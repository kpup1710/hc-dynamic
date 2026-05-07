"""Eigenvalue analysis of attention value matrices (W_V) for a trained checkpoint.

Extracts W_V from either:
1) packed c_attn.weight (legacy), or
2) constrained c_v.raw where W_V = -(L L^T + eps I),
computes eigenvalues and singular values, and writes per-layer summary + plots.

Usage:
    python analyze_wv_eigvals.py \
        --ckpt out-train_fineweb10B_hc_1s_48l-d150/ckpt.pt \
        --out-dir analysis/hc_1s_48l_d150

Notes on the math
-----------------
nn.Linear(c_attn).weight has shape (3*n_embd, n_embd); rows are stacked
[W_Q; W_K; W_V]. W_V is therefore (n_embd, n_embd) and square, so full
eigenvalues are well-defined (generally complex).

Per-head view: split W_V along the output dim into n_head blocks of
shape (head_dim, n_embd). Per-head W_V is NOT square, so we additionally
report per-head W_OV = W_O_head @ W_V_head (shape n_embd x n_embd, rank
<= head_dim) which is the interpretability circuit that moves information
through the residual stream.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch


def _layer_key_score(key):
    preference = (".attn.", ".attn_branch.", ".hc_attn.")
    for i, tag in enumerate(preference):
        if tag in key:
            return i
    return len(preference)


def find_c_attn_keys(state_dict):
    """Return one (layer_idx, key) per layer. HC aliases one attn module under
    multiple paths (attn, attn_branch.attn, hc_attn.branch.attn) — they point
    at the same parameters, so we keep a single canonical key per layer."""
    pat = re.compile(r"\.(\d+)\..*c_attn\.weight$")
    by_layer = {}
    for k in state_dict.keys():
        m = pat.search(k)
        if not m or not k.endswith("c_attn.weight"):
            continue
        li = int(m.group(1))
        existing = by_layer.get(li)
        if existing is None or _layer_key_score(k) < _layer_key_score(existing):
            by_layer[li] = k
    return sorted(by_layer.items())


def find_c_v_raw_keys(state_dict):
    """Return one (layer_idx, key) per layer for constrained c_v.raw."""
    pat = re.compile(r"\.(\d+)\..*c_v\.raw$")
    by_layer = {}
    for k in state_dict.keys():
        m = pat.search(k)
        if not m or not k.endswith("c_v.raw"):
            continue
        li = int(m.group(1))
        existing = by_layer.get(li)
        if existing is None or _layer_key_score(k) < _layer_key_score(existing):
            by_layer[li] = k
    return sorted(by_layer.items())


def find_c_proj_key(state_dict, layer_idx):
    """Attention output projection for a given layer. Returns None if missing."""
    pat = re.compile(rf"\.{layer_idx}\..*attn.*c_proj\.weight$")
    for k in state_dict.keys():
        if pat.search(k):
            return k
    # fallback: look for c_proj under any attn-like scope
    for k in state_dict.keys():
        if f".{layer_idx}." in k and "attn" in k and k.endswith("c_proj.weight"):
            return k
    return None


def eig_stats(eigvals):
    mag = np.abs(eigvals)
    re = eigvals.real
    im = eigvals.imag
    return {
        "n": int(eigvals.size),
        "max_abs": float(mag.max()),
        "min_abs": float(mag.min()),
        "mean_abs": float(mag.mean()),
        "median_abs": float(np.median(mag)),
        "spectral_radius": float(mag.max()),
        "n_complex": int(np.sum(np.abs(im) > 1e-8)),
        "max_real": float(re.max()),
        "min_real": float(re.min()),
        "frac_outside_unit": float(np.mean(mag > 1.0)),
    }


def svd_stats(s):
    return {
        "n": int(s.size),
        "sigma_max": float(s.max()),
        "sigma_min": float(s.min()),
        "sigma_mean": float(s.mean()),
        "cond": float(s.max() / max(s.min(), 1e-30)),
        "stable_rank": float((s ** 2).sum() / (s.max() ** 2)),
        "nuclear": float(s.sum()),
        "frob": float(np.sqrt((s ** 2).sum())),
    }


def analyze(ckpt_path: Path, out_dir: Path, plot: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    cfg = ckpt.get("config", {})
    n_embd = int(cfg.get("n_embd", 0)) or None
    n_head = int(cfg.get("n_head", 0)) or None

    c_attn_keys = find_c_attn_keys(sd)
    c_v_raw_keys = find_c_v_raw_keys(sd)
    if not c_attn_keys and not c_v_raw_keys:
        raise SystemExit("No c_attn.weight or c_v.raw keys found; check checkpoint structure")

    # infer n_embd / n_head if missing
    if c_attn_keys:
        W0 = sd[c_attn_keys[0][1]]
        if n_embd is None:
            n_embd = W0.shape[1]
        assert W0.shape == (3 * n_embd, n_embd), f"unexpected c_attn shape {W0.shape}"
    else:
        raw0 = sd[c_v_raw_keys[0][1]]
        if n_embd is None:
            n_embd = raw0.shape[1]
        assert raw0.shape == (n_embd, n_embd), f"unexpected c_v.raw shape {raw0.shape}"

    if n_head is None:
        # fall back — caller may override via CLI if wrong
        n_head = 6
    head_dim = n_embd // n_head

    key_by_layer = {}
    for layer_idx, key in c_attn_keys:
        key_by_layer[layer_idx] = ("c_attn", key)
    for layer_idx, key in c_v_raw_keys:
        key_by_layer[layer_idx] = ("c_v_raw", key)

    per_layer = []
    all_eig = []  # (layer_idx, eigvals) pairs for combined plot
    all_sv = []
    wv_eps = float(cfg.get("wv_negdef_eps", 1e-4))

    for layer_idx in sorted(key_by_layer):
        key_type, key = key_by_layer[layer_idx]
        if key_type == "c_attn":
            W = sd[key].float().cpu().numpy()
            Wv = W[2 * n_embd : 3 * n_embd, :]  # (n_embd, n_embd)
        else:
            raw = sd[key].float().cpu().numpy()
            L = np.tril(raw)
            Wv = -(L @ L.T + wv_eps * np.eye(n_embd, dtype=raw.dtype))

        # full W_V eigenvalues (complex in general)
        eig = np.linalg.eigvals(Wv)
        sv = np.linalg.svd(Wv, compute_uv=False)

        row = {
            "layer": layer_idx,
            "Wv_source": key_type,
            "Wv_shape": list(Wv.shape),
            "Wv_eig": eig_stats(eig),
            "Wv_svd": svd_stats(sv),
        }

        # optional per-head W_OV = W_O_h @ W_V_h (n_embd x n_embd, rank <= head_dim)
        c_proj_key = find_c_proj_key(sd, layer_idx)
        if c_proj_key is not None:
            Wo = sd[c_proj_key].float().cpu().numpy()  # (n_embd, n_embd)
            per_head = []
            for h in range(n_head):
                Wv_h = Wv[h * head_dim : (h + 1) * head_dim, :]        # (head_dim, n_embd)
                Wo_h = Wo[:, h * head_dim : (h + 1) * head_dim]        # (n_embd, head_dim)
                Wov_h = Wo_h @ Wv_h                                    # (n_embd, n_embd)
                eig_h = np.linalg.eigvals(Wov_h)
                sv_h = np.linalg.svd(Wov_h, compute_uv=False)
                per_head.append({
                    "head": h,
                    "Wov_eig": eig_stats(eig_h),
                    "Wov_svd_top": svd_stats(sv_h[:head_dim]),  # non-zero part
                })
            row["per_head"] = per_head

        per_layer.append(row)
        all_eig.append((layer_idx, eig))
        all_sv.append((layer_idx, sv))

        # save raw arrays (eigvals are complex; save re/im separately)
        np.savez(
            out_dir / f"layer_{layer_idx:02d}.npz",
            Wv_eig_real=eig.real,
            Wv_eig_imag=eig.imag,
            Wv_sv=sv,
        )

    summary = {
        "ckpt": str(ckpt_path),
        "n_embd": n_embd,
        "n_head": n_head,
        "head_dim": head_dim,
        "n_layers": len(per_layer),
        "per_layer": per_layer,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir/'summary.json'} ({len(per_layer)} layers)")

    # compact table
    print(f"\n{'layer':>5} {'|λ|_max':>9} {'|λ|_med':>9} {'σ_max':>8} {'σ_min':>8} {'stab_rank':>9} {'cond':>10}")
    for r in per_layer:
        e, s = r["Wv_eig"], r["Wv_svd"]
        print(f"{r['layer']:>5} {e['max_abs']:>9.4f} {e['median_abs']:>9.4f} "
              f"{s['sigma_max']:>8.4f} {s['sigma_min']:>8.4f} "
              f"{s['stable_rank']:>9.2f} {s['cond']:>10.2e}")

    if plot:
        make_plots(all_eig, all_sv, out_dir)


def make_plots(all_eig, all_sv, out_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    # 1. All eigenvalues in complex plane, colored by layer
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("viridis")
    L = len(all_eig)
    for i, (layer_idx, eig) in enumerate(all_eig):
        ax.scatter(eig.real, eig.imag, s=4, alpha=0.5,
                   color=cmap(i / max(L - 1, 1)), label=f"L{layer_idx}" if i in (0, L // 2, L - 1) else None)
    # unit circle
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), "k--", lw=0.8, alpha=0.5)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title("W_V eigenvalues (all layers)")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "wv_eigvals_complex_plane.png", dpi=150)
    plt.close(fig)

    # 2. Spectral radius and sigma_max per layer
    layers = [l for l, _ in all_eig]
    spec_rad = [np.abs(e).max() for _, e in all_eig]
    sigma_max = [s.max() for _, s in all_sv]
    sigma_min = [s.min() for _, s in all_sv]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(layers, spec_rad, "o-", label="spectral radius max|λ|")
    ax.plot(layers, sigma_max, "s-", label="σ_max")
    ax.plot(layers, sigma_min, "^-", label="σ_min")
    ax.axhline(1.0, color="k", lw=0.7, ls="--", alpha=0.6)
    ax.set_xlabel("layer index")
    ax.set_ylabel("value")
    ax.set_title("W_V spectrum per layer")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "wv_spectrum_per_layer.png", dpi=150)
    plt.close(fig)

    # 3. Singular-value curves overlaid, colored by layer
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (layer_idx, sv) in enumerate(all_sv):
        ax.plot(sv, color=cmap(i / max(L - 1, 1)), alpha=0.6, lw=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("index")
    ax.set_ylabel("σ (log)")
    ax.set_title("W_V singular-value decay (all layers)")
    fig.tight_layout()
    fig.savefig(out_dir / "wv_singular_values.png", dpi=150)
    plt.close(fig)

    print(f"Wrote plots to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    analyze(args.ckpt, args.out_dir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
