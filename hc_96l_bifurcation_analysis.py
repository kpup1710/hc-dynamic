"""Checkpoint-side HC case constraint audit for the 96-layer runs.

This script analyzes the runs referenced by examples/nanogpt/run_96l_cases.sh.
For each available checkpoint it:

1. Loads the checkpoint config and model.
2. Reconstructs each layer's W_v matrix from the trained model.
3. Computes per-layer eigenvalues, lambda_max, and positive-eigenvalue counts.
4. Computes the token-indexed bifurcation criterion
       sum_i alpha_i beta_i / (1 - h_i)
   and the threshold
       L / lambda_max.
5. Computes the critical h_1* implied by the configured token-wise case parameters.
6. Produces run-wise summaries and plots.

Missing or still-training runs are reported and skipped gracefully.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


RUN_CONFIGS = (
    ("hc-s1-case1-96l", "config/train_fineweb10B_hc_s1_case1_96l.py"),
    ("hc-s1-case2-96l", "config/train_fineweb10B_hc_s1_case2_96l.py"),
    ("hc-s1-case3-96l", "config/train_fineweb10B_hc_s1_case3_96l.py"),
    ("hc-s1-case4-96l", "config/train_fineweb10B_hc_s1_case4_96l.py"),
    ("hc-s1-case5-96l", "config/train_fineweb10B_hc_s1_case5_96l.py"),
    ("hc-s2-case1-96l", "config/train_fineweb10B_hc_s2_case1_96l.py"),
    ("hc-s2-case2-96l", "config/train_fineweb10B_hc_s2_case2_96l.py"),
    ("hc-s2-case3-96l", "config/train_fineweb10B_hc_s2_case3_96l.py"),
    ("hc-s2-case4-96l", "config/train_fineweb10B_hc_s2_case4_96l.py"),
)


@dataclass
class RunPaths:
    run_name: str
    config_path: str
    out_dir: Path
    ckpt: Path
    summary: Path
    config_effective: Path


def run_ckpt_dir(config_path: str, dim_tag: str) -> str:
    return f"out-{Path(config_path).stem}-{dim_tag}"


def discover_out_dir(nanogpt_dir: Path, run_name: str, config_path: str, dim_tag: str) -> Path:
    expected = nanogpt_dir / run_ckpt_dir(config_path, dim_tag)
    candidates = []
    for metadata_path in nanogpt_dir.glob("out-*/run_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text())
        except Exception:
            continue
        wandb = metadata.get("wandb", {})
        run_name_meta = wandb.get("run_name") or ""
        out_dir_meta = metadata.get("out_dir")
        if run_name_meta == f"{run_name}-{dim_tag}" and out_dir_meta:
            candidates.append(nanogpt_dir / out_dir_meta)
    if expected.exists():
        return expected
    if candidates:
        return candidates[0]
    return expected


def get_run_paths(nanogpt_dir: Path, n_embd: int) -> list[RunPaths]:
    dim_tag = f"d{n_embd}"
    out = []
    for run_name, config_path in RUN_CONFIGS:
        out_dir = discover_out_dir(nanogpt_dir, run_name, config_path, dim_tag)
        out.append(
            RunPaths(
                run_name=run_name,
                config_path=config_path,
                out_dir=out_dir,
                ckpt=out_dir / "ckpt.pt",
                summary=out_dir / "summary.json",
                config_effective=out_dir / "config_effective.json",
            )
        )
    return out


def relation_label(value: float, threshold: float, tol: float = 1e-8) -> str:
    diff = value - threshold
    if abs(diff) <= tol:
        return "equal"
    return "above" if diff > 0 else "below"


def critical_h1(alpha: np.ndarray, beta: np.ndarray, h: np.ndarray, threshold: float) -> float:
    if len(h) == 0:
        return math.nan
    rest = 0.0
    for i in range(1, len(h)):
        denom = 1.0 - h[i]
        if abs(denom) <= 1e-12:
            return math.nan
        rest += alpha[i] * beta[i] / denom
    critical_denom = threshold - rest
    if abs(critical_denom) <= 1e-12:
        return math.nan
    return float(1.0 - (alpha[0] * beta[0]) / critical_denom)


def load_model(nanogpt_dir: Path, ckpt_path: Path):
    sys.path.insert(0, str(nanogpt_dir.resolve()))
    from model import GPT, GPTConfig  # pylint: disable=import-error

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return ckpt, cfg, model


def layer_wv_spectrum(model) -> list[dict]:
    rows = []
    with torch.no_grad():
        for layer_idx, block in enumerate(model.transformer.h):
            attn = block.attn
            if not hasattr(attn, "c_v") or attn.c_v is None:
                continue
            c_v = attn.c_v
            if hasattr(c_v, "weight") and callable(c_v.weight):
                weight = c_v.weight().detach().cpu().to(torch.float64).numpy()
            else:
                raise ValueError(
                    f"Layer {layer_idx} c_v does not expose a callable weight(); "
                    f"type={type(c_v).__name__}"
                )
            eigvals = np.linalg.eigvalsh(weight)
            rows.append(
                {
                    "layer": layer_idx,
                    "lambda_max": float(eigvals.max()),
                    "lambda_min": float(eigvals.min()),
                    "n_positive": int(np.sum(eigvals > 1e-8)),
                    "n_negative": int(np.sum(eigvals < -1e-8)),
                    "n_near_zero": int(np.sum(np.abs(eigvals) <= 1e-8)),
                    "eigvals": eigvals,
                }
            )
    return rows


def run_status(paths: RunPaths, ckpt_meta: dict | None) -> str:
    if not paths.ckpt.exists():
        return "missing"
    if paths.summary.exists():
        try:
            summary = json.loads(paths.summary.read_text())
            if summary.get("ok") is True and int(summary.get("iter_num", -1)) == int(
                ckpt_meta.get("iter_num", -2) if ckpt_meta is not None else -2
            ):
                return "finished"
        except Exception:
            pass
    if ckpt_meta is not None:
        return "in_progress"
    return "checkpoint_only"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_margins(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    names = [row["run"] + ("*" if row["status"] != "finished" else "") for row in rows]
    margins = [row["condition_minus_threshold"] for row in rows]
    colors = ["#1f77b4" if m < 0 else "#d62728" if m > 0 else "#9467bd" for m in margins]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(names, margins, color=colors)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_ylabel("condition_sum - threshold")
    ax.set_title("Bifurcation margin by run")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out_dir / "condition_margin.png", dpi=150)
    plt.close(fig)


def plot_h1_vs_critical(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    names = [row["run"] + ("*" if row["status"] != "finished" else "") for row in rows]
    h1 = [row["h1"] for row in rows]
    h1_star = [row["h1_star"] for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, h1, marker="o", lw=2, label="configured h1")
    ax.plot(x, h1_star, marker="s", lw=2, label="critical h1*")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35)
    ax.set_ylabel("h1")
    ax.set_title("Configured h1 vs critical h1*")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "h1_vs_h1_star.png", dpi=150)
    plt.close(fig)


def plot_lambda_max(out_dir: Path, layer_rows_by_run: dict[str, list[dict]]) -> None:
    if not layer_rows_by_run:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for run_name, layer_rows in layer_rows_by_run.items():
        xs = [row["layer"] for row in layer_rows]
        ys = [row["lambda_max"] for row in layer_rows]
        label = run_name
        if any(row.get("status") != "finished" for row in layer_rows):
            label = f"{run_name}*"
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1.6, label=label)
    ax.set_xlabel("layer")
    ax.set_ylabel("lambda_max(W_v)")
    ax.set_title("Per-layer lambda_max(W_v)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "lambda_max_per_layer.png", dpi=150)
    plt.close(fig)


def analyze(args) -> None:
    runs = get_run_paths(args.nanogpt_dir, args.n_embd)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    missing_rows = []
    all_layer_rows = []
    layer_rows_by_run: dict[str, list[dict]] = {}

    for paths in runs:
        if not paths.ckpt.exists():
            missing_rows.append(
                {
                    "run": paths.run_name,
                    "status": "missing",
                    "ckpt": str(paths.ckpt),
                    "out_dir": str(paths.out_dir),
                }
            )
            print(f"[missing] {paths.run_name}: {paths.ckpt}")
            continue

        print(f"[analyze] {paths.run_name}: {paths.ckpt}")
        ckpt_meta, cfg, model = load_model(args.nanogpt_dir, paths.ckpt)
        if bool(getattr(cfg, "attn_case_constrained_learnable", False)):
            alpha_t, h_t, beta_t = model.get_effective_attn_case_values(
                seq_len=cfg.block_size, device="cpu", dtype=torch.float64
            )
            alpha = alpha_t.numpy()
            h = h_t.numpy()
            beta = beta_t.numpy()
        else:
            alpha = np.asarray(cfg.attn_case_alpha_values, dtype=np.float64)
            h = np.asarray(cfg.attn_case_h_values, dtype=np.float64)
            beta = np.asarray(cfg.attn_case_beta_values, dtype=np.float64)
            if alpha.size != cfg.block_size or h.size != cfg.block_size or beta.size != cfg.block_size:
                raise ValueError(
                    f"{paths.run_name}: expected token-indexed alpha/h/beta of length block_size={cfg.block_size}, "
                    f"got alpha={alpha.size}, h={h.size}, beta={beta.size}"
                )

        condition_sum = float(np.sum(alpha * beta / (1.0 - h)))
        layer_rows = layer_wv_spectrum(model)
        if not layer_rows:
            raise ValueError(f"{paths.run_name}: no constrained W_v layers found")
        lambda_max_values = np.asarray([row["lambda_max"] for row in layer_rows], dtype=np.float64)
        if bool(getattr(cfg, "fixed_spectrum_symmetric_wv", False)):
            lambda_max_ref = -1.0 if int(getattr(cfg, "wv_num_positive", 0)) == 0 else 1.0
        elif bool(getattr(cfg, "fixed_negative_identity_wv", False)):
            lambda_max_ref = -1.0
        else:
            lambda_max_ref = float(lambda_max_values.max())
        threshold = float(cfg.block_size / lambda_max_ref)
        h1_star = critical_h1(alpha, beta, h, threshold)
        rel = relation_label(condition_sum, threshold, tol=args.relation_tol)
        status = run_status(paths, ckpt_meta)
        summary = {
            "run": paths.run_name,
            "status": status,
            "iter_num": int(ckpt_meta.get("iter_num", -1)),
            "block_size": int(cfg.block_size),
            "n_layer": int(cfg.n_layer),
            "n_embd": int(cfg.n_embd),
            "fixed_spectrum_symmetric_wv": bool(getattr(cfg, "fixed_spectrum_symmetric_wv", False)),
            "wv_num_positive": int(getattr(cfg, "wv_num_positive", -1)),
            "h1": float(h[0]),
            "h1_star": h1_star,
            "condition_sum": condition_sum,
            "threshold": threshold,
            "condition_minus_threshold": float(condition_sum - threshold),
            "relation": rel,
            "analysis_kind": "constraint_audit",
            "lambda_max_reference": float(lambda_max_ref),
            "lambda_max_mean": float(lambda_max_values.mean()),
            "lambda_max_std": float(lambda_max_values.std()),
            "lambda_max_min": float(lambda_max_values.min()),
            "lambda_max_max": float(lambda_max_values.max()),
            "lambda_max_abs_deviation_max": float(np.max(np.abs(lambda_max_values - lambda_max_ref))),
            "layer_positive_eigs_min": int(min(row["n_positive"] for row in layer_rows)),
            "layer_positive_eigs_max": int(max(row["n_positive"] for row in layer_rows)),
            "ckpt": str(paths.ckpt),
        }
        summary_rows.append(summary)
        layer_rows_by_run[paths.run_name] = layer_rows

        run_out = out_dir / paths.run_name
        run_out.mkdir(parents=True, exist_ok=True)
        per_layer_rows = []
        for row in layer_rows:
            per_layer_rows.append(
                {
                    "run": paths.run_name,
                    "status": status,
                    "layer": row["layer"],
                    "lambda_max": row["lambda_max"],
                    "lambda_min": row["lambda_min"],
                    "n_positive": row["n_positive"],
                    "n_negative": row["n_negative"],
                    "n_near_zero": row["n_near_zero"],
                }
            )
        write_csv(run_out / "wv_layer_spectrum.csv", per_layer_rows)
        (run_out / "bifurcation_summary.json").write_text(json.dumps(summary, indent=2))
        all_layer_rows.extend(per_layer_rows)
        print(
            f"  status={status} iter={summary['iter_num']} "
            f"condition={condition_sum:.6f} threshold={threshold:.6f} relation={rel} "
            f"h1={summary['h1']:.6f} h1*={summary['h1_star']:.6f} "
            f"max|lambda_max-layer-ref|={summary['lambda_max_abs_deviation_max']:.3e}"
        )

    write_csv(out_dir / "bifurcation_summary.csv", summary_rows)
    write_csv(out_dir / "wv_layer_spectrum_all.csv", all_layer_rows)
    (out_dir / "bifurcation_summary.json").write_text(
        json.dumps({"runs": summary_rows, "missing": missing_rows}, indent=2)
    )
    plot_margins(out_dir, summary_rows)
    plot_h1_vs_critical(out_dir, summary_rows)
    plot_lambda_max(out_dir, layer_rows_by_run)
    print(f"\nWrote bifurcation analysis to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nanogpt-dir", type=Path, default=Path("examples/nanogpt"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_cases_bifurcation"),
    )
    parser.add_argument("--n-embd", type=int, default=150)
    parser.add_argument("--relation-tol", type=float, default=1e-8)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
