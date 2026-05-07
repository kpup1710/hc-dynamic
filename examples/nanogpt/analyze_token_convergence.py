"""Analyze token representation convergence/divergence across GPT layers.

This script loads a nanoGPT checkpoint, runs real token windows through the
model, captures hidden states at each block boundary, and measures whether token
representations collapse together or spread apart across depth.

Usage:
    python analyze_token_convergence.py \
        --ckpt out-train_fineweb10B_hc_1s_negsymwv_48l-d150/ckpt.pt \
        --out-dir analysis/hc_1s_negsymwv_48l_d150_tokens
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


FINEWEB_MAGIC = 20240520
FINEWEB_VERSION = 1
HEADER_SIZE = 256


def log(message: str) -> None:
    print(message, flush=True)


def load_fineweb_tokens(path: Path) -> np.memmap:
    header = np.fromfile(path, dtype=np.int32, count=HEADER_SIZE)
    if int(header[0]) != FINEWEB_MAGIC:
        raise ValueError(f"bad FineWeb magic in {path}: {header[0]}")
    if int(header[1]) != FINEWEB_VERSION:
        raise ValueError(f"bad FineWeb version in {path}: {header[1]}")
    num_tokens = int(header[2])
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_SIZE * 4, shape=(num_tokens,))


def sample_windows(tokens: np.ndarray, batch_size: int, block_size: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"token file is too short for block_size={block_size}")
    starts = rng.integers(0, max_start, size=batch_size)
    batch = np.stack([tokens[s : s + block_size].astype(np.int64) for s in starts])
    return torch.from_numpy(batch)


def token_count_from_fineweb_header(path: Path) -> int:
    header = np.fromfile(path, dtype=np.int32, count=HEADER_SIZE)
    if int(header[0]) != FINEWEB_MAGIC:
        raise ValueError(f"bad FineWeb magic in {path}: {header[0]}")
    if int(header[1]) != FINEWEB_VERSION:
        raise ValueError(f"bad FineWeb version in {path}: {header[1]}")
    return int(header[2])


def resolve_data_paths(args) -> list[Path]:
    if args.data is not None:
        return [args.data]

    manifest_path = args.dataset_manifest
    if manifest_path is None:
        manifest_path = args.ckpt.parent / "dataset_manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        entries = manifest.get(args.split)
        if not entries:
            raise ValueError(f"no split '{args.split}' found in {manifest_path}")
        return [Path(entry["path"]) for entry in entries]

    data_dir = Path(__file__).parent / "data" / "fineweb10B"
    pattern = "fineweb_train_*.bin" if args.split == "train" else "fineweb_val_*.bin"
    paths = sorted(data_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no {pattern} files found in {data_dir}")
    return paths


def sample_windows_from_paths(
    paths: list[Path], batch_size: int, block_size: int, seed: int
) -> tuple[torch.Tensor, list[dict]]:
    rng = np.random.default_rng(seed)
    counts = np.array([token_count_from_fineweb_header(path) for path in paths], dtype=np.int64)
    usable = counts - block_size - 1
    if np.any(usable <= 0):
        bad = [str(path) for path, n in zip(paths, usable) if n <= 0]
        raise ValueError(f"token file(s) too short for block_size={block_size}: {bad}")

    probs = usable / usable.sum()
    shard_indices = rng.choice(len(paths), size=batch_size, p=probs)
    by_shard = {i: load_fineweb_tokens(paths[i]) for i in sorted(set(shard_indices.tolist()))}

    batch = []
    samples = []
    for shard_idx in shard_indices:
        path = paths[int(shard_idx)]
        tokens = by_shard[int(shard_idx)]
        start = int(rng.integers(0, len(tokens) - block_size - 1))
        batch.append(tokens[start : start + block_size].astype(np.int64))
        samples.append({"path": str(path), "start": start})
    return torch.from_numpy(np.stack(batch)), samples


def load_model(ckpt_path: Path, device: torch.device) -> GPT:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = GPT(GPTConfig(**cfg))
    state_dict = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"warning: missing keys while loading checkpoint: {len(missing)}")
    if unexpected:
        print(f"warning: unexpected keys while loading checkpoint: {len(unexpected)}")
    model.to(device)
    model.eval()
    return model


def append_state(
    states: list[tuple[str, torch.Tensor]],
    name: str,
    x: torch.Tensor,
    model: GPT,
    batch_size: int,
    keep_on_device: bool,
) -> None:
    captured = x.detach().float() if x.shape[0] == batch_size else model.reduce_stream(x).detach().float()
    if not keep_on_device:
        captured = captured.cpu()
    states.append((name, captured))


def detach_state(x: torch.Tensor, keep_on_device: bool) -> torch.Tensor:
    x = x.detach().float()
    return x if keep_on_device else x.cpu()


def tensor_for_numpy(x: torch.Tensor) -> torch.Tensor:
    return x.detach().cpu()


def scalar(x: torch.Tensor) -> float:
    return float(x.detach().cpu())


def quantile_scalar(x: torch.Tensor, q: float) -> float:
    return scalar(torch.quantile(x, q))


def set_robust_ylim(ax, values: np.ndarray, nonnegative: bool = True) -> None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return
    if nonnegative:
        finite = finite[finite >= 0]
        if finite.size == 0:
            return
        upper = float(np.quantile(finite, 0.99))
        if upper <= 0:
            upper = float(finite.max())
        if upper > 0:
            ax.set_ylim(bottom=0.0, top=upper * 1.1)
    else:
        lower, upper = np.quantile(finite, [0.01, 0.99])
        if lower < upper:
            pad = 0.05 * (upper - lower)
            ax.set_ylim(float(lower - pad), float(upper + pad))


def finite_for_plot(values: np.ndarray) -> np.ndarray:
    values = np.array(values, dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def plot_with_nonfinite_markers(ax, x, values, *, color, lw, alpha, label=None):
    values = np.array(values, dtype=float, copy=True)
    finite = np.isfinite(values)
    ax.plot(
        x,
        np.where(finite, values, np.nan),
        color=color,
        lw=lw,
        alpha=alpha,
        label=label,
    )
    if np.any(~finite):
        finite_positive = values[finite & (values > 0)]
        marker_y = float(np.nanmax(finite_positive)) if finite_positive.size else 1.0
        ax.scatter(
            x[~finite],
            np.full(np.count_nonzero(~finite), marker_y),
            color=color,
            marker="x",
            s=32,
            linewidths=1.2,
            alpha=0.95,
            zorder=5,
        )


@torch.no_grad()
def collect_states(
    model: GPT,
    idx: torch.Tensor,
    capture: str,
    verbose: bool = False,
    keep_states_on_device: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    b, t = idx.size()
    if t > model.config.block_size:
        raise ValueError(f"sequence length {t} exceeds model block_size {model.config.block_size}")

    device = next(model.parameters()).device
    idx = idx.to(device)
    pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)

    x = model.transformer.drop(model.transformer.wte(idx) + model.transformer.wpe(pos))
    states = []
    if capture in ("all", "block"):
        states.append(("embed", detach_state(x, keep_states_on_device)))

    x = model.expand_stream(x)
    if capture in ("all", "block"):
        append_state(states, "stream_in", x, model, b, keep_states_on_device)

    vrl_state = model.vrl_state
    if vrl_state is not None:
        vrl_state.reset()

    for layer_idx, block in enumerate(model.transformer.h):
        if capture == "attn_pre":
            append_state(states, f"attn_pre_{layer_idx:02d}", x, model, b, keep_states_on_device)
            x = block.forward_attn_residual(x, vrl_state=vrl_state)
            x = block.hc_mlp(x)
        elif capture == "attn":
            x = block.forward_attn_residual(x, vrl_state=vrl_state)
            append_state(states, f"attn_{layer_idx:02d}", x, model, b, keep_states_on_device)
            x = block.hc_mlp(x)
        else:
            x = block(x, vrl_state=vrl_state)
            append_state(states, f"block_{layer_idx:02d}", x, model, b, keep_states_on_device)
        if verbose and ((layer_idx + 1) % 8 == 0 or layer_idx + 1 == len(model.transformer.h)):
            log(f"captured block {layer_idx + 1}/{len(model.transformer.h)}")

    if capture in ("all", "block"):
        x = model.transformer.ln_f(x)
        x = model.reduce_stream(x)
        states.append(("final", detach_state(x, keep_states_on_device)))
    return states


def effective_rank_from_singular_values(s: torch.Tensor) -> float:
    energy = s.square()
    total = energy.sum()
    if total <= 0:
        return 0.0
    p = energy / total
    entropy = -(p * (p + 1e-30).log()).sum()
    return scalar(entropy.exp())


def offdiag_mean(mat: torch.Tensor) -> float:
    n = mat.shape[-1]
    if n <= 1:
        return float("nan")
    return scalar(
        (mat.sum(dim=(-2, -1)) - mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).mean()
        / (n * (n - 1))
    )


def layer_metrics(name: str, x: torch.Tensor, x0: torch.Tensor | None, prev: torch.Tensor | None) -> dict:
    # x: batch, time, channel
    b, t, c = x.shape
    flat = x.reshape(b * t, c)
    centered = flat - flat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    token_centered = x - x.mean(dim=1, keepdim=True)

    x_norm = x.norm(dim=-1)
    x_unit = F.normalize(x, dim=-1)
    gram = x_unit @ x_unit.transpose(-1, -2)

    diffs = x[:, :, None, :] - x[:, None, :, :]
    dists = diffs.square().sum(dim=-1).sqrt()

    row = {
        "layer": name,
        "mean_norm": scalar(x_norm.mean()),
        "median_norm": scalar(x_norm.median()),
        "std_norm": scalar(x_norm.std(unbiased=False)),
        "min_norm": scalar(x_norm.min()),
        "p05_norm": quantile_scalar(x_norm, 0.05),
        "p95_norm": quantile_scalar(x_norm, 0.95),
        "max_norm": scalar(x_norm.max()),
        "token_variance": scalar(token_centered.square().sum(dim=-1).mean()),
        "effective_rank": effective_rank_from_singular_values(s),
        "mean_token_cosine": offdiag_mean(gram),
        "mean_token_distance": offdiag_mean(dists),
        "max_token_cosine": scalar(
            (gram - torch.eye(t, device=gram.device, dtype=gram.dtype).unsqueeze(0)).amax()
        ),
    }

    if x0 is not None:
        row["cosine_to_embed"] = scalar(F.cosine_similarity(flat, x0.reshape(b * t, c), dim=-1).mean())
        row["rms_delta_from_embed"] = scalar((x - x0).square().mean().sqrt())
    else:
        row["cosine_to_embed"] = 1.0
        row["rms_delta_from_embed"] = 0.0

    if prev is not None:
        delta = x - prev
        delta_norm = delta.norm(dim=-1)
        row["cosine_to_prev"] = scalar(F.cosine_similarity(flat, prev.reshape(b * t, c), dim=-1).mean())
        row["rms_delta_from_prev"] = scalar(delta.square().mean().sqrt())
        row["mean_step_norm"] = scalar(delta_norm.mean())
        row["median_step_norm"] = scalar(delta_norm.median())
        row["p95_step_norm"] = quantile_scalar(delta_norm, 0.95)
        row["max_step_norm"] = scalar(delta_norm.max())
    else:
        row["cosine_to_prev"] = 1.0
        row["rms_delta_from_prev"] = 0.0
        row["mean_step_norm"] = 0.0
        row["median_step_norm"] = 0.0
        row["p95_step_norm"] = 0.0
        row["max_step_norm"] = 0.0

    return row


def cauchy_tail_metrics(
    states: list[tuple[str, torch.Tensor]], eps_values: list[float], verbose: bool = False
) -> tuple[list[dict], dict]:
    names = [name for name, _ in states]
    stacked = torch.stack([x.reshape(-1, x.shape[-1]) for _, x in states], dim=0)
    num_states, num_tokens, _ = stacked.shape

    rows = []
    for start in range(num_states):
        tail = stacked[start:]
        tail_len = tail.shape[0]
        if tail_len == 1:
            per_token_diameter = torch.zeros(num_tokens)
            per_token_mean_pair = torch.zeros(num_tokens)
            adjacent = torch.zeros(num_tokens)
        else:
            # [tokens, tail_len, dim] -> [tokens, tail_len, tail_len]
            pairwise = torch.cdist(tail.transpose(0, 1), tail.transpose(0, 1))
            upper = torch.triu_indices(tail_len, tail_len, offset=1, device=tail.device)
            upper_dist = pairwise[:, upper[0], upper[1]]
            per_token_diameter = upper_dist.max(dim=-1).values
            per_token_mean_pair = upper_dist.mean(dim=-1)
            adjacent = (tail[1:] - tail[:-1]).norm(dim=-1).mean(dim=0)

        rows.append(
            {
                "tail_start_index": start,
                "tail_start_layer": names[start],
                "tail_length": tail_len,
                "mean_tail_diameter": scalar(per_token_diameter.mean()),
                "median_tail_diameter": scalar(per_token_diameter.median()),
                "p95_tail_diameter": quantile_scalar(per_token_diameter, 0.95),
                "max_tail_diameter": scalar(per_token_diameter.max()),
                "mean_pairwise_tail_distance": scalar(per_token_mean_pair.mean()),
                "mean_adjacent_step": scalar(adjacent.mean()),
            }
        )
        if verbose and ((start + 1) % 10 == 0 or start + 1 == num_states):
            log(f"computed Cauchy tails {start + 1}/{num_states}")

    criterion = {}
    for eps in eps_values:
        first = next((r for r in rows if r["max_tail_diameter"] <= eps), None)
        criterion[str(eps)] = {
            "passes": first is not None,
            "first_tail_start_layer": first["tail_start_layer"] if first else None,
            "first_tail_start_index": first["tail_start_index"] if first else None,
        }

    return rows, criterion


def per_token_timeseries(states: list[tuple[str, torch.Tensor]]) -> tuple[list[str], torch.Tensor]:
    names = [name for name, _ in states]
    stacked = torch.stack([x for _, x in states], dim=0)
    return names, stacked


def per_token_cauchy_tail_diameter(stacked: torch.Tensor) -> torch.Tensor:
    # stacked: layers, batch, time, dim. Returns layers, batch, time.
    num_states = stacked.shape[0]
    rows = []
    for start in range(num_states):
        tail = stacked[start:]
        tail_len = tail.shape[0]
        if tail_len == 1:
            rows.append(torch.zeros_like(stacked[0, :, :, 0]))
            continue

        flat_tail = tail.reshape(tail_len, -1, tail.shape[-1]).transpose(0, 1)
        pairwise = torch.cdist(flat_tail, flat_tail)
        upper = torch.triu_indices(tail_len, tail_len, offset=1, device=tail.device)
        diam = pairwise[:, upper[0], upper[1]].max(dim=-1).values
        rows.append(diam.reshape(stacked.shape[1], stacked.shape[2]))
    return torch.stack(rows, dim=0)


def write_per_token_csv(
    names: list[str], stacked: torch.Tensor, tail_diameter: torch.Tensor, out_dir: Path
) -> None:
    stacked_cpu = tensor_for_numpy(stacked)
    tail_diameter_cpu = tensor_for_numpy(tail_diameter)
    norms = stacked_cpu.norm(dim=-1)
    step_norms = torch.zeros_like(norms)
    step_norms[1:] = (stacked_cpu[1:] - stacked_cpu[:-1]).norm(dim=-1)
    rows = []
    for layer_idx, name in enumerate(names):
        for batch_idx in range(stacked_cpu.shape[1]):
            for token_idx in range(stacked_cpu.shape[2]):
                rows.append(
                    {
                        "layer_index": layer_idx,
                        "layer": name,
                        "sequence": batch_idx,
                        "token_position": token_idx,
                        "norm": float(norms[layer_idx, batch_idx, token_idx]),
                        "step_norm": float(step_norms[layer_idx, batch_idx, token_idx]),
                        "tail_diameter": float(tail_diameter_cpu[layer_idx, batch_idx, token_idx]),
                    }
                )
    write_csv(rows, out_dir / "per_token_metrics.csv")


def write_nonfinite_report(
    names: list[str], stacked: torch.Tensor, tail_diameter: torch.Tensor, out_dir: Path
) -> None:
    stacked_cpu = tensor_for_numpy(stacked)
    tail_diameter_cpu = tensor_for_numpy(tail_diameter)
    norms = stacked_cpu.norm(dim=-1)
    step_norms = torch.zeros_like(norms)
    step_norms[1:] = (stacked_cpu[1:] - stacked_cpu[:-1]).norm(dim=-1)

    rows = []
    for metric_name, values in (
        ("norm", norms),
        ("step_norm", step_norms),
        ("tail_diameter", tail_diameter_cpu),
    ):
        bad = ~torch.isfinite(values)
        for layer_idx, batch_idx, token_idx in bad.nonzero(as_tuple=False).tolist():
            rows.append(
                {
                    "metric": metric_name,
                    "layer_index": layer_idx,
                    "layer": names[layer_idx],
                    "sequence": batch_idx,
                    "token_position": token_idx,
                    "token_k": token_idx + 1,
                    "value": str(values[layer_idx, batch_idx, token_idx].item()),
                }
            )
    if rows:
        write_csv(rows, out_dir / "nonfinite_per_token_points.csv")


def write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows: list[dict], cauchy_rows: list[dict], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    x = np.arange(len(rows))
    labels = [r["layer"] for r in rows]

    def plot_series(keys, title, ylabel, filename, yscale=None):
        fig, ax = plt.subplots(figsize=(10, 5))
        for key in keys:
            values = np.array([r[key] for r in rows], dtype=float)
            values[~np.isfinite(values)] = np.nan
            ax.plot(x, values, marker=".", linewidth=1.4, label=key)
        ax.set_title(title)
        ax.set_xlabel("captured state")
        ax.set_ylabel(ylabel)
        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-6)
        tick_step = max(1, math.ceil(len(labels) / 12))
        ax.set_xticks(x[::tick_step])
        ax.set_xticklabels(labels[::tick_step], rotation=35, ha="right")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)

    plot_series(
        ["mean_token_cosine", "cosine_to_embed", "cosine_to_prev"],
        "Token representation cosine metrics across depth",
        "cosine",
        "token_cosines.png",
    )
    plot_series(
        ["token_variance", "mean_token_distance", "rms_delta_from_embed"],
        "Token spread and drift across depth",
        "value",
        "token_spread_drift.png",
        yscale="symlog",
    )
    plot_series(
        ["mean_norm", "median_norm", "p95_norm", "max_norm"],
        "Token norm distribution across depth",
        "L2 norm",
        "token_norms.png",
        yscale="symlog",
    )
    plot_series(
        ["mean_step_norm", "median_step_norm", "p95_step_norm", "max_step_norm"],
        "Consecutive-layer activation difference norm",
        r"$\|X_l - X_{l-1}\|$",
        "consecutive_layer_delta_norms.png",
        yscale="symlog",
    )
    plot_series(
        ["effective_rank"],
        "Representation rank and norm across depth",
        "value",
        "token_effective_rank.png",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ("mean_tail_diameter", "p95_tail_diameter", "max_tail_diameter"):
        values = np.array([r[key] for r in cauchy_rows], dtype=float)
        values[~np.isfinite(values)] = np.nan
        ax.plot(
            np.arange(len(cauchy_rows)),
            values,
            marker=".",
            linewidth=1.4,
            label=key,
        )
    ax.set_title("Cauchy tail diameter across depth")
    ax.set_xlabel("tail start state")
    ax.set_ylabel("max pairwise token-state distance within tail")
    ax.set_yscale("symlog", linthresh=1e-6)
    tick_step = max(1, math.ceil(len(labels) / 12))
    ax.set_xticks(np.arange(len(labels))[::tick_step])
    ax.set_xticklabels(labels[::tick_step], rotation=35, ha="right")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cauchy_tail_diameter.png", dpi=150)
    plt.close(fig)


def make_per_token_plots(
    names: list[str],
    stacked: torch.Tensor,
    tail_diameter: torch.Tensor,
    out_dir: Path,
    plot_first_n_tokens: int | None = None,
    plot_last_n_tokens: int | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping per-token plots")
        return

    per_token_dir = out_dir / "per_token_plots"
    per_token_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(names))
    tick_step = max(1, math.ceil(len(names) / 8))
    tick_positions = x[::tick_step]
    tick_labels = [names[i] for i in tick_positions]
    token_count = stacked.shape[2]
    if plot_first_n_tokens is not None and plot_first_n_tokens > 0:
        token_indices = list(range(0, min(plot_first_n_tokens, token_count)))
    elif plot_last_n_tokens is not None and plot_last_n_tokens > 0:
        token_indices = list(range(max(0, token_count - plot_last_n_tokens), token_count))
    else:
        token_indices = list(range(token_count))
    plotted_token_count = len(token_indices)
    cmap = plt.cm.viridis
    token_colors = cmap(np.linspace(0, 1.0, max(plotted_token_count, 1)))
    line_width = 2.8 if plotted_token_count <= 32 else 1.6
    line_alpha = 0.9 if plotted_token_count <= 32 else 0.45
    show_legend = plotted_token_count <= 32
    stacked_cpu = tensor_for_numpy(stacked)
    tail_diameter_cpu = tensor_for_numpy(tail_diameter)
    norms = stacked_cpu.norm(dim=-1).numpy()
    step_norms = np.zeros_like(norms)
    step_norms[1:] = (stacked_cpu[1:] - stacked_cpu[:-1]).norm(dim=-1).numpy()
    diam = tail_diameter_cpu.numpy()

    for batch_idx in range(stacked.shape[1]):
        fig, axes = plt.subplots(3, 1, figsize=(14, 11))
        if plotted_token_count == token_count:
            token_range = "all token positions"
        elif token_indices and token_indices[0] == 0:
            token_range = f"first {plotted_token_count} token positions"
        else:
            token_range = f"last {plotted_token_count} token positions"
        fig.suptitle(
            f"Token trajectories for sampled sequence {batch_idx} ({token_range})",
            fontsize=12,
        )

        ax = axes[0]
        for color_idx, token_idx in enumerate(token_indices):
            plot_with_nonfinite_markers(
                ax,
                x,
                norms[:, batch_idx, token_idx],
                color=token_colors[color_idx],
                lw=line_width,
                alpha=line_alpha,
                label=f"k={token_idx + 1}" if show_legend else None,
            )
        ax.set_ylabel(r"$\|X_k\|$")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([])
        ax.grid(True, alpha=0.22)
        if show_legend:
            ax.legend(fontsize=7, ncol=min(token_count, 8), loc="upper right")

        ax = axes[1]
        for color_idx, token_idx in enumerate(token_indices):
            plot_with_nonfinite_markers(
                ax,
                x,
                step_norms[:, batch_idx, token_idx],
                color=token_colors[color_idx],
                lw=line_width,
                alpha=line_alpha,
                label=f"k={token_idx + 1}" if show_legend else None,
            )
        ax.set_ylabel(r"$\|X_l - X_{l-1}\|$")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([])
        ax.grid(True, alpha=0.22)
        if show_legend:
            ax.legend(fontsize=7, ncol=min(token_count, 8), loc="upper right")

        ax = axes[2]
        for color_idx, token_idx in enumerate(token_indices):
            plot_with_nonfinite_markers(
                ax,
                x,
                diam[:, batch_idx, token_idx],
                color=token_colors[color_idx],
                lw=line_width,
                alpha=line_alpha,
                label=f"k={token_idx + 1}" if show_legend else None,
            )
        ax.set_xlabel("captured transformer state across depth")
        ax.set_ylabel("Cauchy tail diameter")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=8)
        ax.grid(True, alpha=0.22)
        if show_legend:
            ax.legend(fontsize=7, ncol=min(token_count, 8), loc="upper right")
        else:
            sm = plt.cm.ScalarMappable(
                cmap=cmap,
                norm=plt.Normalize(vmin=token_indices[0] + 1, vmax=token_indices[-1] + 1),
            )
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=axes, pad=0.01, fraction=0.025)
            cbar.set_label("token position k")

        fig.subplots_adjust(left=0.08, right=0.92, top=0.93, bottom=0.14, hspace=0.28)
        fig.savefig(per_token_dir / f"sequence_{batch_idx:02d}_tokens.png", dpi=150)
        plt.close(fig)


def parse_eps_list(text: str) -> list[float]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError("--cauchy-eps must contain at least one float")
    return values


def analyze(args) -> None:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    log(f"loading checkpoint: {args.ckpt}")
    model = load_model(args.ckpt, device)
    log(f"loaded model on {device}")

    data_paths = resolve_data_paths(args)
    log(f"sampling {args.split} tokens from {len(data_paths)} shard(s)")
    idx, samples = sample_windows_from_paths(
        data_paths, args.batch_size, args.block_size, args.seed
    )
    keep_states_on_device = args.metrics_device == "same"
    log(
        "running forward capture: "
        f"batch_size={args.batch_size}, block_size={args.block_size}, "
        f"metrics_device={args.metrics_device}"
    )
    states = collect_states(
        model,
        idx,
        capture=args.capture,
        verbose=args.verbose,
        keep_states_on_device=keep_states_on_device,
    )
    state_device = str(states[0][1].device) if states else "unknown"
    log(f"captured {len(states)} states on {state_device}")
    x0 = states[0][1]

    rows = []
    prev = None
    log("computing token norm / spread metrics")
    for state_idx, (name, x) in enumerate(states):
        rows.append(layer_metrics(name, x, x0=x0, prev=prev))
        prev = x
        if args.verbose and ((state_idx + 1) % 10 == 0 or state_idx + 1 == len(states)):
            log(f"computed layer metrics {state_idx + 1}/{len(states)}")

    eps_values = parse_eps_list(args.cauchy_eps)
    log(f"computing Cauchy tail metrics for eps={eps_values}")
    cauchy_rows, cauchy_criterion = cauchy_tail_metrics(
        states, eps_values, verbose=args.verbose
    )
    state_names, state_stack = per_token_timeseries(states)
    token_tail_diameter = per_token_cauchy_tail_diameter(state_stack)

    log("writing outputs")
    write_csv(rows, out_dir / "token_convergence_metrics.csv")
    write_csv(cauchy_rows, out_dir / "cauchy_criterion_metrics.csv")
    write_per_token_csv(state_names, state_stack, token_tail_diameter, out_dir)
    write_nonfinite_report(state_names, state_stack, token_tail_diameter, out_dir)
    summary = {
        "ckpt": str(args.ckpt),
        "split": args.split,
        "data": [str(path) for path in data_paths],
        "samples": samples,
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "seed": args.seed,
        "device": args.device,
        "metrics_device": args.metrics_device,
        "state_device": state_device,
        "capture": args.capture,
        "per_token_plots": bool(args.per_token_plots),
        "plot_first_n_tokens": args.plot_first_n_tokens,
        "plot_last_n_tokens": args.plot_last_n_tokens,
        "no_plot": bool(args.no_plot),
        "metrics": rows,
        "cauchy_eps": eps_values,
        "cauchy_criterion": cauchy_criterion,
        "cauchy_metrics": cauchy_rows,
    }
    (out_dir / "token_convergence_summary.json").write_text(json.dumps(summary, indent=2))
    if not args.no_plot:
        log("writing plots")
        make_plots(rows, cauchy_rows, out_dir)
        if args.per_token_plots:
            log("writing per-token plots")
            make_per_token_plots(
                state_names,
                state_stack,
                token_tail_diameter,
                out_dir,
                plot_first_n_tokens=args.plot_first_n_tokens,
                plot_last_n_tokens=args.plot_last_n_tokens,
            )

    first = rows[0]
    last = rows[-1]
    print(f"Wrote token convergence analysis to {out_dir}")
    print(
        "embed -> final: "
        f"mean_token_cosine {first['mean_token_cosine']:.4f} -> {last['mean_token_cosine']:.4f}, "
        f"mean_norm {first['mean_norm']:.4f} -> {last['mean_norm']:.4f}, "
        f"token_variance {first['token_variance']:.4f} -> {last['token_variance']:.4f}, "
        f"effective_rank {first['effective_rank']:.2f} -> {last['effective_rank']:.2f}, "
        f"cosine_to_embed {last['cosine_to_embed']:.4f}"
    )
    last_tail = cauchy_rows[-2] if len(cauchy_rows) >= 2 else cauchy_rows[-1]
    print(
        "cauchy tail check: "
        f"last nontrivial tail starts at {last_tail['tail_start_layer']}, "
        f"max_tail_diameter={last_tail['max_tail_diameter']:.4f}, "
        f"mean_tail_diameter={last_tail['mean_tail_diameter']:.4f}"
    )
    for eps, result in cauchy_criterion.items():
        status = "passes" if result["passes"] else "fails"
        layer = result["first_tail_start_layer"]
        print(f"  eps={eps}: {status}" + (f" from {layer}" if layer else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dataset-manifest", type=Path, default=None)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--metrics-device",
        choices=("cpu", "same"),
        default="cpu",
        help="Where to keep captured states and run metrics. 'same' keeps them on the model device.",
    )
    ap.add_argument(
        "--capture", choices=("attn_pre", "attn", "block", "all"), default="attn"
    )
    ap.add_argument("--cauchy-eps", default="0.1,0.5,1.0,2.0")
    ap.add_argument("--per-token-plots", action="store_true")
    ap.add_argument(
        "--plot-last-n-tokens",
        type=int,
        default=None,
        help="When plotting per-token trajectories, show only the last N token positions.",
    )
    ap.add_argument(
        "--plot-first-n-tokens",
        type=int,
        default=None,
        help="When plotting per-token trajectories, show only the first N token positions.",
    )
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    analyze(args)


if __name__ == "__main__":
    main()
