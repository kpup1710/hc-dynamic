"""Plot first-token trajectories to inspect token coalescence in activation space.

This is intentionally separate from the token-convergence/Cauchy analysis. It
captures hidden states across depth, projects the first N token trajectories to
2D with PCA, and measures which token endpoints land close together.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hc_96l_token_convergence_analysis import discover_out_dir, infer_block_size


RUN_CONFIGS = (
    ("hc-s1-case1-96l-partial10", "config/train_fineweb10B_hc_s1_case1_96l_partial10_constrained.py"),
    ("hc-s1-case2-96l-partial10", "config/train_fineweb10B_hc_s1_case2_96l_partial10_constrained.py"),
    ("hc-s1-case3-96l-partial10", "config/train_fineweb10B_hc_s1_case3_96l_partial10_constrained.py"),
    ("hc-s1-case4-96l-partial10", "config/train_fineweb10B_hc_s1_case4_96l_partial10_constrained.py"),
    ("hc-s1-case5-96l-partial10", "config/train_fineweb10B_hc_s1_case5_96l_partial10_constrained.py"),
    ("hc-s2-case1-96l-partial10", "config/train_fineweb10B_hc_s2_case1_96l_partial10_constrained.py"),
    ("hc-s2-case2-96l-partial10", "config/train_fineweb10B_hc_s2_case2_96l_partial10_constrained.py"),
    ("hc-s2-case3-96l-partial10", "config/train_fineweb10B_hc_s2_case3_96l_partial10_constrained.py"),
    ("hc-s2-case4-96l-partial10", "config/train_fineweb10B_hc_s2_case4_96l_partial10_constrained.py"),
)


def import_token_analyzer(nanogpt_dir: Path):
    sys.path.insert(0, str(nanogpt_dir.resolve()))
    import analyze_token_convergence as analyzer

    return analyzer


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_reduced_state(analyzer, states, name, x, model, batch_size):
    captured = x.detach().float() if x.shape[0] == batch_size else model.reduce_stream(x).detach().float()
    states.append((name, captured.cpu()))


def apply_attention_only_block(analyzer, block, x, vrl_state=None):
    """Run the block attention residual and attention-side h correction, skipping MLP."""
    torch = analyzer.torch
    x_in = x
    x = block.forward_attn_residual(x, vrl_state=vrl_state)
    if getattr(block, "attn_h_correction_n", 0) > 0:
        if getattr(block, "attn_h_constraint", None) is not None:
            _, h, _ = block.attn_h_constraint.effective_values(
                seq_len=x_in.size(1), device=x_in.device, dtype=x_in.dtype
            )
            h = h.view(1, x_in.size(1), 1)
            x = x + (h - 1.0) * x_in
        else:
            n = min(block.attn_h_correction_n, x_in.size(1))
            head = (block.attn_h_correction_value - 1.0) * x_in[:, :n]
            if n < x_in.size(1):
                x = x + torch.cat([head, torch.zeros_like(x_in[:, n:])], dim=1)
            else:
                x = x + head
    return x


def collect_attention_only_states(analyzer, model, idx, capture: str, verbose: bool = False):
    """Capture states while applying only attention layers through depth."""
    if capture not in {"attn_pre", "attn", "block", "all"}:
        raise ValueError(f"unsupported capture={capture!r}")

    torch = analyzer.torch
    b, t = idx.size()
    if t > model.config.block_size:
        raise ValueError(f"sequence length {t} exceeds model block_size {model.config.block_size}")

    device = next(model.parameters()).device
    idx = idx.to(device)
    pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)

    x = model.transformer.drop(model.transformer.wte(idx) + model.transformer.wpe(pos))
    states = []
    if capture in ("all", "block"):
        states.append(("embed", x.detach().float().cpu()))

    x = model.expand_stream(x)
    if capture in ("all", "block"):
        append_reduced_state(analyzer, states, "stream_in", x, model, b)

    vrl_state = model.vrl_state
    if vrl_state is not None:
        vrl_state.reset()

    for layer_idx, block in enumerate(model.transformer.h):
        if capture == "attn_pre":
            append_reduced_state(analyzer, states, f"attn_pre_{layer_idx:02d}", x, model, b)
            x = apply_attention_only_block(analyzer, block, x, vrl_state=vrl_state)
        elif capture == "attn":
            x = apply_attention_only_block(analyzer, block, x, vrl_state=vrl_state)
            append_reduced_state(analyzer, states, f"attn_{layer_idx:02d}", x, model, b)
        else:
            x = apply_attention_only_block(analyzer, block, x, vrl_state=vrl_state)
            append_reduced_state(analyzer, states, f"attn_only_{layer_idx:02d}", x, model, b)
        if verbose and ((layer_idx + 1) % 8 == 0 or layer_idx + 1 == len(model.transformer.h)):
            print(f"captured attention-only block {layer_idx + 1}/{len(model.transformer.h)}", flush=True)

    if capture in ("all", "block"):
        x = model.transformer.ln_f(x)
        x = model.reduce_stream(x)
        states.append(("final", x.detach().float().cpu()))
    return states


def finite_pca2(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project [num_points, dim] to 2D, leaving nonfinite input rows as NaN."""
    coords = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    finite_rows = np.isfinite(points).all(axis=1)
    finite_points = points[finite_rows]
    if finite_points.shape[0] == 0:
        return coords, np.full(2, np.nan)

    center = finite_points.mean(axis=0, keepdims=True)
    centered = finite_points - center
    max_abs = float(np.max(np.abs(centered))) if centered.size else 0.0
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return coords, np.full(2, np.nan)
    centered = centered / max_abs
    try:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return coords, np.full(2, np.nan)
    components = vt[: min(2, vt.shape[0])]
    projected = centered @ components.T
    if projected.shape[1] == 1:
        projected = np.pad(projected, ((0, 0), (0, 1)), constant_values=0.0)
    coords[finite_rows] = projected[:, :2]

    scale = float(np.max(s)) if s.size else 0.0
    scaled_s = s / scale if scale > 0 else s
    denom = float(np.square(scaled_s).sum())
    explained = np.full(2, np.nan)
    if denom > 0:
        explained[: min(2, len(s))] = np.square(scaled_s[:2]) / denom
    return coords, explained


def normalize_for_direction_plot(points: np.ndarray) -> np.ndarray:
    """L2-normalize finite activation vectors for a direction-only visualization."""
    original_shape = points.shape
    flat = np.array(points, dtype=np.float64, copy=True).reshape(-1, original_shape[-1])
    finite = np.isfinite(flat).all(axis=-1)
    norms = np.linalg.norm(flat[finite], axis=-1, keepdims=True)
    safe = norms[:, 0] > 0
    finite_indices = np.flatnonzero(finite)
    flat[finite_indices[~safe]] = np.nan
    flat[finite_indices[safe]] = flat[finite_indices[safe]] / norms[safe]
    flat[~finite] = np.nan
    return flat.reshape(original_shape)


def connected_components(close: np.ndarray) -> list[list[int]]:
    seen = np.zeros(close.shape[0], dtype=bool)
    groups = []
    for start in range(close.shape[0]):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        group = []
        while stack:
            i = stack.pop()
            group.append(i)
            for j in np.flatnonzero(close[i]):
                if not seen[j]:
                    seen[j] = True
                    stack.append(int(j))
        groups.append(sorted(group))
    return groups


def endpoint_rows(
    run_name: str,
    sequence_idx: int,
    state_names: list[str],
    selected: np.ndarray,
    token_indices: list[int],
    threshold: float,
) -> tuple[list[dict], list[dict], dict]:
    endpoints = selected[-1]
    finite = np.isfinite(endpoints).all(axis=1)
    pair_rows = []
    for i, token_i in enumerate(token_indices):
        for j, token_j in enumerate(token_indices[i + 1 :], start=i + 1):
            if finite[i] and finite[j]:
                distance = float(np.linalg.norm(endpoints[i] - endpoints[j]))
                close = distance <= threshold
            else:
                distance = float("nan")
                close = False
            pair_rows.append(
                {
                    "run": run_name,
                    "sequence": sequence_idx,
                    "token_i": token_i,
                    "token_j": token_j,
                    "final_state": state_names[-1],
                    "endpoint_distance": distance,
                    "close": close,
                }
            )

    distance_matrix = np.full((len(token_indices), len(token_indices)), np.nan)
    for row in pair_rows:
        i = token_indices.index(row["token_i"])
        j = token_indices.index(row["token_j"])
        distance_matrix[i, j] = distance_matrix[j, i] = row["endpoint_distance"]
    np.fill_diagonal(distance_matrix, 0.0)
    close_matrix = np.isfinite(distance_matrix) & (distance_matrix <= threshold)
    groups = connected_components(close_matrix)
    cluster_rows = []
    for cluster_id, group in enumerate(groups):
        cluster_rows.append(
            {
                "run": run_name,
                "sequence": sequence_idx,
                "cluster_id": cluster_id,
                "tokens": " ".join(str(token_indices[i]) for i in group),
                "size": len(group),
                "all_finite": bool(finite[group].all()),
            }
        )

    finite_distances = distance_matrix[np.triu_indices(len(token_indices), k=1)]
    finite_distances = finite_distances[np.isfinite(finite_distances)]
    summary = {
        "run": run_name,
        "sequence": sequence_idx,
        "final_state": state_names[-1],
        "finite_endpoint_tokens": int(finite.sum()),
        "nonfinite_endpoint_tokens": int((~finite).sum()),
        "min_endpoint_distance": float(finite_distances.min()) if finite_distances.size else float("nan"),
        "median_endpoint_distance": float(np.median(finite_distances)) if finite_distances.size else float("nan"),
        "max_endpoint_distance": float(finite_distances.max()) if finite_distances.size else float("nan"),
        "num_close_pairs": int(sum(row["close"] for row in pair_rows)),
        "num_clusters": len(groups),
        "largest_cluster_size": max((len(group) for group in groups), default=0),
    }
    return pair_rows, cluster_rows, summary


def plot_sequence_trajectories(
    run_name: str,
    sequence_idx: int,
    coords: np.ndarray,
    token_indices: list[int],
    explained: np.ndarray,
    out_path: Path,
    title_suffix: str = "",
    layer_stride: int = 1,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(token_indices), 1)))
    layer_indices = list(range(0, coords.shape[0], max(1, layer_stride)))
    if layer_indices[-1] != coords.shape[0] - 1:
        layer_indices.append(coords.shape[0] - 1)
    plot_coords = coords[layer_indices]
    for color_idx, token_idx in enumerate(token_indices):
        xy = plot_coords[:, color_idx, :]
        finite = np.isfinite(xy).all(axis=1)
        if not finite.any():
            continue
        ax.plot(
            np.where(finite, xy[:, 0], np.nan),
            np.where(finite, xy[:, 1], np.nan),
            color=colors[color_idx],
            lw=3.4,
            alpha=0.9,
            label=f"tok {token_idx}",
        )
        finite_idx = np.flatnonzero(finite)
        start = xy[finite_idx[0]]
        end = xy[finite_idx[-1]]
        ax.scatter(start[0], start[1], color=colors[color_idx], s=18, alpha=0.65)
        if len(finite_idx) >= 2:
            prev = xy[finite_idx[-2]]
            delta = end - prev
        else:
            delta = np.array([0.0, 0.0])
        if np.linalg.norm(delta) > 0:
            ax.annotate(
                "",
                xy=(end[0], end[1]),
                xytext=(prev[0], prev[1]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": colors[color_idx],
                    "lw": 3.4,
                    "mutation_scale": 10,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "alpha": 0.95,
                },
                zorder=5,
            )
        else:
            ax.scatter(end[0], end[1], color=colors[color_idx], marker=">", s=60)

    title = f"{run_name} sequence {sequence_idx}{title_suffix}"
    if layer_stride > 1:
        title += f" | every {layer_stride} layers"
    if np.isfinite(explained).any():
        title += f" | PCA var {explained[0]:.2%}, {explained[1]:.2%}"
    ax.set_title(title)
    ax.set_xlabel("First PCA dimension")
    ax.set_ylabel("Second PCA dimension")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, ncol=2, loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def layer_subset_indices(num_layers: int, layer_stride: int) -> list[int]:
    indices = list(range(0, num_layers, max(1, layer_stride)))
    if indices[-1] != num_layers - 1:
        indices.append(num_layers - 1)
    return indices


def add_endpoint_arrow(ax, prev, end, color, lw=2.8, alpha=0.9):
    delta = end - prev
    if np.linalg.norm(delta) <= 0:
        ax.scatter(end[0], end[1], color=color, marker=">", s=35, alpha=alpha)
        return
    ax.annotate(
        "",
        xy=(end[0], end[1]),
        xytext=(prev[0], prev[1]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": lw,
            "mutation_scale": 8,
            "shrinkA": 0,
            "shrinkB": 0,
            "alpha": alpha,
        },
        zorder=5,
    )


def plot_combined_sequence_unit_trajectories(
    run_name: str,
    coords: np.ndarray,
    token_indices: list[int],
    explained: np.ndarray,
    out_path: Path,
    layer_stride: int = 1,
    title_suffix: str = "unit-norm PCA",
) -> None:
    """Plot [layers, sequences, tokens, 2] with color keyed by sequence."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 8))
    num_sequences = coords.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(num_sequences, 1)))
    layer_indices = layer_subset_indices(coords.shape[0], layer_stride)
    plot_coords = coords[layer_indices]

    for sequence_idx in range(num_sequences):
        color = colors[sequence_idx]
        labeled = False
        for token_offset, _token_idx in enumerate(token_indices):
            xy = plot_coords[:, sequence_idx, token_offset, :]
            finite = np.isfinite(xy).all(axis=1)
            if not finite.any():
                continue
            ax.plot(
                np.where(finite, xy[:, 0], np.nan),
                np.where(finite, xy[:, 1], np.nan),
                color=color,
                lw=2.5,
                alpha=0.52,
                label=f"seq {sequence_idx}" if not labeled else None,
            )
            labeled = True
            finite_idx = np.flatnonzero(finite)
            start = xy[finite_idx[0]]
            end = xy[finite_idx[-1]]
            ax.scatter(start[0], start[1], color=color, s=12, alpha=0.35)
            if len(finite_idx) >= 2:
                add_endpoint_arrow(ax, xy[finite_idx[-2]], end, color, lw=2.4, alpha=0.75)

    title = f"{run_name} | all sampled sequences | {title_suffix}"
    if layer_stride > 1:
        title += f" | every {layer_stride} layers"
    if np.isfinite(explained).any():
        title += f" | PCA var {explained[0]:.2%}, {explained[1]:.2%}"
    ax.set_title(title)
    ax.set_xlabel("First PCA dimension")
    ax.set_ylabel("Second PCA dimension")
    ax.grid(True, alpha=0.32)
    ax.legend(fontsize=8, ncol=2, loc="best", title="input sequence")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_stacked_sequence_unit_trajectories(
    run_name: str,
    coords: np.ndarray,
    explained: np.ndarray,
    out_path: Path,
    layer_stride: int = 1,
) -> None:
    """Plot [layers, sequences, 2], where each point is all selected tokens stacked."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7.5))
    num_sequences = coords.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(num_sequences, 1)))
    layer_indices = layer_subset_indices(coords.shape[0], layer_stride)
    plot_coords = coords[layer_indices]

    for sequence_idx in range(num_sequences):
        color = colors[sequence_idx]
        xy = plot_coords[:, sequence_idx, :]
        finite = np.isfinite(xy).all(axis=1)
        if not finite.any():
            continue
        ax.plot(
            np.where(finite, xy[:, 0], np.nan),
            np.where(finite, xy[:, 1], np.nan),
            color=color,
            lw=3.8,
            alpha=0.9,
            label=f"seq {sequence_idx}",
        )
        finite_idx = np.flatnonzero(finite)
        start = xy[finite_idx[0]]
        end = xy[finite_idx[-1]]
        ax.scatter(start[0], start[1], color=color, s=24, alpha=0.55)
        if len(finite_idx) >= 2:
            add_endpoint_arrow(ax, xy[finite_idx[-2]], end, color, lw=3.4, alpha=0.95)

    title = f"{run_name} | stacked sequence states | unit-norm PCA"
    if layer_stride > 1:
        title += f" | every {layer_stride} layers"
    if np.isfinite(explained).any():
        title += f" | PCA var {explained[0]:.2%}, {explained[1]:.2%}"
    ax.set_title(title)
    ax.set_xlabel("First PCA dimension")
    ax.set_ylabel("Second PCA dimension")
    ax.grid(True, alpha=0.32)
    ax.legend(fontsize=8, ncol=2, loc="best", title="input sequence")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def parse_s1_case(run_name: str) -> int | None:
    for case in range(1, 6):
        if f"hc-s1-case{case}-" in run_name:
            return case
    return None


def setting1_extreme_h_values(
    run_name: str,
    num_tokens: int,
    rest_h: float,
    case2_c0: float,
    case4_h0: float,
) -> dict | None:
    """Return theorem-valid extreme h overrides for Setting-1 cases 1-4.

    For h-only dynamics with alpha=beta=1, define c_i = 1 / (1 - h_i).
    Setting 1 has lambda_max=-1, hence threshold = L / lambda_max = -L.
    """
    case = parse_s1_case(run_name)
    if case not in {1, 2, 3, 4}:
        return None
    if num_tokens < 2:
        raise ValueError("extreme Setting-1 h override requires at least two constrained tokens")
    if rest_h >= 1.0:
        raise ValueError(f"rest_h must be < 1 for Setting-1 cases 1-4, got {rest_h}")
    if case2_c0 >= 0.0:
        raise ValueError(f"case2_c0 must be negative, got {case2_c0}")
    if case4_h0 <= 1.0:
        raise ValueError(f"case4_h0 must be > 1, got {case4_h0}")

    threshold = -float(num_tokens)
    rest_c = 1.0 / (1.0 - rest_h)
    rest_total = (num_tokens - 1) * rest_c

    if case == 1:
        h_values = [rest_h] * num_tokens
        description = "Case 1: all constrained tokens have very negative h_i < 1."
    elif case == 2:
        # A very positive h_0 would make c_0 only mildly negative and violate
        # sum c_i < threshold. The valid extreme is a near-singular h_0=1+eps,
        # equivalently a very large negative c_0.
        h0 = 1.0 - 1.0 / case2_c0
        h_values = [h0] + [rest_h] * (num_tokens - 1)
        description = (
            "Case 2: h_0 is just above 1, giving very negative c_0; "
            "remaining constrained tokens have very negative h_i < 1."
        )
    elif case == 3:
        c0 = threshold - rest_total
        h0 = 1.0 - 1.0 / c0
        h_values = [h0] + [rest_h] * (num_tokens - 1)
        description = (
            "Case 3: h_0 is chosen from the equality constraint; "
            "remaining constrained tokens have very negative h_i < 1."
        )
    else:
        h_values = [case4_h0] + [rest_h] * (num_tokens - 1)
        description = (
            "Case 4: h_0 is very positive; remaining constrained tokens "
            "have very negative h_i < 1."
        )

    c_values = [1.0 / (1.0 - h) for h in h_values]
    condition_sum = float(sum(c_values))
    if case == 2 and not condition_sum < threshold:
        raise ValueError(f"Case 2 override violates sum<threshold: {condition_sum} !< {threshold}")
    if case == 3 and not abs(condition_sum - threshold) < 1e-6:
        raise ValueError(f"Case 3 override violates sum=threshold: {condition_sum} != {threshold}")
    if case == 4 and not condition_sum > threshold:
        raise ValueError(f"Case 4 override violates sum>threshold: {condition_sum} !> {threshold}")

    return {
        "case": case,
        "description": description,
        "num_tokens": num_tokens,
        "h_values": h_values,
        "c_values": c_values,
        "condition_sum": condition_sum,
        "threshold": threshold,
        "rest_h": rest_h,
        "case2_c0": case2_c0,
        "case4_h0": case4_h0,
    }


class FixedAttnHOverride:
    """Analysis-only token-wise h correction object.

    It mimics the small interface used by nanoGPT blocks:
    `effective_values(seq_len, device, dtype) -> alpha, h, beta`.
    """

    def __init__(self, analyzer, h_values: list[float]):
        self.analyzer = analyzer
        self.h_values = list(float(x) for x in h_values)

    def effective_values(self, seq_len=None, device=None, dtype=None):
        torch = self.analyzer.torch
        n = len(self.h_values) if seq_len is None else int(seq_len)
        constrained_n = min(n, len(self.h_values))
        h = torch.ones(n, dtype=torch.float32)
        if constrained_n > 0:
            h[:constrained_n] = torch.tensor(self.h_values[:constrained_n], dtype=torch.float32)
        alpha = torch.ones(n, dtype=torch.float32)
        beta = torch.ones(n, dtype=torch.float32)
        if device is not None:
            alpha = alpha.to(device=device)
            h = h.to(device=device)
            beta = beta.to(device=device)
        if dtype is not None:
            alpha = alpha.to(dtype=dtype)
            h = h.to(dtype=dtype)
            beta = beta.to(dtype=dtype)
        return alpha, h, beta


def apply_attn_h_override(analyzer, model, override: dict) -> dict:
    torch = analyzer.torch
    h = torch.tensor(override["h_values"], dtype=torch.float32, device=next(model.parameters()).device)
    alpha = torch.ones_like(h)
    beta = torch.ones_like(h)

    if hasattr(model, "attn_h_constraint"):
        model.attn_h_constraint.init_from_effective(alpha, h, beta)
        effective_alpha, effective_h, effective_beta = model.attn_h_constraint.effective_values(
            seq_len=len(override["h_values"]), device=h.device, dtype=torch.float32
        )
    elif hasattr(model, "attn_case_constraint"):
        model.attn_case_constraint.init_from_effective(alpha, h, beta)
        effective_alpha, effective_h, effective_beta = model.attn_case_constraint.effective_values(
            seq_len=len(override["h_values"]), device=h.device, dtype=torch.float32
        )
    else:
        # Older checkpoints may have been trained before the h-correction flags
        # were written into the checkpoint config. Attach an analysis-only
        # token-wise h correction to every block while keeping all pretrained
        # weights unchanged.
        fixed = FixedAttnHOverride(analyzer, override["h_values"])
        object.__setattr__(model, "attn_h_constraint", fixed)
        for block in model.transformer.h:
            block.attn_h_correction_n = len(override["h_values"])
            object.__setattr__(block, "attn_h_constraint", fixed)
        effective_alpha, effective_h, effective_beta = fixed.effective_values(
            seq_len=len(override["h_values"]), device=h.device, dtype=torch.float32
        )

    effective_h_cpu = effective_h.detach().cpu().tolist()
    effective_c = [1.0 / (1.0 - float(x)) for x in effective_h_cpu]
    return override | {
        "effective_h_values": effective_h_cpu,
        "effective_c_values": effective_c,
        "effective_condition_sum": float(sum(effective_c)),
        "effective_alpha_values": effective_alpha.detach().cpu().tolist(),
        "effective_beta_values": effective_beta.detach().cpu().tolist(),
    }


def analyze_run(analyzer, args, run_name: str, config_path: str) -> dict:
    run_dir = discover_out_dir(args.nanogpt_dir, run_name, config_path, f"d{args.n_embd}")
    ckpt = run_dir / "ckpt.pt"
    if not ckpt.exists():
        return {"run": run_name, "missing": str(ckpt)}

    run_out = args.out_dir / run_name
    plot_dir = run_out / "trajectory_plots"
    run_out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    block_size = infer_block_size(ckpt, args.block_size)
    dataset_manifest = args.dataset_manifest or ckpt.parent / "dataset_manifest.json"
    run_args = SimpleNamespace(
        ckpt=ckpt,
        data=args.data,
        dataset_manifest=dataset_manifest,
        split=args.split,
    )

    print(f"[capture:{args.forward_mode}] {run_name}: {ckpt}", flush=True)
    device = analyzer.torch.device(args.device)
    model = analyzer.load_model(ckpt, device)
    h_override = None
    if args.extreme_s1_h:
        h_override = setting1_extreme_h_values(
            run_name,
            num_tokens=args.extreme_s1_tokens,
            rest_h=args.extreme_s1_rest_h,
            case2_c0=args.extreme_s1_case2_c0,
            case4_h0=args.extreme_s1_case4_h0,
        )
        if h_override is not None:
            h_override = apply_attn_h_override(analyzer, model, h_override)
            print(
                "[h-override] "
                f"{run_name}: sum={h_override['effective_condition_sum']:.6g}, "
                f"threshold={h_override['threshold']:.6g}, "
                f"h={', '.join(f'{x:.4g}' for x in h_override['effective_h_values'])}",
                flush=True,
            )
    data_paths = analyzer.resolve_data_paths(run_args)
    idx, samples = analyzer.sample_windows_from_paths(
        data_paths, args.batch_size, block_size, args.seed
    )
    if args.forward_mode == "full":
        states = analyzer.collect_states(
            model,
            idx,
            capture=args.capture,
            verbose=args.verbose,
            keep_states_on_device=False,
        )
    else:
        states = collect_attention_only_states(
            analyzer,
            model,
            idx,
            capture=args.capture,
            verbose=args.verbose,
        )
    state_names = [name for name, _ in states]
    stacked = np.stack([x.numpy() for _, x in states], axis=0)

    token_indices = list(range(min(args.first_n_tokens, stacked.shape[2])))
    pair_rows = []
    cluster_rows = []
    summary_rows = []
    coordinate_rows = []
    combined_coordinate_rows = []
    unit_coordinate_rows = []
    endpoint_norm_rows = []

    all_selected = stacked[:, :, token_indices, :]
    all_selected_flat = all_selected.reshape(-1, all_selected.shape[-1])
    all_selected_flat_coords, all_selected_explained = finite_pca2(all_selected_flat)
    all_selected_coords = all_selected_flat_coords.reshape(
        all_selected.shape[0],
        all_selected.shape[1],
        all_selected.shape[2],
        2,
    )
    if not args.unit_pca_only:
        plot_combined_sequence_unit_trajectories(
            run_name,
            all_selected_coords,
            token_indices,
            all_selected_explained,
            plot_dir / f"all_sequences_first{len(token_indices)}_pca_trajectories.png",
            layer_stride=args.plot_layer_stride,
            title_suffix="raw activation PCA",
        )

    all_direction = normalize_for_direction_plot(all_selected)
    all_direction_flat = all_direction.reshape(-1, all_direction.shape[-1])
    all_direction_flat_coords, all_direction_explained = finite_pca2(all_direction_flat)
    all_direction_coords = all_direction_flat_coords.reshape(
        all_direction.shape[0],
        all_direction.shape[1],
        all_direction.shape[2],
        2,
    )
    plot_combined_sequence_unit_trajectories(
        run_name,
        all_direction_coords,
        token_indices,
        all_direction_explained,
        plot_dir / f"all_sequences_first{len(token_indices)}_unit_pca_trajectories.png",
        layer_stride=args.plot_layer_stride,
    )

    stacked_sequence_vectors = all_selected.reshape(
        all_selected.shape[0],
        all_selected.shape[1],
        all_selected.shape[2] * all_selected.shape[3],
    )
    stacked_sequence_directions = normalize_for_direction_plot(stacked_sequence_vectors)
    stacked_sequence_flat = stacked_sequence_directions.reshape(
        -1, stacked_sequence_directions.shape[-1]
    )
    stacked_sequence_flat_coords, stacked_sequence_explained = finite_pca2(stacked_sequence_flat)
    stacked_sequence_coords = stacked_sequence_flat_coords.reshape(
        stacked_sequence_directions.shape[0],
        stacked_sequence_directions.shape[1],
        2,
    )
    plot_stacked_sequence_unit_trajectories(
        run_name,
        stacked_sequence_coords,
        stacked_sequence_explained,
        plot_dir / f"all_sequences_stacked_first{len(token_indices)}_unit_pca_trajectories.png",
        layer_stride=args.plot_layer_stride,
    )

    for sequence_idx in range(stacked.shape[1]):
        selected = stacked[:, sequence_idx, token_indices, :]
        if not args.unit_pca_only:
            flat = selected.reshape(-1, selected.shape[-1])
            flat_coords, explained = finite_pca2(flat)
            coords = flat_coords.reshape(selected.shape[0], selected.shape[1], 2)
            plot_sequence_trajectories(
                run_name,
                sequence_idx,
                coords,
                token_indices,
                explained,
                plot_dir / f"sequence_{sequence_idx:02d}_first{len(token_indices)}_pca_trajectories.png",
                title_suffix=" | raw activations",
                layer_stride=args.plot_layer_stride,
            )
        else:
            explained = np.full(2, np.nan)
            coords = np.full((selected.shape[0], selected.shape[1], 2), np.nan)

        if not args.combined_plots_only:
            direction_selected = normalize_for_direction_plot(selected)
            direction_flat = direction_selected.reshape(-1, direction_selected.shape[-1])
            direction_flat_coords, direction_explained = finite_pca2(direction_flat)
            direction_coords = direction_flat_coords.reshape(selected.shape[0], selected.shape[1], 2)
            plot_sequence_trajectories(
                run_name,
                sequence_idx,
                direction_coords,
                token_indices,
                direction_explained,
                plot_dir / f"sequence_{sequence_idx:02d}_first{len(token_indices)}_unit_pca_trajectories.png",
                title_suffix=" | unit-norm directions",
                layer_stride=args.plot_layer_stride,
            )
        pairs, clusters, summary = endpoint_rows(
            run_name,
            sequence_idx,
            state_names,
            selected,
            token_indices,
            args.endpoint_threshold,
        )
        pair_rows.extend(pairs)
        cluster_rows.extend(clusters)
        summary_rows.append(
            summary
            | {
                "pca_var_1": explained[0],
                "pca_var_2": explained[1],
                "combined_pca_var_1": all_selected_explained[0],
                "combined_pca_var_2": all_selected_explained[1],
                "combined_unit_pca_var_1": all_direction_explained[0],
                "combined_unit_pca_var_2": all_direction_explained[1],
            }
        )

        for layer_idx, state_name in enumerate(state_names):
            for token_offset, token_idx in enumerate(token_indices):
                activation = selected[layer_idx, token_offset]
                x, y = coords[layer_idx, token_offset]
                coordinate_rows.append(
                    {
                        "run": run_name,
                        "sequence": sequence_idx,
                        "layer_index": layer_idx,
                        "layer": state_name,
                        "token_position": token_idx,
                        "pca_x": x,
                        "pca_y": y,
                        "distance_to_activation_zero": (
                            float(np.linalg.norm(activation))
                            if np.isfinite(activation).all()
                            else float("nan")
                        ),
                    }
                )
                ux, uy = all_direction_coords[layer_idx, sequence_idx, token_offset]
                cx, cy = all_selected_coords[layer_idx, sequence_idx, token_offset]
                unit_coordinate_rows.append(
                    {
                        "run": run_name,
                        "sequence": sequence_idx,
                        "layer_index": layer_idx,
                        "layer": state_name,
                        "token_position": token_idx,
                        "unit_pca_x": ux,
                        "unit_pca_y": uy,
                    }
                )
                combined_coordinate_rows.append(
                    {
                        "run": run_name,
                        "sequence": sequence_idx,
                        "layer_index": layer_idx,
                        "layer": state_name,
                        "token_position": token_idx,
                        "combined_pca_x": cx,
                        "combined_pca_y": cy,
                    }
                )
        for token_offset, token_idx in enumerate(token_indices):
            endpoint = selected[-1, token_offset]
            endpoint_norm_rows.append(
                {
                    "run": run_name,
                    "sequence": sequence_idx,
                    "final_state": state_names[-1],
                    "token_position": token_idx,
                    "endpoint_norm": (
                        float(np.linalg.norm(endpoint))
                        if np.isfinite(endpoint).all()
                        else float("nan")
                    ),
                    "finite": bool(np.isfinite(endpoint).all()),
                }
            )

    write_csv(pair_rows, run_out / "endpoint_pairwise_distances.csv")
    write_csv(cluster_rows, run_out / "endpoint_clusters.csv")
    write_csv(summary_rows, run_out / "sequence_coalescence_summary.csv")
    if not args.unit_pca_only:
        write_csv(coordinate_rows, run_out / "pca_trajectory_coordinates.csv")
        write_csv(combined_coordinate_rows, run_out / "combined_pca_trajectory_coordinates.csv")
    write_csv(unit_coordinate_rows, run_out / "combined_unit_pca_trajectory_coordinates.csv")
    write_csv(endpoint_norm_rows, run_out / "endpoint_norms.csv")
    (run_out / "coalescence_summary.json").write_text(
        json.dumps(
            {
                "run": run_name,
                "ckpt": str(ckpt),
                "capture": args.capture,
                "forward_mode": args.forward_mode,
                "split": args.split,
                "batch_size": args.batch_size,
                "block_size": block_size,
                "seed": args.seed,
                "device": args.device,
                "state_device": "cpu",
                "first_n_tokens": len(token_indices),
                "endpoint_threshold": args.endpoint_threshold,
                "plot_layer_stride": args.plot_layer_stride,
                "unit_pca_only": bool(args.unit_pca_only),
                "combined_plots_only": bool(args.combined_plots_only),
                "h_override": h_override,
                "combined_unit_pca_plot": str(
                    plot_dir / f"all_sequences_first{len(token_indices)}_unit_pca_trajectories.png"
                ),
                "stacked_sequence_unit_pca_plot": str(
                    plot_dir
                    / f"all_sequences_stacked_first{len(token_indices)}_unit_pca_trajectories.png"
                ),
                "samples": samples,
                "sequences": summary_rows,
            },
            indent=2,
        )
    )

    finite_mins = [row["min_endpoint_distance"] for row in summary_rows if math.isfinite(row["min_endpoint_distance"])]
    return {
        "run": run_name,
        "ckpt": str(ckpt),
        "out_dir": str(run_out),
        "forward_mode": args.forward_mode,
        "h_override": h_override,
        "num_sequences": len(summary_rows),
        "min_endpoint_distance": min(finite_mins) if finite_mins else float("nan"),
        "largest_cluster_size": max((row["largest_cluster_size"] for row in summary_rows), default=0),
    }


def resolve_device(analyzer, requested: str) -> str:
    if requested == "auto":
        return "cuda" if analyzer.torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not analyzer.torch.cuda.is_available():
        raise RuntimeError(f"requested {requested}, but torch.cuda.is_available() is False")
    return requested


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanogpt-dir", type=Path, default=Path("examples/nanogpt"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_partial10_token_coalescence"),
    )
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dataset-manifest", type=Path, default=None)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--n-embd", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--capture", choices=("attn_pre", "attn", "block", "all"), default="attn_pre")
    ap.add_argument(
        "--forward-mode",
        choices=("full", "attention_only"),
        default="full",
        help="Use 'attention_only' to skip every MLP layer during the forward pass.",
    )
    ap.add_argument("--first-n-tokens", type=int, default=10)
    ap.add_argument(
        "--plot-layer-stride",
        type=int,
        default=1,
        help="Plot only every Nth captured layer, always including the final captured layer.",
    )
    ap.add_argument(
        "--unit-pca-only",
        action="store_true",
        help="Skip raw-activation PCA plots and write only unit-norm PCA visualizations.",
    )
    ap.add_argument(
        "--combined-plots-only",
        action="store_true",
        help="Skip per-sequence plots; write only the combined token and stacked-sequence unit-PCA plots.",
    )
    ap.add_argument(
        "--endpoint-threshold",
        type=float,
        default=1.0,
        help="Final activation-space distance used to mark two tokens as coalesced.",
    )
    ap.add_argument(
        "--extreme-s1-h",
        action="store_true",
        help=(
            "After loading each pretrained Setting-1 case checkpoint, override only the "
            "attention h-correction values with theorem-valid extreme values before analysis."
        ),
    )
    ap.add_argument(
        "--extreme-s1-tokens",
        type=int,
        default=10,
        help="Number of constrained token positions to override for --extreme-s1-h.",
    )
    ap.add_argument(
        "--extreme-s1-rest-h",
        type=float,
        default=-5.0,
        help="Very negative h_i used for non-leading constrained tokens in Setting-1 overrides.",
    )
    ap.add_argument(
        "--extreme-s1-case2-c0",
        type=float,
        default=-1000.0,
        help=(
            "Negative c_0=1/(1-h_0) for Setting-1 Case 2. "
            "This produces h_0=1-1/c_0 just above 1 while preserving sum<threshold."
        ),
    )
    ap.add_argument(
        "--extreme-s1-case4-h0",
        type=float,
        default=5.0,
        help="Very positive h_0 used for Setting-1 Case 4.",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    analyzer = import_token_analyzer(args.nanogpt_dir)
    args.device = resolve_device(analyzer, args.device)
    print(
        f"Using device: {args.device} "
        f"(torch.cuda.is_available()={analyzer.torch.cuda.is_available()}, "
        f"cuda_device_count={analyzer.torch.cuda.device_count()})",
        flush=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for run_name, config_path in RUN_CONFIGS:
        row = analyze_run(analyzer, args, run_name, config_path)
        if "missing" in row:
            print(f"[missing] {run_name}: {row['missing']}", flush=True)
            missing.append(row)
        else:
            rows.append(row)

    write_csv(rows, args.out_dir / "combined_coalescence_summary.csv")
    (args.out_dir / "combined_coalescence_summary.json").write_text(
        json.dumps({"runs": rows, "missing": missing}, indent=2)
    )
    print(f"Wrote token coalescence analysis to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
