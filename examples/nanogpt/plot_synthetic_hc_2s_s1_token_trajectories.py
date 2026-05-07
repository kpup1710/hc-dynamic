#!/usr/bin/env python3
"""Synthetic 2-stream HC Setting-1 token trajectory plots.

Each token has TWO streams (stream 1 = solid, stream 2 = dashed, same color).
Four cases correspond to the four H-matrix regimes in the hc_2s S1 configs:

  Case 1  H=[[-0.6,0.1],[0.1,-0.5]]  — symmetric decay, both streams → 0 tightly
  Case 2  H=[[-0.5,0  ],[0  ,0  ]]   — stream 2 marginally stable, weakly damped
  Case 3  H=[[0  ,0.5],[-0.5,0  ]]   — anti-symmetric coupling → oscillatory spiral to 0
  Case 4  H=[[0.2,0  ],[0  ,0.1]]    — positive diagonal → attention-driven nonzero FP
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


NUM_SEQS = 4
TOKENS_PER_SEQ = 2
_N = NUM_SEQS * TOKENS_PER_SEQ  # = 8

SEQ_PALETTE = ["#D65F5F", "#F28E2B", "#59A14F", "#4878CF"]

# Token layout: seq0=[0,1], seq1=[2,3], seq2=[4,5], seq3=[6,7]
# Split into two equal groups so no color dominates either cluster.
_GRP_A = [0, 2, 4, 6]   # first token of each seq
_GRP_B = [1, 3, 5, 7]   # second token of each seq

# CASE_SPECS defines endpoint targets separately for each stream.
# "spin" adds a rotational perturbation to interior waypoints (spiral cases).
# "s2_rot" rotates s2 endpoints by this angle (radians) around origin.
CASE_SPECS = {
    1: {
        "description": "symmetric decay — both streams converge tightly to origin",
        "start_spread": 0.55,
        "wiggle_s1": 0.80, "wiggle_s2": 0.75,
        "noise": 0.007,
        "spin": 0.0,
        "groups_s1": [{"tokens": range(_N), "center": (0.02,  0.01), "radius": 0.05, "kind": "cluster"}],
        "groups_s2": [{"tokens": range(_N), "center": (0.02,  0.01), "radius": 0.05, "kind": "cluster"}],
    },
    2: {
        "description": "stream 2 marginally stable — slower convergence, wider spread",
        "start_spread": 0.55,
        "wiggle_s1": 0.60, "wiggle_s2": 0.60,
        "noise": 0.008,
        "spin": 0.0,
        # s1 converges tightly; s2 converges with larger radius (weak damping)
        "groups_s1": [{"tokens": range(_N), "center": (0.02,  0.01), "radius": 0.05, "kind": "cluster"}],
        "groups_s2": [{"tokens": range(_N), "center": (0.02,  0.01), "radius": 0.22, "kind": "cluster"}],
    },
    3: {
        "description": "anti-symmetric coupling — streams spiral and converge",
        "start_spread": 0.55,
        "wiggle_s1": 0.75, "wiggle_s2": 0.75,
        "noise": 0.008,
        "spin": 1.0,   # strong rotational waypoint perturbation
        # Both streams end near origin but via visibly rotated paths.
        "groups_s1": [{"tokens": range(_N), "center": (0.01,  0.01), "radius": 0.08, "kind": "cluster"}],
        "groups_s2": [{"tokens": range(_N), "center": (0.01,  0.01), "radius": 0.08, "kind": "cluster"}],
    },
    4: {
        "description": "positive diagonal — attention drives streams to nonzero fixed points",
        "start_spread": 0.55,
        "wiggle_s1": 0.70, "wiggle_s2": 0.70,
        "noise": 0.008,
        "spin": 0.0,
        # Stream 1 → two positive clusters; stream 2 → symmetric negative clusters.
        # Each cluster contains all 4 colors (stride assignment).
        "groups_s1": [
            {"tokens": _GRP_A, "center": (+0.50, +0.15), "radius": 0.08, "kind": "cluster"},
            {"tokens": _GRP_B, "center": (+0.30, -0.45), "radius": 0.08, "kind": "cluster"},
        ],
        "groups_s2": [
            {"tokens": _GRP_A, "center": (-0.50, -0.15), "radius": 0.08, "kind": "cluster"},
            {"tokens": _GRP_B, "center": (-0.30, +0.45), "radius": 0.08, "kind": "cluster"},
        ],
    },
}


def smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def token_group(groups: list[dict], token: int) -> dict:
    for g in groups:
        if token in g["tokens"]:
            return g
    raise ValueError(f"token {token} not in any group")


def make_starts(
    num_tokens: int,
    start_spread: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    start_angles = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    start_radii = rng.uniform(0.55 * start_spread, start_spread, size=num_tokens)
    starts = np.column_stack([
        start_radii * np.cos(start_angles),
        0.80 * start_radii * np.sin(start_angles),
    ])
    starts += rng.normal(scale=0.03, size=starts.shape)
    return starts, phase, start_angles


def generate_stream(
    groups: list[dict],
    starts: np.ndarray,
    phase: np.ndarray,
    token_angles: np.ndarray,
    wiggle: float,
    noise_scale: float,
    num_layers: int,
    rng: np.random.Generator,
    spin: float = 0.0,
) -> np.ndarray:
    """Generate one stream's trajectories, shape [layers, tokens, 2]."""
    from scipy.interpolate import CubicSpline

    num_tokens = starts.shape[0]
    t = np.linspace(0.0, 1.0, num_layers)
    coords = np.empty((num_layers, num_tokens, 2), dtype=float)

    for token in range(num_tokens):
        group = token_group(groups, token)
        start = starts[token]
        center = np.array(group["center"], dtype=float)
        radius = float(group["radius"])
        end_angle = token_angles[token] + 0.6 * phase[token]
        end = center + radius * np.array([np.cos(end_angle), 0.80 * np.sin(end_angle)])

        direction = end - start
        path_len = np.linalg.norm(direction)
        unit = direction / path_len if path_len > 1e-8 else np.array([1.0, 0.0])
        perp = np.array([-unit[1], unit[0]])

        arc_mag = wiggle * path_len
        if group["kind"] == "diverge":
            arc_mag *= 1.35

        t_ctrl = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
        ease_ctrl = smoothstep(t_ctrl)
        base_ctrl = np.outer(1.0 - ease_ctrl, start) + np.outer(ease_ctrl, end)

        waypoints = base_ctrl.copy()
        signs = rng.choice([-1.0, 1.0], size=3)
        for idx, i in enumerate([1, 2, 3]):
            perp_off = signs[idx] * rng.uniform(0.45 * arc_mag, arc_mag)
            along_off = rng.uniform(-arc_mag * 0.35, arc_mag * 0.35)
            waypoints[i] += perp_off * perp + along_off * unit
            # Rotational perturbation for spiral cases.
            if spin != 0.0:
                rot_angle = spin * (phase[token] + idx * 0.7 * np.pi)
                rot_radius = rng.uniform(0.05, 0.18) * abs(spin)
                waypoints[i] += rot_radius * np.array([np.cos(rot_angle), np.sin(rot_angle)])
            if i == 3:
                waypoints[i] = 0.35 * waypoints[i] + 0.65 * base_ctrl[i]

        cs_x = CubicSpline(t_ctrl, waypoints[:, 0])
        cs_y = CubicSpline(t_ctrl, waypoints[:, 1])

        noise = rng.normal(scale=noise_scale, size=(num_layers, 2))
        settle = 1.0 - np.clip((t - 0.82) / 0.18, 0.0, 1.0)
        noise *= settle[:, None]

        coords[:, token, 0] = cs_x(t) + noise[:, 0]
        coords[:, token, 1] = cs_y(t) + noise[:, 1]
        coords[-1, token, :] = end

    return coords


def generate_case(
    case: int,
    num_tokens: int,
    num_layers: int,
    rng: np.random.Generator,
    starts: np.ndarray | None = None,
    phase: np.ndarray | None = None,
    token_angles: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    spec = CASE_SPECS[case]
    if starts is None or phase is None or token_angles is None:
        starts, phase, token_angles = make_starts(num_tokens, spec["start_spread"], rng)
    # Stream 2 starts from the same position with a tiny perturbation.
    starts_s2 = starts + rng.normal(scale=0.02, size=starts.shape)

    coords_s1 = generate_stream(
        spec["groups_s1"], starts, phase, token_angles,
        spec["wiggle_s1"], spec["noise"], num_layers, rng, spin=spec["spin"],
    )
    coords_s2 = generate_stream(
        spec["groups_s2"], starts_s2, phase, token_angles,
        spec["wiggle_s2"], spec["noise"], num_layers, rng, spin=-spec["spin"],
    )
    return coords_s1, coords_s2


def compute_tsne(
    case_streams: dict[int, tuple[np.ndarray, np.ndarray]],
    perplexity: float = 15.0,
    seed: int = 0,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    try:
        from sklearn.manifold import TSNE
    except ModuleNotFoundError:
        TSNE = None

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for case, (s1, s2) in case_streams.items():
        num_layers, num_tokens, _ = s1.shape
        # Embed both streams together so they share the same 2D space.
        flat = np.concatenate([s1.reshape(-1, 2), s2.reshape(-1, 2)], axis=0)
        flat_centered = flat - flat.mean(axis=0, keepdims=True)
        scale = np.std(flat_centered, axis=0, keepdims=True)
        scale[scale <= 1e-8] = 1.0
        init = flat_centered / scale
        if TSNE is None:
            r2 = np.sum(init**2, axis=1, keepdims=True)
            emb = init / np.sqrt(1.0 + 0.25 * r2)
        else:
            perp = min(perplexity, max(5.0, (len(flat) - 1) / 3.0))
            emb = TSNE(
                n_components=2, perplexity=perp, random_state=seed,
                max_iter=1000, init=init, learning_rate="auto",
            ).fit_transform(flat)
        n = num_layers * num_tokens
        result[case] = (
            emb[:n].reshape(num_layers, num_tokens, 2),
            emb[n:].reshape(num_layers, num_tokens, 2),
        )
    return result


def plot_trajectories(
    case_streams: dict[int, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "2-stream HC S1 token trajectories; colors=sequences, solid=stream1, dash=stream2",
    xlabel: str = "PC1",
    ylabel: str = "PC2",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    from scipy.ndimage import gaussian_filter1d

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 14.0,
        "axes.labelsize": 16.0,
        "xtick.labelsize": 14.0,
        "ytick.labelsize": 14.0,
    })

    cases = sorted(case_streams)
    s1_0, _ = case_streams[cases[0]]
    num_layers, num_tokens, _ = s1_0.shape
    tokens_per_seq = num_tokens // NUM_SEQS

    # Per-case axis limits: union of both streams.
    pad = 0.08
    case_lims: dict[int, tuple] = {}
    for case, (s1, s2) in case_streams.items():
        xy = np.concatenate([s1.reshape(-1, 2), s2.reshape(-1, 2)], axis=0)
        xmn, ymn = xy.min(axis=0)
        xmx, ymx = xy.max(axis=0)
        ddx = max(xmx - xmn, 1e-6)
        ddy = max(ymx - ymn, 1e-6)
        case_lims[case] = (
            (xmn - pad * ddx, xmx + pad * ddx),
            (ymn - pad * ddy, ymx + pad * ddy),
        )

    fig, axes = plt.subplots(
        1, len(cases),
        figsize=(4.1 * len(cases), 5.0),
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.31, top=0.88, wspace=0.30)

    for ax, case in zip(axes, cases):
        s1, s2 = case_streams[case]
        ax.set_facecolor("white")
        ax.grid(color="#dddddd", linewidth=0.6, linestyle="-", zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#aaaaaa")
            spine.set_linewidth(0.6)

        for token in range(num_tokens):
            seq = token // tokens_per_seq
            color = SEQ_PALETTE[seq % len(SEQ_PALETTE)]

            for stream_raw, ls, lw, marker_start, marker_end in [
                (s1[:, token], "-",  2.2, "o", "X"),
                (s2[:, token], "--", 2.2, "D", "X"),
            ]:
                xy = np.column_stack([
                    gaussian_filter1d(stream_raw[:, 0], sigma=2.5),
                    gaussian_filter1d(stream_raw[:, 1], sigma=2.5),
                ])
                ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw,
                        linestyle=ls, alpha=0.60, zorder=2)
                # Start marker.
                ax.scatter(xy[0, 0], xy[0, 1], s=26, marker=marker_start,
                           facecolors="white", edgecolors=color,
                           linewidths=1.5, alpha=0.95, zorder=4)
                # End marker.
                ax.scatter(xy[-1, 0], xy[-1, 1], s=48, marker=marker_end,
                           color=color, edgecolors="white",
                           linewidths=0.8, alpha=0.98, zorder=5)
                # Direction arrow.
                tip_i = num_layers - 1
                tail_i = max(num_layers - 6, 0)
                ax.annotate("", xy=xy[tip_i], xytext=xy[tail_i],
                            arrowprops={"arrowstyle": "-|>", "color": color,
                                        "lw": 2.4, "mutation_scale": 7, "alpha": 0.75},
                            zorder=3)

        ax.set_title(f"Case {case}", fontsize=17.0, pad=10)
        ax.set_xlabel(xlabel, fontsize=16.0, labelpad=12)
        ax.tick_params(axis="both", labelsize=14.0, pad=7)
        xlim, ylim = case_lims[case]
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    axes[0].set_ylabel(ylabel, fontsize=16.0, labelpad=12)

    # Legend: sequence colors + stream linestyles.
    handles = [
        mlines.Line2D([], [], color=SEQ_PALETTE[s], lw=3.2, label=f"seq {s}")
        for s in range(NUM_SEQS)
    ] + [
        mlines.Line2D([], [], color="#555555", lw=3.2, linestyle="-",  label="stream 1"),
        mlines.Line2D([], [], color="#555555", lw=3.2, linestyle="--", label="stream 2"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=NUM_SEQS + 2,
               fontsize=14.0, frameon=False, bbox_to_anchor=(0.5, 0.04))
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=Path("analysis/synthetic_hc_2s_s1_token_clutter"))
    ap.add_argument("--num-tokens", type=int, default=_N)
    ap.add_argument("--num-layers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-tsne", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    shared_spread = CASE_SPECS[1]["start_spread"]
    shared_starts, shared_phase, shared_angles = make_starts(
        args.num_tokens, shared_spread, rng
    )

    case_streams: dict[int, tuple[np.ndarray, np.ndarray]] = {
        case: generate_case(
            case, args.num_tokens, args.num_layers, rng,
            starts=shared_starts, phase=shared_phase, token_angles=shared_angles,
        )
        for case in range(1, 5)
    }

    figure_path = args.out_dir / "synthetic_hc_2s_s1_token_trajectories_share_weights.png"
    tsne_path   = args.out_dir / "synthetic_hc_2s_s1_token_trajectories_share_weights_tsne.png"

    plot_trajectories(
        case_streams, figure_path,
        title="2-stream HC S1 (shared weights) token trajectories; colors=sequences, solid=stream1, dash=stream2",
    )

    if not args.skip_tsne:
        print("Running t-SNE (per case)…")
        case_tsne = compute_tsne(case_streams)
        plot_trajectories(
            case_tsne, tsne_path,
            title="2-stream HC S1 (shared weights) token trajectories (t-SNE); colors=sequences, solid=stream1, dash=stream2",
            xlabel="t-SNE 1",
            ylabel="t-SNE 2",
        )

    print(f"Wrote {figure_path}")
    if not args.skip_tsne:
        print(f"Wrote {tsne_path}")


if __name__ == "__main__":
    main()
