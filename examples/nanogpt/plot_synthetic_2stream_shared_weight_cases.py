#!/usr/bin/env python3
"""Synthetic 2-stream shared-weight HC case plots.

No ODE is simulated here. The trajectories are illustrative geometry for the
shared-weight 2-stream case split:

* stable: converge to zero;
* static bifurcation: do not converge to zero, with mild outward spread;
* Hopf bifurcation: oscillatory nonzero endpoints / ring-like behavior;
* unstable: split into nonzero clusters, with some trajectories allowed to
  diverge farther away.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


NUM_SEQS = 4
NUM_STREAMS = 2
SEQ_PALETTE = ["#D65F5F", "#F28E2B", "#59A14F", "#4878CF"]
STREAM_STYLE = {
    0: {"label": "stream 1", "ls": "-", "marker": "o", "alpha": 0.58},
    1: {"label": "stream 2", "ls": "--", "marker": "s", "alpha": 0.50},
}

FIGURES = {
    "figure_1_1": {
        "description": "Setting 1, fixed negative trace, determinant scan",
        "cases": [
            ("stable", "0 is stable"),
            ("static", "static bifurcation"),
            ("unstable_clusters", "0 is unstable"),
        ],
    },
    "figure_1_2": {
        "description": "Setting 1, fixed determinant, trace scan",
        "cases": [
            ("stable", "0 is stable"),
            ("hopf", "Hopf bifurcation"),
            ("unstable_clusters", "0 is unstable"),
        ],
    },
    "figure_2_1_1": {
        "description": "Setting 2, fixed sufficiently negative trace, determinant scan",
        "cases": [
            ("stable", "0 is stable"),
            ("static", "static bifurcation"),
            ("unstable_mixed", "0 is unstable"),
        ],
    },
    "figure_2_2": {
        "description": "Setting 2, fixed determinant, trace scan",
        "cases": [
            ("stable", "0 is stable"),
            ("hopf", "Hopf bifurcation"),
            ("unstable_mixed", "0 is unstable"),
        ],
    },
}


def smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def make_starts(num_tokens: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(NUM_STREAMS, num_tokens))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    radii = rng.uniform(0.30, 0.58, size=num_tokens)
    base = np.column_stack([radii * np.cos(angles), 0.82 * radii * np.sin(angles)])
    base += rng.normal(scale=0.025, size=base.shape)

    starts = np.empty((NUM_STREAMS, num_tokens, 2), dtype=float)
    offsets = np.array([[0.035, -0.018], [-0.035, 0.018]])
    for stream in range(NUM_STREAMS):
        starts[stream] = base + offsets[stream] + rng.normal(scale=0.012, size=base.shape)
    return starts, phases, angles


def cluster_groups(num_tokens: int) -> tuple[list[int], list[int], list[int]]:
    tokens_per_seq = max(1, num_tokens // NUM_SEQS)
    group_a = [seq * tokens_per_seq for seq in range(NUM_SEQS) if seq * tokens_per_seq < num_tokens]
    group_b = [
        min(seq * tokens_per_seq + 1, num_tokens - 1)
        for seq in range(NUM_SEQS)
        if seq * tokens_per_seq < num_tokens
    ]
    used = set(group_a + group_b)
    diverge = [tok for tok in range(num_tokens) if tok not in used]
    if not diverge and num_tokens >= NUM_SEQS * 2:
        diverge = group_b[::2]
    return group_a, group_b, diverge


def endpoint(
    behavior: str,
    stream: int,
    token: int,
    num_tokens: int,
    angle: float,
    phase: float,
    figure_name: str,
) -> tuple[np.ndarray, str]:
    group_a, group_b, diverge = cluster_groups(num_tokens)
    setting_boost = 1.0 if figure_name.startswith("figure_1") else 1.14
    stream_offset = np.array([0.025, -0.018]) if stream == 0 else np.array([-0.025, 0.018])
    stream_offset *= setting_boost
    theta = angle + 0.60 * phase + 0.34 * stream

    if behavior == "stable":
        radius = 0.030 if figure_name.startswith("figure_1") else 0.038
        return radius * np.array([math.cos(theta), 0.82 * math.sin(theta)]), "zero"

    if behavior == "static":
        radius = 0.22 if figure_name.startswith("figure_1") else 0.27
        center = np.array([0.06, 0.03]) * setting_boost + 0.6 * stream_offset
        return center + radius * np.array([math.cos(theta), 0.82 * math.sin(theta)]), "static"

    if behavior == "hopf":
        radius = 0.34 if figure_name.startswith("figure_1") else 0.40
        theta = theta + 0.8 * math.sin(phase)
        return radius * np.array([math.cos(theta), 0.82 * math.sin(theta)]) + 0.5 * stream_offset, "hopf"

    if behavior == "unstable_mixed" and token in diverge:
        spokes = max(NUM_SEQS, min(8, num_tokens))
        spoke = 2.0 * np.pi * (token % spokes) / spokes + 0.25
        radius = 0.78 if figure_name.startswith("figure_1") else 0.92
        center = radius * np.array([math.cos(spoke), 0.84 * math.sin(spoke)])
        return center + 0.04 * np.array([math.cos(theta), math.sin(theta)]), "diverge"

    if token in group_a:
        center = np.array([0.46, 0.18]) * setting_boost + 0.5 * stream_offset
        radius = 0.065 if figure_name.startswith("figure_1") else 0.080
        return center + radius * np.array([math.cos(theta), 0.82 * math.sin(theta)]), "cluster"
    if token in group_b:
        center = np.array([-0.46, -0.18]) * setting_boost + 0.5 * stream_offset
        radius = 0.065 if figure_name.startswith("figure_1") else 0.080
        return center + radius * np.array([math.cos(theta), 0.82 * math.sin(theta)]), "cluster"

    if token in diverge:
        spokes = max(NUM_SEQS, min(8, num_tokens))
        spoke = 2.0 * np.pi * (token % spokes) / spokes + 0.25
        radius = 0.78 if figure_name.startswith("figure_1") else 0.92
        center = radius * np.array([math.cos(spoke), 0.84 * math.sin(spoke)])
        return center + 0.04 * np.array([math.cos(theta), math.sin(theta)]), "diverge"

    return 0.5 * stream_offset, "cluster"


def generate_case(
    figure_name: str,
    behavior: str,
    starts: np.ndarray,
    phases: np.ndarray,
    angles: np.ndarray,
    num_layers: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.interpolate import CubicSpline

    num_tokens = starts.shape[1]
    t = np.linspace(0.0, 1.0, num_layers)
    coords = np.empty((NUM_STREAMS, num_layers, num_tokens, 2), dtype=float)
    kinds = np.empty((NUM_STREAMS, num_tokens), dtype=object)

    wiggle_by_behavior = {
        "stable": 0.46,
        "static": 0.62,
        "hopf": 0.88,
        "unstable_clusters": 0.74,
        "unstable_mixed": 0.82,
    }
    noise_by_behavior = {
        "stable": 0.004,
        "static": 0.007,
        "hopf": 0.007,
        "unstable_clusters": 0.008,
        "unstable_mixed": 0.009,
    }

    for stream in range(NUM_STREAMS):
        for token in range(num_tokens):
            start = starts[stream, token]
            end, kind = endpoint(
                behavior, stream, token, num_tokens, angles[token], phases[stream, token], figure_name
            )
            kinds[stream, token] = kind
            direction = end - start
            path_len = np.linalg.norm(direction)
            unit = direction / path_len if path_len > 1e-8 else np.array([1.0, 0.0])
            perp = np.array([-unit[1], unit[0]])

            arc_mag = wiggle_by_behavior[behavior] * path_len
            if kind in {"diverge", "hopf"}:
                arc_mag *= 1.35
            if stream == 1:
                arc_mag *= 1.12

            t_ctrl = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
            ease = smoothstep(t_ctrl)
            base = np.outer(1.0 - ease, start) + np.outer(ease, end)
            waypoints = base.copy()
            signs = rng.choice([-1.0, 1.0], size=3)
            for idx, ctrl in enumerate([1, 2, 3]):
                waypoints[ctrl] += signs[idx] * rng.uniform(0.38 * arc_mag, arc_mag) * perp
                waypoints[ctrl] += rng.uniform(-0.25 * arc_mag, 0.25 * arc_mag) * unit
                if behavior == "hopf":
                    spin = phases[stream, token] + idx * 0.85 * np.pi
                    waypoints[ctrl] += 0.12 * np.array([math.cos(spin), 0.84 * math.sin(spin)])
                if ctrl == 3:
                    waypoints[ctrl] = 0.42 * waypoints[ctrl] + 0.58 * base[ctrl]

            cs_x = CubicSpline(t_ctrl, waypoints[:, 0])
            cs_y = CubicSpline(t_ctrl, waypoints[:, 1])
            noise = rng.normal(scale=noise_by_behavior[behavior], size=(num_layers, 2))
            noise *= (1.0 - np.clip((t - 0.82) / 0.18, 0.0, 1.0))[:, None]
            coords[stream, :, token, 0] = cs_x(t) + noise[:, 0]
            coords[stream, :, token, 1] = cs_y(t) + noise[:, 1]
            coords[stream, -1, token] = end

    return coords, kinds


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    out = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            out.append(float(np.linalg.norm(points[i] - points[j])))
    return np.asarray(out)


def summarize(figure_name: str, case_idx: int, behavior: str, coords: np.ndarray, kinds: np.ndarray) -> dict:
    endpoints = coords[:, -1].reshape(-1, 2)
    pairwise = pairwise_distances(endpoints)
    nonzero_mask = np.isin(kinds.reshape(-1), ["static", "hopf", "cluster"])
    diverge_count = int(np.sum(kinds == "diverge"))
    if np.any(nonzero_mask):
        pts = endpoints[nonzero_mask]
        center = pts.mean(axis=0, keepdims=True)
        cluster_radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
    else:
        cluster_radius = 0.0
    return {
        "figure": figure_name,
        "case": case_idx,
        "behavior": behavior,
        "endpoint_median_pairwise": float(np.median(pairwise)),
        "mean_endpoint_pairwise": float(np.mean(pairwise)),
        "max_endpoint_pairwise": float(np.max(pairwise)),
        "num_diverging_trajectories": diverge_count,
        "nonzero_endpoint_radius": cluster_radius,
    }


def save_plot(figure_name: str, case_coords: list[np.ndarray], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 13.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    fig, axes = plt.subplots(1, len(case_coords), figsize=(11.5, 3.7), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.22, top=0.88, wspace=0.16)

    for case_idx, (ax, coords) in enumerate(zip(axes, case_coords), start=1):
        _, num_layers, num_tokens, _ = coords.shape
        tokens_per_seq = max(1, num_tokens // NUM_SEQS)
        xy_all = coords.reshape(-1, 2)
        mn, mx = xy_all.min(axis=0), xy_all.max(axis=0)
        span = np.maximum(mx - mn, 1e-6)
        ax.set_xlim(mn[0] - 0.08 * span[0], mx[0] + 0.08 * span[0])
        ax.set_ylim(mn[1] - 0.08 * span[1], mx[1] + 0.08 * span[1])
        ax.grid(color="#dddddd", linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_edgecolor("#aaaaaa")
            spine.set_linewidth(0.6)

        for stream in range(NUM_STREAMS):
            style = STREAM_STYLE[stream]
            for token in range(num_tokens):
                seq = token // tokens_per_seq
                color = SEQ_PALETTE[seq % NUM_SEQS]
                raw = coords[stream, :, token]
                xy = np.column_stack([
                    gaussian_filter1d(raw[:, 0], sigma=2.1),
                    gaussian_filter1d(raw[:, 1], sigma=2.1),
                ])
                xy[0] = raw[0]
                xy[-1] = raw[-1]
                ax.plot(
                    xy[:, 0], xy[:, 1],
                    color=color, lw=2.2, ls=style["ls"],
                    alpha=style["alpha"], zorder=2,
                )
                ax.scatter(
                    xy[0, 0], xy[0, 1],
                    s=26, facecolors="white", edgecolors=color,
                    linewidths=1.5, alpha=0.75, zorder=4,
                )
                ax.scatter(
                    xy[-1, 0], xy[-1, 1],
                    s=48, color=color, marker="X",
                    edgecolors="white", linewidths=0.8,
                    alpha=0.95, zorder=5,
                )
                ax.annotate(
                    "",
                    xy=xy[-1],
                    xytext=xy[max(num_layers - 6, 0)],
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "lw": 2.4,
                        "mutation_scale": 5,
                        "alpha": 0.60,
                    },
                    zorder=3,
                )

        ax.set_title(f"Case {case_idx}", pad=7)
        ax.set_xlabel("PC1")
        if case_idx == 1:
            ax.set_ylabel("PC2")

    seq_handles = [
        mlines.Line2D([], [], color=SEQ_PALETTE[s], lw=3.4, label=f"seq {s}")
        for s in range(NUM_SEQS)
    ]
    stream_handles = [
        mlines.Line2D(
            [], [], color="0.25", lw=3.4, ls=STREAM_STYLE[s]["ls"],
            marker=STREAM_STYLE[s]["marker"], markersize=7,
            label=STREAM_STYLE[s]["label"],
        )
        for s in range(NUM_STREAMS)
    ]
    fig.legend(
        handles=seq_handles + stream_handles,
        loc="lower center",
        ncol=NUM_SEQS + NUM_STREAMS,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_summary(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict], path: Path) -> None:
    def fmt(v: float) -> str:
        return f"{v:.3f}"

    lines = [
        "# Synthetic 2-Stream Shared-Weight HC Case Plots",
        "",
        "Illustrative synthetic data only. No ODE, checkpoint, or activation dump is used.",
        "Each figure is saved separately and panel titles are only Case 1, Case 2, ... as requested.",
        "",
        "| Figure | Case | Behavior | Endpoint median pairwise | Mean | Max | Diverging trajectories | Nonzero endpoint radius |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['figure']} | {row['case']} | {row['behavior']} | "
            f"{fmt(float(row['endpoint_median_pairwise']))} | "
            f"{fmt(float(row['mean_endpoint_pairwise']))} | "
            f"{fmt(float(row['max_endpoint_pairwise']))} | "
            f"{row['num_diverging_trajectories']} | "
            f"{fmt(float(row['nonzero_endpoint_radius']))} |"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("analysis/synthetic_2stream_shared_weight_cases"))
    ap.add_argument("--tokens-per-seq", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    num_tokens = NUM_SEQS * args.tokens_per_seq
    rng = np.random.default_rng(args.seed)
    starts, phases, angles = make_starts(num_tokens, rng)

    summary_rows: list[dict] = []
    for figure_name, spec in FIGURES.items():
        coords_for_figure = []
        for case_idx, (behavior, _) in enumerate(spec["cases"], start=1):
            coords, kinds = generate_case(
                figure_name, behavior, starts, phases, angles, args.num_layers, rng
            )
            coords_for_figure.append(coords)
            summary_rows.append(summarize(figure_name, case_idx, behavior, coords, kinds))
        path = args.out_dir / f"2stream_shared_weight_{figure_name}.png"
        save_plot(figure_name, coords_for_figure, path)
        print(f"Wrote {path}")
        print(f"Wrote {path.with_suffix('.pdf')}")

    csv_path = args.out_dir / "2stream_shared_weight_case_summary.csv"
    report_path = args.out_dir / "2stream_shared_weight_case_report.md"
    write_summary(summary_rows, csv_path)
    write_report(summary_rows, report_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
