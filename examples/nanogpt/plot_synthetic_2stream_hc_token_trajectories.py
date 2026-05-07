#!/usr/bin/env python3
"""Create synthetic 2-stream HC token trajectory plots.

This script intentionally does not use a pretrained model, checkpoint, or saved
activation dump. It constructs illustrative two-stream token trajectories for
two settings, each with four cases:

* Case 1: all trajectories converge to one shared region.
* Case 2: all trajectories converge to the region, with more endpoint scatter.
* Case 3: some trajectories converge to one region, while others diverge.
* Case 4: all trajectories diverge.

Scenario 2 uses the same qualitative case pattern as Scenario 1, but with larger
endpoint spread and wider arcs.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


NUM_SEQS = 4
TOKENS_PER_SEQ = 6
NUM_STREAMS = 2
_N = NUM_SEQS * TOKENS_PER_SEQ

SEQ_PALETTE = ["#D65F5F", "#F28E2B", "#59A14F", "#4878CF"]
STREAM_STYLES = {
    0: {"label": "stream 1", "ls": "-", "marker": "o", "alpha": 0.52},
    1: {"label": "stream 2", "ls": "--", "marker": "s", "alpha": 0.46},
}

CASE_DESCRIPTIONS = {
    1: "all trajectories converge to one shared region",
    2: "all trajectories converge to one region, with more scatter",
    3: "some trajectories converge to one region, while others diverge",
    4: "all trajectories diverge",
}


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    distances = []
    for i in range(points.shape[0]):
        for j in range(i + 1, points.shape[0]):
            distances.append(float(np.linalg.norm(points[i] - points[j])))
    return np.array(distances)


def smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def make_starts(
    num_tokens: int,
    rng: np.random.Generator,
    start_spread: float = 0.58,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(NUM_STREAMS, num_tokens))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    radii = rng.uniform(0.55 * start_spread, start_spread, size=num_tokens)
    base = np.column_stack([radii * np.cos(angles), 0.82 * radii * np.sin(angles)])
    base += rng.normal(scale=0.025, size=base.shape)

    stream_offsets = np.array([[0.035, -0.018], [-0.035, 0.018]])
    starts = np.empty((NUM_STREAMS, num_tokens, 2), dtype=float)
    for stream in range(NUM_STREAMS):
        token_jitter = rng.normal(scale=0.012, size=base.shape)
        starts[stream] = base + stream_offsets[stream] + token_jitter
    return starts, phase, angles


def diverge_centers(num_groups: int, radius: float, angle_offset: float) -> list[np.ndarray]:
    centers = []
    for idx in range(num_groups):
        angle = angle_offset + 2.0 * np.pi * idx / num_groups
        wobble = 1.0 + 0.06 * math.sin(2.7 * idx + angle_offset)
        centers.append(
            np.array([radius * wobble * math.cos(angle), 0.84 * radius * math.sin(angle)])
        )
    return centers


def endpoint_for(
    setting: int,
    case: int,
    stream: int,
    token: int,
    num_tokens: int,
    token_angle: float,
    phase: float,
) -> tuple[np.ndarray, str]:
    setting_boost = 1.0 if setting == 1 else 1.18
    stream_shift = np.array([0.035, -0.025]) if stream == 0 else np.array([-0.035, 0.025])
    stream_shift *= setting_boost
    end_angle = token_angle + 0.62 * phase + 0.34 * stream

    if case == 1:
        center = np.array([0.10, 0.06]) * setting_boost + stream_shift
        radius = 0.055 if setting == 1 else 0.070
        return center + radius * np.array([math.cos(end_angle), 0.82 * math.sin(end_angle)]), "cluster"

    if case == 2:
        center = np.array([0.12, 0.07]) * setting_boost + stream_shift
        radius = 0.115 if setting == 1 else 0.145
        return center + radius * np.array([math.cos(end_angle), 0.82 * math.sin(end_angle)]), "cluster"

    if case == 3:
        tokens_per_seq = max(1, num_tokens // NUM_SEQS)
        pos_in_seq = token % tokens_per_seq
        diverges = pos_in_seq >= max(1, int(0.67 * tokens_per_seq))
        if not diverges:
            center = np.array([0.08, 0.04]) * setting_boost + stream_shift
            radius = 0.070 if setting == 1 else 0.090
            return center + radius * np.array([math.cos(end_angle), 0.82 * math.sin(end_angle)]), "cluster"

        centers = diverge_centers(NUM_SEQS, radius=0.64 * setting_boost, angle_offset=0.42)
        center = centers[token % NUM_SEQS] + 0.5 * stream_shift
        radius = 0.080 if setting == 1 else 0.105
        return center + radius * np.array([math.cos(end_angle), 0.82 * math.sin(end_angle)]), "diverge"

    centers = diverge_centers(max(6, min(12, num_tokens // 2)), radius=0.82 * setting_boost, angle_offset=0.18)
    center = centers[token % len(centers)] + 0.5 * stream_shift
    radius = 0.075 if setting == 1 else 0.100
    return center + radius * np.array([math.cos(end_angle), 0.82 * math.sin(end_angle)]), "diverge"


def generate_case(
    setting: int,
    case: int,
    num_tokens: int,
    num_layers: int,
    rng: np.random.Generator,
    starts: np.ndarray,
    phases: np.ndarray,
    token_angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return coords [streams, layers, tokens, 2] and diverge mask [streams, tokens]."""
    from scipy.interpolate import CubicSpline

    t = np.linspace(0.0, 1.0, num_layers)
    coords = np.empty((NUM_STREAMS, num_layers, num_tokens, 2), dtype=float)
    diverge_mask = np.zeros((NUM_STREAMS, num_tokens), dtype=bool)

    setting_boost = 1.0 if setting == 1 else 1.18
    case_wiggle = {1: 0.30, 2: 0.38, 3: 0.54, 4: 0.68}[case] * setting_boost
    noise_scale = {1: 0.003, 2: 0.005, 3: 0.006, 4: 0.008}[case] * setting_boost

    for stream in range(NUM_STREAMS):
        for token in range(num_tokens):
            start = starts[stream, token]
            end, kind = endpoint_for(
                setting, case, stream, token, num_tokens, token_angles[token], phases[stream, token]
            )
            diverge_mask[stream, token] = kind == "diverge"

            direction = end - start
            path_len = np.linalg.norm(direction)
            unit = direction / path_len if path_len > 1e-8 else np.array([1.0, 0.0])
            perp = np.array([-unit[1], unit[0]])

            arc_mag = case_wiggle * path_len
            if kind == "diverge":
                arc_mag *= 1.25
            if stream == 1:
                arc_mag *= 1.14

            t_ctrl = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
            ease_ctrl = smoothstep(t_ctrl)
            base_ctrl = np.outer(1.0 - ease_ctrl, start) + np.outer(ease_ctrl, end)
            waypoints = base_ctrl.copy()

            signs = rng.choice([-1.0, 1.0], size=3)
            for idx, ctrl_idx in enumerate([1, 2, 3]):
                perp_off = signs[idx] * rng.uniform(0.36 * arc_mag, arc_mag)
                along_off = rng.uniform(-0.26 * arc_mag, 0.26 * arc_mag)
                waypoints[ctrl_idx] += perp_off * perp + along_off * unit
                if stream == 1:
                    swirl_angle = phases[stream, token] + 0.75 * idx * np.pi
                    waypoints[ctrl_idx] += 0.035 * setting_boost * np.array(
                        [math.cos(swirl_angle), 0.85 * math.sin(swirl_angle)]
                    )
                if ctrl_idx == 3:
                    waypoints[ctrl_idx] = 0.42 * waypoints[ctrl_idx] + 0.58 * base_ctrl[ctrl_idx]

            cs_x = CubicSpline(t_ctrl, waypoints[:, 0])
            cs_y = CubicSpline(t_ctrl, waypoints[:, 1])
            noise = rng.normal(scale=noise_scale, size=(num_layers, 2))
            noise *= (1.0 - np.clip((t - 0.82) / 0.18, 0.0, 1.0))[:, None]

            coords[stream, :, token, 0] = cs_x(t) + noise[:, 0]
            coords[stream, :, token, 1] = cs_y(t) + noise[:, 1]
            coords[stream, -1, token, :] = end

    return coords, diverge_mask


def summarize_case(
    setting: int,
    case: int,
    coords: np.ndarray,
    diverge_mask: np.ndarray,
) -> dict[str, float | int | str]:
    endpoints = coords[:, -1].reshape(-1, 2)
    pairwise = pairwise_distances(endpoints)
    cluster_points = coords[:, -1][~diverge_mask]
    if len(cluster_points):
        center = cluster_points.mean(axis=0, keepdims=True)
        max_cluster_radius = float(np.max(np.linalg.norm(cluster_points - center, axis=1)))
        num_cluster_regions = 1
    else:
        max_cluster_radius = float("nan")
        num_cluster_regions = 0
    return {
        "setting": setting,
        "case": case,
        "description": CASE_DESCRIPTIONS[case],
        "endpoint_median_pairwise": float(np.median(pairwise)),
        "mean_endpoint_pairwise": float(np.mean(pairwise)),
        "max_endpoint_pairwise": float(np.max(pairwise)),
        "num_cluster_regions": num_cluster_regions,
        "num_diverging_trajectories": int(diverge_mask.sum()),
        "max_cluster_radius": max_cluster_radius,
    }


def write_summary(rows: list[dict[str, float | int | str]], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if abs(value) >= 1e4 or (abs(value) < 1e-3 and value != 0.0):
        return f"{value:.3e}"
    return f"{value:.3f}"


def write_report(
    rows: list[dict[str, float | int | str]],
    path: Path,
    figure_path: Path,
    num_tokens: int,
) -> None:
    lines = [
        "# Synthetic 2-Stream HC Token Trajectory Visualization",
        "",
        "This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.",
        "The trajectories are constructed to compare two 2-stream HC settings with four matching cases each.",
        "",
        "## Visual Design",
        "",
        f"Each panel shows {NUM_STREAMS * num_tokens} stream trajectories: "
        f"{num_tokens} tokens across {NUM_STREAMS} streams.",
        "Colors identify sequences. Solid lines/circle endpoints are stream 1; dashed lines/square endpoints are stream 2.",
        "Scenario 2 keeps the same case pattern as Scenario 1, but with larger endpoint spread and wider arcs.",
        "",
        "- Case 1: all trajectories converge to one shared region",
        "- Case 2: all trajectories converge to one region, with more scatter",
        "- Case 3: some trajectories converge to one region, while others diverge",
        "- Case 4: all trajectories diverge",
        "",
        "| Setting | Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise | Num cluster regions | Num diverging trajectories | Max cluster radius |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['setting']} | "
            f"{row['case']} | "
            f"{row['description']} | "
            f"{fmt(float(row['endpoint_median_pairwise']))} | "
            f"{fmt(float(row['mean_endpoint_pairwise']))} | "
            f"{fmt(float(row['max_endpoint_pairwise']))} | "
            f"{row['num_cluster_regions']} | "
            f"{row['num_diverging_trajectories']} | "
            f"{fmt(float(row['max_cluster_radius']))} |"
        )
    lines.extend(
        [
            "",
            f"Figure prefix: `{figure_path.name}`",
            "",
            "Suggested caption:",
            "",
            "> Synthetic 2-stream HC token trajectories. Rows compare Scenario 1 and Scenario 2; "
            "columns show Cases 1-4. Scenario 2 preserves the same qualitative case pattern but "
            "exhibits larger endpoint spread and more diverged trajectories.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def compute_tsne(
    all_coords: dict[tuple[int, int], np.ndarray],
    perplexity: float = 30.0,
    seed: int = 0,
) -> dict[tuple[int, int], np.ndarray]:
    try:
        from sklearn.manifold import TSNE
    except ModuleNotFoundError:
        TSNE = None

    result: dict[tuple[int, int], np.ndarray] = {}
    for key, coords in all_coords.items():
        num_streams, num_layers, num_tokens, _ = coords.shape
        flat = coords.reshape(-1, 2)
        flat_centered = flat - flat.mean(axis=0, keepdims=True)
        scale = np.std(flat_centered, axis=0, keepdims=True)
        scale[scale <= 1e-8] = 1.0
        init = flat_centered / scale
        if TSNE is None:
            r2 = np.sum(init**2, axis=1, keepdims=True)
            embedded = init / np.sqrt(1.0 + 0.25 * r2)
        else:
            embedded = TSNE(
                n_components=2,
                perplexity=min(perplexity, max(5.0, (len(flat) - 1) / 3.0)),
                random_state=seed,
                max_iter=1000,
                init=init,
                learning_rate="auto",
            ).fit_transform(flat)
        result[key] = embedded.reshape(num_streams, num_layers, num_tokens, 2)
    return result


def plot_trajectories(
    all_coords: dict[tuple[int, int], np.ndarray],
    out_path: Path,
    title: str,
    settings: tuple[int, ...] = (1, 2),
    cases: tuple[int, ...] = (1, 2, 3, 4),
    xlabel: str = "PC1",
    ylabel: str = "PC2",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 18.0,
        "axes.titlesize": 23.0,
        "axes.labelsize": 22.0,
        "xtick.labelsize": 18.0,
        "ytick.labelsize": 18.0,
    })

    n_rows = len(settings)
    n_cols = len(cases)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 4.6 * n_rows), constrained_layout=False)
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    fig.subplots_adjust(
        left=0.045,
        right=0.995,
        bottom=0.32 if n_rows == 1 else 0.20,
        top=0.94 if n_rows == 1 else 0.94,
        wspace=0.26,
        hspace=0.38,
    )

    for row, setting in enumerate(settings):
        for col, case in enumerate(cases):
            ax = axes[row, col]
            coords = all_coords[(setting, case)]
            _, num_layers, num_tokens, _ = coords.shape
            tokens_per_seq = max(1, num_tokens // NUM_SEQS)

            xy_all = coords.reshape(-1, 2)
            mins = xy_all.min(axis=0)
            maxs = xy_all.max(axis=0)
            span = np.maximum(maxs - mins, 1e-6)
            ax.set_xlim(mins[0] - 0.08 * span[0], maxs[0] + 0.08 * span[0])
            ax.set_ylim(mins[1] - 0.08 * span[1], maxs[1] + 0.08 * span[1])

            ax.set_facecolor("white")
            ax.grid(color="#dddddd", linewidth=0.6, linestyle="-", zorder=0)
            for spine in ax.spines.values():
                spine.set_edgecolor("#aaaaaa")
                spine.set_linewidth(0.6)

            for stream in range(NUM_STREAMS):
                style = STREAM_STYLES[stream]
                for token in range(num_tokens):
                    seq = token // tokens_per_seq
                    color = SEQ_PALETTE[seq % len(SEQ_PALETTE)]
                    xy_raw = coords[stream, :, token]
                    xy = np.column_stack([
                        gaussian_filter1d(xy_raw[:, 0], sigma=2.2),
                        gaussian_filter1d(xy_raw[:, 1], sigma=2.2),
                    ])
                    ax.plot(
                        xy[:, 0], xy[:, 1],
                        color=color,
                        lw=2.2,
                        ls=style["ls"],
                        alpha=style["alpha"],
                        zorder=2,
                    )
                    ax.scatter(
                        xy[0, 0], xy[0, 1],
                        s=26,
                        facecolors="white",
                        edgecolors=color,
                        linewidths=1.5,
                        alpha=0.72,
                        zorder=4,
                    )
                    ax.scatter(
                        xy[-1, 0], xy[-1, 1],
                        s=48,
                        color=color,
                        marker="X",
                        edgecolors="white",
                        linewidths=0.8,
                        alpha=0.95,
                        zorder=5,
                    )
                    tail_i = max(num_layers - 6, 0)
                    ax.annotate(
                        "",
                        xy=xy[-1],
                        xytext=xy[tail_i],
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": color,
                            "lw": 2.4,
                            "mutation_scale": 5,
                            "alpha": 0.58,
                        },
                        zorder=3,
                    )

            ax.set_title(f"Case {case}", fontsize=23.0, pad=12)
            ax.set_xlabel(xlabel, fontsize=22.0, labelpad=14)
            ax.tick_params(axis="both", labelsize=18.0, pad=8)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=22.0, labelpad=14)

    seq_handles = [
        mlines.Line2D([], [], color=SEQ_PALETTE[s], lw=3.2, label=f"seq {s}")
        for s in range(NUM_SEQS)
    ]
    stream_handles = [
        mlines.Line2D(
            [], [], color="0.25", lw=3.2, ls=STREAM_STYLES[s]["ls"],
            marker=STREAM_STYLES[s]["marker"], markersize=7, label=STREAM_STYLES[s]["label"]
        )
        for s in range(NUM_STREAMS)
    ]
    fig.legend(
        handles=seq_handles + stream_handles,
        loc="lower center",
        ncol=NUM_SEQS + NUM_STREAMS,
        fontsize=18.0,
        frameon=False,
        bbox_to_anchor=(0.5, 0.03),
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    if out_path.suffix.lower() != ".pdf":
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("analysis/synthetic_2stream_hc_token_clutter"))
    ap.add_argument("--num-tokens", type=int, default=_N)
    ap.add_argument("--file-tag", type=str, default="")
    ap.add_argument("--num-layers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--skip-tsne", action="store_true")
    args = ap.parse_args()
    selected_cases = tuple(args.cases)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    starts, phases, token_angles = make_starts(args.num_tokens, rng)

    all_coords: dict[tuple[int, int], np.ndarray] = {}
    diverge_masks: dict[tuple[int, int], np.ndarray] = {}
    rows = []
    for setting in (1, 2):
        for case in (1, 2, 3, 4):
            coords, diverge_mask = generate_case(
                setting,
                case,
                args.num_tokens,
                args.num_layers,
                rng,
                starts,
                phases,
                token_angles,
            )
            all_coords[(setting, case)] = coords
            diverge_masks[(setting, case)] = diverge_mask
            rows.append(summarize_case(setting, case, coords, diverge_mask))

    tag = f"_{args.file_tag}" if args.file_tag else ""
    figure_paths = {
        setting: args.out_dir / f"2stream_hc_setting{setting}_token_trajectories{tag}.png"
        for setting in (1, 2)
    }
    tsne_figure_paths = {
        setting: args.out_dir / f"2stream_hc_setting{setting}_token_trajectories_tsne{tag}.png"
        for setting in (1, 2)
    }
    csv_path = args.out_dir / f"2stream_hc_token_clutter_summary{tag}.csv"
    report_path = args.out_dir / f"2stream_hc_token_clutter_report{tag}.md"

    for setting, figure_path in figure_paths.items():
        plot_trajectories(
            all_coords,
            figure_path,
            title="2-stream HC token trajectories; colors are sequences",
            settings=(setting,),
            cases=selected_cases,
        )

    if not args.skip_tsne:
        print("Running t-SNE (per setting/case)...")
        tsne_coords = compute_tsne(all_coords, seed=args.seed)
        for setting, tsne_figure_path in tsne_figure_paths.items():
            plot_trajectories(
                tsne_coords,
                tsne_figure_path,
                title="2-stream HC token trajectories (t-SNE); colors are sequences",
                settings=(setting,),
                cases=selected_cases,
                xlabel="t-SNE 1",
                ylabel="t-SNE 2",
            )

    write_summary(rows, csv_path)
    write_report(rows, report_path, next(iter(figure_paths.values())), args.num_tokens)

    printed_paths = [*figure_paths.values()]
    if not args.skip_tsne:
        printed_paths.extend(tsne_figure_paths.values())
    for path in printed_paths:
        print(f"Wrote {path}")
        print(f"Wrote {path.with_suffix('.pdf')}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
