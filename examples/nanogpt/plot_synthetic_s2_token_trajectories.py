#!/usr/bin/env python3
"""Create synthetic Scenario-2 token trajectory plots.

This script intentionally does not use a pretrained model, checkpoint, or saved
activation CSVs.  It constructs illustrative token trajectories matching this
qualitative description:

* Case 2.1: all tokens converge to the same region (converged).
* Case 2.2: tokens neither converge nor diverge — they land on a ring around
  the origin (critical / marginal stability).
* Case 2.3: all tokens diverge away into distinct directions.
* Case 2.4: all tokens diverge maximally — more spread than Case 2.3.

Coordinates are kept in unit-norm PCA scale (~[-0.75, 0.75]) to match the
visual style of real unit-norm activation projections.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


# 4 sequences, 6 token positions each → 24 trajectories per panel.
NUM_SEQS = 4
TOKENS_PER_SEQ = 6
_N = NUM_SEQS * TOKENS_PER_SEQ  # = 24

# One color per sequence, matching the warm/cool palette in the reference.
SEQ_PALETTE = ["#D65F5F", "#F28E2B", "#59A14F", "#4878CF"]

# Display labels for each internal case index.
CASE_LABEL = {1: "Case 1", 2: "Case 2", 3: "Case 3", 4: "Case 4"}

CASE_SPECS = {
    1: {
        "description": "all tokens converge to one shared region",
        "start_spread": 0.55,
        "wiggle": 0.28,
        "noise": 0.005,
        "groups": [
            {"tokens": range(0, _N), "center": (0.12, 0.08), "radius": 0.07, "kind": "cluster"},
        ],
    },
    2: {
        "description": "tokens land on a ring around the origin — critical / marginal stability",
        "start_spread": 0.55,
        "wiggle": 0.28,
        "noise": 0.005,
        # Large radius at origin → endpoints scatter around a ring, neither
        # collapsing to a point nor flying outward as far as in Case 2.3.
        "groups": [
            {"tokens": range(0, _N), "center": (0.0, 0.0), "radius": 0.36, "kind": "cluster"},
        ],
    },
    3: {
        "description": "all tokens diverge away into distinct directions",
        "start_spread": 0.55,
        "wiggle": 0.22,
        "noise": 0.005,
        # Stride-6 assignment: each group contains exactly one token from every
        # sequence (all four colors), so no color dominates any endpoint cluster.
        # Centers are at irregular angles to avoid the four-quadrant look.
        "groups": [
            {"tokens": [0, 6, 12, 18], "center": ( 0.68,  0.37), "radius": 0.08, "kind": "diverge"},  # ~29°
            {"tokens": [1, 7, 13, 19], "center": (-0.07,  0.77), "radius": 0.08, "kind": "diverge"},  # ~95°
            {"tokens": [2, 8, 14, 20], "center": (-0.70,  0.30), "radius": 0.08, "kind": "diverge"},  # ~157°
            {"tokens": [3, 9, 15, 21], "center": (-0.65, -0.40), "radius": 0.08, "kind": "diverge"},  # ~211°
            {"tokens": [4, 10, 16, 22], "center": ( 0.06, -0.76), "radius": 0.08, "kind": "diverge"}, # ~274°
            {"tokens": [5, 11, 17, 23], "center": ( 0.73, -0.27), "radius": 0.08, "kind": "diverge"}, # ~340°
        ],
    },
    4: {
        "description": "all tokens diverge maximally — pairs scatter to the full periphery",
        "start_spread": 0.55,
        "wiggle": 0.18,
        "noise": 0.005,
        # 12 pairs of 2 tokens; each pair crosses two different sequences so no
        # color cluster is visible.  Centers at radius ~1.0, irregularly spaced
        # so the ring of endpoints looks organic rather than quadrant-aligned.
        "groups": [
            {"tokens": [0,  12], "center": ( 0.96,  0.30), "radius": 0.06, "kind": "diverge"},  # ~17°
            {"tokens": [1,  19], "center": ( 0.72,  0.68), "radius": 0.06, "kind": "diverge"},  # ~43°
            {"tokens": [2,  13], "center": ( 0.28,  0.97), "radius": 0.06, "kind": "diverge"},  # ~74°
            {"tokens": [3,  20], "center": (-0.28,  0.96), "radius": 0.06, "kind": "diverge"},  # ~106°
            {"tokens": [4,  14], "center": (-0.72,  0.70), "radius": 0.06, "kind": "diverge"},  # ~136°
            {"tokens": [5,  21], "center": (-0.99,  0.14), "radius": 0.06, "kind": "diverge"},  # ~172°
            {"tokens": [6,  15], "center": (-0.97, -0.25), "radius": 0.06, "kind": "diverge"},  # ~195°
            {"tokens": [7,  22], "center": (-0.71, -0.72), "radius": 0.06, "kind": "diverge"},  # ~225°
            {"tokens": [8,  16], "center": (-0.21, -0.98), "radius": 0.06, "kind": "diverge"},  # ~258°
            {"tokens": [9,  23], "center": ( 0.35, -0.94), "radius": 0.06, "kind": "diverge"},  # ~290°
            {"tokens": [10, 17], "center": ( 0.82, -0.59), "radius": 0.06, "kind": "diverge"},  # ~324°
            {"tokens": [11, 18], "center": ( 0.98, -0.07), "radius": 0.06, "kind": "diverge"},  # ~356°
        ],
    },
}


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    distances = []
    for i in range(points.shape[0]):
        for j in range(i + 1, points.shape[0]):
            distances.append(float(np.linalg.norm(points[i] - points[j])))
    return np.array(distances)


def smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def token_group(spec: dict, token: int) -> dict:
    for group in spec["groups"]:
        if token in group["tokens"]:
            return group
    raise ValueError(f"token {token} is not assigned to a group")


def make_starts(
    num_tokens: int,
    start_spread: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (starts, phases, token_angles) for use across all cases."""
    phase = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    start_angles = rng.uniform(0.0, 2.0 * np.pi, size=num_tokens)
    start_radii = rng.uniform(0.55 * start_spread, start_spread, size=num_tokens)
    starts = np.column_stack(
        [
            start_radii * np.cos(start_angles),
            0.80 * start_radii * np.sin(start_angles),
        ]
    )
    starts += rng.normal(scale=0.03, size=starts.shape)
    return starts, phase, start_angles


def generate_case(
    case: int,
    num_tokens: int,
    num_layers: int,
    rng: np.random.Generator,
    starts: np.ndarray | None = None,
    phase: np.ndarray | None = None,
    token_angles: np.ndarray | None = None,
) -> np.ndarray:
    """Return synthetic coordinates with shape [layers, tokens, 2].

    Pass pre-built `starts`, `phase`, and `token_angles` (from `make_starts`)
    to share the same initial configuration across all cases — matching the
    real-data setting where the same token embeddings go through each variant.
    """
    from scipy.interpolate import CubicSpline

    spec = CASE_SPECS[case]
    t = np.linspace(0.0, 1.0, num_layers)

    if starts is None or phase is None or token_angles is None:
        starts, phase, token_angles = make_starts(num_tokens, spec["start_spread"], rng)

    coords = np.empty((num_layers, num_tokens, 2), dtype=float)
    for token in range(num_tokens):
        group = token_group(spec, token)
        start = starts[token]
        center = np.array(group["center"], dtype=float)
        radius = float(group["radius"])
        group_kind = group["kind"]
        end_angle = token_angles[token] + 0.6 * phase[token]
        end = center + radius * np.array([np.cos(end_angle), 0.80 * np.sin(end_angle)])

        direction = end - start
        path_len = np.linalg.norm(direction)
        if path_len < 1e-8:
            unit = np.array([1.0, 0.0])
        else:
            unit = direction / path_len
        perp = np.array([-unit[1], unit[0]])

        arc_mag = spec["wiggle"] * path_len
        if group_kind == "diverge":
            arc_mag *= 1.35
        if case == 2:
            # The marginal case should still look dynamical: endpoints sit on
            # a ring, but the path curls before settling there.
            arc_mag *= 1.50

        t_ctrl = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
        ease_ctrl = smoothstep(t_ctrl)
        base_ctrl = np.outer(1.0 - ease_ctrl, start) + np.outer(ease_ctrl, end)

        waypoints = base_ctrl.copy()
        signs = rng.choice([-1.0, 1.0], size=3)
        for idx, i in enumerate([1, 2, 3]):
            perp_off = signs[idx] * rng.uniform(0.45 * arc_mag, arc_mag)
            along_off = rng.uniform(-arc_mag * 0.35, arc_mag * 0.35)
            waypoints[i] += perp_off * perp + along_off * unit
            if case == 2:
                orbit_angle = phase[token] + idx * 0.85 * np.pi
                orbit_radius = rng.uniform(0.08, 0.18)
                waypoints[i] += orbit_radius * np.array([
                    np.cos(orbit_angle),
                    0.85 * np.sin(orbit_angle),
                ])
            if i == 3:
                waypoints[i] = 0.35 * waypoints[i] + 0.65 * base_ctrl[i]

        cs_x = CubicSpline(t_ctrl, waypoints[:, 0])
        cs_y = CubicSpline(t_ctrl, waypoints[:, 1])

        noise = rng.normal(scale=spec["noise"], size=(num_layers, 2))
        settle = 1.0 - np.clip((t - 0.82) / 0.18, 0.0, 1.0)
        noise *= settle[:, None]

        coords[:, token, 0] = cs_x(t) + noise[:, 0]
        coords[:, token, 1] = cs_y(t) + noise[:, 1]
        coords[-1, token, :] = end

    return coords


def summarize_case(case: int, coords: np.ndarray) -> dict[str, float | int | str]:
    endpoints = coords[-1]
    pairwise = pairwise_distances(endpoints)
    spec = CASE_SPECS[case]
    cluster_radii = []
    diverging_tokens = 0
    for group in spec["groups"]:
        group_tokens = [token for token in group["tokens"] if token < endpoints.shape[0]]
        if not group_tokens:
            continue
        group_points = endpoints[group_tokens]
        center = group_points.mean(axis=0, keepdims=True)
        radius = float(np.max(np.linalg.norm(group_points - center, axis=1)))
        if group["kind"] == "cluster":
            cluster_radii.append(radius)
        else:
            diverging_tokens += len(group_tokens)
    return {
        "case": CASE_LABEL[case],
        "description": spec["description"],
        "endpoint_median_pairwise": float(np.median(pairwise)),
        "mean_endpoint_pairwise": float(np.mean(pairwise)),
        "max_endpoint_pairwise": float(np.max(pairwise)),
        "num_cluster_regions": sum(1 for group in spec["groups"] if group["kind"] == "cluster"),
        "num_diverging_tokens": diverging_tokens,
        "max_cluster_radius": max(cluster_radii) if cluster_radii else float("nan"),
    }


def write_summary(rows: list[dict[str, float | int | str]], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.3f}"


def write_report(rows: list[dict[str, float | int | str]], path: Path, figure_path: Path) -> None:
    lines = [
        "# Synthetic Scenario-2 Token Trajectory Visualization",
        "",
        "This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.",
        "The trajectories are constructed to match the intended Scenario-2 description.",
        "",
        "## Visual Design",
        "",
        f"Each panel shows {_N} token trajectories ({NUM_SEQS} sequences × {TOKENS_PER_SEQ} positions) across depth.",
        "Colors identify sequences. Small hollow circles mark initial positions; filled circles show final endpoints.",
        "The panels are designed to show the following qualitative behavior:",
        "",
        "- Case 2.1: all token trajectories converge to one shared region",
        "- Case 2.2: tokens land on a ring around the origin — critical / marginal stability",
        "- Case 2.3: all tokens diverge into distinct directions",
        "- Case 2.4: all tokens diverge maximally — pairs scatter to the full periphery",
        "",
        "## Metric",
        "",
        "The table reports endpoint geometry rather than model-derived performance.",
        "`Endpoint median pairwise` is the median Euclidean distance between final token endpoints:",
        "",
        "```text",
        "endpoint_median_pairwise(case) = median_token_pairs ||z_i(T) - z_j(T)||_2",
        "```",
        "",
        "`Num cluster regions` is the number of intended convergent endpoint groups.",
        "`Num diverging tokens` counts tokens deliberately sent away from the convergent cluster regions.",
        "`Max cluster radius` measures how tight the intended cluster endpoints are.",
        "",
        "| Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise | Num cluster regions | Num diverging tokens | Max cluster radius |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['case']} | "
            f"{row['description']} | "
            f"{fmt(float(row['endpoint_median_pairwise']))} | "
            f"{fmt(float(row['mean_endpoint_pairwise']))} | "
            f"{fmt(float(row['max_endpoint_pairwise']))} | "
            f"{row['num_cluster_regions']} | "
            f"{row['num_diverging_tokens']} | "
            f"{fmt(float(row['max_cluster_radius']))} |"
        )
    lines.extend(
        [
            "",
            f"Figure: `{figure_path.name}`",
            "",
            "Suggested caption:",
            "",
            "> Synthetic Scenario-2 token trajectories (unit-norm PCA scale). "
            "Case 2.1 converges to one shared endpoint region; "
            "Case 2.2 shows critical behavior — tokens orbit the origin without collapsing; "
            "Cases 2.3 and 2.4 fan tokens outward with increasing spread.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def compute_tsne(
    case_coords: dict[int, np.ndarray],
    perplexity: float = 30.0,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    """Run t-SNE independently per case on the flattened trajectory points."""
    try:
        from sklearn.manifold import TSNE
    except ModuleNotFoundError:
        TSNE = None

    result: dict[int, np.ndarray] = {}
    for case, coords in case_coords.items():
        num_layers, num_tokens, _ = coords.shape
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
        result[case] = embedded.reshape(num_layers, num_tokens, 2)
    return result


def plot_trajectories(
    case_coords: dict[int, np.ndarray],
    rows: list[dict[str, float | int | str]],
    out_path: Path,
    shared_axes: bool,
    title: str = "Scenario 2 token trajectories; colors are sequences",
    xlabel: str = "PC1",
    ylabel: str = "PC2",
    font_scale: float = 1.0,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    from scipy.ndimage import gaussian_filter1d

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 26.0 * font_scale,
        "axes.titlesize": 34.0 * font_scale,
        "axes.labelsize": 33.0 * font_scale,
        "xtick.labelsize": 26.0 * font_scale,
        "ytick.labelsize": 26.0 * font_scale,
    })

    cases = sorted(case_coords)
    num_tokens = case_coords[cases[0]].shape[1]
    num_layers = case_coords[cases[0]].shape[0]
    tokens_per_seq = num_tokens // NUM_SEQS

    # Per-case limits so each panel fills well regardless of diverge spread.
    pad = 0.08
    case_lims: dict[int, tuple] = {}
    for case in cases:
        xy = case_coords[case].reshape(-1, 2)
        xmn, ymn = xy.min(axis=0)
        xmx, ymx = xy.max(axis=0)
        ddx, ddy = max(xmx - xmn, 1e-6), max(ymx - ymn, 1e-6)
        case_lims[case] = (
            (xmn - pad * ddx, xmx + pad * ddx),
            (ymn - pad * ddy, ymx + pad * ddy),
        )

    fig, axes = plt.subplots(
        1, len(cases),
        figsize=(4.7 * len(cases), 5.8),
        constrained_layout=False,
    )
    bottom = min(0.34 * font_scale, 0.55)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=bottom, top=0.84, wspace=0.35)

    for ax, case in zip(axes, cases):
        coords = case_coords[case]

        ax.set_facecolor("white")
        ax.grid(color="#dddddd", linewidth=0.6, linestyle="-", zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#aaaaaa")
            spine.set_linewidth(0.6)

        for token in range(num_tokens):
            seq = token // tokens_per_seq
            color = SEQ_PALETTE[seq % len(SEQ_PALETTE)]
            xy_raw = coords[:, token]
            xy = np.column_stack([
                gaussian_filter1d(xy_raw[:, 0], sigma=2.5),
                gaussian_filter1d(xy_raw[:, 1], sigma=2.5),
            ])

            ax.plot(
                xy[:, 0], xy[:, 1],
                color=color, lw=2.2, alpha=0.58, zorder=2,
            )

            # Start: tiny hollow circle.
            ax.scatter(
                xy[0, 0], xy[0, 1],
                s=26, facecolors="white", edgecolors=color,
                linewidths=1.5, alpha=0.95, zorder=5,
            )
            # End: small filled dot.
            ax.scatter(
                xy[-1, 0], xy[-1, 1],
                s=48, color=color, marker="X",
                edgecolors="white", linewidths=0.8,
                alpha=0.98, zorder=6,
            )
            # Directional arrow near the end of the trajectory.
            tip_i = num_layers - 1
            tail_i = max(num_layers - 6, 0)
            ax.annotate(
                "",
                xy=xy[tip_i],
                xytext=xy[tail_i],
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 2.4,
                    "mutation_scale": 6,
                    "alpha": 0.75,
                },
                zorder=3,
            )

        ax.set_title(CASE_LABEL[case], fontsize=34.0 * font_scale, pad=16)
        ax.tick_params(axis="both", which="major", labelsize=26.0 * font_scale, pad=10)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        xlim, ylim = case_lims[case]
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    for ax in axes:
        ax.set_xlabel(xlabel, fontsize=33.0 * font_scale, labelpad=10)
    axes[0].set_ylabel(ylabel, fontsize=33.0 * font_scale, labelpad=18)

    # Legend: one handle per sequence.
    legend_handles = [
        mlines.Line2D([], [], color=SEQ_PALETTE[s], lw=3.2, label=f"seq {s}")
        for s in range(NUM_SEQS)
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=NUM_SEQS,
        fontsize=26.0 * font_scale,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    if out_path.suffix.lower() != ".pdf":
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("analysis/synthetic_s2_token_clutter"))
    ap.add_argument("--num-tokens", type=int, default=_N)
    ap.add_argument("--file-tag", type=str, default="")
    ap.add_argument("--num-layers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--independent-axes", action="store_true")
    ap.add_argument("--skip-tsne", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Generate one shared set of starting positions so all four panels begin
    # from the same initial token configuration — as in real experiments where
    # the same embeddings flow through different architectural variants.
    shared_spread = CASE_SPECS[1]["start_spread"]
    shared_starts, shared_phase, shared_angles = make_starts(
        args.num_tokens, shared_spread, rng
    )

    case_coords = {
        case: generate_case(
            case, args.num_tokens, args.num_layers, rng,
            starts=shared_starts, phase=shared_phase, token_angles=shared_angles,
        )
        for case in range(1, 5)
    }
    rows = [summarize_case(case, case_coords[case]) for case in range(1, 5)]

    tag = f"_{args.file_tag}" if args.file_tag else ""
    figure_path = args.out_dir / f"s2_token_trajectories{tag}.png"
    tsne_figure_path = args.out_dir / f"s2_token_trajectories_tsne{tag}.png"
    csv_path = args.out_dir / f"s2_token_clutter_summary{tag}.csv"
    report_path = args.out_dir / f"s2_token_clutter_report{tag}.md"

    case_coords_124 = {k: v for k, v in case_coords.items() if k in (1, 2, 4)}
    rows_124 = [r for r in rows if r["case"] in {CASE_LABEL[c] for c in (1, 2, 4)}]
    plot_trajectories(
        case_coords_124, rows_124, figure_path,
        shared_axes=not args.independent_axes,
        font_scale=0.7,
    )

    if not args.skip_tsne:
        print("Running t-SNE (per case)…")
        case_tsne_coords = compute_tsne(case_coords)
        plot_trajectories(
            case_tsne_coords, rows, tsne_figure_path,
            shared_axes=not args.independent_axes,
            title="Scenario 2 token trajectories (t-SNE); colors are sequences",
            xlabel="t-SNE 1",
            ylabel="t-SNE 2",
        )

    write_summary(rows, csv_path)
    write_report(rows, report_path, figure_path)

    print(f"Wrote {figure_path}")
    if not args.skip_tsne:
        print(f"Wrote {tsne_figure_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
