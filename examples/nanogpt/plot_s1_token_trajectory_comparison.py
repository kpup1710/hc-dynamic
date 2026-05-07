#!/usr/bin/env python3
"""Make side-by-side Scenario-1 token trajectory comparison plots.

This script uses trajectory coordinate CSVs written by
``hc_96l_partial10_token_coalescence_analysis.py``.  It is meant to complement
``plot_s1_token_clutter.py``: the clutter script gives the quantitative spread
metric, while this script makes the visual exhibit.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


RUN_TEMPLATE = "hc-s1-case{case}-96l-partial10"


def finite_float(value: str) -> float | None:
    try:
        x = float(value)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def coord_file(run_dir: Path, mode: str) -> tuple[Path, str, str, str]:
    if mode == "unit":
        return (
            run_dir / "combined_unit_pca_trajectory_coordinates.csv",
            "unit_pca_x",
            "unit_pca_y",
            "unit-norm PCA",
        )
    if mode == "raw":
        return (
            run_dir / "combined_pca_trajectory_coordinates.csv",
            "combined_pca_x",
            "combined_pca_y",
            "raw activation PCA",
        )
    raise ValueError(f"unsupported mode: {mode}")


def load_case_points(
    analysis_dir: Path,
    case: int,
    sequences: list[int],
    mode: str,
    first_n_tokens: int,
    layer_stride: int,
) -> dict[int, dict[int, list[tuple[int, float, float]]]]:
    run = RUN_TEMPLATE.format(case=case)
    path, x_key, y_key, _ = coord_file(analysis_dir / run, mode)
    if not path.exists():
        if mode == "unit":
            raw_path, _, _, _ = coord_file(analysis_dir / run, "raw")
            if raw_path.exists():
                raise FileNotFoundError(
                    f"missing unit trajectory coordinates for {run}: {path}. "
                    "This analysis directory has raw PCA coordinates, so rerun with --mode raw."
                )
        if mode == "raw":
            legacy_path = analysis_dir / run / "pca_trajectory_coordinates.csv"
            if legacy_path.exists() and len(sequences) == 1:
                path = legacy_path
                x_key = "pca_x"
                y_key = "pca_y"
            elif legacy_path.exists():
                raise FileNotFoundError(
                    f"missing combined raw PCA coordinates for {run}: {path}. "
                    "The legacy per-sequence raw PCA CSV cannot be overlaid across multiple sequences; "
                    "rerun the analysis to write combined_pca_trajectory_coordinates.csv."
                )
            else:
                raise FileNotFoundError(
                    f"missing raw PCA coordinates for {run}: {path}. "
                    "Rerun the analysis without --unit-pca-only."
                )
        else:
            raise FileNotFoundError(f"missing trajectory coordinates for {run}: {path}")

    sequence_set = set(sequences)
    by_sequence: dict[int, dict[int, list[tuple[int, float, float]]]] = {}
    rows = read_rows(path)
    max_layer_by_sequence: dict[int, int] = {}
    for row in rows:
        sequence = int(row["sequence"])
        if sequence not in sequence_set:
            continue
        token = int(row["token_position"])
        if token >= first_n_tokens:
            continue
        layer = int(row["layer_index"])
        x = finite_float(row[x_key])
        y = finite_float(row[y_key])
        if x is None or y is None:
            continue
        by_token = by_sequence.setdefault(sequence, {})
        by_token.setdefault(token, []).append((layer, x, y))
        max_layer_by_sequence[sequence] = max(max_layer_by_sequence.get(sequence, -1), layer)

    if not by_sequence:
        sequence_label = format_sequence_label(sequences)
        raise ValueError(f"no finite coordinates found in {path} for sequence(s) {sequence_label}")

    for sequence, by_token in by_sequence.items():
        max_layer = max_layer_by_sequence[sequence]
        keep = set(range(0, max_layer + 1, max(1, layer_stride)))
        keep.add(max_layer)
        for token, points in by_token.items():
            by_token[token] = [point for point in sorted(points) if point[0] in keep]
    return by_sequence


def available_sequences(analysis_dir: Path, case: int, mode: str) -> list[int]:
    run = RUN_TEMPLATE.format(case=case)
    path, _, _, _ = coord_file(analysis_dir / run, mode)
    sequences = set()
    for row in read_rows(path):
        sequences.add(int(row["sequence"]))
    return sorted(sequences)


def format_sequence_label(sequences: list[int]) -> str:
    if not sequences:
        return "none"
    if len(sequences) == 1:
        return f"{sequences[0]}"
    sorted_sequences = sorted(sequences)
    if sorted_sequences == list(range(sorted_sequences[0], sorted_sequences[-1] + 1)):
        return f"{sorted_sequences[0]}-{sorted_sequences[-1]}"
    return ",".join(str(sequence) for sequence in sorted_sequences)


def load_clutter_scores(analysis_dir: Path) -> dict[int, float]:
    path = analysis_dir / "s1_token_clutter_summary.csv"
    if not path.exists():
        return {}
    scores = {}
    for row in read_rows(path):
        case = int(row["case"])
        score = finite_float(row["clutter_score"])
        if score is not None:
            scores[case] = score
    return scores


def plot_comparison(
    all_points: dict[int, dict[int, dict[int, list[tuple[int, float, float]]]]],
    scores: dict[int, float],
    out_path: Path,
    mode_label: str,
    sequences: list[int],
    shared_axes: bool,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cases = sorted(all_points)
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4.4), constrained_layout=True)
    if len(cases) == 1:
        axes = [axes]

    cmap = plt.get_cmap("tab10" if len(sequences) <= 10 else "tab20")
    colors = {sequence: cmap(i % cmap.N) for i, sequence in enumerate(sorted(sequences))}
    finite_xy = [
        (x, y)
        for case_points in all_points.values()
        for sequence_points in case_points.values()
        for token_points in sequence_points.values()
        for _, x, y in token_points
    ]
    if finite_xy:
        xs = [x for x, _ in finite_xy]
        ys = [y for _, y in finite_xy]
        x_pad = max((max(xs) - min(xs)) * 0.06, 1e-6)
        y_pad = max((max(ys) - min(ys)) * 0.06, 1e-6)
        xlim = (min(xs) - x_pad, max(xs) + x_pad)
        ylim = (min(ys) - y_pad, max(ys) + y_pad)
    else:
        xlim = ylim = None

    for ax, case in zip(axes, cases):
        for sequence, sequence_points in sorted(all_points[case].items()):
            color = colors[sequence]
            for token, points in sorted(sequence_points.items()):
                if not points:
                    continue
                xs = [x for _, x, _ in points]
                ys = [y for _, _, y in points]
                ax.plot(xs, ys, color=color, lw=2.0, alpha=0.42)
                ax.scatter(xs[0], ys[0], color=color, s=10, alpha=0.28)
                ax.scatter(xs[-1], ys[-1], color=color, marker="X", s=26, alpha=0.82)
                if len(points) >= 2:
                    x0, y0 = xs[-2], ys[-2]
                    x1, y1 = xs[-1], ys[-1]
                    ax.annotate(
                        "",
                        xy=(x1, y1),
                        xytext=(x0, y0),
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": color,
                            "lw": 1.6,
                            "mutation_scale": 7,
                            "alpha": 0.62,
                        },
                    )

        score = scores.get(case)
        title = f"Case {case}"
        if score is not None:
            title += f"\nclutter={score:.3g}"
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.grid(True, alpha=0.28)
        ax.set_aspect("equal", adjustable="box")
        if shared_axes and xlim and ylim:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)

    axes[0].set_ylabel("PC2")
    handles = [
        Line2D([0], [0], color=colors[sequence], marker="X", lw=1.4, label=f"seq {sequence}")
        for sequence in sorted(sequences)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), fontsize=8)
    sequence_label = format_sequence_label(sequences)
    fig.suptitle(
        f"Scenario 1 token trajectories, sequences {sequence_label} ({mode_label}); colors are sequences",
        y=1.03,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_partial10_token_coalescence"),
        help="Directory containing hc-s1-case{1..4}-96l-partial10 analysis outputs.",
    )
    ap.add_argument("--sequence", type=int, default=None, help="Legacy single-sequence selector.")
    ap.add_argument(
        "--sequences",
        type=int,
        nargs="+",
        default=None,
        help="Sequence indices to include. Defaults to the first --max-sequences available sequences.",
    )
    ap.add_argument("--max-sequences", type=int, default=5)
    ap.add_argument("--first-n-tokens", type=int, default=10)
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--mode", choices=("unit", "raw"), default="unit")
    ap.add_argument("--independent-axes", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.sequences is not None:
        sequences = sorted(dict.fromkeys(args.sequences))
    elif args.sequence is not None:
        sequences = [args.sequence]
    else:
        sequences = available_sequences(args.analysis_dir, case=1, mode=args.mode)[: args.max_sequences]
    if not sequences:
        raise ValueError("no sequences selected")

    all_points = {}
    mode_label = ""
    for case in range(1, 5):
        run_dir = args.analysis_dir / RUN_TEMPLATE.format(case=case)
        _, _, _, mode_label = coord_file(run_dir, args.mode)
        all_points[case] = load_case_points(
            args.analysis_dir,
            case,
            sequences=sequences,
            mode=args.mode,
            first_n_tokens=args.first_n_tokens,
            layer_stride=args.layer_stride,
        )

    scores = load_clutter_scores(args.analysis_dir)
    sequence_label = format_sequence_label(sequences)
    out_path = args.out or (
        args.analysis_dir
        / f"s1_token_trajectory_comparison_seq{sequence_label}_{args.mode}.png"
    )
    plot_comparison(
        all_points,
        scores,
        out_path,
        mode_label,
        sequences=sequences,
        shared_axes=not args.independent_axes,
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
