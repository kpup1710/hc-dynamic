#!/usr/bin/env python3
"""Summarize and plot Scenario-1 token trajectory clutter for cases 1-4.

The script consumes outputs from ``hc_96l_partial10_token_coalescence_analysis.py``.
It turns the per-sequence endpoint distance CSVs into a compact table, a
log-scale comparison plot, and a short Markdown report.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


RUN_TEMPLATE = "hc-s1-case{case}-96l-partial10"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def finite_float(value: str) -> float | None:
    try:
        x = float(value)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def fmt(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.3f}"


def log10_safe(value: float) -> float:
    if value > 0 and math.isfinite(value):
        return math.log10(value)
    return float("nan")


def summarize_case(analysis_dir: Path, case: int) -> dict[str, float | int | str]:
    run = RUN_TEMPLATE.format(case=case)
    run_dir = analysis_dir / run
    seq_path = run_dir / "sequence_coalescence_summary.csv"
    norm_path = run_dir / "endpoint_norms.csv"
    pair_path = run_dir / "endpoint_pairwise_distances.csv"

    missing = [p for p in (seq_path, norm_path, pair_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"missing required file(s) for {run}: {missing_str}")

    seq_rows = read_csv(seq_path)
    norm_rows = read_csv(norm_path)
    pair_rows = read_csv(pair_path)

    min_d = [x for row in seq_rows if (x := finite_float(row["min_endpoint_distance"])) is not None]
    med_d = [x for row in seq_rows if (x := finite_float(row["median_endpoint_distance"])) is not None]
    max_d = [x for row in seq_rows if (x := finite_float(row["max_endpoint_distance"])) is not None]
    endpoint_norms = [
        x
        for row in norm_rows
        if row.get("finite") == "True" and (x := finite_float(row["endpoint_norm"])) is not None
    ]
    pair_distances = [
        x for row in pair_rows if (x := finite_float(row["endpoint_distance"])) is not None
    ]

    close_pairs = sum(int(row["num_close_pairs"]) for row in seq_rows)
    largest_cluster = max((int(row["largest_cluster_size"]) for row in seq_rows), default=0)
    finite_endpoint_tokens = sum(int(row["finite_endpoint_tokens"]) for row in seq_rows)
    nonfinite_endpoint_tokens = sum(int(row["nonfinite_endpoint_tokens"]) for row in seq_rows)

    # Lower scores mean less endpoint spread. This is the main "clutter" metric.
    clutter_score = mean(med_d)

    return {
        "case": case,
        "run": run,
        "num_sequences": len(seq_rows),
        "finite_endpoint_tokens": finite_endpoint_tokens,
        "nonfinite_endpoint_tokens": nonfinite_endpoint_tokens,
        "mean_min_pairwise": mean(min_d),
        "median_min_pairwise": median(min_d),
        "mean_median_pairwise": mean(med_d),
        "median_median_pairwise": median(med_d),
        "mean_max_pairwise": mean(max_d),
        "median_max_pairwise": median(max_d),
        "all_pairwise_median": median(pair_distances),
        "all_pairwise_p90": percentile(pair_distances, 90),
        "mean_endpoint_norm": mean(endpoint_norms),
        "median_endpoint_norm": median(endpoint_norms),
        "close_pairs": close_pairs,
        "largest_cluster_size": largest_cluster,
        "clutter_score": clutter_score,
        "log10_clutter_score": log10_safe(clutter_score),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * pct / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return xs[lo]
    weight = rank - lo
    return xs[lo] * (1.0 - weight) + xs[hi] * weight


def write_summary_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fieldnames = [
        "case",
        "run",
        "num_sequences",
        "finite_endpoint_tokens",
        "nonfinite_endpoint_tokens",
        "clutter_score",
        "log10_clutter_score",
        "mean_min_pairwise",
        "median_min_pairwise",
        "mean_median_pairwise",
        "median_median_pairwise",
        "mean_max_pairwise",
        "median_max_pairwise",
        "all_pairwise_median",
        "all_pairwise_p90",
        "mean_endpoint_norm",
        "median_endpoint_norm",
        "close_pairs",
        "largest_cluster_size",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(rows: list[dict[str, float | int | str]], path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return False

    cases = [int(row["case"]) for row in rows]
    labels = [f"Case {case}" for case in cases]
    clutter = [float(row["mean_median_pairwise"]) for row in rows]
    max_pairwise = [float(row["mean_max_pairwise"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    colors = ["#36688d", "#f2a541", "#5b8c5a", "#b55355"]

    axes[0].bar(labels, clutter, color=colors)
    axes[0].set_yscale("log")
    axes[0].set_title("Token Clutter Score")
    axes[0].set_ylabel("Mean median endpoint distance")
    axes[0].set_xlabel("Scenario-1 case")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, max_pairwise, color=colors)
    axes[1].set_yscale("log")
    axes[1].set_title("Endpoint Spread")
    axes[1].set_ylabel("Mean max endpoint distance")
    axes[1].set_xlabel("Scenario-1 case")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Scenario 1: lower endpoint spread means less token trajectory clutter")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return True


def trend_sentence(rows: list[dict[str, float | int | str]]) -> str:
    first = float(rows[0]["clutter_score"])
    last = float(rows[-1]["clutter_score"])
    if first > 0 and last > 0:
        ratio = first / last
        return (
            f"By the main clutter score, case 4 is {ratio:.2e}x lower than case 1 "
            f"({fmt(first)} -> {fmt(last)})."
        )
    return "The main clutter score could not be ratio-normalized because one endpoint was nonpositive or nonfinite."


def write_report(
    rows: list[dict[str, float | int | str]],
    path: Path,
    plot_path: Path,
    wrote_plot: bool,
) -> None:
    lines = [
        "# Scenario-1 Token Clutter Summary",
        "",
        "## Metric Definition",
        "",
        "For each scenario-1 case, I measure how spread out the selected token trajectories are at the final captured layer.",
        "The selected tokens are the first 10 token positions used by the coalescence analysis.",
        "",
        "For one input sequence, let `z_i` be the final activation vector for token `i` at the endpoint layer.",
        "The script computes every pairwise endpoint distance `d_ij = ||z_i - z_j||_2` for token pairs `i < j`.",
        "With 10 selected tokens, this gives 45 endpoint distances per sequence.",
        "",
        "The per-sequence clutter value is the median of those 45 distances.",
        "The reported `Clutter score` is the mean of that per-sequence median across all sampled sequences:",
        "",
        "```text",
        "clutter_score(case) = mean_sequences median_token_pairs ||z_i - z_j||_2",
        "```",
        "",
        "Lower `Clutter score` means the token endpoints occupy a smaller region of activation space.",
        "That is the numerical proxy for less visual clutter in the trajectory plots.",
        "I use the median pairwise distance instead of the minimum distance because a single close token pair can be misleading, and instead of the maximum distance because one outlier token can dominate the result.",
        "",
        "`log10 score` is just `log10(Clutter score)`, which makes order-of-magnitude changes easier to read.",
        "`Mean max pairwise` is included as a supporting spread measure: it is the average, over sequences, of the largest token-token endpoint distance.",
        "`Close pairs` and `Largest cluster` use the coalescence threshold from the upstream analysis, so they measure strict endpoint coalescence rather than general clutter.",
        "",
        "## Result",
        "",
        trend_sentence(rows),
        "Cases 3 and 4 are close by this metric, so the strongest conclusion is that scenario-1 trajectories become much less cluttered from cases 1-2 to cases 3-4, rather than strictly decreasing at every step.",
        "",
        "| Case | Clutter score | log10 score | Mean max pairwise | Median endpoint norm | Close pairs | Largest cluster |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['case']} | "
            f"{fmt(float(row['clutter_score']))} | "
            f"{fmt(float(row['log10_clutter_score']))} | "
            f"{fmt(float(row['mean_max_pairwise']))} | "
            f"{fmt(float(row['median_endpoint_norm']))} | "
            f"{row['close_pairs']} | "
            f"{row['largest_cluster_size']} |"
        )
    lines.extend(
        [
            "",
            f"Plot: `{plot_path.name}`" if wrote_plot else "Plot: skipped because matplotlib is not installed.",
            "",
            "## Trajectory Visualization",
            "",
            "To visually showcase the same effect, use a four-panel trajectory comparison with cases 1-4 side by side.",
            "Use the same sampled sequence and the same token positions in every panel.",
            "The start of each token path is shown with a small circle, and the final endpoint is shown with an `X` marker.",
            "The key visual pattern to look for is whether the final endpoint markers and paths occupy a very large, tangled region or a compact region.",
            "",
            "For the full-forward analysis directory, use raw PCA coordinates:",
            "",
            "```bash",
            "conda run -n mhc python examples/nanogpt/plot_s1_token_trajectory_comparison.py --mode raw",
            "```",
            "",
            "For the attention-only analysis directory produced by `plot_1s_traj.sh`, use unit-norm PCA coordinates:",
            "",
            "```bash",
            "conda run -n mhc python examples/nanogpt/plot_s1_token_trajectory_comparison.py \\",
            "  --analysis-dir examples/nanogpt/analysis/96l_partial10_token_coalescence_attention_only \\",
            "  --mode unit",
            "```",
            "",
            "Use the trajectory figure as qualitative evidence and the clutter table above as quantitative evidence.",
            "Because raw PCA coordinates are fit within each run, they are best for within-case shape and spread; the shared-axis four-panel plot is a visual aid, not the formal metric.",
            "",
            "Suggested caption:",
            "",
            "> Lower endpoint spread indicates less trajectory clutter. In scenario 1, the later cases greatly reduce the token endpoint spread relative to case 1.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_partial10_token_coalescence"),
        help="Directory containing hc-s1-case{1..4}-96l-partial10 analysis outputs.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write the summary CSV, Markdown report, and PNG. Defaults to analysis-dir.",
    )
    ap.add_argument("--prefix", default="s1_token_clutter")
    args = ap.parse_args()

    out_dir = args.out_dir or args.analysis_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [summarize_case(args.analysis_dir, case) for case in range(1, 5)]

    csv_path = out_dir / f"{args.prefix}_summary.csv"
    plot_path = out_dir / f"{args.prefix}_log_endpoint_spread.png"
    report_path = out_dir / f"{args.prefix}_report.md"

    write_summary_csv(rows, csv_path)
    wrote_plot = plot_rows(rows, plot_path)
    write_report(rows, report_path, plot_path, wrote_plot)

    print(f"Wrote {csv_path}")
    if wrote_plot:
        print(f"Wrote {plot_path}")
    else:
        print("Skipped plot: matplotlib is not installed in this Python environment")
    print(f"Wrote {report_path}")
    print(trend_sentence(rows))


if __name__ == "__main__":
    main()
