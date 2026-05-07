"""Run first-token trajectory analysis for 96-layer partial10 constrained cases.

This batches the nanoGPT token convergence analyzer over the nine checkpoints
listed in examples/nanogpt/run_96l_cases_partial10_constrained.sh, with output
organized one directory per case plus combined summary files.
"""

import argparse
from pathlib import Path

import hc_96l_token_convergence_analysis as base


PARTIAL10_RUN_CONFIGS = (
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanogpt-dir", type=Path, default=Path("examples/nanogpt"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_partial10_token_trajectories"),
    )
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dataset-manifest", type=Path, default=None)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Token window length to analyze. Defaults to checkpoint config block_size.",
    )
    ap.add_argument(
        "--n-embd",
        type=int,
        default=150,
        help="Embedding dimension tag used by run_96l_cases_partial10_constrained.sh, e.g. d150.",
    )
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--metrics-device",
        choices=("cpu", "same"),
        default="same",
        help="Use 'same' to keep captured states on the model device for SVD/cdist metrics.",
    )
    ap.add_argument(
        "--capture",
        choices=("attn_pre", "attn", "block", "all"),
        default="attn_pre",
    )
    ap.add_argument("--cauchy-eps", default="0.1,0.5,1.0,2.0")
    ap.add_argument("--per-token-plots", action="store_true", default=True)
    ap.add_argument(
        "--plot-first-n-tokens",
        type=int,
        default=10,
        help="When plotting per-token trajectories, show only the first N token positions.",
    )
    ap.add_argument(
        "--plot-last-n-tokens",
        type=int,
        default=None,
        help="When plotting per-token trajectories, show only the last N token positions.",
    )
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--force", action="store_true")

    base.RUN_CONFIGS = PARTIAL10_RUN_CONFIGS
    base.analyze_all(ap.parse_args())


if __name__ == "__main__":
    main()
