"""Run token-convergence analysis for all 96-layer token-indexed HC checkpoints.

This script batches the existing nanoGPT token convergence analyzer over the
nine checkpoints produced by examples/nanogpt/run_96l_cases.sh:

  - hc-s1-case1-96l through hc-s1-case5-96l
  - hc-s2-case1-96l through hc-s2-case4-96l

It writes one analysis directory per checkpoint plus combined summary files.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace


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


def import_token_analyzer(nanogpt_dir: Path):
    sys.path.insert(0, str(nanogpt_dir.resolve()))
    import analyze_token_convergence as analyzer

    return analyzer


def run_ckpt_dir(config_path: str, dim_tag: str) -> str:
    """Match examples/nanogpt/run_96l_cases.sh out-dir naming exactly."""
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


def infer_block_size(ckpt: Path, fallback: int | None) -> int:
    if fallback is not None:
        return fallback
    config_effective = ckpt.parent / "config_effective.json"
    if config_effective.exists():
        try:
            cfg = json.loads(config_effective.read_text())
            if "block_size" in cfg:
                return int(cfg["block_size"])
        except Exception:
            pass
    return 1024


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_last_metrics(summary_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    metrics = summary["metrics"]
    cauchy_metrics = summary["cauchy_metrics"]
    first = metrics[0]
    last = metrics[-1]
    last_nontrivial_tail = cauchy_metrics[-2] if len(cauchy_metrics) >= 2 else cauchy_metrics[-1]
    return {
        "capture": summary["capture"],
        "metrics_device": summary.get("metrics_device", "cpu"),
        "state_device": summary.get("state_device", summary.get("device", "unknown")),
        "split": summary["split"],
        "batch_size": summary["batch_size"],
        "block_size": summary["block_size"],
        "seed": summary["seed"],
        "num_states": len(metrics),
        "first_layer": first["layer"],
        "last_layer": last["layer"],
        "first_mean_token_cosine": first["mean_token_cosine"],
        "last_mean_token_cosine": last["mean_token_cosine"],
        "first_mean_norm": first["mean_norm"],
        "last_mean_norm": last["mean_norm"],
        "first_token_variance": first["token_variance"],
        "last_token_variance": last["token_variance"],
        "first_effective_rank": first["effective_rank"],
        "last_effective_rank": last["effective_rank"],
        "last_cosine_to_embed": last["cosine_to_embed"],
        "last_rms_delta_from_embed": last["rms_delta_from_embed"],
        "last_mean_step_norm": last["mean_step_norm"],
        "last_max_step_norm": last["max_step_norm"],
        "last_nontrivial_tail_start": last_nontrivial_tail["tail_start_layer"],
        "last_nontrivial_max_tail_diameter": last_nontrivial_tail["max_tail_diameter"],
        "last_nontrivial_mean_tail_diameter": last_nontrivial_tail["mean_tail_diameter"],
        "cauchy_criterion": summary["cauchy_criterion"],
    }


def summary_matches_request(summary_path: Path, args) -> bool:
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    return (
        summary.get("device") == args.device
        and summary.get("split") == args.split
        and summary.get("batch_size") == args.batch_size
        and summary.get("block_size") == args.block_size
        and summary.get("seed") == args.seed
        and summary.get("capture") == args.capture
        and summary.get("metrics_device", "cpu") == args.metrics_device
        and summary.get("per_token_plots", False) == bool(args.per_token_plots)
        and summary.get("plot_first_n_tokens") == args.plot_first_n_tokens
        and summary.get("plot_last_n_tokens") == args.plot_last_n_tokens
        and summary.get("no_plot", False) == bool(args.no_plot)
    )


def analyze_all(args) -> None:
    nanogpt_dir = args.nanogpt_dir
    analyzer = import_token_analyzer(nanogpt_dir)
    cuda_available = analyzer.torch.cuda.is_available()
    valid_device = (
        args.device == "auto"
        or args.device == "cpu"
        or args.device == "mps"
        or args.device.startswith("cuda")
    )
    if not valid_device:
        raise ValueError(
            f"invalid --device {args.device!r}; use 'auto', 'cpu', 'mps', 'cuda', or 'cuda:N'"
        )
    if args.device == "auto":
        args.device = "cuda" if cuda_available else "cpu"
    elif args.device.startswith("cuda") and not cuda_available:
        raise RuntimeError(
            f"requested --device {args.device}, but torch.cuda.is_available() is False"
        )
    print(
        f"Using device: {args.device} "
        f"(torch.cuda.is_available()={cuda_available}, "
        f"cuda_device_count={analyzer.torch.cuda.device_count()})"
    )
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    dim_tag = f"d{args.n_embd}"
    for run_name, config_path in RUN_CONFIGS:
        run_dir = discover_out_dir(nanogpt_dir, run_name, config_path, dim_tag)
        ckpt = run_dir / "ckpt.pt"
        run_out = out_root / run_name
        summary_path = run_out / "token_convergence_summary.json"

        if not ckpt.exists():
            print(f"[missing] {run_name}: {ckpt}")
            missing.append({"run": run_name, "ckpt": str(ckpt)})
            continue

        run_block_size = infer_block_size(ckpt, args.block_size)
        run_args_for_match = SimpleNamespace(**vars(args))
        run_args_for_match.block_size = run_block_size
        if summary_matches_request(summary_path, run_args_for_match) and not args.force:
            print(f"[skip] {run_name}: existing {summary_path}")
        else:
            print(f"[analyze] {run_name}: {ckpt}")
            dataset_manifest = args.dataset_manifest
            if dataset_manifest is None:
                dataset_manifest = ckpt.parent / "dataset_manifest.json"
            run_args = SimpleNamespace(
                ckpt=ckpt,
                out_dir=run_out,
                data=args.data,
                dataset_manifest=dataset_manifest,
                split=args.split,
                batch_size=args.batch_size,
                block_size=run_block_size,
                seed=args.seed,
                device=args.device,
                metrics_device=args.metrics_device,
                capture=args.capture,
                cauchy_eps=args.cauchy_eps,
                per_token_plots=args.per_token_plots,
                plot_first_n_tokens=args.plot_first_n_tokens,
                plot_last_n_tokens=args.plot_last_n_tokens,
                verbose=args.verbose,
                no_plot=args.no_plot,
            )
            analyzer.analyze(run_args)

        if summary_path.exists():
            row = {"run": run_name, "ckpt": str(ckpt), "out_dir": str(run_out)}
            row.update(load_last_metrics(summary_path))
            rows.append(row)

    write_csv(rows, out_root / "combined_token_convergence_summary.csv")
    (out_root / "combined_token_convergence_summary.json").write_text(
        json.dumps({"runs": rows, "missing": missing}, indent=2)
    )

    print(f"\nWrote combined summary to {out_root}")
    if missing:
        print(f"Missing checkpoints: {len(missing)}")
    print(f"Analyzed checkpoints: {len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanogpt-dir", type=Path, default=Path("examples/nanogpt"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("examples/nanogpt/analysis/96l_cases_token_convergence"),
    )
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dataset-manifest", type=Path, default=None)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Token window length to analyze. Defaults to the checkpoint config block_size (1024 for the 96-layer cases).",
    )
    ap.add_argument(
        "--n-embd",
        type=int,
        default=150,
        help="Embedding dimension tag used by run_96l_cases.sh, e.g. d150.",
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
    ap.add_argument("--per-token-plots", action="store_true")
    ap.add_argument(
        "--plot-first-n-tokens",
        type=int,
        default=None,
        help="When plotting per-token trajectories, show only the first N token positions.",
    )
    ap.add_argument(
        "--plot-last-n-tokens",
        type=int,
        default=5,
        help="When plotting per-token trajectories, show only the last N token positions.",
    )
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--force", action="store_true")
    analyze_all(ap.parse_args())


if __name__ == "__main__":
    main()
