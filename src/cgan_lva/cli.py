"""Command-line interface for the public cGAN-LVA release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .comprehensive_evaluation import run_comprehensive_evaluation
from .diversity_analysis import METHOD_ORDER, run_diversity_analysis
from .fair_timing import DIRECT_TIMING_METHODS, run_fair_timing
from .formal_training import run_formal_training
from .multiseed_reporting import build_20k_multiseed_summary
from .parent_scale_evaluation import run_parent_scale_evaluation
from .real_data_application import run_real_data_application
from .revision_dataset import RevisionDatasetConfig, build_revision_dataset
from .validation_diversity import build_validation_diversity_subset


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgan-lva",
        description=(
            "Reproduce the synthetic and real-data workflows for stochastic "
            "modeling with locally varying anisotropy."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dataset = subparsers.add_parser(
        "build-dataset", help="generate the parent-grouped synthetic dataset"
    )
    dataset.add_argument("--output-dir", type=_path, required=True)
    dataset.add_argument("--profile", choices=("smoke", "formal"), default="smoke")
    dataset.add_argument("--device", default="auto")
    dataset.add_argument("--row-block", type=int, default=4)
    dataset.add_argument("--resume", action="store_true")

    reference = subparsers.add_parser(
        "build-validation-reference",
        help="generate the fixed FFT-MA reference subset used during training",
    )
    reference.add_argument("--dataset-dir", type=_path, required=True)
    reference.add_argument("--output-dir", type=_path, required=True)
    reference.add_argument("--parents-per-scenario", type=int, default=8)
    reference.add_argument("--realizations-per-parent", type=int, default=8)
    reference.add_argument("--window-id", type=int, default=24)

    training = subparsers.add_parser(
        "train", help="train one cGAN configuration with resumable checkpoints"
    )
    training.add_argument("--config", type=_path, required=True)
    training.add_argument("--output-dir", type=_path, required=True)
    training.add_argument("--training-size", choices=("5k", "10k", "20k"), required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--dry-run", action="store_true")
    training.add_argument("--dry-run-epochs", type=int, default=2)
    training.add_argument("--dry-run-samples", type=int, default=32)

    evaluation = subparsers.add_parser(
        "evaluate", help="evaluate one trained checkpoint on parent-grouped splits"
    )
    evaluation.add_argument("--config", type=_path, required=True)
    evaluation.add_argument("--checkpoint", type=_path, required=True)
    evaluation.add_argument("--run-dir", type=_path, required=True)
    evaluation.add_argument("--output-dir", type=_path, required=True)
    evaluation.add_argument(
        "--splits",
        nargs="+",
        choices=("validation", "id_test", "parameter_ood"),
        default=("validation", "id_test", "parameter_ood"),
    )
    evaluation.add_argument("--inference-seed", type=int, default=420100)
    evaluation.add_argument("--bootstrap-seed", type=int, default=42)
    evaluation.add_argument("--bootstrap-draws", type=int, default=2000)

    parent_scale = subparsers.add_parser(
        "evaluate-parent-scale", help="evaluate direct inference on complete parent models"
    )
    parent_scale.add_argument("--config", type=_path, required=True)
    parent_scale.add_argument("--checkpoint-root", type=_path, required=True)
    parent_scale.add_argument("--evaluation-root", type=_path, required=True)
    parent_scale.add_argument("--output-dir", type=_path, required=True)
    parent_scale.add_argument(
        "--training-sizes", nargs="+", choices=("5k", "10k", "20k"), default=("20k",)
    )
    parent_scale.add_argument("--training-seed", type=int, default=42)
    parent_scale.add_argument("--batch-size", type=int, default=4)
    parent_scale.add_argument("--inference-seed", type=int, default=420100)
    parent_scale.add_argument("--bootstrap-seed", type=int, default=42)
    parent_scale.add_argument("--bootstrap-draws", type=int, default=2000)

    diversity = subparsers.add_parser(
        "evaluate-diversity", help="run the fixed 40-parent ensemble comparison"
    )
    diversity.add_argument("--config", type=_path, required=True)
    diversity.add_argument("--output-dir", type=_path, required=True)
    diversity.add_argument("--methods", nargs="+", choices=METHOD_ORDER, default=METHOD_ORDER)

    timing = subparsers.add_parser(
        "benchmark", help="run one method in the fixed 1,000-realization benchmark"
    )
    timing.add_argument("--config", type=_path, required=True)
    timing.add_argument("--output-dir", type=_path, required=True)
    timing.add_argument("--method", choices=DIRECT_TIMING_METHODS, required=True)

    multiseed = subparsers.add_parser(
        "summarize-seeds", help="aggregate the three independent 20k training runs"
    )
    multiseed.add_argument("--evaluation-root", type=_path, required=True)
    multiseed.add_argument("--training-root", type=_path, required=True)
    multiseed.add_argument("--output-dir", type=_path, required=True)
    multiseed.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    multiseed.add_argument("--bootstrap-seed", type=int, default=42)
    multiseed.add_argument("--bootstrap-draws", type=int, default=2000)

    real_data = subparsers.add_parser(
        "real-data-application",
        help="run the staged post-stack seismic acoustic-impedance application",
    )
    real_data.add_argument("--config", type=_path, required=True)
    real_data.add_argument(
        "--stage", choices=("audit", "pilot", "full", "evaluate"), required=True
    )
    real_data.add_argument("--resume", action="store_true")
    real_data.add_argument("--accept-pilot", action="store_true")

    return parser


def dispatch(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "build-dataset":
        config = RevisionDatasetConfig.for_profile(args.profile, row_block=args.row_block)
        return build_revision_dataset(
            output_dir=args.output_dir,
            config=config,
            device=args.device,
            resume=args.resume,
        )
    if args.command == "build-validation-reference":
        return build_validation_diversity_subset(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            parents_per_scenario=args.parents_per_scenario,
            realizations_per_parent=args.realizations_per_parent,
            window_id=args.window_id,
        )
    if args.command == "train":
        return run_formal_training(
            config_path=args.config,
            output_dir=args.output_dir,
            learning_curve=args.training_size,
            seed=args.seed,
            resume=args.resume,
            dry_run=args.dry_run,
            dry_run_epochs=args.dry_run_epochs,
            dry_run_samples=args.dry_run_samples,
        )
    if args.command == "evaluate":
        return run_comprehensive_evaluation(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            run_dir=args.run_dir,
            output_dir=args.output_dir,
            splits=args.splits,
            inference_seed=args.inference_seed,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_draws=args.bootstrap_draws,
        )
    if args.command == "evaluate-parent-scale":
        return run_parent_scale_evaluation(
            config_path=args.config,
            checkpoint_root=args.checkpoint_root,
            evaluation_root=args.evaluation_root,
            output_dir=args.output_dir,
            scales=args.training_sizes,
            training_seed=args.training_seed,
            batch_size=args.batch_size,
            inference_seed=args.inference_seed,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_draws=args.bootstrap_draws,
        )
    if args.command == "evaluate-diversity":
        return run_diversity_analysis(
            protocol_path=args.config,
            output_dir=args.output_dir,
            methods=args.methods,
        )
    if args.command == "benchmark":
        return run_fair_timing(
            protocol_path=args.config,
            output_dir=args.output_dir,
            method=args.method,
        )
    if args.command == "summarize-seeds":
        return build_20k_multiseed_summary(
            evaluation_root=args.evaluation_root,
            training_root=args.training_root,
            output_dir=args.output_dir,
            seeds=args.seeds,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_draws=args.bootstrap_draws,
        )
    if args.command == "real-data-application":
        return run_real_data_application(
            args.config,
            stage=args.stage,
            resume=args.resume,
            accept_pilot=args.accept_pilot,
        )
    raise RuntimeError(f"Unhandled command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(dispatch(args), indent=2, ensure_ascii=False))
    return 0
