"""Reproducible amplitude, diversity, and orientation QC for cGAN checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import ShardedPairedFieldDataset
from .formal_training import _atomic_json, _build_models, _utc_now, sha256_file
from .metrics import off_diagonal_mean, pairwise_distance_matrix, weighted_orientation_mae
from .models import configure_generator_inference


def _balanced_parent_indices(
    dataset: ShardedPairedFieldDataset,
    count: int,
    *,
    preferred_window_id: int = 24,
) -> list[int]:
    scenarios = ("fold", "fold_fault")
    if count % len(scenarios):
        raise ValueError("parent_count must be divisible by the scenario count")
    per_scenario = count // len(scenarios)
    selected_by_scenario: dict[str, list[int]] = {
        scenario: [] for scenario in scenarios
    }
    seen: dict[str, set[str]] = {scenario: set() for scenario in scenarios}
    for index, row in enumerate(dataset.rows):
        scenario = row.get("scenario", "")
        if scenario not in selected_by_scenario:
            continue
        if len(selected_by_scenario[scenario]) >= per_scenario:
            continue
        if int(row.get("window_id", -1)) != preferred_window_id:
            continue
        parent_id = row.get("parent_id", str(index))
        if parent_id in seen[scenario]:
            continue
        seen[scenario].add(parent_id)
        selected_by_scenario[scenario].append(index)
        if all(len(values) == per_scenario for values in selected_by_scenario.values()):
            break
    selected = [
        index
        for scenario in scenarios
        for index in selected_by_scenario[scenario]
    ]
    if len(selected) != count:
        counts = {key: len(value) for key, value in selected_by_scenario.items()}
        raise ValueError(f"Requested {count} balanced parents; found {counts}")
    return selected


def _evaluate_gate(
    summary: dict[str, Any],
    checkpoint: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, Any]:
    thresholds = gate["thresholds"]
    recent_count = int(thresholds["recent_loss_epochs"])
    history = list(checkpoint.get("history", []))
    recent = history[-recent_count:]
    recent_discriminator_loss = (
        float(np.mean([row["discriminator_loss"] for row in recent]))
        if recent
        else float("nan")
    )
    checks = {
        "finite": bool(summary["finite"]),
        "amplitude_ratio_mean_min": (
            summary["amplitude_std_ratio_mean"]
            >= float(thresholds["amplitude_ratio_mean_min"])
        ),
        "amplitude_ratio_mean_max": (
            summary["amplitude_std_ratio_mean"]
            <= float(thresholds["amplitude_ratio_mean_max"])
        ),
        "amplitude_ratio_parent_max": (
            summary["amplitude_std_ratio_max"]
            <= float(thresholds["amplitude_ratio_parent_max"])
        ),
        "diversity_ratio_mean_min": (
            summary["diversity_ratio_mean"]
            >= float(thresholds["diversity_ratio_mean_min"])
        ),
        "diversity_ratio_mean_max": (
            summary["diversity_ratio_mean"]
            <= float(thresholds["diversity_ratio_mean_max"])
        ),
        "orientation_mae_degrees_max": (
            summary["orientation_mae_degrees_mean"]
            <= float(thresholds["orientation_mae_degrees_max"])
        ),
        "recent_discriminator_loss_min": (
            recent_discriminator_loss
            >= float(thresholds["recent_discriminator_loss_min"])
        ),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "recent_discriminator_loss_mean": recent_discriminator_loss,
        "recent_loss_epochs_available": len(recent),
        "thresholds": thresholds,
    }


def run_checkpoint_qc(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_json: str | Path,
    parent_count: int = 16,
    samples_per_parent: int = 8,
    seed: int = 4242,
    diversity_reference_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run checkpoint QC without advancing the caller's Torch RNG streams."""

    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        return _run_checkpoint_qc(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            output_json=output_json,
            parent_count=parent_count,
            samples_per_parent=samples_per_parent,
            seed=seed,
            diversity_reference_dir=diversity_reference_dir,
        )
    finally:
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)


def _run_checkpoint_qc(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_json: str | Path,
    parent_count: int = 16,
    samples_per_parent: int = 8,
    seed: int = 4242,
    diversity_reference_dir: str | Path | None = None,
) -> dict[str, Any]:
    if parent_count < 1 or samples_per_parent < 2:
        raise ValueError("parent_count must be positive and samples_per_parent >= 2")
    config_file = Path(config_path).expanduser().resolve()
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    gate_config = config.get("checkpoint_gate", {})
    if diversity_reference_dir is None and gate_config.get("enabled"):
        diversity_reference_dir = (
            config_file.parent / gate_config["reference_path_relative_to_config"]
        ).resolve()
    dataset_root = (
        config_file.parent / config["dataset"]["path_relative_to_config"]
    ).resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint QC requires CUDA")
    device = torch.device(config["runtime"]["device"])
    generator, discriminator = _build_models(config["main_model"], device)
    del discriminator
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    state = checkpoint.get("generator", checkpoint)
    state = {name.replace("module.", ""): value for name, value in state.items()}
    generator.load_state_dict(state, strict=True)
    configure_generator_inference(generator, stochastic=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dataset: ShardedPairedFieldDataset | None = None
    conditions: list[tuple[dict[str, Any], torch.Tensor, np.ndarray]] = []
    reference_root: Path | None = None
    if diversity_reference_dir is not None:
        reference_root = Path(diversity_reference_dir).expanduser().resolve()
        summary_path = reference_root / "summary.json"
        reference_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if gate_config.get("enabled"):
            expected_summary_hash = gate_config["reference_summary_sha256"]
            if sha256_file(summary_path) != expected_summary_hash:
                raise ValueError("Validation-diversity summary hash mismatch")
        artifact_paths: dict[str, Path] = {}
        for artifact_name in ("angles", "reference_fields", "manifest"):
            artifact = reference_summary["artifacts"][artifact_name]
            artifact_path = (reference_root / artifact["path"]).resolve()
            if artifact_path.parent != reference_root:
                raise ValueError("Validation-diversity artifact leaves its root")
            if sha256_file(artifact_path) != artifact["sha256"]:
                raise ValueError(
                    f"Validation-diversity {artifact_name} hash mismatch"
                )
            artifact_paths[artifact_name] = artifact_path
        angles = np.load(artifact_paths["angles"], allow_pickle=False)
        reference_fields = np.load(
            artifact_paths["reference_fields"], allow_pickle=False
        )
        if (
            list(angles.shape)
            != reference_summary["artifacts"]["angles"]["shape"]
        ):
            raise ValueError("Validation-diversity angle shape mismatch")
        if (
            list(reference_fields.shape)
            != reference_summary["artifacts"]["reference_fields"]["shape"]
        ):
            raise ValueError("Validation-diversity field shape mismatch")
        if angles.shape[0] != parent_count:
            raise ValueError("Diversity reference parent count mismatch")
        if reference_fields.shape[:2] != (parent_count, samples_per_parent):
            raise ValueError("Diversity reference realization count mismatch")
        with artifact_paths["manifest"].open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            manifest = list(csv.DictReader(handle))
        if len(manifest) != int(
            reference_summary["artifacts"]["manifest"]["rows"]
        ):
            raise ValueError("Validation-diversity manifest row-count mismatch")
        metadata: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for row in manifest:
            parent_id = row["angle_map_id"]
            if parent_id not in seen_ids:
                seen_ids.add(parent_id)
                metadata.append(row)
        if len(metadata) != parent_count:
            raise ValueError("Diversity reference manifest parent count mismatch")
        conditions = [
            (
                {
                    "dataset_index": None,
                    "parent_id": metadata[index]["angle_map_id"],
                    "scenario": metadata[index]["scenario"],
                },
                torch.from_numpy(angles[index][None].copy()),
                reference_fields[index],
            )
            for index in range(parent_count)
        ]
    else:
        dataset = ShardedPairedFieldDataset(dataset_root, splits="validation")
        for index in _balanced_parent_indices(dataset, parent_count):
            angle, reference = dataset[index]
            conditions.append(
                (
                    {
                        "dataset_index": index,
                        "parent_id": dataset.rows[index].get("parent_id"),
                        "scenario": dataset.rows[index].get("scenario"),
                    },
                    angle,
                    reference.numpy(),
                )
            )
    records: list[dict[str, Any]] = []
    try:
        for metadata, angle, references in conditions:
            repeated = angle.unsqueeze(0).repeat(samples_per_parent, 1, 1, 1)
            with torch.no_grad():
                generated = generator(repeated.to(device)).float().cpu().numpy()[:, 0]
            angle_np = angle.numpy()[0]
            references_np = np.asarray(references).reshape(
                -1, angle_np.shape[0], angle_np.shape[1]
            )
            spatial_standard_deviations = generated.std(axis=(1, 2))
            reference_standard_deviations = references_np.std(axis=(1, 2))
            orientation_errors = [
                weighted_orientation_mae(angle_np, image) for image in generated
            ]
            reference_orientation_errors = [
                weighted_orientation_mae(angle_np, image)
                for image in references_np
            ]
            generated_pairwise_rmse = off_diagonal_mean(
                pairwise_distance_matrix(generated, metric="rmse")
            )
            reference_pairwise_rmse = (
                off_diagonal_mean(
                    pairwise_distance_matrix(references_np, metric="rmse")
                )
                if references_np.shape[0] >= 2
                else float("nan")
            )
            records.append(
                {
                    **metadata,
                    "finite": bool(np.isfinite(generated).all()),
                    "generated_mean": float(generated.mean()),
                    "generated_spatial_std_mean": float(
                        spatial_standard_deviations.mean()
                    ),
                    "reference_spatial_std": float(
                        reference_standard_deviations.mean()
                    ),
                    "amplitude_std_ratio": float(
                        spatial_standard_deviations.mean()
                        / max(float(reference_standard_deviations.mean()), 1e-12)
                    ),
                    "generated_min": float(generated.min()),
                    "generated_max": float(generated.max()),
                    "mc_pixel_std_mean": float(generated.std(axis=0).mean()),
                    "pairwise_rmse": generated_pairwise_rmse,
                    "reference_pairwise_rmse": reference_pairwise_rmse,
                    "diversity_ratio": float(
                        generated_pairwise_rmse / reference_pairwise_rmse
                    )
                    if np.isfinite(reference_pairwise_rmse)
                    else float("nan"),
                    "orientation_mae_degrees": float(
                        np.degrees(np.nanmean(orientation_errors))
                    ),
                    "reference_orientation_mae_degrees": float(
                        np.degrees(np.nanmean(reference_orientation_errors))
                    ),
                }
            )
    finally:
        if dataset is not None:
            dataset.close()

    ratios = np.asarray([row["amplitude_std_ratio"] for row in records])
    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "config": str(config_file),
        "config_sha256": sha256_file(config_file),
        "checkpoint": str(checkpoint_file),
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "selection": {
            "split": "validation",
            "one_window_per_distinct_parent": True,
            "balanced_scenarios": {"fold": parent_count // 2, "fold_fault": parent_count // 2},
            "preferred_window_id": 24,
            "parent_count": parent_count,
            "samples_per_parent": samples_per_parent,
            "seed": seed,
            "batch_normalization": "eval_running_statistics",
            "dropout": "enabled",
            "diversity_reference_dir": (
                str(reference_root) if reference_root is not None else None
            ),
        },
        "summary": {
            "finite": bool(all(row["finite"] for row in records)),
            "generated_spatial_std_mean": float(
                np.mean([row["generated_spatial_std_mean"] for row in records])
            ),
            "reference_spatial_std_mean": float(
                np.mean([row["reference_spatial_std"] for row in records])
            ),
            "amplitude_std_ratio_mean": float(ratios.mean()),
            "amplitude_std_ratio_max": float(ratios.max()),
            "pairwise_rmse_mean": float(
                np.mean([row["pairwise_rmse"] for row in records])
            ),
            "reference_pairwise_rmse_mean": float(
                np.nanmean([row["reference_pairwise_rmse"] for row in records])
            ),
            "diversity_ratio_mean": float(
                np.nanmean([row["diversity_ratio"] for row in records])
            ),
            "mc_pixel_std_mean": float(
                np.mean([row["mc_pixel_std_mean"] for row in records])
            ),
            "orientation_mae_degrees_mean": float(
                np.mean([row["orientation_mae_degrees"] for row in records])
            ),
            "reference_orientation_mae_degrees_mean": float(
                np.mean(
                    [row["reference_orientation_mae_degrees"] for row in records]
                )
            ),
        },
        "records": records,
    }
    if gate_config.get("enabled"):
        if reference_root is None:
            raise ValueError("The checkpoint gate requires a diversity reference")
        result["gate"] = _evaluate_gate(result["summary"], checkpoint, gate_config)
    _atomic_json(Path(output_json).expanduser().resolve(), result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--parent-count", type=int, default=16)
    parser.add_argument("--samples-per-parent", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--diversity-reference-dir", type=Path)
    args = parser.parse_args(argv)
    result = run_checkpoint_qc(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_json=args.output_json,
        parent_count=args.parent_count,
        samples_per_parent=args.samples_per_parent,
        seed=args.seed,
        diversity_reference_dir=args.diversity_reference_dir,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
