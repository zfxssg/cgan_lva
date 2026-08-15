"""Build the fixed multi-realization validation subset used for checkpoint QC."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import ShardedPairedFieldDataset
from .formal_training import sha256_file
from .metrics import off_diagonal_mean, pairwise_distance_matrix, weighted_orientation_mae
from .revision_dataset import (
    RevisionDatasetConfig,
    _derive_seed,
    _parent_and_window_rows,
    _write_json,
    _write_npy,
    frozen_partitions,
)
from .simulations import LocalFFTMA


def build_validation_diversity_subset(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    parents_per_scenario: int = 8,
    realizations_per_parent: int = 8,
    window_id: int = 24,
) -> dict[str, Any]:
    if parents_per_scenario < 1 or realizations_per_parent < 2:
        raise ValueError("Need at least one parent and two realizations")
    source = Path(dataset_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Validation-diversity output is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)

    source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    source_summary = json.loads(
        (source / "dataset_summary.json").read_text(encoding="utf-8")
    )
    config = RevisionDatasetConfig.for_profile(
        "formal", row_block=int(source_config["row_block"])
    )
    if config.config_hash != source_summary["config_hash"]:
        raise ValueError("Reconstructed formal dataset config hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("Validation-diversity generation requires CUDA")
    device = torch.device("cuda")
    simulator = LocalFFTMA(
        range_major=config.range_major,
        range_minor=config.range_minor,
        exponent_parameter=config.exponent_parameter,
        window_radius=config.window_radius,
        row_block=config.row_block,
    ).to(device)
    partitions = frozen_partitions(config)
    selected_partitions = [
        (index, partition)
        for index, partition in enumerate(partitions)
        if partition.split == "validation"
        and partition.scenario in {"fold", "fold_fault"}
    ]
    if len(selected_partitions) != 2:
        raise RuntimeError("Expected fold and fold_fault validation partitions")

    generated_at = datetime.now(timezone.utc).isoformat()
    parent_count = parents_per_scenario * 2
    angles = np.empty((parent_count, config.patch_size, config.patch_size), dtype=np.float32)
    fields = np.empty(
        (
            parent_count,
            realizations_per_parent,
            config.patch_size,
            config.patch_size,
        ),
        dtype=np.float32,
    )
    records: list[dict[str, Any]] = []
    source_dataset = ShardedPairedFieldDataset(source, splits="validation")
    source_by_parent_window = {
        (row["parent_id"], int(row["window_id"])): index
        for index, row in enumerate(source_dataset.rows)
    }
    parent_offset = 0
    try:
        for partition_index, partition in selected_partitions:
            for parent_index in range(parents_per_scenario):
                parent_id = (
                    f"validation__{partition.scenario}__id__p{parent_index:04d}"
                )
                source_index = source_by_parent_window[(parent_id, window_id)]
                source_angle, _ = source_dataset[source_index]
                for realization in range(realizations_per_parent):
                    simulation_seed = _derive_seed(
                        config.root_seed,
                        404,
                        partition_index,
                        parent_index,
                        realization,
                    )
                    samples, _, _, _, _, _, _ = _parent_and_window_rows(
                        config=config,
                        partition=partition,
                        partition_index=partition_index,
                        parent_index=parent_index,
                        shard_relative="validation_diversity",
                        shard_offset=0,
                        generated_at=generated_at,
                        simulator=simulator,
                        device=device,
                        simulation_seed_override=simulation_seed,
                    )
                    generated_angle = samples[window_id, 0]
                    if not np.array_equal(generated_angle, source_angle.numpy()[0]):
                        raise RuntimeError(f"Angle reproduction mismatch: {parent_id}")
                    angles[parent_offset] = generated_angle
                    fields[parent_offset, realization] = samples[window_id, 1]
                    records.append(
                        {
                            "angle_map_id": parent_id,
                            "scenario": partition.scenario,
                            "parent_index": parent_index,
                            "window_id": window_id,
                            "realization": realization,
                            "simulation_seed": simulation_seed,
                        }
                    )
                parent_offset += 1
    finally:
        source_dataset.close()

    if not np.isfinite(angles).all() or not np.isfinite(fields).all():
        raise FloatingPointError("Validation-diversity subset contains NaN/Inf")
    angle_path = target / "angles.npy"
    field_path = target / "reference_fields.npy"
    manifest_path = target / "manifest.csv"
    _write_npy(angle_path, angles)
    _write_npy(field_path, fields)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    pairwise_values = []
    orientation_values = []
    for parent in range(parent_count):
        pairwise_values.append(
            off_diagonal_mean(
                pairwise_distance_matrix(fields[parent], metric="rmse")
            )
        )
        orientation_values.append(
            float(
                np.degrees(
                    np.mean(
                        [
                            weighted_orientation_mae(angles[parent], field)
                            for field in fields[parent]
                        ]
                    )
                )
            )
        )
    subset_config = {
        "schema_version": 1,
        "source_dataset": str(source),
        "source_dataset_config_hash": config.config_hash,
        "source_manifest_sha256": sha256_file(source / "manifest.csv"),
        "selection": {
            "split": "validation",
            "scenarios": {"fold": parents_per_scenario, "fold_fault": parents_per_scenario},
            "parent_indices_per_scenario": list(range(parents_per_scenario)),
            "window_id": window_id,
            "realizations_per_parent": realizations_per_parent,
            "seed_namespace": [config.root_seed, 404, "partition", "parent", "realization"],
        },
        "generated_at_utc": generated_at,
    }
    _write_json(target / "config.json", subset_config)
    summary = {
        **subset_config,
        "status": "pass",
        "parent_count": parent_count,
        "realization_count": int(parent_count * realizations_per_parent),
        "reference_pairwise_rmse_mean": float(np.mean(pairwise_values)),
        "reference_pairwise_rmse_by_parent": pairwise_values,
        "reference_orientation_mae_degrees_mean": float(
            np.mean(orientation_values)
        ),
        "reference_orientation_mae_degrees_by_parent": orientation_values,
        "artifacts": {
            "angles": {
                "path": angle_path.name,
                "sha256": sha256_file(angle_path),
                "shape": list(angles.shape),
            },
            "reference_fields": {
                "path": field_path.name,
                "sha256": sha256_file(field_path),
                "shape": list(fields.shape),
            },
            "manifest": {
                "path": manifest_path.name,
                "sha256": sha256_file(manifest_path),
                "rows": len(records),
            },
        },
    }
    _write_json(target / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parents-per-scenario", type=int, default=8)
    parser.add_argument("--realizations-per-parent", type=int, default=8)
    parser.add_argument("--window-id", type=int, default=24)
    args = parser.parse_args(argv)
    result = build_validation_diversity_subset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        parents_per_scenario=args.parents_per_scenario,
        realizations_per_parent=args.realizations_per_parent,
        window_id=args.window_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
