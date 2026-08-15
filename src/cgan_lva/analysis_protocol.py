"""Shared identity and deterministic-sampling helpers for post-training analyses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import ShardedPairedFieldDataset


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of a local file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: Any) -> Path:
    """Write JSON atomically without permitting non-finite numeric values."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def derived_seed(root_seed: int, *labels: object) -> int:
    """Derive a stable unsigned 32-bit seed from a root seed and labels."""

    payload = "|".join([str(root_seed), *(str(label) for label in labels)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def load_analysis_protocol(config_path: str | Path) -> dict[str, Any]:
    """Load the analysis protocol and verify every frozen input identity."""

    config_file = Path(config_path).expanduser().resolve()
    protocol = json.loads(config_file.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_ANALYSIS_PROTOCOL":
        raise ValueError("Analysis protocol is not frozen for execution")

    main_entry = protocol["main_training_config"]
    main_path = (config_file.parent / main_entry["path_relative_to_config"]).resolve()
    if sha256_file(main_path) != str(main_entry["sha256"]).lower():
        raise ValueError("Frozen main training config hash mismatch")

    dataset_entry = protocol["dataset"]
    dataset_root = (config_file.parent / dataset_entry["path_relative_to_config"]).resolve()
    manifest_path = dataset_root / "manifest.csv"
    if sha256_file(manifest_path) != str(dataset_entry["manifest_sha256"]).lower():
        raise ValueError("Frozen dataset manifest hash mismatch")
    dataset_summary = json.loads(
        (dataset_root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    if dataset_summary["config_hash"] != dataset_entry["config_hash"]:
        raise ValueError("Frozen dataset config hash mismatch")

    checkpoint_paths: dict[int, Path] = {}
    for raw_seed, entry in protocol["selected_model"]["checkpoints"].items():
        seed = int(raw_seed)
        path = (config_file.parent / entry["path_relative_to_config"]).resolve()
        if sha256_file(path) != str(entry["sha256"]).lower():
            raise ValueError(f"Frozen checkpoint hash mismatch for seed {seed}")
        checkpoint_paths[seed] = path

    protocol["_resolved"] = {
        "config_path": config_file,
        "main_training_config": main_path,
        "dataset_root": dataset_root,
        "checkpoint_paths": checkpoint_paths,
    }
    return protocol


def select_fixed_windows(
    dataset_root: str | Path,
    *,
    split: str,
    parents_per_scenario: int,
    window_id: int,
    seed: int,
    scenarios: Sequence[str] = ("fold", "fold_fault"),
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Select one fixed window from stratified, deterministic parent samples."""

    if parents_per_scenario < 1:
        raise ValueError("parents_per_scenario must be positive")
    dataset = ShardedPairedFieldDataset(dataset_root, splits=split)
    try:
        candidates: dict[str, list[tuple[str, int]]] = {
            scenario: [] for scenario in scenarios
        }
        for index, row in enumerate(dataset.rows):
            scenario = row["scenario"]
            if scenario in candidates and int(row["window_id"]) == window_id:
                candidates[scenario].append((row["parent_id"], index))

        selected: list[tuple[str, int]] = []
        for scenario_index, scenario in enumerate(scenarios):
            rows = sorted(candidates[scenario])
            if len(rows) < parents_per_scenario:
                raise ValueError(
                    f"Not enough {scenario} parents for fixed selection: {len(rows)}"
                )
            rng = np.random.default_rng(derived_seed(seed, "selection", scenario_index))
            positions = np.sort(
                rng.choice(len(rows), size=parents_per_scenario, replace=False)
            )
            selected.extend(rows[int(position)] for position in positions)

        selected.sort(key=lambda item: item[0])
        angles: list[torch.Tensor] = []
        metadata: list[dict[str, Any]] = []
        for parent_id, index in selected:
            angle, _ = dataset[index]
            row = dataset.rows[index]
            angles.append(angle)
            metadata.append(
                {
                    "dataset_index": index,
                    "sample_id": row["sample_id"],
                    "parent_id": parent_id,
                    "angle_map_id": row["angle_map_id"],
                    "scenario": row["scenario"],
                    "window_id": int(row["window_id"]),
                    "crop_row": int(row["crop_row"]),
                    "crop_column": int(row["crop_column"]),
                    "geometry_seed": int(row["geometry_seed"]),
                    "shard": row["shard"],
                    "shard_index": int(row["shard_index"]),
                }
            )
        return torch.stack(angles), metadata
    finally:
        dataset.close()


def expand_realization_inputs(
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
    realizations_per_parent: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Repeat fixed parent windows in parent-major realization order."""

    if angles.ndim != 4 or angles.shape[1] != 1:
        raise ValueError("angles must have shape [parents, 1, height, width]")
    if len(metadata) != angles.shape[0] or realizations_per_parent < 1:
        raise ValueError("Invalid realization expansion inputs")
    expanded = angles.repeat_interleave(realizations_per_parent, dim=0)
    expanded_metadata: list[dict[str, Any]] = []
    for row in metadata:
        for realization in range(realizations_per_parent):
            expanded_metadata.append({**row, "realization": realization})
    return expanded, expanded_metadata
