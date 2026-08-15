"""Evaluate direct full-parent inference for formal training checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .comprehensive_evaluation import (
    PRIMARY_METRIC,
    SUMMARY_METRICS,
    _batch_metrics,
    _batch_structure_tensor,
    _load_generator,
    bootstrap_mean_ci,
)
from .data import ShardedPairedFieldDataset
from .formal_training import sha256_file
from .metrics import axial_angular_error
from .models import configure_generator_inference


COMPARABLE_METRICS = (
    PRIMARY_METRIC,
    "generated_orientation_mae_reference_weighted_deg",
    "reference_orientation_mae_own_weighted_deg",
    "amplitude_std_ratio",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _stable_seed(root_seed: int, *labels: str) -> int:
    payload = "|".join((str(root_seed), *labels)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _groups(rows: Sequence[dict[str, Any]]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    result = [("all", "all", list(rows))]
    for scenario in ("fold", "fold_fault"):
        result.append(
            (
                "scenario",
                scenario,
                [row for row in rows if row["scenario"] == scenario],
            )
        )
    return result


def _summarize_rows(
    rows: Sequence[dict[str, Any]],
    *,
    scale: str,
    support: str,
    metrics: Iterable[str],
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for group_type, group_name, group_rows in _groups(rows):
        if not group_rows:
            continue
        scenario = group_name if group_type == "scenario" else "mixed"
        for metric in metrics:
            statistics = bootstrap_mean_ci(
                (float(row[metric]) for row in group_rows),
                seed=_stable_seed(
                    bootstrap_seed,
                    scale,
                    support,
                    group_type,
                    group_name,
                    metric,
                ),
                draws=bootstrap_draws,
            )
            summaries.append(
                {
                    "training_scale": scale,
                    "support": support,
                    "group_type": group_type,
                    "group": group_name,
                    "scenario": scenario,
                    "metric": metric,
                    **statistics,
                }
            )
    return summaries


def _select_parent_ids(
    rows_by_parent: dict[str, list[int]],
    rows: Sequence[dict[str, str]],
    maximum_parents: int | None,
) -> list[str]:
    by_scenario: dict[str, list[str]] = defaultdict(list)
    for parent_id in sorted(rows_by_parent):
        by_scenario[rows[rows_by_parent[parent_id][0]]["scenario"]].append(parent_id)
    if maximum_parents is None:
        return sorted(rows_by_parent)
    if maximum_parents < 2:
        raise ValueError("maximum_parents must be at least 2")
    fold_count = maximum_parents // 2
    fault_count = maximum_parents - fold_count
    selected = (
        by_scenario["fold"][:fold_count]
        + by_scenario["fold_fault"][:fault_count]
    )
    if len(selected) != maximum_parents:
        raise ValueError("Not enough parents for the requested balanced subset")
    return sorted(selected)


def _reconstruct_id_parents(
    dataset_root: Path,
    *,
    maximum_parents: int | None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    dataset_config = json.loads(
        (dataset_root / "config.json").read_text(encoding="utf-8")
    )
    height = int(dataset_config["parent_height"])
    width = int(dataset_config["parent_width"])
    patch_size = int(dataset_config["patch_size"])
    dataset = ShardedPairedFieldDataset(dataset_root, splits="id_test")
    rows_by_parent: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(dataset.rows):
        rows_by_parent[row["parent_id"]].append(index)
    selected_ids = _select_parent_ids(
        rows_by_parent,
        dataset.rows,
        maximum_parents,
    )
    angles = np.empty((len(selected_ids), height, width), dtype=np.float32)
    references = np.empty_like(angles)
    metadata: list[dict[str, Any]] = []
    maximum_angle_overlap_difference = 0.0
    maximum_reference_overlap_difference = 0.0
    positions: list[tuple[int, int]] | None = None
    try:
        for parent_offset, parent_id in enumerate(selected_ids):
            indices = rows_by_parent[parent_id]
            if len(indices) != 50:
                raise ValueError(f"{parent_id} has {len(indices)} windows, expected 50")
            angle = np.zeros((height, width), dtype=np.float32)
            reference = np.zeros_like(angle)
            coverage = np.zeros((height, width), dtype=np.uint16)
            parent_positions: list[tuple[int, int]] = []
            for index in indices:
                row = dataset.rows[index]
                crop_row = int(row["crop_row"])
                crop_column = int(row["crop_column"])
                parent_positions.append((crop_row, crop_column))
                angle_patch_t, reference_patch_t = dataset[index]
                angle_patch = angle_patch_t.numpy()[0]
                reference_patch = reference_patch_t.numpy()[0]
                row_slice = slice(crop_row, crop_row + patch_size)
                column_slice = slice(crop_column, crop_column + patch_size)
                overlap = coverage[row_slice, column_slice] > 0
                if np.any(overlap):
                    maximum_angle_overlap_difference = max(
                        maximum_angle_overlap_difference,
                        float(
                            np.max(
                                np.abs(
                                    angle[row_slice, column_slice][overlap]
                                    - angle_patch[overlap]
                                )
                            )
                        ),
                    )
                    maximum_reference_overlap_difference = max(
                        maximum_reference_overlap_difference,
                        float(
                            np.max(
                                np.abs(
                                    reference[row_slice, column_slice][overlap]
                                    - reference_patch[overlap]
                                )
                            )
                        ),
                    )
                angle[row_slice, column_slice] = angle_patch
                reference[row_slice, column_slice] = reference_patch
                coverage[row_slice, column_slice] += 1
            if np.any(coverage == 0):
                raise ValueError(f"Window coverage is incomplete for {parent_id}")
            ordered_positions = sorted(parent_positions)
            if positions is None:
                positions = ordered_positions
            elif positions != ordered_positions:
                raise ValueError("Parent window geometries are inconsistent")
            angles[parent_offset] = angle
            references[parent_offset] = reference
            first = dataset.rows[indices[0]]
            metadata.append(
                {
                    "parent_id": parent_id,
                    "angle_map_id": first["angle_map_id"],
                    "split": first["split"],
                    "scenario": first["scenario"],
                    "ood_condition": first["ood_condition"],
                    "ood_parameter": first["ood_parameter"],
                    "ood_side": first["ood_side"],
                }
            )
            if (parent_offset + 1) % 20 == 0 or parent_offset + 1 == len(selected_ids):
                print(
                    json.dumps(
                        {
                            "event": "parent_reconstruction_progress",
                            "completed": parent_offset + 1,
                            "total": len(selected_ids),
                        }
                    ),
                    flush=True,
                )
    finally:
        dataset.close()
    if positions is None:
        raise RuntimeError("No parent windows were reconstructed")
    reconstruction = {
        "parent_count": len(selected_ids),
        "height": height,
        "width": width,
        "patch_size": patch_size,
        "stride": int(dataset_config["stride"]),
        "windows_per_parent": len(positions),
        "positions": [list(position) for position in positions],
        "coverage_minimum": 1,
        "maximum_angle_overlap_difference": maximum_angle_overlap_difference,
        "maximum_reference_overlap_difference": (
            maximum_reference_overlap_difference
        ),
    }
    return angles, references, metadata, reconstruction


def _crop_windows(
    fields: np.ndarray,
    positions: Sequence[tuple[int, int]],
    patch_size: int,
) -> np.ndarray:
    batch = fields.shape[0]
    result = np.empty(
        (batch * len(positions), patch_size, patch_size),
        dtype=np.float32,
    )
    output_index = 0
    for batch_index in range(batch):
        for row, column in positions:
            result[output_index] = fields[
                batch_index,
                row : row + patch_size,
                column : column + patch_size,
            ]
            output_index += 1
    return result


def _comparable_window_metrics(
    angles: np.ndarray,
    references: np.ndarray,
    generated: np.ndarray,
) -> dict[str, np.ndarray]:
    generated_orientation, generated_coherence = _batch_structure_tensor(generated)
    reference_orientation, reference_coherence = _batch_structure_tensor(references)
    generated_error = axial_angular_error(angles, generated_orientation)
    reference_error = axial_angular_error(angles, reference_orientation)
    radians_to_degrees = 180.0 / math.pi

    generated_mask = generated_coherence >= 0.1
    reference_mask = reference_coherence >= 0.1

    def weighted(
        errors: np.ndarray,
        weights: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        numerator = np.sum(errors * weights * mask, axis=(1, 2))
        denominator = np.sum(weights * mask, axis=(1, 2))
        return numerator / np.maximum(denominator, 1e-12) * radians_to_degrees

    return {
        PRIMARY_METRIC: weighted(
            generated_error,
            generated_coherence,
            generated_mask,
        ),
        "generated_orientation_mae_reference_weighted_deg": weighted(
            generated_error,
            reference_coherence,
            reference_mask,
        ),
        "reference_orientation_mae_own_weighted_deg": weighted(
            reference_error,
            reference_coherence,
            reference_mask,
        ),
        "amplitude_std_ratio": generated.std(axis=(1, 2))
        / np.maximum(references.std(axis=(1, 2)), 1e-12),
    }


def _fixed_example_indices(metadata: Sequence[dict[str, Any]]) -> list[int]:
    result: list[int] = []
    for scenario in ("fold", "fold_fault"):
        result.extend(
            [
                index
                for index, row in enumerate(metadata)
                if row["scenario"] == scenario
            ][:3]
        )
    return result


def _shape_smoke(
    generator: torch.nn.Module,
    *,
    scale: str,
    angle: np.ndarray,
    device: torch.device,
) -> list[dict[str, Any]]:
    configure_generator_inference(generator, stochastic=False)
    base = torch.from_numpy(angle[None, None]).to(device)
    sizes = ((121, 121), tuple(angle.shape), (257, 389))
    records: list[dict[str, Any]] = []
    for height, width in sizes:
        input_tensor = F.interpolate(
            base,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = generator(input_tensor)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        records.append(
            {
                "training_scale": scale,
                "input_height": height,
                "input_width": width,
                "output_height": int(output.shape[-2]),
                "output_width": int(output.shape[-1]),
                "same_shape": tuple(output.shape[-2:]) == (height, width),
                "finite": bool(torch.isfinite(output).all().item()),
                "seconds": elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated(device)
                / 1024**2,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(device)
                / 1024**2,
            }
        )
        del input_tensor, output
    return records


def _deterministic_equivalence(
    generator: torch.nn.Module,
    *,
    scale: str,
    angles: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    positions: Sequence[tuple[int, int]],
    patch_size: int,
    device: torch.device,
    example_indices: Sequence[int],
    receptive_field_radius: int,
) -> list[dict[str, Any]]:
    configure_generator_inference(generator, stochastic=False)
    records: list[dict[str, Any]] = []
    for index in example_indices:
        full_input = torch.from_numpy(angles[index][None, None]).to(device)
        with torch.inference_mode():
            full_output = generator(full_input).float().cpu().numpy()[0, 0]
        patches = _crop_windows(
            angles[index : index + 1],
            positions,
            patch_size,
        )
        patch_outputs: list[np.ndarray] = []
        for start in range(0, len(patches), 16):
            inputs = torch.from_numpy(patches[start : start + 16, None]).to(device)
            with torch.inference_mode():
                outputs = generator(inputs).float().cpu().numpy()[:, 0]
            patch_outputs.extend(outputs)
        interior_values: list[np.ndarray] = []
        all_values: list[np.ndarray] = []
        radius = receptive_field_radius
        for patch_output, (row, column) in zip(
            patch_outputs,
            positions,
            strict=True,
        ):
            expected = full_output[
                row : row + patch_size,
                column : column + patch_size,
            ]
            difference = np.abs(patch_output - expected)
            all_values.append(difference.ravel())
            interior_values.append(
                difference[radius:-radius, radius:-radius].ravel()
            )
        all_difference = np.concatenate(all_values)
        interior_difference = np.concatenate(interior_values)
        records.append(
            {
                "training_scale": scale,
                "parent_id": metadata[index]["parent_id"],
                "scenario": metadata[index]["scenario"],
                "receptive_field_radius_pixels": receptive_field_radius,
                "interior_mean_abs_difference": float(interior_difference.mean()),
                "interior_max_abs_difference": float(interior_difference.max()),
                "all_pixel_mean_abs_difference": float(all_difference.mean()),
                "all_pixel_max_abs_difference": float(all_difference.max()),
            }
        )
        del full_input
    return records


def _evaluate_checkpoint(
    *,
    scale: str,
    checkpoint_path: Path,
    config: dict[str, Any],
    angles: np.ndarray,
    references: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    positions: Sequence[tuple[int, int]],
    patch_size: int,
    device: torch.device,
    batch_size: int,
    inference_seed: int,
    example_indices: Sequence[int],
) -> dict[str, Any]:
    generator, checkpoint = _load_generator(config, checkpoint_path, device)
    if int(checkpoint["epoch"]) != 100:
        raise ValueError(f"{scale} checkpoint is not epoch 100")
    shape_rows = _shape_smoke(
        generator,
        scale=scale,
        angle=angles[0],
        device=device,
    )
    equivalence_rows = _deterministic_equivalence(
        generator,
        scale=scale,
        angles=angles,
        metadata=metadata,
        positions=positions,
        patch_size=patch_size,
        device=device,
        example_indices=example_indices,
        receptive_field_radius=18,
    )

    configure_generator_inference(generator, stochastic=True)
    torch.manual_seed(inference_seed)
    torch.cuda.manual_seed_all(inference_seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    full_rows: list[dict[str, Any]] = []
    rewindowed_rows: list[dict[str, Any]] = []
    example_outputs: dict[int, np.ndarray] = {}
    inference_seconds = 0.0
    for start in range(0, len(metadata), batch_size):
        stop = min(start + batch_size, len(metadata))
        inputs = torch.from_numpy(angles[start:stop, None]).to(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            generated_t = generator(inputs).float().cpu()
        torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started
        generated = generated_t.numpy()[:, 0]
        metrics = _batch_metrics(
            angles[start:stop],
            references[start:stop],
            generated,
        )
        for offset, metric_values in enumerate(metrics):
            index = start + offset
            full_rows.append(
                {
                    "training_scale": scale,
                    **metadata[index],
                    "height": int(angles.shape[1]),
                    "width": int(angles.shape[2]),
                    "inference_seed": inference_seed,
                    **metric_values,
                }
            )
            if index in example_indices:
                example_outputs[index] = generated[offset].copy()

        angle_windows = _crop_windows(
            angles[start:stop],
            positions,
            patch_size,
        )
        reference_windows = _crop_windows(
            references[start:stop],
            positions,
            patch_size,
        )
        generated_windows = _crop_windows(
            generated,
            positions,
            patch_size,
        )
        window_metrics = _comparable_window_metrics(
            angle_windows,
            reference_windows,
            generated_windows,
        )
        windows_per_parent = len(positions)
        for offset in range(stop - start):
            index = start + offset
            window_slice = slice(
                offset * windows_per_parent,
                (offset + 1) * windows_per_parent,
            )
            rewindowed_rows.append(
                {
                    "training_scale": scale,
                    **metadata[index],
                    "window_count": windows_per_parent,
                    **{
                        metric: float(values[window_slice].mean())
                        for metric, values in window_metrics.items()
                    },
                }
            )
        completed = stop
        if completed % 20 == 0 or completed == len(metadata):
            print(
                json.dumps(
                    {
                        "event": "full_parent_evaluation_progress",
                        "training_scale": scale,
                        "completed": completed,
                        "total": len(metadata),
                    }
                ),
                flush=True,
            )
        del inputs, generated_t
    timing = {
        "training_scale": scale,
        "parent_count": len(metadata),
        "height": int(angles.shape[1]),
        "width": int(angles.shape[2]),
        "batch_size": batch_size,
        "inference_seconds": inference_seconds,
        "parents_per_second": len(metadata) / inference_seconds,
        "megapixels_per_second": (
            len(metadata) * angles.shape[1] * angles.shape[2] / inference_seconds / 1e6
        ),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
    }
    del generator, checkpoint
    torch.cuda.empty_cache()
    return {
        "full_rows": full_rows,
        "rewindowed_rows": rewindowed_rows,
        "shape_rows": shape_rows,
        "equivalence_rows": equivalence_rows,
        "timing": timing,
        "example_outputs": example_outputs,
    }


def _load_existing_patch_rows(
    evaluation_root: Path,
    scales: Sequence[str],
    training_seed: int,
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for scale in scales:
        path = (
            evaluation_root
            / f"{scale}_seed{training_seed}_v1"
            / "metrics"
            / "id_test_parents.csv"
        )
        rows: list[dict[str, Any]] = []
        for source in _read_csv(path):
            row: dict[str, Any] = dict(source)
            for metric in COMPARABLE_METRICS:
                row[metric] = float(source[metric])
            rows.append(row)
        result[scale] = rows
    return result


def _support_comparison_rows(
    direct_rows: dict[str, list[dict[str, Any]]],
    patch_rows: dict[str, list[dict[str, Any]]],
    *,
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    for scale in direct_rows:
        direct_parent_ids = {row["parent_id"] for row in direct_rows[scale]}
        selected_patch_rows = [
            row for row in patch_rows[scale] if row["parent_id"] in direct_parent_ids
        ]
        for support, rows in (
            ("direct_parent_rewindowed", direct_rows[scale]),
            ("native_121_window", selected_patch_rows),
        ):
            summaries.extend(
                _summarize_rows(
                    rows,
                    scale=scale,
                    support=support,
                    metrics=COMPARABLE_METRICS,
                    bootstrap_seed=bootstrap_seed,
                    bootstrap_draws=bootstrap_draws,
                )
            )
        direct_by_parent = {row["parent_id"]: row for row in direct_rows[scale]}
        patch_by_parent = {
            row["parent_id"]: row
            for row in patch_rows[scale]
            if row["parent_id"] in direct_by_parent
        }
        if direct_by_parent.keys() != patch_by_parent.keys():
            raise ValueError(f"{scale} direct and patch parent sets differ")
        delta_rows: list[dict[str, Any]] = []
        for parent_id in sorted(direct_by_parent):
            direct = direct_by_parent[parent_id]
            patch = patch_by_parent[parent_id]
            delta_rows.append(
                {
                    "parent_id": parent_id,
                    "scenario": direct["scenario"],
                    **{
                        metric: float(direct[metric]) - float(patch[metric])
                        for metric in COMPARABLE_METRICS
                    },
                }
            )
        for group_type, group_name, group_rows in _groups(delta_rows):
            if not group_rows:
                continue
            for metric in COMPARABLE_METRICS:
                statistics = bootstrap_mean_ci(
                    (float(row[metric]) for row in group_rows),
                    seed=_stable_seed(
                        bootstrap_seed,
                        "support_delta",
                        scale,
                        group_type,
                        group_name,
                        metric,
                    ),
                    draws=bootstrap_draws,
                )
                paired.append(
                    {
                        "training_scale": scale,
                        "comparison": "direct_parent_rewindowed_minus_native_121_window",
                        "group_type": group_type,
                        "group": group_name,
                        "metric": metric,
                        **statistics,
                    }
                )
    return summaries, paired


def _paired_scale_differences(
    rows_by_scale: dict[str, list[dict[str, Any]]],
    *,
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> list[dict[str, Any]]:
    scale_pairs = (("10k", "5k"), ("20k", "5k"), ("20k", "10k"))
    result: list[dict[str, Any]] = []
    for left_scale, right_scale in scale_pairs:
        if left_scale not in rows_by_scale or right_scale not in rows_by_scale:
            continue
        left_rows = {row["parent_id"]: row for row in rows_by_scale[left_scale]}
        right_rows = {row["parent_id"]: row for row in rows_by_scale[right_scale]}
        if left_rows.keys() != right_rows.keys():
            raise ValueError(f"Parent sets differ for {left_scale} and {right_scale}")
        differences: list[dict[str, Any]] = []
        for parent_id in sorted(left_rows):
            left = left_rows[parent_id]
            right = right_rows[parent_id]
            differences.append(
                {
                    "parent_id": parent_id,
                    "scenario": left["scenario"],
                    **{
                        metric: float(left[metric]) - float(right[metric])
                        for metric in SUMMARY_METRICS
                    },
                }
            )
        for group_type, group_name, group_rows in _groups(differences):
            if not group_rows:
                continue
            for metric in SUMMARY_METRICS:
                statistics = bootstrap_mean_ci(
                    (float(row[metric]) for row in group_rows),
                    seed=_stable_seed(
                        bootstrap_seed,
                        "scale_delta",
                        left_scale,
                        right_scale,
                        group_type,
                        group_name,
                        metric,
                    ),
                    draws=bootstrap_draws,
                )
                result.append(
                    {
                        "left_scale": left_scale,
                        "right_scale": right_scale,
                        "comparison": f"{left_scale}_minus_{right_scale}",
                        "group_type": group_type,
                        "group": group_name,
                        "metric": metric,
                        **statistics,
                    }
                )
    return result


def _summary_lookup(
    rows: Sequence[dict[str, Any]],
    *,
    scale: str,
    support: str,
    group: str,
    metric: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["training_scale"] == scale
        and row["support"] == support
        and row["group"] == group
        and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one summary row for {scale}/{support}/{group}/{metric}"
        )
    return matches[0]


def _plot_performance(
    path_stem: Path,
    *,
    full_summary: Sequence[dict[str, Any]],
    support_summary: Sequence[dict[str, Any]],
    scales: Sequence[str],
    training_seed: int,
) -> list[Path]:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    scenario_colors = {
        "all": "#2F4858",
        "fold": "#4C78A8",
        "fold_fault": "#C65D57",
    }
    x = np.arange(len(scales))
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 6.3), constrained_layout=True)

    def errorbar_summary(
        axis: Any,
        *,
        support: str,
        group: str,
        metric: str,
        color: str,
        label: str,
        marker: str = "o",
        offset: float = 0.0,
    ) -> None:
        values = [
            _summary_lookup(
                full_summary if support == "full_parent" else support_summary,
                scale=scale,
                support=support,
                group=group,
                metric=metric,
            )
            for scale in scales
        ]
        means = np.asarray([float(row["mean"]) for row in values])
        lows = np.asarray([float(row["ci95_low"]) for row in values])
        highs = np.asarray([float(row["ci95_high"]) for row in values])
        axis.errorbar(
            x + offset,
            means,
            yerr=np.vstack((means - lows, highs - means)),
            color=color,
            marker=marker,
            markersize=4,
            linewidth=1.3,
            capsize=2.5,
            label=label,
        )

    axis = axes[0, 0]
    errorbar_summary(
        axis,
        support="full_parent",
        group="all",
        metric=PRIMARY_METRIC,
        color=scenario_colors["all"],
        label="All parents",
    )
    axis.set_title("a  Direct full-parent orientation")
    axis.set_ylabel("Orientation MAE (degrees) ↓")
    all_count = int(
        _summary_lookup(
            full_summary,
            scale=scales[0],
            support="full_parent",
            group="all",
            metric=PRIMARY_METRIC,
        )["n"]
    )
    axis.text(
        0.02,
        0.96,
        f"n = {all_count} parents",
        transform=axis.transAxes,
        va="top",
    )

    axis = axes[0, 1]
    for group, label in (("fold", "Fold"), ("fold_fault", "Fold + fault")):
        errorbar_summary(
            axis,
            support="full_parent",
            group=group,
            metric=PRIMARY_METRIC,
            color=scenario_colors[group],
            label=label,
        )
    axis.set_title("b  Geological-scenario robustness")
    axis.set_ylabel("Orientation MAE (degrees) ↓")
    axis.legend(loc="best")
    scenario_count = int(
        _summary_lookup(
            full_summary,
            scale=scales[0],
            support="full_parent",
            group="fold",
            metric=PRIMARY_METRIC,
        )["n"]
    )
    axis.text(
        0.02,
        0.04,
        f"n = {scenario_count} per scenario",
        transform=axis.transAxes,
        va="bottom",
    )

    axis = axes[0, 2]
    errorbar_summary(
        axis,
        support="native_121_window",
        group="all",
        metric=PRIMARY_METRIC,
        color="#7A7A7A",
        label="Native 121×121 windows",
        marker="s",
        offset=-0.04,
    )
    errorbar_summary(
        axis,
        support="direct_parent_rewindowed",
        group="all",
        metric=PRIMARY_METRIC,
        color="#7A5195",
        label="201×301 direct, rewindowed",
        marker="o",
        offset=0.04,
    )
    axis.set_title("c  Matched-support size effect")
    axis.set_ylabel("Orientation MAE (degrees) ↓")
    axis.legend(loc="best", fontsize=6)
    axis.text(
        0.02,
        0.04,
        f"n = {all_count} paired parents",
        transform=axis.transAxes,
        va="bottom",
    )

    axis = axes[1, 0]
    errorbar_summary(
        axis,
        support="full_parent",
        group="all",
        metric="amplitude_std_ratio",
        color="#7A5195",
        label="Generated / reference",
    )
    axis.axhline(1.0, color="#9CA3AF", linewidth=0.9, linestyle="--")
    axis.set_title("d  Full-parent amplitude")
    axis.set_ylabel("Standard-deviation ratio")

    axis = axes[1, 1]
    errorbar_summary(
        axis,
        support="full_parent",
        group="all",
        metric="power_spectrum_total_variation",
        color="#4C78A8",
        label="Power-spectrum TV",
    )
    axis.set_title("e  Spectral fidelity")
    axis.set_ylabel("Total variation ↓")

    axis = axes[1, 2]
    errorbar_summary(
        axis,
        support="full_parent",
        group="all",
        metric="semivariogram_log_rmse",
        color="#5B8E7D",
        label="Semivariogram",
    )
    axis.set_title("f  Spatial covariance fidelity")
    axis.set_ylabel("Log-RMSE ↓")

    for axis in axes.ravel():
        axis.set_xticks(x, scales)
        axis.set_xlabel("Training windows")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    top_limits = [axis.get_ylim() for axis in axes[0]]
    common_top_limit = (
        min(limit[0] for limit in top_limits),
        max(limit[1] for limit in top_limits),
    )
    for axis in axes[0]:
        axis.set_ylim(common_top_limit)
    fig.suptitle(
        f"Direct 201×301 parent-model inference with seed-{training_seed} checkpoints",
        fontsize=10,
    )
    outputs = [
        path_stem.with_suffix(".png"),
        path_stem.with_suffix(".pdf"),
        path_stem.with_suffix(".svg"),
    ]
    fig.savefig(outputs[0], dpi=300, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], bbox_inches="tight")
    plt.close(fig)
    return outputs


def _plot_examples(
    path_stem: Path,
    *,
    angles: np.ndarray,
    references: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    scales: Sequence[str],
    example_indices: Sequence[int],
    outputs_by_scale: dict[str, dict[int, np.ndarray]],
    training_seed: int,
) -> list[Path]:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
        }
    )
    field_values = [references[list(example_indices)]]
    for scale in scales:
        field_values.append(
            np.stack([outputs_by_scale[scale][index] for index in example_indices])
        )
    robust_limit = float(
        np.quantile(np.abs(np.concatenate([value.ravel() for value in field_values])), 0.995)
    )
    columns = 2 + len(scales)
    fig, axes = plt.subplots(
        len(example_indices),
        columns,
        figsize=(10.0, 10.5),
        constrained_layout=True,
        squeeze=False,
    )
    field_image = None
    angle_image = None
    for row_index, parent_index in enumerate(example_indices):
        angle_image = axes[row_index, 0].imshow(
            angles[parent_index],
            cmap="twilight_shifted",
            vmin=-math.pi / 2,
            vmax=math.pi / 2,
            aspect="auto",
        )
        field_image = axes[row_index, 1].imshow(
            references[parent_index],
            cmap="RdBu_r",
            vmin=-robust_limit,
            vmax=robust_limit,
            aspect="auto",
        )
        for column_offset, scale in enumerate(scales, start=2):
            axes[row_index, column_offset].imshow(
                outputs_by_scale[scale][parent_index],
                cmap="RdBu_r",
                vmin=-robust_limit,
                vmax=robust_limit,
                aspect="auto",
            )
        label = "Fold" if metadata[parent_index]["scenario"] == "fold" else "Fold + fault"
        axes[row_index, 0].set_ylabel(
            f"{label}\n{metadata[parent_index]['parent_id'].split('__')[-1]}",
            fontsize=6,
        )
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    titles = ["Angle map", "FFT-MA reference", *[f"{scale} direct" for scale in scales]]
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=8)
    if angle_image is not None:
        angle_bar = fig.colorbar(
            angle_image,
            ax=axes[:, 0],
            orientation="horizontal",
            fraction=0.025,
            pad=0.02,
        )
        angle_bar.set_label("Axial angle (radians)")
    if field_image is not None:
        field_bar = fig.colorbar(
            field_image,
            ax=axes[:, 1:],
            orientation="horizontal",
            fraction=0.025,
            pad=0.02,
        )
        field_bar.set_label("Standardized field amplitude")
    fig.suptitle(
        f"Fixed ID examples generated directly at 201×301 (seed {training_seed})",
        fontsize=10,
    )
    outputs = [
        path_stem.with_suffix(".png"),
        path_stem.with_suffix(".pdf"),
        path_stem.with_suffix(".svg"),
    ]
    fig.savefig(outputs[0], dpi=300, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], bbox_inches="tight")
    plt.close(fig)
    return outputs


def run_parent_scale_evaluation(
    *,
    config_path: str | Path,
    checkpoint_root: str | Path,
    evaluation_root: str | Path,
    output_dir: str | Path,
    scales: Sequence[str] = ("5k", "10k", "20k"),
    training_seed: int = 42,
    batch_size: int = 4,
    inference_seed: int = 420100,
    bootstrap_seed: int = 42,
    bootstrap_draws: int = 2000,
    maximum_parents: int | None = None,
) -> dict[str, Any]:
    config_file = Path(config_path).expanduser().resolve()
    checkpoint_directory = Path(checkpoint_root).expanduser().resolve()
    prior_evaluation_directory = Path(evaluation_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metrics_dir = output / "metrics"
    figures_dir = output / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    dataset_root = (
        config_file.parent / config["dataset"]["path_relative_to_config"]
    ).resolve()
    dataset_summary = json.loads(
        (dataset_root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    if dataset_summary["manifest_sha256"] != config["dataset"]["manifest_sha256"]:
        raise ValueError("Dataset manifest hash differs from the training config")
    if not torch.cuda.is_available():
        raise RuntimeError("Parent-scale evaluation requires CUDA")
    device = torch.device(config["runtime"]["device"])

    angles, references, metadata, reconstruction = _reconstruct_id_parents(
        dataset_root,
        maximum_parents=maximum_parents,
    )
    positions = [tuple(value) for value in reconstruction["positions"]]
    patch_size = int(reconstruction["patch_size"])
    example_indices = _fixed_example_indices(metadata)
    if len(example_indices) < 2:
        raise ValueError("Need fixed examples from both geological scenarios")

    full_rows_by_scale: dict[str, list[dict[str, Any]]] = {}
    rewindowed_rows_by_scale: dict[str, list[dict[str, Any]]] = {}
    outputs_by_scale: dict[str, dict[int, np.ndarray]] = {}
    shape_rows: list[dict[str, Any]] = []
    equivalence_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    checkpoint_records: list[dict[str, Any]] = []
    for scale in scales:
        checkpoint = (
            checkpoint_directory
            / scale
            / f"seed_{training_seed}"
            / "checkpoints"
            / "checkpoint_epoch_0100.pt"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        checkpoint_records.append(
            {
                "training_scale": scale,
                "training_seed": training_seed,
                "checkpoint": str(checkpoint),
                "sha256": sha256_file(checkpoint),
            }
        )
        result = _evaluate_checkpoint(
            scale=scale,
            checkpoint_path=checkpoint,
            config=config,
            angles=angles,
            references=references,
            metadata=metadata,
            positions=positions,
            patch_size=patch_size,
            device=device,
            batch_size=batch_size,
            inference_seed=inference_seed,
            example_indices=example_indices,
        )
        full_rows_by_scale[scale] = result["full_rows"]
        rewindowed_rows_by_scale[scale] = result["rewindowed_rows"]
        outputs_by_scale[scale] = result["example_outputs"]
        shape_rows.extend(result["shape_rows"])
        equivalence_rows.extend(result["equivalence_rows"])
        timing_rows.append(result["timing"])

    full_rows = [row for scale in scales for row in full_rows_by_scale[scale]]
    rewindowed_rows = [
        row for scale in scales for row in rewindowed_rows_by_scale[scale]
    ]
    full_summary: list[dict[str, Any]] = []
    for scale in scales:
        full_summary.extend(
            _summarize_rows(
                full_rows_by_scale[scale],
                scale=scale,
                support="full_parent",
                metrics=SUMMARY_METRICS,
                bootstrap_seed=bootstrap_seed,
                bootstrap_draws=bootstrap_draws,
            )
        )
    prior_patch_rows = _load_existing_patch_rows(
        prior_evaluation_directory,
        scales,
        training_seed,
    )
    support_summary, support_differences = _support_comparison_rows(
        rewindowed_rows_by_scale,
        prior_patch_rows,
        bootstrap_seed=bootstrap_seed,
        bootstrap_draws=bootstrap_draws,
    )
    scale_differences = _paired_scale_differences(
        full_rows_by_scale,
        bootstrap_seed=bootstrap_seed,
        bootstrap_draws=bootstrap_draws,
    )

    csv_artifacts = {
        "full_parent_records": metrics_dir / "full_parent_records.csv",
        "full_parent_summary": metrics_dir / "full_parent_summary.csv",
        "rewindowed_parent_records": metrics_dir / "rewindowed_parent_records.csv",
        "matched_support_summary": metrics_dir / "matched_support_summary.csv",
        "matched_support_paired_differences": metrics_dir
        / "matched_support_paired_differences.csv",
        "paired_scale_differences": metrics_dir / "paired_scale_differences.csv",
        "shape_smoke": metrics_dir / "shape_smoke.csv",
        "deterministic_equivalence": metrics_dir / "deterministic_equivalence.csv",
        "inference_timing": metrics_dir / "inference_timing.csv",
    }
    _write_csv(csv_artifacts["full_parent_records"], full_rows)
    _write_csv(csv_artifacts["full_parent_summary"], full_summary)
    _write_csv(csv_artifacts["rewindowed_parent_records"], rewindowed_rows)
    _write_csv(csv_artifacts["matched_support_summary"], support_summary)
    _write_csv(
        csv_artifacts["matched_support_paired_differences"], support_differences
    )
    if scale_differences:
        _write_csv(csv_artifacts["paired_scale_differences"], scale_differences)
    else:
        del csv_artifacts["paired_scale_differences"]
    _write_csv(csv_artifacts["shape_smoke"], shape_rows)
    _write_csv(csv_artifacts["deterministic_equivalence"], equivalence_rows)
    _write_csv(csv_artifacts["inference_timing"], timing_rows)

    performance_figures = _plot_performance(
        figures_dir / "parent_scale_performance",
        full_summary=full_summary,
        support_summary=support_summary,
        scales=scales,
        training_seed=training_seed,
    )
    example_figures = _plot_examples(
        figures_dir / "parent_scale_examples",
        angles=angles,
        references=references,
        metadata=metadata,
        scales=scales,
        example_indices=example_indices,
        outputs_by_scale=outputs_by_scale,
        training_seed=training_seed,
    )
    example_metadata = {
        "selection_rule": "First three lexicographic parent IDs per scenario, fixed before inspecting outputs.",
        "parents": [metadata[index] for index in example_indices],
        "inference_seed": inference_seed,
        "post_hoc_selection": False,
    }
    _atomic_json(output / "examples.json", example_metadata)
    np.savez_compressed(
        output / "examples.npz",
        angles=angles[list(example_indices)],
        references=references[list(example_indices)],
        **{
            f"generated_{scale}": np.stack(
                [outputs_by_scale[scale][index] for index in example_indices]
            )
            for scale in scales
        },
    )

    structural_pass = (
        all(bool(row["same_shape"]) and bool(row["finite"]) for row in shape_rows)
        and max(float(row["interior_max_abs_difference"]) for row in equivalence_rows)
        <= 1e-4
        and all(bool(row["finite"]) for row in full_rows)
        and reconstruction["maximum_angle_overlap_difference"] == 0.0
        and reconstruction["maximum_reference_overlap_difference"] == 0.0
    )
    artifacts = {
        **{name: str(path) for name, path in csv_artifacts.items()},
        "examples_json": str(output / "examples.json"),
        "examples_npz": str(output / "examples.npz"),
        "performance_png": str(performance_figures[0]),
        "performance_pdf": str(performance_figures[1]),
        "performance_svg": str(performance_figures[2]),
        "examples_png": str(example_figures[0]),
        "examples_pdf": str(example_figures[1]),
        "examples_svg": str(example_figures[2]),
    }
    artifact_hashes = {
        name: sha256_file(path)
        for name, path in artifacts.items()
    }
    primary_results = {
        scale: {
            "full_parent": _summary_lookup(
                full_summary,
                scale=scale,
                support="full_parent",
                group="all",
                metric=PRIMARY_METRIC,
            ),
            "direct_parent_rewindowed": _summary_lookup(
                support_summary,
                scale=scale,
                support="direct_parent_rewindowed",
                group="all",
                metric=PRIMARY_METRIC,
            ),
            "native_121_window": _summary_lookup(
                support_summary,
                scale=scale,
                support="native_121_window",
                group="all",
                metric=PRIMARY_METRIC,
            ),
        }
        for scale in scales
    }
    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "status": "pass" if structural_pass else "fail",
        "scope": "direct_full_parent_spatial_scale_generalization",
        "training_seed": training_seed,
        "core_conclusion_tested": (
            f"Whether the unchanged fully convolutional seed-{training_seed} "
            "generators can "
            "produce finite same-size 201x301 ID parent models, and how their "
            "parent-level performance varies across 5k, 10k, and 20k training."
        ),
        "interpretation_limit": (
            "Quantitative performance is validated at 201x301 only. The arbitrary "
            "257x389 smoke test verifies tensor compatibility and finite output, "
            "not geological fidelity at that unpaired size."
        ),
        "stochastic_inference": (
            "Batch normalization uses frozen evaluation statistics and Dropout2d "
            "remains active, matching the formal checkpoint evaluation. The same "
            "root inference seed is reset for each training scale."
        ),
        "dataset": str(dataset_root),
        "dataset_manifest_sha256": dataset_summary["manifest_sha256"],
        "config": str(config_file),
        "config_sha256": sha256_file(config_file),
        "checkpoints": checkpoint_records,
        "scales": list(scales),
        "reconstruction": reconstruction,
        "parent_sampling": {
            "split": "id_test",
            "parent_count": len(metadata),
            "scenario_counts": {
                scenario: sum(row["scenario"] == scenario for row in metadata)
                for scenario in ("fold", "fold_fault")
            },
            "independent_unit": "parent_id",
            "overlapping_windows_counted_as_independent": False,
        },
        "statistics": {
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_draws": bootstrap_draws,
            "confidence_interval": "two-sided percentile 95% parent bootstrap",
            "primary_metric": PRIMARY_METRIC,
        },
        "primary_results": primary_results,
        "timing": timing_rows,
        "structural_checks": {
            "all_shape_smoke_pass": all(
                bool(row["same_shape"]) and bool(row["finite"]) for row in shape_rows
            ),
            "deterministic_interior_tolerance": 1e-4,
            "deterministic_interior_max_abs_difference": max(
                float(row["interior_max_abs_difference"])
                for row in equivalence_rows
            ),
            "all_full_parent_metrics_finite": all(
                bool(row["finite"]) for row in full_rows
            ),
        },
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_total_memory": torch.cuda.get_device_properties(
                device
            ).total_memory,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "python": platform.python_version(),
        },
        "figure_contract": {
            "archetype": "quantitative grid plus fixed image plate",
            "backend": "Python/matplotlib",
            "target": "reproducible parent-scale analysis",
            "image_integrity": (
                "All field panels share one symmetric robust color range; angle "
                "maps use the frozen axial range [-pi/2, pi/2]. No post-hoc "
                "example selection or local image adjustment was used."
            ),
        },
        "artifacts": artifacts,
        "artifact_sha256": artifact_hashes,
    }
    _atomic_json(output / "evaluation_summary.json", summary)
    return summary
