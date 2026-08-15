"""Comprehensive parent-grouped evaluation for a frozen formal checkpoint."""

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

from .data import ShardedPairedFieldDataset
from .formal_training import (
    _build_models,
    _checkpoint_enforcement,
    sha256_file,
)
from .metrics import axial_angular_error, wrap_axial
from .models import configure_generator_inference


PRIMARY_METRIC = "generated_orientation_mae_own_weighted_deg"
SUMMARY_METRICS = (
    PRIMARY_METRIC,
    "generated_orientation_mae_reference_weighted_deg",
    "generated_orientation_mae_unweighted_deg",
    "reference_orientation_mae_own_weighted_deg",
    "orientation_mae_delta_vs_reference_deg",
    "orientation_mae_reference_weighted_delta_deg",
    "orientation_mae_low_reference_coherence_deg",
    "orientation_mae_mid_reference_coherence_deg",
    "orientation_mae_high_reference_coherence_deg",
    "amplitude_std_ratio",
    "field_mean_abs_error",
    "field_std_abs_error",
    "field_skew_abs_error",
    "field_excess_kurtosis_abs_error",
    "pixel_rmse",
    "amplitude_energy_distance",
    "power_spectrum_total_variation",
    "power_spectrum_log_rmse",
    "directional_roughness_log_ratio_abs_error",
    "semivariogram_log_rmse",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _batch_structure_tensor(
    fields: np.ndarray,
    *,
    gradient_sigma: float = 1.0,
    tensor_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized equivalent of the frozen structure-tensor implementation."""

    try:
        from scipy.ndimage import gaussian_filter
    except ImportError as exc:
        raise RuntimeError("Comprehensive evaluation requires scipy") from exc

    images = np.asarray(fields, dtype=np.float64)
    if images.ndim != 3:
        raise ValueError("fields must have shape [batch, height, width]")
    smooth_sigma = (0.0, gradient_sigma, gradient_sigma)
    tensor_smooth_sigma = (0.0, tensor_sigma, tensor_sigma)
    smoothed = gaussian_filter(images, smooth_sigma)
    gradient_y, gradient_x = np.gradient(smoothed, axis=(1, 2))
    j_xx = gaussian_filter(gradient_x * gradient_x, tensor_smooth_sigma)
    j_yy = gaussian_filter(gradient_y * gradient_y, tensor_smooth_sigma)
    j_xy = gaussian_filter(gradient_x * gradient_y, tensor_smooth_sigma)
    normal = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy)
    elevation_tangent = wrap_axial(normal + np.pi / 2)
    tangent = wrap_axial(-elevation_tangent)
    discriminant = np.sqrt((j_xx - j_yy) ** 2 + 4.0 * j_xy**2)
    coherence = discriminant / (j_xx + j_yy + 1e-12)
    return tangent.astype(np.float32), coherence.astype(np.float32)


def _safe_weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> float:
    selected_weights = np.asarray(weights)[mask]
    if not selected_weights.size or float(selected_weights.sum()) <= 0.0:
        return float("nan")
    return float(np.average(np.asarray(values)[mask], weights=selected_weights))


def _standardized_moments(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = fields.mean(axis=(1, 2), keepdims=True)
    centered = fields - means
    standard_deviations = fields.std(axis=(1, 2))
    denominator = np.maximum(standard_deviations, 1e-12)
    skewness = (centered**3).mean(axis=(1, 2)) / denominator**3
    excess_kurtosis = (centered**4).mean(axis=(1, 2)) / denominator**4 - 3.0
    return skewness, excess_kurtosis


def _radial_bin_map(height: int, width: int, bins: int = 32) -> np.ndarray:
    frequency_y = np.fft.fftfreq(height)[:, None]
    frequency_x = np.fft.rfftfreq(width)[None, :]
    radius = np.sqrt(frequency_y**2 + frequency_x**2)
    scaled = radius / max(float(radius.max()), 1e-12)
    return np.minimum((scaled * bins).astype(np.int32), bins - 1)


def _radial_power_profiles(
    fields: np.ndarray,
    bin_map: np.ndarray,
    bins: int = 32,
) -> np.ndarray:
    centered = fields - fields.mean(axis=(1, 2), keepdims=True)
    power = np.abs(np.fft.rfft2(centered, axes=(1, 2))) ** 2
    flat_bins = bin_map.ravel()
    profiles = np.empty((fields.shape[0], bins), dtype=np.float64)
    for index in range(fields.shape[0]):
        profile = np.bincount(
            flat_bins,
            weights=power[index].ravel(),
            minlength=bins,
        ).astype(np.float64)
        profiles[index] = profile / max(float(profile.sum()), 1e-12)
    return profiles


def _semivariogram_vector(fields: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    values: list[np.ndarray] = []
    for lag in lags:
        horizontal = 0.5 * np.mean(
            (fields[:, :, lag:] - fields[:, :, :-lag]) ** 2,
            axis=(1, 2),
        )
        vertical = 0.5 * np.mean(
            (fields[:, lag:, :] - fields[:, :-lag, :]) ** 2,
            axis=(1, 2),
        )
        diagonal_down = 0.5 * np.mean(
            (fields[:, lag:, lag:] - fields[:, :-lag, :-lag]) ** 2,
            axis=(1, 2),
        )
        diagonal_up = 0.5 * np.mean(
            (fields[:, lag:, :-lag] - fields[:, :-lag, lag:]) ** 2,
            axis=(1, 2),
        )
        values.extend((horizontal, vertical, diagonal_down, diagonal_up))
    return np.stack(values, axis=1)


def _directional_roughness_ratio(
    fields: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    gradient_y, gradient_x = np.gradient(fields, axis=(1, 2))
    cosine = np.cos(angles)
    sine = np.sin(angles)
    along_layer = gradient_x * cosine - gradient_y * sine
    across_layer = gradient_x * sine + gradient_y * cosine
    along_energy = np.mean(along_layer**2, axis=(1, 2))
    across_energy = np.mean(across_layer**2, axis=(1, 2))
    return along_energy / np.maximum(across_energy, 1e-12)


def _batch_metrics(
    angles: np.ndarray,
    references: np.ndarray,
    generated: np.ndarray,
) -> list[dict[str, float | bool]]:
    """Compute orientation, distribution, spectrum, and covariance diagnostics."""

    try:
        from scipy.stats import energy_distance
    except ImportError as exc:
        raise RuntimeError("Comprehensive evaluation requires scipy") from exc

    generated_orientation, generated_coherence = _batch_structure_tensor(generated)
    reference_orientation, reference_coherence = _batch_structure_tensor(references)
    generated_errors = axial_angular_error(angles, generated_orientation)
    reference_errors = axial_angular_error(angles, reference_orientation)

    generated_means = generated.mean(axis=(1, 2))
    reference_means = references.mean(axis=(1, 2))
    generated_stds = generated.std(axis=(1, 2))
    reference_stds = references.std(axis=(1, 2))
    generated_skew, generated_kurtosis = _standardized_moments(generated)
    reference_skew, reference_kurtosis = _standardized_moments(references)
    bin_map = _radial_bin_map(generated.shape[1], generated.shape[2])
    generated_power = _radial_power_profiles(generated, bin_map)
    reference_power = _radial_power_profiles(references, bin_map)
    generated_variograms = _semivariogram_vector(generated, (1, 4, 8))
    reference_variograms = _semivariogram_vector(references, (1, 4, 8))
    generated_roughness = _directional_roughness_ratio(generated, angles)
    reference_roughness = _directional_roughness_ratio(references, angles)

    records: list[dict[str, float | bool]] = []
    radians_to_degrees = 180.0 / math.pi
    for index in range(generated.shape[0]):
        generated_mask = generated_coherence[index] >= 0.1
        reference_mask = reference_coherence[index] >= 0.1
        lower, upper = np.quantile(reference_coherence[index], (1 / 3, 2 / 3))
        low_mask = reference_coherence[index] <= lower
        middle_mask = (reference_coherence[index] > lower) & (
            reference_coherence[index] <= upper
        )
        high_mask = reference_coherence[index] > upper
        amplitude_stride = 16
        generated_sample = generated[index].ravel()[::amplitude_stride]
        reference_sample = references[index].ravel()[::amplitude_stride]
        power_difference = generated_power[index] - reference_power[index]
        record: dict[str, float | bool] = {
            "finite": bool(
                np.isfinite(generated[index]).all()
                and np.isfinite(references[index]).all()
            ),
            "generated_orientation_mae_own_weighted_deg": (
                _safe_weighted_mean(
                    generated_errors[index],
                    generated_coherence[index],
                    generated_mask,
                )
                * radians_to_degrees
            ),
            "generated_orientation_mae_reference_weighted_deg": (
                _safe_weighted_mean(
                    generated_errors[index],
                    reference_coherence[index],
                    reference_mask,
                )
                * radians_to_degrees
            ),
            "generated_orientation_mae_unweighted_deg": float(
                np.mean(generated_errors[index]) * radians_to_degrees
            ),
            "generated_orientation_mae_coherent_unweighted_deg": float(
                np.mean(generated_errors[index][reference_mask])
                * radians_to_degrees
            ),
            "reference_orientation_mae_own_weighted_deg": (
                _safe_weighted_mean(
                    reference_errors[index],
                    reference_coherence[index],
                    reference_mask,
                )
                * radians_to_degrees
            ),
            "orientation_mae_low_reference_coherence_deg": float(
                np.mean(generated_errors[index][low_mask]) * radians_to_degrees
            ),
            "orientation_mae_mid_reference_coherence_deg": float(
                np.mean(generated_errors[index][middle_mask]) * radians_to_degrees
            ),
            "orientation_mae_high_reference_coherence_deg": float(
                np.mean(generated_errors[index][high_mask]) * radians_to_degrees
            ),
            "reference_coherence_mean": float(reference_coherence[index].mean()),
            "generated_coherence_mean": float(generated_coherence[index].mean()),
            "generated_field_mean": float(generated_means[index]),
            "reference_field_mean": float(reference_means[index]),
            "generated_field_std": float(generated_stds[index]),
            "reference_field_std": float(reference_stds[index]),
            "amplitude_std_ratio": float(
                generated_stds[index] / max(float(reference_stds[index]), 1e-12)
            ),
            "field_mean_abs_error": float(
                abs(generated_means[index] - reference_means[index])
            ),
            "field_std_abs_error": float(
                abs(generated_stds[index] - reference_stds[index])
            ),
            "field_skew_abs_error": float(
                abs(generated_skew[index] - reference_skew[index])
            ),
            "field_excess_kurtosis_abs_error": float(
                abs(generated_kurtosis[index] - reference_kurtosis[index])
            ),
            "pixel_rmse": float(
                np.sqrt(np.mean((generated[index] - references[index]) ** 2))
            ),
            "amplitude_energy_distance": float(
                energy_distance(generated_sample, reference_sample)
            ),
            "power_spectrum_total_variation": float(
                0.5 * np.sum(np.abs(power_difference))
            ),
            "power_spectrum_log_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            np.log10(generated_power[index] + 1e-12)
                            - np.log10(reference_power[index] + 1e-12)
                        )
                        ** 2
                    )
                )
            ),
            "directional_roughness_log_ratio_abs_error": float(
                abs(
                    np.log(max(float(generated_roughness[index]), 1e-12))
                    - np.log(max(float(reference_roughness[index]), 1e-12))
                )
            ),
            "semivariogram_log_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            np.log(generated_variograms[index] + 1e-12)
                            - np.log(reference_variograms[index] + 1e-12)
                        )
                        ** 2
                    )
                )
            ),
            "generated_abs_max": float(np.max(np.abs(generated[index]))),
        }
        record["orientation_mae_delta_vs_reference_deg"] = float(
            record["generated_orientation_mae_own_weighted_deg"]
            - record["reference_orientation_mae_own_weighted_deg"]
        )
        reference_weighted_reference_error = (
            _safe_weighted_mean(
                reference_errors[index],
                reference_coherence[index],
                reference_mask,
            )
            * radians_to_degrees
        )
        record["orientation_mae_reference_weighted_delta_deg"] = float(
            record["generated_orientation_mae_reference_weighted_deg"]
            - reference_weighted_reference_error
        )
        records.append(record)
    return records


def _numeric_keys(rows: Sequence[dict[str, Any]]) -> list[str]:
    excluded = {
        "sample_id",
        "parent_id",
        "angle_map_id",
        "split",
        "scenario",
        "ood_condition",
        "ood_parameter",
        "ood_side",
        "window_id",
        "finite",
    }
    return [
        key
        for key, value in rows[0].items()
        if key not in excluded and isinstance(value, (int, float, np.number))
    ]


def aggregate_parent_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["parent_id"])].append(row)
    numeric_keys = _numeric_keys(rows)
    result: list[dict[str, Any]] = []
    for parent_id in sorted(grouped):
        group = grouped[parent_id]
        first = group[0]
        parent: dict[str, Any] = {
            "parent_id": parent_id,
            "angle_map_id": first["angle_map_id"],
            "split": first["split"],
            "scenario": first["scenario"],
            "ood_condition": first["ood_condition"],
            "ood_parameter": first["ood_parameter"],
            "ood_side": first["ood_side"],
            "window_count": len(group),
            "finite": bool(all(bool(row["finite"]) for row in group)),
        }
        for key in numeric_keys:
            values = np.asarray([float(row[key]) for row in group], dtype=np.float64)
            parent[key] = float(np.nanmean(values))
        result.append(parent)
    return result


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    seed: int,
    draws: int = 2000,
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "standard_deviation": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(draws, array.size))
    bootstrap_means = array[indices].mean(axis=1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "standard_deviation": (
            float(array.std(ddof=1)) if array.size > 1 else 0.0
        ),
        "ci95_low": float(np.quantile(bootstrap_means, 0.025)),
        "ci95_high": float(np.quantile(bootstrap_means, 0.975)),
    }


def _derived_seed(root_seed: int, *labels: str) -> int:
    payload = "|".join((str(root_seed), *labels)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def summarize_parent_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    split: str,
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> list[dict[str, Any]]:
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    if split in {"validation", "id_test"}:
        groups.append(("all", "all", list(rows)))
        for scenario in ("fold", "fold_fault"):
            groups.append(
                (
                    "scenario",
                    scenario,
                    [row for row in rows if row["scenario"] == scenario],
                )
            )
    elif split == "parameter_ood":
        conditions = sorted(
            {
                (str(row["scenario"]), str(row["ood_condition"]))
                for row in rows
            }
        )
        for scenario, condition in conditions:
            groups.append(
                (
                    "condition",
                    f"{scenario}:{condition}",
                    [
                        row
                        for row in rows
                        if row["scenario"] == scenario
                        and row["ood_condition"] == condition
                    ],
                )
            )
    else:
        raise ValueError(f"Unsupported evaluation split: {split}")

    summaries: list[dict[str, Any]] = []
    for group_type, group_name, group_rows in groups:
        scenario = (
            str(group_rows[0]["scenario"])
            if group_rows and len({row["scenario"] for row in group_rows}) == 1
            else "mixed"
        )
        for metric in SUMMARY_METRICS:
            statistics = bootstrap_mean_ci(
                (float(row[metric]) for row in group_rows),
                seed=_derived_seed(
                    bootstrap_seed,
                    split,
                    group_type,
                    group_name,
                    metric,
                ),
                draws=bootstrap_draws,
            )
            summaries.append(
                {
                    "split": split,
                    "group_type": group_type,
                    "group": group_name,
                    "scenario": scenario,
                    "metric": metric,
                    **statistics,
                }
            )
    return summaries


def _load_generator(
    config: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    generator, discriminator = _build_models(config["main_model"], device)
    del discriminator
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("generator", checkpoint)
    state = {name.replace("module.", ""): value for name, value in state.items()}
    generator.load_state_dict(state, strict=True)
    configure_generator_inference(generator, stochastic=True)
    return generator, checkpoint


def _evaluate_split(
    *,
    dataset_root: Path,
    split: str,
    generator: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    inference_seed: int,
    output_dir: Path,
    bootstrap_seed: int,
    bootstrap_draws: int,
    collect_examples: bool,
) -> dict[str, Any]:
    dataset = ShardedPairedFieldDataset(dataset_root, splits=split)
    torch.manual_seed(inference_seed)
    torch.cuda.manual_seed_all(inference_seed)
    records: list[dict[str, Any]] = []
    example_payload: dict[str, list[Any]] = defaultdict(list)
    inference_seconds = 0.0
    metric_seconds = 0.0
    try:
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            batch = [dataset[index] for index in range(start, stop)]
            angles_t = torch.stack([item[0] for item in batch])
            references_t = torch.stack([item[1] for item in batch])
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                generated_t = generator(angles_t.to(device)).float().cpu()
            torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - started
            angles = angles_t.numpy()[:, 0]
            references = references_t.numpy()[:, 0]
            generated = generated_t.numpy()[:, 0]
            started = time.perf_counter()
            metrics = _batch_metrics(angles, references, generated)
            metric_seconds += time.perf_counter() - started
            for offset, metric_values in enumerate(metrics):
                index = start + offset
                source_row = dataset.rows[index]
                record: dict[str, Any] = {
                    "sample_id": source_row["sample_id"],
                    "parent_id": source_row["parent_id"],
                    "angle_map_id": source_row["angle_map_id"],
                    "split": source_row["split"],
                    "scenario": source_row["scenario"],
                    "ood_condition": source_row["ood_condition"],
                    "ood_parameter": source_row["ood_parameter"],
                    "ood_side": source_row["ood_side"],
                    "window_id": int(source_row["window_id"]),
                    **metric_values,
                }
                records.append(record)
                if (
                    collect_examples
                    and int(source_row["window_id"]) == 24
                    and sum(
                        1
                        for value in example_payload["scenario"]
                        if value == source_row["scenario"]
                    )
                    < 3
                ):
                    generated_orientation, _ = _batch_structure_tensor(
                        generated[offset : offset + 1]
                    )
                    example_payload["scenario"].append(source_row["scenario"])
                    example_payload["parent_id"].append(source_row["parent_id"])
                    example_payload["angles"].append(angles[offset])
                    example_payload["references"].append(references[offset])
                    example_payload["generated"].append(generated[offset])
                    example_payload["orientation_errors"].append(
                        axial_angular_error(
                            angles[offset], generated_orientation[0]
                        )
                        * 180.0
                        / math.pi
                    )
            completed = stop
            if completed % 5000 == 0 or completed == len(dataset):
                print(
                    json.dumps(
                        {
                            "event": "evaluation_progress",
                            "split": split,
                            "completed": completed,
                            "total": len(dataset),
                        }
                    ),
                    flush=True,
                )
    finally:
        dataset.close()

    parent_rows = aggregate_parent_rows(records)
    expected_windows = 50
    if any(int(row["window_count"]) != expected_windows for row in parent_rows):
        raise ValueError(f"{split} parent aggregation did not retain 50 windows")
    summaries = summarize_parent_metrics(
        parent_rows,
        split=split,
        bootstrap_seed=bootstrap_seed,
        bootstrap_draws=bootstrap_draws,
    )
    metrics_dir = output_dir / "metrics"
    _write_csv(metrics_dir / f"{split}_windows.csv", records)
    _write_csv(metrics_dir / f"{split}_parents.csv", parent_rows)
    _write_csv(metrics_dir / f"{split}_summary.csv", summaries)
    if collect_examples:
        arrays = {
            key: np.stack(value)
            for key, value in example_payload.items()
            if key not in {"scenario", "parent_id"}
        }
        np.savez_compressed(output_dir / "examples_id.npz", **arrays)
        _atomic_json(
            output_dir / "examples_id.json",
            {
                "scenario": example_payload["scenario"],
                "parent_id": example_payload["parent_id"],
                "window_id": 24,
            },
        )
    result = {
        "split": split,
        "status": "pass" if all(bool(row["finite"]) for row in records) else "fail",
        "window_count": len(records),
        "parent_count": len(parent_rows),
        "scenarios": {
            scenario: sum(1 for row in parent_rows if row["scenario"] == scenario)
            for scenario in sorted({str(row["scenario"]) for row in parent_rows})
        },
        "ood_condition_count": len(
            {
                (row["scenario"], row["ood_condition"])
                for row in parent_rows
                if row["ood_condition"]
            }
        ),
        "inference_seed": inference_seed,
        "inference_seconds": inference_seconds,
        "inference_samples_per_second": len(records) / inference_seconds,
        "metric_seconds": metric_seconds,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": bootstrap_draws,
        "primary_metric": PRIMARY_METRIC,
        "summary_rows": len(summaries),
        "artifacts": {
            "windows_csv": str(metrics_dir / f"{split}_windows.csv"),
            "parents_csv": str(metrics_dir / f"{split}_parents.csv"),
            "summary_csv": str(metrics_dir / f"{split}_summary.csv"),
        },
    }
    _atomic_json(metrics_dir / f"{split}_run_summary.json", result)
    return result


def _training_audit(
    *,
    run_dir: Path,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    latest = json.loads((run_dir / "latest.json").read_text(encoding="utf-8"))
    with (run_dir / "training_history.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        history = list(csv.DictReader(handle))
    if [int(row["epoch"]) for row in history] != list(range(1, 101)):
        raise ValueError("Training history is not a complete epoch 1-100 sequence")
    numeric_history_fields = [
        key for key in history[0] if key not in {"epoch", "global_step", "samples"}
    ]
    if not all(
        np.isfinite(float(row[key]))
        for row in history
        for key in numeric_history_fields
    ):
        raise ValueError("Training history contains NaN/Inf")
    checkpoint_hash = sha256_file(checkpoint_path)
    if latest["sha256"] != checkpoint_hash:
        raise ValueError("Final checkpoint hash differs from latest.json")
    config_hash = sha256_file(config_path)
    if run["run_identity"]["training_config_sha256"] != config_hash:
        raise ValueError("Run identity differs from the frozen training config")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gate_config = config.get("checkpoint_gate", {})
    qc_rows: list[dict[str, Any]] = []
    for qc_path in sorted((run_dir / "qc").glob("checkpoint_epoch_*_qc.json")):
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        enforcement = _checkpoint_enforcement(qc["gate"]["checks"], gate_config)
        qc_rows.append(
            {
                "epoch": int(qc_path.stem.split("_")[2]),
                "gate_status": enforcement["training_gate_status"],
                "quality_gate_status": qc["gate"]["status"],
                "failed_fatal_checks": "|".join(
                    enforcement["failed_fatal_checks"]
                ),
                "failed_monitoring_only_checks": "|".join(
                    enforcement["failed_monitoring_only_checks"]
                ),
                "finite": qc["summary"]["finite"],
                "amplitude_std_ratio_mean": qc["summary"][
                    "amplitude_std_ratio_mean"
                ],
                "amplitude_std_ratio_max": qc["summary"][
                    "amplitude_std_ratio_max"
                ],
                "diversity_ratio_mean": qc["summary"]["diversity_ratio_mean"],
                "orientation_mae_degrees_mean": qc["summary"][
                    "orientation_mae_degrees_mean"
                ],
                "reference_orientation_mae_degrees_mean": qc["summary"][
                    "reference_orientation_mae_degrees_mean"
                ],
                "recent_discriminator_loss_mean": qc["gate"][
                    "recent_discriminator_loss_mean"
                ],
                "qc_sha256": sha256_file(qc_path),
            }
        )
    if len(qc_rows) != 10 or any(row["gate_status"] != "pass" for row in qc_rows):
        raise ValueError("Expected ten passing fatal-checkpoint gates")
    _write_csv(output_dir / "metrics" / "checkpoint_qc_trend.csv", qc_rows)
    total_seconds = sum(float(row["seconds"]) for row in history)
    checkpoint_enforcement = _checkpoint_enforcement(
        json.loads(
            sorted((run_dir / "qc").glob("checkpoint_epoch_*_qc.json"))[
                0
            ].read_text(encoding="utf-8")
        )["gate"]["checks"],
        gate_config,
    )
    result = {
        "status": "pass",
        "learning_curve": run["run_identity"]["learning_curve"],
        "training_seed": int(run["run_identity"]["seed"]),
        "completed_epochs": int(run["completed_epochs"]),
        "global_steps": int(run["global_step"]),
        "history_rows": len(history),
        "all_history_values_finite": True,
        "checkpoint_gate_count": len(qc_rows),
        "checkpoint_gates_passed": sum(
            row["gate_status"] == "pass" for row in qc_rows
        ),
        "quality_checkpoint_gates_passed": sum(
            row["quality_gate_status"] == "pass" for row in qc_rows
        ),
        "checkpoint_enforcement_mode": checkpoint_enforcement["mode"],
        "checkpoint_policy_version": checkpoint_enforcement[
            "policy_version"
        ],
        "fatal_checks": checkpoint_enforcement["fatal_checks"],
        "monitoring_only_checks": checkpoint_enforcement[
            "monitoring_only_checks"
        ],
        "generator_amp_overflows": sum(
            int(row["generator_amp_overflows"]) for row in history
        ),
        "discriminator_amp_overflows": sum(
            int(row["discriminator_amp_overflows"]) for row in history
        ),
        "total_training_seconds": total_seconds,
        "mean_samples_per_second": float(
            np.mean([float(row["samples_per_second"]) for row in history])
        ),
        "final_generator_loss": float(history[-1]["generator_loss"]),
        "final_discriminator_loss": float(history[-1]["discriminator_loss"]),
        "final_learning_rate": float(history[-1]["generator_learning_rate"]),
        "final_checkpoint": str(checkpoint_path),
        "final_checkpoint_sha256": checkpoint_hash,
        "run_json_sha256": sha256_file(run_dir / "run.json"),
        "history_sha256": sha256_file(run_dir / "training_history.csv"),
        "training_config_sha256": config_hash,
        "qc_epoch10_orientation_mae_deg": qc_rows[0][
            "orientation_mae_degrees_mean"
        ],
        "qc_epoch100_orientation_mae_deg": qc_rows[-1][
            "orientation_mae_degrees_mean"
        ],
        "qc_epoch100_amplitude_ratio_mean": qc_rows[-1][
            "amplitude_std_ratio_mean"
        ],
        "qc_epoch100_diversity_ratio_mean": qc_rows[-1][
            "diversity_ratio_mean"
        ],
    }
    _atomic_json(output_dir / "metrics" / "training_audit.json", result)
    return result


def run_comprehensive_evaluation(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    run_dir: str | Path,
    output_dir: str | Path,
    splits: Sequence[str] = ("id_test", "parameter_ood"),
    inference_seed: int = 420100,
    bootstrap_seed: int = 42,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    config_file = Path(config_path).expanduser().resolve()
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    formal_run_dir = Path(run_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    dataset_root = (
        config_file.parent / config["dataset"]["path_relative_to_config"]
    ).resolve()
    dataset_summary = json.loads(
        (dataset_root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    if dataset_summary["config_hash"] != config["dataset"]["config_hash"]:
        raise ValueError("Dataset config hash mismatch")
    if dataset_summary["manifest_sha256"] != config["dataset"]["manifest_sha256"]:
        raise ValueError("Dataset manifest hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("Comprehensive checkpoint evaluation requires CUDA")
    device = torch.device(config["runtime"]["device"])
    training_audit = _training_audit(
        run_dir=formal_run_dir,
        checkpoint_path=checkpoint_file,
        config_path=config_file,
        output_dir=output,
    )
    generator, checkpoint = _load_generator(config, checkpoint_file, device)
    if int(checkpoint["epoch"]) != 100:
        raise ValueError("Comprehensive evaluation requires the epoch-100 checkpoint")
    split_results: dict[str, Any] = {}
    try:
        for split_index, split in enumerate(splits):
            if split not in {"validation", "id_test", "parameter_ood"}:
                raise ValueError(f"Unsupported split: {split}")
            split_results[split] = _evaluate_split(
                dataset_root=dataset_root,
                split=split,
                generator=generator,
                device=device,
                batch_size=int(config["runtime"]["batch_size"]),
                inference_seed=inference_seed + split_index,
                output_dir=output,
                bootstrap_seed=bootstrap_seed,
                bootstrap_draws=bootstrap_draws,
                collect_examples=split == "id_test",
            )
    finally:
        del generator
        torch.cuda.empty_cache()

    result = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "status": (
            "pass"
            if training_audit["status"] == "pass"
            and all(value["status"] == "pass" for value in split_results.values())
            else "fail"
        ),
        "scope": "single_formal_training_seed_comprehensive_evaluation",
        "formal_result_limit": (
            "This artifact evaluates one formal training seed. Training-seed "
            "robustness is summarized only after all predeclared repeats of the "
            "selected configuration are complete."
        ),
        "config": str(config_file),
        "config_sha256": sha256_file(config_file),
        "dataset": str(dataset_root),
        "dataset_config_hash": dataset_summary["config_hash"],
        "dataset_manifest_sha256": dataset_summary["manifest_sha256"],
        "checkpoint": str(checkpoint_file),
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "run_dir": str(formal_run_dir),
        "model": config["main_model"],
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_total_memory": torch.cuda.get_device_properties(
                device
            ).total_memory,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "python": platform.python_version(),
        },
        "metric_definitions": {
            "primary": (
                "Coherence-weighted axial orientation MAE using each generated "
                "field's structure-tensor coherence, matching checkpoint QC."
            ),
            "reference_weighted_sensitivity": (
                "Generated axial errors weighted and masked by the paired FFT-MA "
                "reference coherence."
            ),
            "coherence_tiers": (
                "Per-window terciles of paired FFT-MA reference coherence."
            ),
            "power_spectrum_total_variation": (
                "Total variation distance between normalized 32-bin radial power "
                "spectra."
            ),
            "directional_roughness": (
                "Absolute log-ratio error of target-aligned along-layer versus "
                "across-layer gradient energy."
            ),
            "semivariogram": (
                "Log-RMSE across horizontal, vertical, and two diagonal empirical "
                "semivariograms at lags 1, 4, and 8 pixels."
            ),
            "bootstrap": (
                "Two-sided percentile 95% confidence interval from 2,000 "
                "parent-level resamples with seed 42."
            ),
        },
        "training_audit": training_audit,
        "splits": split_results,
        "scope_notes": [
            "This command evaluates one trained checkpoint.",
            "Training-seed aggregation, ensemble diversity, and timing are provided by separate commands.",
        ],
    }
    _atomic_json(output / "evaluation_summary.json", result)
    return result


def append_validation_evaluation(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    inference_seed: int = 420102,
    bootstrap_seed: int = 42,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    """Append the frozen validation split to an existing evaluation."""

    config_file = Path(config_path).expanduser().resolve()
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    evaluation_path = output / "evaluation_summary.json"
    validation_audit_path = output / "metrics" / "validation_append_audit.json"
    if validation_audit_path.exists():
        raise FileExistsError(
            f"Validation append audit already exists: {validation_audit_path}"
        )
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if "validation" in evaluation["splits"]:
        raise ValueError("Validation split already exists in evaluation summary")
    if sha256_file(config_file) != evaluation["config_sha256"]:
        raise ValueError("Evaluation and requested training config differ")
    if sha256_file(checkpoint_file) != evaluation["checkpoint_sha256"]:
        raise ValueError("Evaluation and requested checkpoint differ")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    dataset_root = (
        config_file.parent / config["dataset"]["path_relative_to_config"]
    ).resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("Validation checkpoint evaluation requires CUDA")
    device = torch.device(config["runtime"]["device"])
    generator, checkpoint = _load_generator(config, checkpoint_file, device)
    if int(checkpoint["epoch"]) != 100:
        raise ValueError("Validation append requires the epoch-100 checkpoint")
    previous_evaluation_hash = sha256_file(evaluation_path)
    try:
        validation_result = _evaluate_split(
            dataset_root=dataset_root,
            split="validation",
            generator=generator,
            device=device,
            batch_size=int(config["runtime"]["batch_size"]),
            inference_seed=inference_seed,
            output_dir=output,
            bootstrap_seed=bootstrap_seed,
            bootstrap_draws=bootstrap_draws,
            collect_examples=False,
        )
    finally:
        del generator
        torch.cuda.empty_cache()
    evaluation["splits"]["validation"] = validation_result
    evaluation["validation_appended_at_utc"] = _utc_now()
    _atomic_json(evaluation_path, evaluation)
    audit = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "status": validation_result["status"],
        "purpose": (
            "Frozen parent-grouped validation metrics for later 5k/10k/20k "
            "learning-curve comparison."
        ),
        "inference_seed": inference_seed,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": bootstrap_draws,
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "previous_evaluation_sha256": previous_evaluation_hash,
        "updated_evaluation_sha256": sha256_file(evaluation_path),
        "result": validation_result,
    }
    _atomic_json(validation_audit_path, audit)
    return audit


def refresh_existing_parameter_ood_summary(
    output_dir: str | Path,
    *,
    bootstrap_seed: int = 42,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    """Refresh OOD summaries after enforcing scenario-condition grouping.

    This reads the already computed parent-level metrics, so it does not rerun
    checkpoint inference or alter window/parent measurements.
    """

    output = Path(output_dir).expanduser().resolve()
    metrics_dir = output / "metrics"
    parent_path = metrics_dir / "parameter_ood_parents.csv"
    summary_path = metrics_dir / "parameter_ood_summary.csv"
    run_summary_path = metrics_dir / "parameter_ood_run_summary.json"
    evaluation_path = output / "evaluation_summary.json"
    correction_path = metrics_dir / "parameter_ood_grouping_correction.json"
    if correction_path.exists():
        raise FileExistsError(f"Correction audit already exists: {correction_path}")
    required = (parent_path, summary_path, run_summary_path, evaluation_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing evaluation artifacts: {missing}")

    previous_hashes = {
        path.name: sha256_file(path)
        for path in (summary_path, run_summary_path, evaluation_path)
    }
    with parent_path.open("r", encoding="utf-8", newline="") as handle:
        parent_rows = list(csv.DictReader(handle))
    summaries = summarize_parent_metrics(
        parent_rows,
        split="parameter_ood",
        bootstrap_seed=bootstrap_seed,
        bootstrap_draws=bootstrap_draws,
    )
    scenario_conditions = {
        (str(row["scenario"]), str(row["ood_condition"]))
        for row in parent_rows
        if row["ood_condition"]
    }
    if len(scenario_conditions) != 38:
        raise ValueError(
            "Expected 38 scenario-condition OOD groups, found "
            f"{len(scenario_conditions)}"
        )
    _write_csv(summary_path, summaries)

    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    previous_group_count = int(run_summary["ood_condition_count"])
    run_summary["ood_condition_count"] = len(scenario_conditions)
    run_summary["summary_rows"] = len(summaries)
    run_summary["summary_refreshed_at_utc"] = _utc_now()
    run_summary["grouping_definition"] = (
        "One parameter-OOD condition is a unique (scenario, ood_condition) "
        "pair, matching the frozen 14 fold plus 24 fold_fault design."
    )
    _atomic_json(run_summary_path, run_summary)

    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["splits"]["parameter_ood"] = run_summary
    evaluation["corrected_at_utc"] = _utc_now()
    evaluation["corrections"] = [
        {
            "scope": "parameter_ood_summary_grouping",
            "previous_group_count": previous_group_count,
            "corrected_group_count": len(scenario_conditions),
            "inference_rerun": False,
            "window_or_parent_metrics_changed": False,
        }
    ]
    _atomic_json(evaluation_path, evaluation)

    new_hashes = {
        path.name: sha256_file(path)
        for path in (summary_path, run_summary_path, evaluation_path)
    }
    audit = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "status": "pass",
        "reason": (
            "The initial summary grouped only by ood_condition and merged the "
            "14 names shared by fold and fold_fault. The frozen protocol counts "
            "scenario-condition pairs, so the correct total is 38."
        ),
        "previous_group_count": previous_group_count,
        "corrected_group_count": len(scenario_conditions),
        "parent_count": len(parent_rows),
        "summary_rows": len(summaries),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": bootstrap_draws,
        "inference_rerun": False,
        "window_or_parent_metrics_changed": False,
        "previous_hashes": previous_hashes,
        "new_hashes": new_hashes,
    }
    _atomic_json(correction_path, audit)
    return audit
