"""Frozen synthetic dataset generation and validation.

The implementation is deliberately narrow: fold and fold-fault parent models,
one full FFT-MA realization per parent, parent-level splits, 50 aligned
overlapping windows, float32 ``.npy`` shards, and auditable manifests.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .angle_maps import (
    ANGLE_CONVENTION,
    FOLD_PARAMETER_RANGES,
    FoldParameters,
    apply_fault_block_displacement,
    faulted_fold_layer_branches,
    fault_influence_mask,
    fault_heave,
    fault_line_columns,
    fault_slip,
    fault_zone_boundary_columns,
    generate_fold_angle_map,
    iter_patches,
    signed_fault_dip_degrees,
)
from .simulations import LocalFFTMA
from .utils import resolve_device, seed_everything


CODE_VERSION = "0.8.0"
PARENT_HEIGHT = 201
PARENT_WIDTH = 301
PATCH_SIZE = 121
STRIDE = 20
WINDOWS_PER_PARENT = 50


@dataclass(frozen=True)
class OODCondition:
    """One frozen single-factor OOD condition."""

    condition_id: str
    parameter: str
    side: str
    bounds: tuple[float, float] | None = None
    choices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "parameter": self.parameter,
            "side": self.side,
            "bounds": list(self.bounds) if self.bounds is not None else None,
            "choices": list(self.choices),
        }


FOLD_OOD_CONDITIONS: tuple[OODCondition, ...] = (
    OODCondition("l_low", "carrier_length_factor", "low", (2.0, 4.0)),
    OODCondition("l_high", "carrier_length_factor", "high", (16.0, 20.0)),
    OODCondition("A_low", "amplitude", "low", (5.0, 8.0)),
    OODCondition("A_high", "amplitude", "high", (32.0, 40.0)),
    OODCondition("m_low", "amplitude_modulation", "low", (0.2, 0.4)),
    OODCondition("m_high", "amplitude_modulation", "high", (0.9, 1.1)),
    OODCondition(
        "lambda_m_low",
        "amplitude_modulation_wavelength",
        "low",
        (20.0, 40.0),
    ),
    OODCondition(
        "lambda_m_high",
        "amplitude_modulation_wavelength",
        "high",
        (220.0, 300.0),
    ),
    OODCondition("alpha_low", "thickness_modulation", "low", (0.4, 0.6)),
    OODCondition("alpha_high", "thickness_modulation", "high", (1.0, 1.2)),
    OODCondition(
        "lambda_h_low",
        "thickness_modulation_wavelength",
        "low",
        (20.0, 40.0),
    ),
    OODCondition(
        "lambda_h_high",
        "thickness_modulation_wavelength",
        "high",
        (170.0, 230.0),
    ),
    OODCondition(
        "fold_axial_plane_tilt_low",
        "fold_axial_plane_tilt_degrees",
        "low",
        (-35.0, -25.0),
    ),
    OODCondition(
        "fold_axial_plane_tilt_high",
        "fold_axial_plane_tilt_degrees",
        "high",
        (25.0, 35.0),
    ),
)

FAULT_OOD_CONDITIONS: tuple[OODCondition, ...] = (
    OODCondition("fault_dip_low", "fault_dip_degrees", "low", (10.0, 20.0)),
    OODCondition("fault_dip_high", "fault_dip_degrees", "high", (80.0, 85.0)),
    OODCondition("fault_throw_low", "fault_throw_abs", "low", (2.0, 6.0)),
    OODCondition("fault_throw_high", "fault_throw_abs", "high", (28.0, 40.0)),
    OODCondition("fault_position_low", "fault_center_x", "low", (15.0, 60.0)),
    OODCondition("fault_position_high", "fault_center_x", "high", (240.0, 285.0)),
    OODCondition(
        "fault_zone_low",
        "fault_influence_half_width",
        "low",
        (2.0, 5.0),
    ),
    OODCondition(
        "fault_zone_high",
        "fault_influence_half_width",
        "high",
        (25.0, 40.0),
    ),
    OODCondition(
        "fault_drag_low",
        "fault_drag_fraction",
        "low",
        (0.0, 0.05),
    ),
    OODCondition(
        "fault_drag_high",
        "fault_drag_fraction",
        "high",
        (0.40, 0.48),
    ),
)


@dataclass(frozen=True)
class RevisionDatasetConfig:
    """All generation values that contribute to the dataset configuration hash."""

    profile: str
    root_seed: int = 42
    parent_height: int = PARENT_HEIGHT
    parent_width: int = PARENT_WIDTH
    patch_size: int = PATCH_SIZE
    stride: int = STRIDE
    shard_size: int = 500
    train_parents_per_scenario: int = 200
    validation_parents_per_scenario: int = 50
    id_test_parents_per_scenario: int = 100
    ood_parents_per_condition: int = 20
    qc_parents_per_scenario: int = 3
    range_major: float = 15.0
    range_minor: float = 3.0
    exponent_parameter: float = 1.0
    window_radius: int = 45
    row_block: int = 4
    fault_displacement_mode: str = (
        "rigid_hanging_wall_plus_opposed_quadratic_distance_fault_drag"
    )
    fault_interpolation_order: int = 3
    fault_angle_displacement_mode: str = (
        "axial_double_angle_rigid_plus_opposed_quadratic_distance_fault_drag"
    )
    fault_angle_interpolation_order: int = 1
    fault_boundary_mode: str = "reflect"
    fault_angle_boundary_mode: str = "nearest"
    fault_padding_x: int = 160
    fault_padding_z: int = 48
    dtype: str = "float32"
    angle_unit: str = "radian_axial"
    angle_convention: str = ANGLE_CONVENTION
    code_version: str = CODE_VERSION

    @classmethod
    def for_profile(
        cls,
        profile: str,
        *,
        row_block: int = 4,
    ) -> "RevisionDatasetConfig":
        if profile == "formal":
            return cls(profile=profile, row_block=row_block)
        if profile == "smoke":
            return cls(
                profile=profile,
                train_parents_per_scenario=3,
                validation_parents_per_scenario=0,
                id_test_parents_per_scenario=0,
                ood_parents_per_condition=0,
                row_block=row_block,
            )
        raise ValueError("profile must be 'smoke' or 'formal'")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fold_ood_conditions"] = [
            condition.to_dict() for condition in FOLD_OOD_CONDITIONS
        ]
        payload["fault_ood_conditions"] = [
            condition.to_dict() for condition in FAULT_OOD_CONDITIONS
        ]
        return payload

    @property
    def config_hash(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Partition:
    split: str
    scenario: str
    parent_count: int
    condition: OODCondition | None = None

    @property
    def condition_id(self) -> str:
        return self.condition.condition_id if self.condition is not None else "id"

    @property
    def key(self) -> str:
        return f"{self.split}/{self.scenario}/{self.condition_id}"


MANIFEST_FIELDS = (
    "sample_id",
    "window_id",
    "parent_id",
    "angle_map_id",
    "split",
    "scenario",
    "ood_condition",
    "ood_parameter",
    "ood_side",
    "crop_row",
    "crop_column",
    "geometry_seed",
    "simulation_seed",
    "learning_curve_min",
    "carrier_length_factor",
    "amplitude",
    "wavelength",
    "amplitude_modulation",
    "amplitude_modulation_wavelength",
    "thickness",
    "thickness_modulation",
    "thickness_modulation_wavelength",
    "fold_axial_plane_tilt_degrees",
    "fault_enabled",
    "fault_center_x",
    "fault_throw",
    "fault_dip_degrees",
    "fault_dip_direction",
    "fault_type",
    "fault_influence_half_width",
    "fault_drag_fraction",
    "fault_slip",
    "fault_heave",
    "fault_displacement_mode",
    "fault_interpolation_order",
    "fault_angle_displacement_mode",
    "fault_angle_interpolation_order",
    "fault_boundary_mode",
    "fault_angle_boundary_mode",
    "fault_padding_x",
    "fault_padding_z",
    "fault_visible",
    "fftma_range_major",
    "fftma_range_minor",
    "fftma_exponent_parameter",
    "fftma_window_radius",
    "parent_angle_mean",
    "parent_angle_std",
    "parent_field_mean",
    "parent_field_std",
    "shard",
    "shard_index",
    "dtype",
    "angle_unit",
    "angle_convention",
    "code_version",
    "config_hash",
    "generated_at_utc",
)

PARENT_FIELDS = (
    "parent_id",
    "angle_map_id",
    "split",
    "scenario",
    "ood_condition",
    "ood_parameter",
    "ood_side",
    "geometry_seed",
    "simulation_seed",
    "learning_curve_min",
    "window_count",
    "fault_visible_windows",
    "parent_angle_mean",
    "parent_angle_std",
    "parent_field_mean",
    "parent_field_std",
    "config_hash",
    "generated_at_utc",
)


def frozen_partitions(config: RevisionDatasetConfig) -> list[Partition]:
    """Return partitions in a stable, auditable order."""

    partitions: list[Partition] = []
    for split, count in (
        ("train", config.train_parents_per_scenario),
        ("validation", config.validation_parents_per_scenario),
        ("id_test", config.id_test_parents_per_scenario),
    ):
        if count:
            partitions.extend(
                [
                    Partition(split, "fold", count),
                    Partition(split, "fold_fault", count),
                ]
            )
    if config.ood_parents_per_condition:
        partitions.extend(
            Partition(
                "parameter_ood",
                "fold",
                config.ood_parents_per_condition,
                condition,
            )
            for condition in FOLD_OOD_CONDITIONS
        )
        partitions.extend(
            Partition(
                "parameter_ood",
                "fold_fault",
                config.ood_parents_per_condition,
                condition,
            )
            for condition in FOLD_OOD_CONDITIONS + FAULT_OOD_CONDITIONS
        )
    return partitions


def _derive_seed(root_seed: int, *namespace: int) -> int:
    state = np.random.SeedSequence([root_seed, *namespace]).generate_state(
        1, dtype=np.uint32
    )
    return int(state[0])


def _learning_curve_min(split: str, parent_index: int) -> str:
    if split != "train":
        return ""
    if parent_index < 50:
        return "5k"
    if parent_index < 100:
        return "10k"
    return "20k"


def _condition_options(
    condition: OODCondition | None,
) -> dict[str, tuple[float, float]]:
    if condition is None:
        return {}
    if condition.bounds is None:
        raise ValueError(f"Missing bounds for {condition.condition_id}")
    return {condition.parameter: condition.bounds}


def _write_csv(path: Path, fields: Iterable[str], rows: list[dict[str, Any]]) -> None:
    fieldnames = list(fields)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _write_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_environment(path: Path, device: torch.device) -> Path:
    packages = {}
    for name in ("numpy", "torch", "scipy", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    payload: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        payload["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        }
    _write_json(path, payload)
    return path


def _write_artifact_checksums(
    root: Path,
    paths: Iterable[Path],
) -> Path:
    records = []
    for path in sorted({item.resolve() for item in paths}):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    target = root / "artifact_checksums.json"
    _write_json(target, {"algorithm": "sha256", "files": records})
    return target


def _save_qc_parent(
    output_dir: Path,
    scenario: str,
    parent_index: int,
    parent_id: str,
    angle: np.ndarray,
    field: np.ndarray,
    base_field: np.ndarray,
    parameters: FoldParameters,
) -> None:
    raw_dir = output_dir / "qc" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{scenario}_{parent_index + 1:02d}.npz"
    if target.exists():
        return
    temporary = target.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            angle=np.asarray(angle, dtype=np.float32),
            field=np.asarray(field, dtype=np.float32),
            base_field=np.asarray(base_field, dtype=np.float32),
            parent_id=np.asarray(parent_id),
            parameters_json=np.asarray(
                json.dumps(parameters.to_dict(), sort_keys=True)
            ),
        )
    os.replace(temporary, target)


def _parent_and_window_rows(
    *,
    config: RevisionDatasetConfig,
    partition: Partition,
    partition_index: int,
    parent_index: int,
    shard_relative: str,
    shard_offset: int,
    generated_at: str,
    simulator: LocalFFTMA,
    device: torch.device,
    simulation_seed_override: int | None = None,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    FoldParameters,
]:
    parent_id = (
        f"{partition.split}__{partition.scenario}__{partition.condition_id}"
        f"__p{parent_index:04d}"
    )
    geometry_seed = _derive_seed(
        config.root_seed, 101, partition_index, parent_index
    )
    simulation_seed = (
        _derive_seed(config.root_seed, 202, partition_index, parent_index)
        if simulation_seed_override is None
        else int(simulation_seed_override)
    )
    parameter_ranges = _condition_options(partition.condition)
    include_fault = partition.scenario == "fold_fault"
    fault_combinations = (
        ("normal", "right"),
        ("reverse", "left"),
        ("normal", "left"),
        ("reverse", "right"),
    )
    fault_type, fault_dip_direction = fault_combinations[parent_index % 4]
    padding_x = config.fault_padding_x if include_fault else 0
    padding_z = config.fault_padding_z if include_fault else 0
    generation_width = config.parent_width + 2 * padding_x
    generation_height = config.parent_height + 2 * padding_z
    x_origin = -float(padding_x)
    elevation_origin = -100.0 - float(padding_z)
    generated_angle, parameters = generate_fold_angle_map(
        seed=geometry_seed,
        width=generation_width,
        height=generation_height,
        include_fault=include_fault,
        parameter_ranges=parameter_ranges,
        fault_type=fault_type if include_fault else None,
        fault_dip_direction=fault_dip_direction if include_fault else None,
        fault_angle_interpolation_order=config.fault_angle_interpolation_order,
        fault_boundary_mode=config.fault_angle_boundary_mode,
        x_origin=x_origin,
        elevation_origin=elevation_origin,
    )
    angle = generated_angle[
        padding_z : padding_z + config.parent_height,
        padding_x : padding_x + config.parent_width,
    ]
    if not np.isfinite(angle).all():
        raise ValueError(f"Non-finite angle map for {parent_id}")
    if float(angle.min()) < -np.pi / 2 or float(angle.max()) >= np.pi / 2:
        raise ValueError(f"Angle range violation for {parent_id}")

    simulation_angle = generated_angle
    if include_fault:
        simulation_angle, base_parameters = generate_fold_angle_map(
            seed=geometry_seed,
            width=generation_width,
            height=generation_height,
            include_fault=False,
            parameter_ranges=parameter_ranges,
            x_origin=x_origin,
            elevation_origin=elevation_origin,
        )
        fold_fields = (
            "amplitude",
            "carrier_length_factor",
            "wavelength",
            "amplitude_modulation",
            "amplitude_modulation_wavelength",
            "thickness",
            "thickness_modulation",
            "thickness_modulation_wavelength",
            "fold_axial_plane_tilt_degrees",
        )
        if any(
            getattr(parameters, name) != getattr(base_parameters, name)
            for name in fold_fields
        ):
            raise RuntimeError(f"Base/fault fold geometry mismatch for {parent_id}")
        signed_dip = np.deg2rad(signed_fault_dip_degrees(parameters))
        maximum_slip = abs(fault_slip(parameters))
        maximum_vertical_displacement = maximum_slip * abs(np.sin(signed_dip))
        maximum_horizontal_displacement = maximum_slip * abs(np.cos(signed_dip))
        if maximum_vertical_displacement + 2.0 > padding_z:
            raise ValueError(f"Vertical fault padding is insufficient for {parent_id}")
        if maximum_horizontal_displacement + 2.0 > padding_x:
            raise ValueError(
                f"Horizontal fault padding is insufficient for {parent_id}"
            )

    torch_generator = torch.Generator(device=device)
    torch_generator.manual_seed(simulation_seed)
    angle_tensor = torch.from_numpy(simulation_angle).to(device)
    with torch.no_grad():
        field_tensor = simulator(angle_tensor, generator=torch_generator)
    generated_base_field = field_tensor.detach().cpu().numpy().astype(
        np.float32, copy=False
    )
    generated_field = generated_base_field
    if include_fault:
        generated_field = apply_fault_block_displacement(
            generated_field,
            parameters,
            interpolation_order=config.fault_interpolation_order,
            boundary_mode=config.fault_boundary_mode,
            x_origin=x_origin,
            elevation_origin=elevation_origin,
        )
    base_field = generated_base_field[
        padding_z : padding_z + config.parent_height,
        padding_x : padding_x + config.parent_width,
    ]
    field = generated_field[
        padding_z : padding_z + config.parent_height,
        padding_x : padding_x + config.parent_width,
    ]
    if not np.isfinite(field).all():
        raise ValueError(f"Non-finite FFT-MA field for {parent_id}")

    fault_mask = fault_influence_mask(parameters)
    angle_patches = list(
        iter_patches(angle, patch_size=config.patch_size, stride=config.stride)
    )
    field_patches = list(
        iter_patches(field, patch_size=config.patch_size, stride=config.stride)
    )
    mask_patches = list(
        iter_patches(fault_mask, patch_size=config.patch_size, stride=config.stride)
    )
    if not (
        len(angle_patches) == len(field_patches) == len(mask_patches) == WINDOWS_PER_PARENT
    ):
        raise RuntimeError(f"Expected 50 windows for {parent_id}")

    samples = np.empty(
        (WINDOWS_PER_PARENT, 2, config.patch_size, config.patch_size),
        dtype=np.float32,
    )
    parent_values = parameters.to_dict()
    condition_id = partition.condition_id if partition.condition is not None else ""
    condition_parameter = (
        partition.condition.parameter if partition.condition is not None else ""
    )
    condition_side = (
        partition.condition.side if partition.condition is not None else ""
    )
    angle_mean = float(angle.mean())
    angle_std = float(angle.std())
    field_mean = float(field.mean())
    field_std = float(field.std())
    learning_curve_min = _learning_curve_min(partition.split, parent_index)
    window_rows: list[dict[str, Any]] = []
    visible_windows = 0

    for window_id, (angle_item, field_item, mask_item) in enumerate(
        zip(angle_patches, field_patches, mask_patches, strict=True)
    ):
        row, column, angle_patch = angle_item
        field_row, field_column, field_patch = field_item
        mask_row, mask_column, mask_patch = mask_item
        if (row, column) != (field_row, field_column) or (row, column) != (
            mask_row,
            mask_column,
        ):
            raise RuntimeError(f"Patch coordinate mismatch for {parent_id}")
        fault_visible = bool(np.any(mask_patch))
        visible_windows += int(fault_visible)
        samples[window_id, 0] = angle_patch
        samples[window_id, 1] = field_patch
        window_rows.append(
            {
                "sample_id": f"{parent_id}__w{window_id:02d}",
                "window_id": window_id,
                "parent_id": parent_id,
                "angle_map_id": parent_id,
                "split": partition.split,
                "scenario": partition.scenario,
                "ood_condition": condition_id,
                "ood_parameter": condition_parameter,
                "ood_side": condition_side,
                "crop_row": row,
                "crop_column": column,
                "geometry_seed": geometry_seed,
                "simulation_seed": simulation_seed,
                "learning_curve_min": learning_curve_min,
                **parent_values,
                "fault_visible": int(fault_visible),
                "fault_slip": fault_slip(parameters),
                "fault_heave": fault_heave(parameters),
                "fault_displacement_mode": (
                    config.fault_displacement_mode if include_fault else "none"
                ),
                "fault_interpolation_order": config.fault_interpolation_order,
                "fault_angle_displacement_mode": (
                    config.fault_angle_displacement_mode
                    if include_fault
                    else "none"
                ),
                "fault_angle_interpolation_order": (
                    config.fault_angle_interpolation_order
                ),
                "fault_boundary_mode": config.fault_boundary_mode,
                "fault_angle_boundary_mode": config.fault_angle_boundary_mode,
                "fault_padding_x": padding_x,
                "fault_padding_z": padding_z,
                "fftma_range_major": config.range_major,
                "fftma_range_minor": config.range_minor,
                "fftma_exponent_parameter": config.exponent_parameter,
                "fftma_window_radius": config.window_radius,
                "parent_angle_mean": angle_mean,
                "parent_angle_std": angle_std,
                "parent_field_mean": field_mean,
                "parent_field_std": field_std,
                "shard": shard_relative,
                "shard_index": shard_offset + window_id,
                "dtype": config.dtype,
                "angle_unit": config.angle_unit,
                "angle_convention": config.angle_convention,
                "code_version": config.code_version,
                "config_hash": config.config_hash,
                "generated_at_utc": generated_at,
            }
        )

    parent_row = {
        "parent_id": parent_id,
        "angle_map_id": parent_id,
        "split": partition.split,
        "scenario": partition.scenario,
        "ood_condition": condition_id,
        "ood_parameter": condition_parameter,
        "ood_side": condition_side,
        "geometry_seed": geometry_seed,
        "simulation_seed": simulation_seed,
        "learning_curve_min": learning_curve_min,
        "window_count": WINDOWS_PER_PARENT,
        "fault_visible_windows": visible_windows,
        "parent_angle_mean": angle_mean,
        "parent_angle_std": angle_std,
        "parent_field_mean": field_mean,
        "parent_field_std": field_std,
        "config_hash": config.config_hash,
        "generated_at_utc": generated_at,
    }
    return samples, window_rows, parent_row, angle, field, base_field, parameters


def _prepare_output(
    output_dir: Path,
    config: RevisionDatasetConfig,
    *,
    resume: bool,
) -> str:
    config_path = output_dir / "config.json"
    run_path = output_dir / "run.json"
    invalidation_marker = output_dir / "INVALID_DO_NOT_USE.md"
    if invalidation_marker.exists():
        raise ValueError(
            f"Dataset is explicitly invalidated and cannot be resumed: "
            f"{invalidation_marker}"
        )
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --resume only "
            "for a dataset created with the same configuration."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config.to_dict():
            raise ValueError("Existing dataset configuration does not match")
    else:
        _write_json(config_path, config.to_dict())

    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        return str(run["generated_at_utc"])
    generated_at = datetime.now(timezone.utc).isoformat()
    _write_json(
        run_path,
        {
            "generated_at_utc": generated_at,
            "config_hash": config.config_hash,
            "status": "running",
        },
    )
    return generated_at


def _combine_shard_manifests(output_dir: Path) -> tuple[Path, Path]:
    manifest_files = sorted((output_dir / "shards").rglob("*.manifest.csv"))
    parent_files = sorted((output_dir / "shards").rglob("*.parents.csv"))
    if not manifest_files or not parent_files:
        raise RuntimeError("No completed shard manifests were found")

    manifest_target = output_dir / "manifest.csv"
    manifest_temp = manifest_target.with_suffix(".csv.tmp")
    with manifest_temp.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        for source in manifest_files:
            with source.open("r", encoding="utf-8", newline="") as handle:
                writer.writerows(csv.DictReader(handle))
    os.replace(manifest_temp, manifest_target)

    parents_target = output_dir / "parents.csv"
    parents_temp = parents_target.with_suffix(".csv.tmp")
    with parents_temp.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(PARENT_FIELDS))
        writer.writeheader()
        for source in parent_files:
            with source.open("r", encoding="utf-8", newline="") as handle:
                writer.writerows(csv.DictReader(handle))
    os.replace(parents_temp, parents_target)
    return manifest_target, parents_target


def build_revision_dataset(
    *,
    output_dir: str | Path,
    config: RevisionDatasetConfig,
    device: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Build or resume the frozen dataset at shard boundaries."""

    target = Path(output_dir).expanduser().resolve()
    generated_at = _prepare_output(target, config, resume=resume)
    runtime_device = resolve_device(device)
    environment_path = _write_environment(target / "environment.json", runtime_device)
    seed_everything(config.root_seed)
    simulator = LocalFFTMA(
        range_major=config.range_major,
        range_minor=config.range_minor,
        exponent_parameter=config.exponent_parameter,
        window_radius=config.window_radius,
        row_block=config.row_block,
    ).to(runtime_device)
    partitions = frozen_partitions(config)
    parents_per_shard = config.shard_size // WINDOWS_PER_PARENT
    if parents_per_shard < 1 or config.shard_size % WINDOWS_PER_PARENT:
        raise ValueError("shard_size must be a positive multiple of 50")

    total_parents = sum(partition.parent_count for partition in partitions)
    completed_parents = 0
    for partition_index, partition in enumerate(partitions):
        shard_dir = target / "shards" / Path(partition.key)
        shard_dir.mkdir(parents=True, exist_ok=True)
        for parent_start in range(0, partition.parent_count, parents_per_shard):
            parent_stop = min(
                parent_start + parents_per_shard, partition.parent_count
            )
            shard_number = parent_start // parents_per_shard
            stem = f"shard_{shard_number:04d}"
            data_path = shard_dir / f"{stem}.npy"
            manifest_path = shard_dir / f"{stem}.manifest.csv"
            parents_path = shard_dir / f"{stem}.parents.csv"
            complete_path = shard_dir / f"{stem}.complete.json"
            required = (data_path, manifest_path, parents_path, complete_path)
            if all(path.exists() for path in required):
                completed_parents += parent_stop - parent_start
                print(
                    json.dumps(
                        {
                            "event": "shard_skipped",
                            "partition": partition.key,
                            "shard": shard_number,
                            "completed_parents": completed_parents,
                            "total_parents": total_parents,
                        }
                    ),
                    flush=True,
                )
                continue
            for path in required:
                if path.exists():
                    path.unlink()

            parent_count = parent_stop - parent_start
            shard_samples = np.empty(
                (
                    parent_count * WINDOWS_PER_PARENT,
                    2,
                    config.patch_size,
                    config.patch_size,
                ),
                dtype=np.float32,
            )
            shard_rows: list[dict[str, Any]] = []
            parent_rows: list[dict[str, Any]] = []
            relative = data_path.relative_to(target).as_posix()
            for within_shard, parent_index in enumerate(
                range(parent_start, parent_stop)
            ):
                offset = within_shard * WINDOWS_PER_PARENT
                (
                    samples,
                    rows,
                    parent_row,
                    angle,
                    field,
                    base_field,
                    parameters,
                ) = _parent_and_window_rows(
                    config=config,
                    partition=partition,
                    partition_index=partition_index,
                    parent_index=parent_index,
                    shard_relative=relative,
                    shard_offset=offset,
                    generated_at=generated_at,
                    simulator=simulator,
                    device=runtime_device,
                )
                shard_samples[offset : offset + WINDOWS_PER_PARENT] = samples
                shard_rows.extend(rows)
                parent_rows.append(parent_row)
                if (
                    partition.split == "train"
                    and parent_index < config.qc_parents_per_scenario
                ):
                    _save_qc_parent(
                        target,
                        partition.scenario,
                        parent_index,
                        parent_row["parent_id"],
                        angle,
                        field,
                        base_field,
                        parameters,
                    )

            _write_npy(data_path, shard_samples)
            _write_csv(manifest_path, MANIFEST_FIELDS, shard_rows)
            _write_csv(parents_path, PARENT_FIELDS, parent_rows)
            _write_json(
                complete_path,
                {
                    "partition": partition.key,
                    "parent_start": parent_start,
                    "parent_stop": parent_stop,
                    "parents": parent_count,
                    "windows": parent_count * WINDOWS_PER_PARENT,
                    "shape": list(shard_samples.shape),
                    "dtype": str(shard_samples.dtype),
                    "config_hash": config.config_hash,
                },
            )
            completed_parents += parent_count
            print(
                json.dumps(
                    {
                        "event": "shard_completed",
                        "partition": partition.key,
                        "shard": shard_number,
                        "parents": parent_count,
                        "completed_parents": completed_parents,
                        "total_parents": total_parents,
                    }
                ),
                flush=True,
            )

    manifest_path, parents_path = _combine_shard_manifests(target)
    validation = validate_revision_dataset(target, config=config)
    qc_paths = plot_qc_models(target, expected=config.qc_parents_per_scenario)
    qc_paths.append(
        plot_angle_convention_qc(
            target,
            simulator=simulator,
            device=runtime_device,
        )
    )
    checksum_path = _write_artifact_checksums(
        target,
        [
            target / "config.json",
            environment_path,
            manifest_path,
            parents_path,
            *sorted((target / "shards").rglob("*.npy")),
            *sorted((target / "qc" / "raw").glob("*.npz")),
            *qc_paths,
        ],
    )
    summary = {
        "profile": config.profile,
        "config_hash": config.config_hash,
        "device": str(runtime_device),
        "parent_count": validation["parent_count"],
        "window_count": validation["window_count"],
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "parents": str(parents_path),
        "parents_sha256": _sha256_file(parents_path),
        "environment": str(environment_path),
        "artifact_checksums": str(checksum_path),
        "qc": [str(path) for path in qc_paths],
        "validation": validation,
    }
    _write_json(target / "dataset_summary.json", summary)
    _write_json(
        target / "run.json",
        {
            "generated_at_utc": generated_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_hash": config.config_hash,
            "status": "complete",
        },
    )
    return summary


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _manifest_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid manifest Boolean value: {value!r}")


def _inside(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def _validate_parent_parameters(
    parent_id: str,
    row: dict[str, str],
    config: RevisionDatasetConfig,
) -> FoldParameters:
    """Validate one parent's frozen ID/OOD geometry and return its parameters."""

    scenario = row["scenario"]
    if scenario not in {"fold", "fold_fault"}:
        raise ValueError(f"Unknown scenario for {parent_id}: {scenario}")
    allowed_conditions = (
        FOLD_OOD_CONDITIONS
        if scenario == "fold"
        else FOLD_OOD_CONDITIONS + FAULT_OOD_CONDITIONS
    )
    condition_by_id = {
        condition.condition_id: condition for condition in allowed_conditions
    }
    condition_id = row["ood_condition"]
    condition = condition_by_id.get(condition_id) if condition_id else None
    if row["split"] == "parameter_ood":
        if condition is None:
            raise ValueError(f"Missing/invalid OOD condition for {parent_id}")
        if row["ood_parameter"] != condition.parameter:
            raise ValueError(f"OOD parameter mismatch for {parent_id}")
        if row["ood_side"] != condition.side:
            raise ValueError(f"OOD side mismatch for {parent_id}")
    elif any((condition_id, row["ood_parameter"], row["ood_side"])):
        raise ValueError(f"Non-OOD parent has OOD labels: {parent_id}")

    ranges = dict(FOLD_PARAMETER_RANGES)
    if condition is not None:
        if condition.bounds is not None:
            ranges[condition.parameter] = condition.bounds

    range_fields = (
        "carrier_length_factor",
        "amplitude",
        "amplitude_modulation",
        "amplitude_modulation_wavelength",
        "thickness_modulation",
        "thickness_modulation_wavelength",
        "fold_axial_plane_tilt_degrees",
    )
    for name in range_fields:
        value = float(row[name])
        if not _inside(value, ranges[name]):
            raise ValueError(f"{name}={value} is outside its range for {parent_id}")
    amplitude = float(row["amplitude"])
    carrier = float(row["carrier_length_factor"])
    wavelength = float(row["wavelength"])
    if not np.isclose(wavelength, amplitude * carrier, rtol=1e-12, atol=1e-12):
        raise ValueError(f"Derived wavelength is inconsistent for {parent_id}")
    if float(row["thickness"]) != 4.0:
        raise ValueError(f"Frozen thickness changed for {parent_id}")

    fault_enabled = _manifest_bool(row["fault_enabled"])
    fault_center_x = float(row["fault_center_x"])
    fault_throw = float(row["fault_throw"])
    fault_dip = float(row["fault_dip_degrees"])
    fault_dip_direction = row["fault_dip_direction"]
    fault_type = row["fault_type"]
    fault_influence_half_width = float(row["fault_influence_half_width"])
    fault_drag_fraction = float(row["fault_drag_fraction"])
    if scenario == "fold":
        if (
            fault_enabled
            or fault_throw != 0.0
            or fault_influence_half_width != 0.0
            or fault_drag_fraction != 0.0
            or fault_dip_direction != "none"
            or fault_type != "none"
        ):
            raise ValueError(f"Fold parent contains fault parameters: {parent_id}")
        if not (np.isnan(fault_center_x) and np.isnan(fault_dip)):
            raise ValueError(f"Fold fault coordinates must be NaN: {parent_id}")
    else:
        if not fault_enabled:
            raise ValueError(f"Fold+fault parent has fault disabled: {parent_id}")
        if fault_dip_direction not in {"left", "right"}:
            raise ValueError(f"Invalid fault dip direction for {parent_id}")
        if fault_type not in {"normal", "reverse"}:
            raise ValueError(f"Invalid fault type for {parent_id}")
        if (fault_type == "normal" and fault_throw >= 0.0) or (
            fault_type == "reverse" and fault_throw <= 0.0
        ):
            raise ValueError(f"Fault type/throw sign mismatch for {parent_id}")
        for name, value in (
            ("fault_center_x", fault_center_x),
            ("fault_throw_abs", abs(fault_throw)),
            ("fault_dip_degrees", fault_dip),
            ("fault_influence_half_width", fault_influence_half_width),
            ("fault_drag_fraction", fault_drag_fraction),
        ):
            if not _inside(value, ranges[name]):
                raise ValueError(
                    f"{name}={value} is outside its range for {parent_id}"
                )
    parameters = FoldParameters(
        amplitude=amplitude,
        carrier_length_factor=carrier,
        wavelength=wavelength,
        amplitude_modulation=float(row["amplitude_modulation"]),
        amplitude_modulation_wavelength=float(
            row["amplitude_modulation_wavelength"]
        ),
        thickness=float(row["thickness"]),
        thickness_modulation=float(row["thickness_modulation"]),
        thickness_modulation_wavelength=float(
            row["thickness_modulation_wavelength"]
        ),
        fold_axial_plane_tilt_degrees=float(
            row["fold_axial_plane_tilt_degrees"]
        ),
        fault_enabled=fault_enabled,
        fault_center_x=fault_center_x,
        fault_throw=fault_throw,
        fault_dip_degrees=fault_dip,
        fault_dip_direction=fault_dip_direction,
        fault_type=fault_type,
        fault_influence_half_width=fault_influence_half_width,
        fault_drag_fraction=fault_drag_fraction,
    )
    expected_slip = fault_slip(parameters)
    if not np.isclose(
        float(row["fault_slip"]), expected_slip, rtol=1e-12, atol=1e-12
    ):
        raise ValueError(f"Derived fault slip is inconsistent for {parent_id}")
    expected_heave = fault_heave(parameters)
    if not np.isclose(
        float(row["fault_heave"]), expected_heave, rtol=1e-12, atol=1e-12
    ):
        raise ValueError(f"Derived fault heave is inconsistent for {parent_id}")
    expected_mode = config.fault_displacement_mode if fault_enabled else "none"
    if row["fault_displacement_mode"] != expected_mode:
        raise ValueError(f"Fault displacement mode mismatch for {parent_id}")
    if int(row["fault_interpolation_order"]) != config.fault_interpolation_order:
        raise ValueError(f"Fault interpolation order mismatch for {parent_id}")
    expected_angle_mode = (
        config.fault_angle_displacement_mode if fault_enabled else "none"
    )
    if row["fault_angle_displacement_mode"] != expected_angle_mode:
        raise ValueError(f"Fault angle displacement mode mismatch for {parent_id}")
    if (
        int(row["fault_angle_interpolation_order"])
        != config.fault_angle_interpolation_order
    ):
        raise ValueError(
            f"Fault angle interpolation order mismatch for {parent_id}"
        )
    if row["fault_boundary_mode"] != config.fault_boundary_mode:
        raise ValueError(f"Fault boundary mode mismatch for {parent_id}")
    if row["fault_angle_boundary_mode"] != config.fault_angle_boundary_mode:
        raise ValueError(f"Fault angle boundary mode mismatch for {parent_id}")
    expected_padding_x = config.fault_padding_x if fault_enabled else 0
    expected_padding_z = config.fault_padding_z if fault_enabled else 0
    if int(row["fault_padding_x"]) != expected_padding_x:
        raise ValueError(f"Fault horizontal padding mismatch for {parent_id}")
    if int(row["fault_padding_z"]) != expected_padding_z:
        raise ValueError(f"Fault vertical padding mismatch for {parent_id}")
    return parameters


def validate_revision_dataset(
    output_dir: str | Path,
    *,
    config: RevisionDatasetConfig,
) -> dict[str, Any]:
    """Validate parent isolation, window geometry, shards, and frozen counts."""

    root = Path(output_dir).expanduser().resolve()
    manifest = _read_csv(root / "manifest.csv")
    parent_manifest = _read_csv(root / "parents.csv")
    expected_coordinates = {
        (row, column)
        for row in range(0, PARENT_HEIGHT - config.patch_size + 1, config.stride)
        for column in range(
            0, PARENT_WIDTH - config.patch_size + 1, config.stride
        )
    }
    if len(expected_coordinates) != WINDOWS_PER_PARENT:
        raise AssertionError("Frozen window geometry no longer yields 50 windows")

    by_parent: dict[str, list[dict[str, str]]] = {}
    sample_ids: set[str] = set()
    split_to_parents: dict[str, set[str]] = {}
    angle_to_splits: dict[str, set[str]] = {}
    shard_to_rows: dict[str, list[dict[str, str]]] = {}
    for row in manifest:
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        by_parent.setdefault(row["parent_id"], []).append(row)
        split_to_parents.setdefault(row["split"], set()).add(row["parent_id"])
        angle_to_splits.setdefault(row["angle_map_id"], set()).add(row["split"])
        shard_to_rows.setdefault(row["shard"], []).append(row)
        if row["config_hash"] != config.config_hash:
            raise ValueError(f"Config hash mismatch for {sample_id}")
        if (
            row["dtype"] != config.dtype
            or row["angle_unit"] != config.angle_unit
            or row["angle_convention"] != config.angle_convention
        ):
            raise ValueError(f"Storage metadata mismatch for {sample_id}")

    parent_sets = list(split_to_parents.items())
    for left_index, (left_name, left) in enumerate(parent_sets):
        for right_name, right in parent_sets[left_index + 1 :]:
            overlap = left & right
            if overlap:
                preview = sorted(overlap)[:3]
                raise ValueError(
                    f"Parent leakage between {left_name} and {right_name}: {preview}"
                )

    leaking_angles = sorted(
        angle_id for angle_id, names in angle_to_splits.items() if len(names) > 1
    )
    if leaking_angles:
        raise ValueError(f"Angle-map leakage across splits: {leaking_angles[:3]}")

    parent_rows_by_id: dict[str, dict[str, str]] = {}
    seed_pairs: set[tuple[int, int]] = set()
    for row in parent_manifest:
        parent_id = row["parent_id"]
        if parent_id in parent_rows_by_id:
            raise ValueError(f"Duplicate parent row: {parent_id}")
        parent_rows_by_id[parent_id] = row
        seed_pair = (int(row["geometry_seed"]), int(row["simulation_seed"]))
        if seed_pair in seed_pairs:
            raise ValueError(f"Duplicate parent seed pair: {seed_pair}")
        seed_pairs.add(seed_pair)
        if row["config_hash"] != config.config_hash:
            raise ValueError(f"Parent config hash mismatch: {parent_id}")
    if set(parent_rows_by_id) != set(by_parent):
        raise ValueError("parents.csv and manifest.csv contain different parent IDs")

    fault_category_counts: dict[str, dict[str, int]] = {}
    for parent_id, rows in by_parent.items():
        if len(rows) != WINDOWS_PER_PARENT:
            raise ValueError(f"{parent_id} has {len(rows)} windows, expected 50")
        coordinates = {
            (int(row["crop_row"]), int(row["crop_column"])) for row in rows
        }
        if coordinates != expected_coordinates:
            raise ValueError(f"Window coordinates are incomplete for {parent_id}")
        for column in (
            "split",
            "scenario",
            "ood_condition",
            "ood_parameter",
            "ood_side",
            "geometry_seed",
            "simulation_seed",
            "learning_curve_min",
            "carrier_length_factor",
            "amplitude",
            "wavelength",
            "amplitude_modulation",
            "amplitude_modulation_wavelength",
            "thickness",
            "thickness_modulation",
            "thickness_modulation_wavelength",
            "fold_axial_plane_tilt_degrees",
            "fault_enabled",
            "fault_center_x",
            "fault_throw",
            "fault_dip_degrees",
            "fault_dip_direction",
            "fault_type",
            "fault_influence_half_width",
            "fault_drag_fraction",
            "fault_slip",
            "fault_heave",
            "fault_displacement_mode",
            "fault_interpolation_order",
            "fault_angle_displacement_mode",
            "fault_angle_interpolation_order",
            "fault_boundary_mode",
            "fault_angle_boundary_mode",
            "fault_padding_x",
            "fault_padding_z",
            "fftma_range_major",
            "fftma_range_minor",
            "fftma_exponent_parameter",
            "fftma_window_radius",
            "angle_convention",
            "shard",
            "config_hash",
        ):
            if len({row[column] for row in rows}) != 1:
                raise ValueError(f"{column} varies within {parent_id}")
        first = rows[0]
        parameters = _validate_parent_parameters(parent_id, first, config)
        if parameters.fault_enabled:
            category_group = (
                f"{first['split']}:"
                f"{first['ood_condition'] or 'id'}"
            )
            category_counts = fault_category_counts.setdefault(
                category_group,
                {
                    "normal": 0,
                    "reverse": 0,
                    "left_dipping": 0,
                    "right_dipping": 0,
                    "normal_left": 0,
                    "normal_right": 0,
                    "reverse_left": 0,
                    "reverse_right": 0,
                },
            )
            category_counts[parameters.fault_type] += 1
            category_counts[f"{parameters.fault_dip_direction}_dipping"] += 1
            category_counts[
                f"{parameters.fault_type}_{parameters.fault_dip_direction}"
            ] += 1
        fault_mask = fault_influence_mask(parameters)
        visible_count = 0
        for row in rows:
            crop_row = int(row["crop_row"])
            crop_column = int(row["crop_column"])
            expected_visible = bool(
                fault_mask[
                    crop_row : crop_row + config.patch_size,
                    crop_column : crop_column + config.patch_size,
                ].any()
            )
            actual_visible = bool(int(row["fault_visible"]))
            if actual_visible != expected_visible:
                raise ValueError(f"fault_visible mismatch for {row['sample_id']}")
            visible_count += int(actual_visible)
        parent_row = parent_rows_by_id[parent_id]
        if int(parent_row["fault_visible_windows"]) != visible_count:
            raise ValueError(f"Parent fault-visible count mismatch: {parent_id}")

    for group, counts in fault_category_counts.items():
        if abs(counts["normal"] - counts["reverse"]) > 1:
            raise ValueError(f"Fault-type imbalance in {group}: {counts}")
        if abs(counts["left_dipping"] - counts["right_dipping"]) > 1:
            raise ValueError(f"Fault-direction imbalance in {group}: {counts}")
        combination_counts = [
            counts["normal_left"],
            counts["normal_right"],
            counts["reverse_left"],
            counts["reverse_right"],
        ]
        if max(combination_counts) - min(combination_counts) > 1:
            raise ValueError(f"Fault-combination imbalance in {group}: {counts}")

    for relative, rows in shard_to_rows.items():
        path = root / Path(relative)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        expected_shape = (
            len(rows),
            2,
            config.patch_size,
            config.patch_size,
        )
        if tuple(array.shape) != expected_shape:
            raise ValueError(
                f"Shard shape mismatch for {relative}: {array.shape} != {expected_shape}"
            )
        if array.dtype != np.float32:
            raise ValueError(f"Shard {relative} is {array.dtype}, expected float32")
        indices = sorted(int(row["shard_index"]) for row in rows)
        if indices != list(range(len(rows))):
            raise ValueError(f"Shard indices are not contiguous for {relative}")
        if not np.isfinite(array).all():
            raise ValueError(f"Shard contains non-finite values: {relative}")
        angle_values = array[:, 0]
        if float(angle_values.min()) < -np.pi / 2 or float(
            angle_values.max()
        ) >= np.pi / 2:
            raise ValueError(f"Angle range violation in shard: {relative}")
        shard_parents: dict[str, dict[tuple[int, int], int]] = {}
        for row in rows:
            shard_parents.setdefault(row["parent_id"], {})[
                (int(row["crop_row"]), int(row["crop_column"]))
            ] = int(row["shard_index"])
        overlap = config.patch_size - config.stride
        for parent_id, coordinate_indices in shard_parents.items():
            origin = coordinate_indices[(0, 0)]
            right = coordinate_indices[(0, config.stride)]
            down = coordinate_indices[(config.stride, 0)]
            if not np.array_equal(
                array[origin, :, :, config.stride :],
                array[right, :, :, :overlap],
            ):
                raise ValueError(f"Horizontal parent-field overlap mismatch: {parent_id}")
            if not np.array_equal(
                array[origin, :, config.stride :, :],
                array[down, :, :overlap, :],
            ):
                raise ValueError(f"Vertical parent-field overlap mismatch: {parent_id}")
        complete_path = path.with_suffix(".complete.json")
        if not complete_path.is_file():
            raise ValueError(f"Missing shard completion record: {relative}")
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if (
            complete.get("config_hash") != config.config_hash
            or int(complete.get("windows", -1)) != len(rows)
            or complete.get("shape") != list(expected_shape)
            or complete.get("dtype") != "float32"
        ):
            raise ValueError(f"Invalid shard completion record: {relative}")

    expected_by_split_scenario: dict[tuple[str, str], int] = {}
    for partition in frozen_partitions(config):
        key = (partition.split, partition.scenario)
        expected_by_split_scenario[key] = (
            expected_by_split_scenario.get(key, 0) + partition.parent_count
        )
    actual_by_split_scenario: dict[tuple[str, str], int] = {}
    for row in parent_manifest:
        key = (row["split"], row["scenario"])
        actual_by_split_scenario[key] = actual_by_split_scenario.get(key, 0) + 1
    if actual_by_split_scenario != expected_by_split_scenario:
        raise ValueError(
            "Parent counts differ from the frozen profile: "
            f"actual={actual_by_split_scenario}, expected={expected_by_split_scenario}"
        )

    actual_learning_curve: dict[str, int] = {}
    for row in parent_manifest:
        tier = row["learning_curve_min"]
        if row["split"] == "train":
            actual_learning_curve[tier] = actual_learning_curve.get(tier, 0) + 1
        elif tier:
            raise ValueError("A non-training parent has a learning-curve tier")
    per_scenario = config.train_parents_per_scenario
    expected_learning_curve = {
        "5k": 2 * min(per_scenario, 50),
        "10k": 2 * max(min(per_scenario, 100) - 50, 0),
        "20k": 2 * max(per_scenario - 100, 0),
    }
    expected_learning_curve = {
        key: value for key, value in expected_learning_curve.items() if value
    }
    if actual_learning_curve != expected_learning_curve:
        raise ValueError(
            "Learning-curve nesting differs from frozen counts: "
            f"actual={actual_learning_curve}, expected={expected_learning_curve}"
        )

    ood_condition_counts: dict[str, int] = {}
    for row in parent_manifest:
        if row["split"] == "parameter_ood":
            key = f"{row['scenario']}:{row['ood_condition']}"
            ood_condition_counts[key] = ood_condition_counts.get(key, 0) + 1
    if config.ood_parents_per_condition:
        expected_conditions = len(FOLD_OOD_CONDITIONS) + len(
            FOLD_OOD_CONDITIONS + FAULT_OOD_CONDITIONS
        )
        if len(ood_condition_counts) != expected_conditions:
            raise ValueError("OOD condition count differs from the frozen 38 conditions")
        bad = {
            key: count
            for key, count in ood_condition_counts.items()
            if count != config.ood_parents_per_condition
        }
        if bad:
            raise ValueError(f"OOD parent counts differ from frozen values: {bad}")

    validation = {
        "status": "pass",
        "config_hash": config.config_hash,
        "parent_count": len(parent_manifest),
        "window_count": len(manifest),
        "shard_count": len(shard_to_rows),
        "parents_by_split_scenario": {
            f"{split_name}:{scenario}": count
            for (split_name, scenario), count in sorted(
                actual_by_split_scenario.items()
            )
        },
        "ood_condition_count": len(ood_condition_counts),
        "learning_curve_parent_membership": actual_learning_curve,
        "fault_category_counts": fault_category_counts,
        "windows_per_parent": WINDOWS_PER_PARENT,
        "dtype": "float32",
    }
    _write_json(root / "validation.json", validation)
    return validation


def plot_qc_models(
    output_dir: str | Path,
    *,
    expected: int = 3,
) -> list[Path]:
    """Plot three parent angle/field pairs per scenario with common scales."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    root = Path(output_dir).expanduser().resolve()
    raw_dir = root / "qc" / "raw"
    figure_dir = root / "qc" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    raw_files = {
        scenario: sorted(raw_dir.glob(f"{scenario}_*.npz"))[:expected]
        for scenario in ("fold", "fold_fault")
    }
    for scenario, files in raw_files.items():
        if len(files) != expected:
            raise ValueError(
                f"Expected {expected} QC parents for {scenario}, found {len(files)}"
            )

    all_fields = []
    for files in raw_files.values():
        for path in files:
            with np.load(path, allow_pickle=False) as payload:
                all_fields.append(np.asarray(payload["field"], dtype=np.float32))
    field_limit = float(np.quantile(np.abs(np.concatenate(
        [field.ravel() for field in all_fields]
    )), 0.995))
    field_limit = max(field_limit, 1e-6)

    outputs: list[Path] = []
    metadata: dict[str, Any] = {
        "angle_scale_degrees": [-90.0, 90.0],
        "field_scale": [-field_limit, field_limit],
        "scenarios": {},
    }
    for scenario, files in raw_files.items():
        fig, axes = plt.subplots(
            expected,
            2,
            figsize=(14.5, 3.75 * expected),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        axes = np.atleast_2d(axes)
        angle_image = None
        field_image = None
        scenario_records = []
        for row, path in enumerate(files):
            with np.load(path, allow_pickle=False) as payload:
                angle = np.asarray(payload["angle"], dtype=np.float32)
                field = np.asarray(payload["field"], dtype=np.float32)
                parent_id = str(payload["parent_id"].item())
                parameters = FoldParameters(
                    **json.loads(str(payload["parameters_json"].item()))
                )
            angle_image = axes[row, 0].imshow(
                np.rad2deg(angle),
                origin="lower",
                extent=(0, 300, -100, 100),
                cmap="twilight_shifted",
                vmin=-90,
                vmax=90,
                aspect="auto",
                interpolation="nearest",
            )
            field_image = axes[row, 1].imshow(
                field,
                origin="lower",
                extent=(0, 300, -100, 100),
                cmap="RdBu_r",
                vmin=-field_limit,
                vmax=field_limit,
                aspect="auto",
                interpolation="nearest",
            )
            if parameters.fault_enabled:
                z = np.linspace(-100.0, 100.0, 201)
                x = fault_line_columns(parameters, z)
                zone_boundaries = (
                    fault_zone_boundary_columns(parameters, z, side=-1),
                    fault_zone_boundary_columns(parameters, z, side=1),
                )
                for fault_axis in axes[row]:
                    line = fault_axis.plot(
                        x,
                        z,
                        color="white",
                        linewidth=1.2,
                        linestyle="--",
                    )[0]
                    line.set_path_effects(
                        [
                            patheffects.Stroke(
                                linewidth=2.4, foreground="#222222"
                            ),
                            patheffects.Normal(),
                        ]
                    )
                    for boundary_x in zone_boundaries:
                        boundary = fault_axis.plot(
                            boundary_x,
                            z,
                            color="#fbbf24",
                            linewidth=1.0,
                            linestyle=":",
                        )[0]
                        boundary.set_path_effects(
                            [
                                patheffects.Stroke(
                                    linewidth=2.0, foreground="#222222"
                                ),
                                patheffects.Normal(),
                            ]
                        )
            axes[row, 0].set_title(
                f"Model {row + 1}: angle map\n"
                f"A={parameters.amplitude:.1f} m, "
                f"wavelength={parameters.wavelength:.1f} m, "
                f"axial-plane tilt="
                f"{parameters.fold_axial_plane_tilt_degrees:+.1f} deg",
                fontsize=10,
            )
            field_title = (
                f"Model {row + 1}: FFT-MA field\n"
                f"mean={field.mean():.2f}, SD={field.std():.2f}"
            )
            if parameters.fault_enabled:
                field_title += (
                    f"\n{parameters.fault_type}, "
                    f"{parameters.fault_dip_direction}-dipping, "
                    f"dip={parameters.fault_dip_degrees:.1f} deg, "
                    f"throw={parameters.fault_throw:.1f} m, "
                    f"heave={fault_heave(parameters):.1f} m\n"
                    f"zone half-width="
                    f"{parameters.fault_influence_half_width:.1f} m, "
                    f"drag={parameters.fault_drag_fraction:.2f}"
                )
            axes[row, 1].set_title(field_title, fontsize=10)
            axes[row, 0].set_ylabel("Elevation z\n(m; upward)")
            for axis in axes[row]:
                axis.set_xlim(0, 300)
                axis.set_ylim(-100, 100)
                axis.tick_params(labelsize=8)
            scenario_records.append(
                {"parent_id": parent_id, "parameters": parameters.to_dict()}
            )
        axes[-1, 0].set_xlabel("x (m)")
        axes[-1, 1].set_xlabel("x (m)")
        title = "Fold parent-model quality check"
        if scenario == "fold_fault":
            title = "Fold + fault parent-model quality check"
        fig.suptitle(title, fontsize=14, color="#222222")
        if angle_image is not None:
            colorbar = fig.colorbar(
                angle_image, ax=axes[:, 0].tolist(), shrink=0.82, pad=0.02
            )
            colorbar.set_label("Dip angle (degrees)\n+ falls left-to-right")
        if field_image is not None:
            colorbar = fig.colorbar(
                field_image, ax=axes[:, 1].tolist(), shrink=0.82, pad=0.02
            )
            colorbar.set_label("FFT-MA value")
        target = figure_dir / f"{scenario}_qc_3_parents.png"
        fig.savefig(target, dpi=180, facecolor="white")
        plt.close(fig)
        outputs.append(target)
        metadata["scenarios"][scenario] = scenario_records
    displacement_path = plot_fault_displacement_qc(
        root,
        files=raw_files["fold_fault"],
    )
    outputs.append(displacement_path)
    metadata["fault_displacement_figure"] = str(displacement_path)
    _write_json(root / "qc" / "qc_summary.json", metadata)
    return outputs


def plot_fault_displacement_qc(
    output_dir: str | Path,
    *,
    files: list[Path],
) -> Path:
    """Plot conditional angle, pre-fault field, and displaced field together."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    root = Path(output_dir).expanduser().resolve()
    figure_dir = root / "qc" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, FoldParameters]] = []
    for path in files:
        with np.load(path, allow_pickle=False) as payload:
            if "base_field" not in payload:
                raise ValueError(f"QC file lacks base_field: {path}")
            records.append(
                (
                    np.asarray(payload["angle"], dtype=np.float32),
                    np.asarray(payload["base_field"], dtype=np.float32),
                    np.asarray(payload["field"], dtype=np.float32),
                    FoldParameters(
                        **json.loads(str(payload["parameters_json"].item()))
                    ),
                )
            )
    field_limit = float(
        np.quantile(
            np.abs(
                np.concatenate(
                    [
                        field.ravel()
                        for _, base_field, displaced_field, _ in records
                        for field in (base_field, displaced_field)
                    ]
                )
            ),
            0.995,
        )
    )
    field_limit = max(field_limit, 1e-6)
    fig, axes = plt.subplots(
        len(records),
        4,
        figsize=(20.5, 3.8 * len(records)),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    angle_image = None
    field_image = None
    for row, (angle, base_field, displaced_field, parameters) in enumerate(records):
        angle_image = axes[row, 0].imshow(
            np.rad2deg(angle),
            origin="lower",
            extent=(0, 300, -100, 100),
            cmap="twilight_shifted",
            vmin=-90,
            vmax=90,
            aspect="auto",
            interpolation="nearest",
        )
        for column, field in enumerate((base_field, displaced_field), start=1):
            field_image = axes[row, column].imshow(
                field,
                origin="lower",
                extent=(0, 300, -100, 100),
                cmap="RdBu_r",
                vmin=-field_limit,
                vmax=field_limit,
                aspect="auto",
                interpolation="nearest",
            )

        (
            base_x,
            base_z,
            footwall_x,
            footwall_z,
            hanging_wall_x,
            hanging_wall_z,
        ) = faulted_fold_layer_branches(parameters)
        layer_indices = tuple(range(20, 81, 10))
        layer_colors = plt.get_cmap("Dark2").resampled(len(layer_indices))
        for color_index, layer_index in enumerate(layer_indices):
            color = layer_colors(color_index)
            before_line = axes[row, 1].plot(
                base_x[layer_index],
                base_z[layer_index],
                color=color,
                linewidth=0.9,
                alpha=0.92,
            )[0]
            before_line.set_path_effects(
                [
                    patheffects.Stroke(linewidth=1.7, foreground="#111827"),
                    patheffects.Normal(),
                ]
            )
            for branch_x, branch_z in (
                (footwall_x[layer_index], footwall_z[layer_index]),
                (hanging_wall_x[layer_index], hanging_wall_z[layer_index]),
            ):
                after_line = axes[row, 2].plot(
                    branch_x,
                    branch_z,
                    color=color,
                    linewidth=0.9,
                    alpha=0.92,
                )[0]
                after_line.set_path_effects(
                    [
                        patheffects.Stroke(
                            linewidth=1.7, foreground="#111827"
                        ),
                        patheffects.Normal(),
                    ]
                )

        z_coordinates = np.linspace(-100.0, 100.0, 201)
        x_coordinates = fault_line_columns(parameters, z_coordinates)
        zone_boundaries = (
            fault_zone_boundary_columns(parameters, z_coordinates, side=-1),
            fault_zone_boundary_columns(parameters, z_coordinates, side=1),
        )
        for column, axis in enumerate(axes[row, :3]):
            line = axis.plot(
                x_coordinates,
                z_coordinates,
                color="white",
                linewidth=1.2,
                linestyle="--" if column != 1 else ":",
            )[0]
            line.set_path_effects(
                [
                    patheffects.Stroke(linewidth=2.4, foreground="#222222"),
                    patheffects.Normal(),
                ]
            )
            for boundary_x in zone_boundaries:
                boundary = axis.plot(
                    boundary_x,
                    z_coordinates,
                    color="#fbbf24",
                    linewidth=1.0,
                    linestyle=":",
                )[0]
                boundary.set_path_effects(
                    [
                        patheffects.Stroke(
                            linewidth=2.0, foreground="#222222"
                        ),
                        patheffects.Normal(),
                    ]
                )
            left = max(0.0, parameters.fault_center_x - 90.0)
            right = min(300.0, parameters.fault_center_x + 90.0)
            axis.set_xlim(left, right)
            axis.set_ylim(-100, 100)
            axis.tick_params(labelsize=8)

        axes[row, 0].set_title(
            f"Model {row + 1}: conditional angle map\n"
            f"axial-plane tilt="
            f"{parameters.fold_axial_plane_tilt_degrees:+.1f} deg",
            fontsize=10,
        )
        axes[row, 1].set_title(
            "Before faulting: continuous field + matching horizons",
            fontsize=10,
        )
        axes[row, 2].set_title(
            f"After rigid + opposed localized drag: {parameters.fault_type}, "
            f"{parameters.fault_dip_direction}-dipping\n"
            f"dip={parameters.fault_dip_degrees:.1f} deg, "
            f"throw={parameters.fault_throw:.1f} m, "
            f"heave={fault_heave(parameters):.1f} m\n"
            f"zone half-width={parameters.fault_influence_half_width:.1f} m, "
            f"drag={parameters.fault_drag_fraction:.2f}",
            fontsize=10,
        )
        normalized_distance = np.linspace(-1.2, 1.2, 481)
        drag_weight = np.zeros_like(normalized_distance)
        inside = np.abs(normalized_distance) < 1.0
        drag_weight[inside] = (
            1.0 - np.abs(normalized_distance[inside])
        ) ** 2
        normalized_gradient_magnitude = np.zeros_like(normalized_distance)
        normalized_gradient_magnitude[inside] = (
            2.0
            * parameters.fault_drag_fraction
            * (1.0 - np.abs(normalized_distance[inside]))
        )
        footwall = normalized_distance < 0.0
        hanging_wall = ~footwall
        slip_sign = float(np.sign(fault_slip(parameters)))
        normalized_drag = (
            slip_sign
            * parameters.fault_drag_fraction
            * drag_weight
            * np.where(hanging_wall, -1.0, 1.0)
        )
        profile_axis = axes[row, 3]
        profile_axis.plot(
            normalized_distance[footwall],
            normalized_drag[footwall],
            color="#2563eb",
            linewidth=2.2,
            label="Footwall drag",
        )
        profile_axis.plot(
            normalized_distance[hanging_wall],
            normalized_drag[hanging_wall],
            color="#dc2626",
            linewidth=2.2,
            label="Hanging-wall drag",
        )
        profile_axis.axhline(0.0, color="#374151", linewidth=0.8)
        profile_axis.axvline(
            0.0, color="#111827", linewidth=1.1, linestyle="--"
        )
        for boundary in (-1.0, 1.0):
            profile_axis.axvline(
                boundary, color="#d97706", linewidth=1.0, linestyle=":"
            )
        profile_axis.set_xlim(-1.2, 1.2)
        profile_axis.set_ylim(-0.39, 0.39)
        profile_axis.grid(axis="y", color="#d1d5db", linewidth=0.6)
        profile_axis.tick_params(labelsize=8)
        profile_axis.set_title(
            "Localized drag and one-sided gradient\n"
            "gradient: maximum at trace, zero at bounds",
            fontsize=10,
        )
        profile_axis.set_ylabel(
            "Signed drag / |rigid slip|\n"
            "+ along positive fault tangent",
            fontsize=8,
        )
        gradient_axis = profile_axis.twinx()
        gradient_line = gradient_axis.plot(
            normalized_distance,
            normalized_gradient_magnitude,
            color="#111827",
            linewidth=1.8,
            linestyle="--",
            label="One-sided |drag gradient|",
        )[0]
        gradient_axis.set_ylim(0.0, 0.75)
        gradient_axis.tick_params(labelsize=8, colors="#111827")
        gradient_axis.set_ylabel(
            "W |d(drag)/dd| / |rigid slip|",
            fontsize=8,
            color="#111827",
        )
        if row == 0:
            handles, labels = profile_axis.get_legend_handles_labels()
            profile_axis.legend(
                handles + [gradient_line],
                labels + [gradient_line.get_label()],
                loc="upper right",
                fontsize=7,
                frameon=True,
            )
        axes[row, 0].set_ylabel("Elevation z\n(m; upward)")
    for axis in axes[-1, :3]:
        axis.set_xlabel("x (m)")
    axes[-1, 3].set_xlabel("Signed normal distance d / W")
    if angle_image is not None:
        colorbar = fig.colorbar(
            angle_image, ax=axes[:, 0].tolist(), shrink=0.82, pad=0.02
        )
        colorbar.set_label("Dip angle (degrees)\n+ falls left-to-right")
    if field_image is not None:
        colorbar = fig.colorbar(
            field_image,
            ax=axes[:, 1:3].ravel().tolist(),
            shrink=0.82,
            pad=0.02,
        )
        colorbar.set_label("FFT-MA value")
    fig.suptitle(
        "Fault quality check: same colored horizons before/after; opposed "
        "two-wall drag; distributed gradient peaks at trace and vanishes at "
        "bounds",
        fontsize=14,
        color="#222222",
    )
    target = figure_dir / "fault_displacement_qc_3_parents.png"
    fig.savefig(target, dpi=190, facecolor="white")
    plt.close(fig)
    return target


def plot_angle_convention_qc(
    output_dir: str | Path,
    *,
    simulator: LocalFFTMA,
    device: torch.device,
) -> Path:
    """Visualize the frozen -30/0/+30 degree FFT-MA convention.

    The vertical plotting coordinate is elevation (positive upward), while the
    angle itself is defined using depth positive downward. This makes positive
    angles fall and negative angles rise from left to right on the page.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    root = Path(output_dir).expanduser().resolve()
    figure_dir = root / "qc" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    angle_degrees = (-30.0, 0.0, 30.0)
    seeds = (730, 731, 732)
    labels = (
        "rises left-to-right",
        "horizontal",
        "falls left-to-right",
    )

    correlations: list[np.ndarray] = []
    fields: list[np.ndarray] = []
    with torch.no_grad():
        for angle_degrees_value, seed in zip(angle_degrees, seeds, strict=True):
            angle_radians = float(np.deg2rad(angle_degrees_value))
            angle_value = torch.tensor(
                [angle_radians], dtype=torch.float32, device=device
            )
            correlation = simulator._autocorrelation(angle_value)[0]
            correlations.append(correlation.detach().cpu().numpy())

            constant_map = torch.full(
                (PATCH_SIZE, PATCH_SIZE),
                angle_radians,
                dtype=torch.float32,
                device=device,
            )
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            field = simulator(constant_map, generator=generator)
            fields.append(field.detach().cpu().numpy())

    field_limit = float(
        np.quantile(
            np.abs(np.concatenate([field.ravel() for field in fields])),
            0.995,
        )
    )
    field_limit = max(field_limit, 1e-6)
    radius = simulator.window_radius
    fig, axes = plt.subplots(
        len(angle_degrees),
        3,
        figsize=(13.5, 10.0),
        constrained_layout=True,
    )
    correlation_image = None
    field_image = None

    for row, (angle_value, label, correlation, field) in enumerate(
        zip(angle_degrees, labels, correlations, fields, strict=True)
    ):
        angle_radians = np.deg2rad(angle_value)
        axis = axes[row, 0]
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.axhline(0.5, color="#d0d5dd", linewidth=0.8, zorder=0)
        x_line = np.asarray([0.12, 0.88])
        elevation_line = 0.5 - np.tan(angle_radians) * (x_line - 0.5)
        axis.annotate(
            "",
            xy=(x_line[1], elevation_line[1]),
            xytext=(x_line[0], elevation_line[0]),
            arrowprops={
                "arrowstyle": "->",
                "color": "#175cd3",
                "linewidth": 3.0,
            },
        )
        axis.text(0.04, 0.5, "Left", ha="left", va="bottom", fontsize=9)
        axis.text(0.96, 0.5, "Right", ha="right", va="bottom", fontsize=9)
        axis.text(0.5, 0.96, "Up", ha="center", va="top", fontsize=9)
        axis.text(0.5, 0.04, "Down", ha="center", va="bottom", fontsize=9)
        axis.set_title(
            f"angle = {angle_value:+.0f}°\n{label}",
            fontsize=11,
            fontweight="bold",
        )

        correlation_axis = axes[row, 1]
        correlation_image = correlation_axis.imshow(
            correlation,
            origin="lower",
            extent=(-radius, radius, -radius, radius),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
            interpolation="nearest",
        )
        correlation_axis.set_xlabel("Horizontal offset Δx")
        correlation_axis.set_ylabel("Elevation offset Δz (upward)")
        correlation_axis.set_title("Theoretical autocorrelation", fontsize=10)

        field_axis = axes[row, 2]
        field_image = field_axis.imshow(
            field,
            origin="lower",
            extent=(0, PATCH_SIZE - 1, 0, PATCH_SIZE - 1),
            cmap="RdBu_r",
            vmin=-field_limit,
            vmax=field_limit,
            aspect="equal",
            interpolation="nearest",
        )
        reference_x = np.asarray([10.0, PATCH_SIZE - 11.0])
        reference_z = (
            (PATCH_SIZE - 1) / 2.0
            - np.tan(angle_radians)
            * (reference_x - (PATCH_SIZE - 1) / 2.0)
        )
        reference_line = field_axis.plot(
            reference_x,
            reference_z,
            color="white",
            linewidth=1.3,
            linestyle="--",
        )[0]
        reference_line.set_path_effects(
            [
                patheffects.Stroke(linewidth=2.5, foreground="#111827"),
                patheffects.Normal(),
            ]
        )
        field_axis.set_xlabel("x (rightward)")
        field_axis.set_ylabel("Elevation z (upward)")
        field_axis.set_title("Seeded FFT-MA realization", fontsize=10)

    if correlation_image is not None:
        correlation_colorbar = fig.colorbar(
            correlation_image, ax=axes[:, 1].tolist(), shrink=0.80, pad=0.02
        )
        correlation_colorbar.set_label("Autocorrelation")
    if field_image is not None:
        field_colorbar = fig.colorbar(
            field_image, ax=axes[:, 2].tolist(), shrink=0.80, pad=0.02
        )
        field_colorbar.set_label("FFT-MA value")
    fig.suptitle(
        "Frozen angle convention: 0° horizontal; + down to the right; − up to the right",
        fontsize=14,
        color="#222222",
    )
    target = figure_dir / "angle_convention_qc.png"
    fig.savefig(target, dpi=200, facecolor="white")
    plt.close(fig)
    _write_json(
        root / "qc" / "angle_convention_qc.json",
        {
            "status": "awaiting_author_visual_approval",
            "angle_unit": "degree_axial_for_visualization",
            "angle_convention": ANGLE_CONVENTION,
            "angles_degrees": list(angle_degrees),
            "expected_visual_directions": list(labels),
            "seeds": list(seeds),
            "figure": str(target),
        },
    )
    return target
