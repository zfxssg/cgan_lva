"""Versioned real-data stochastic acoustic-impedance application.

The workflow deliberately separates four stages:

``audit``
    Verify immutable inputs, build the pixel-coordinate angle map, construct
    the 10-Hz background, and calibrate the three in-domain wells.
``pilot``
    Generate three realizations per method and stop for visual approval.
``full``
    Reuse the pilot realizations and complete 30 realizations per method.
``evaluate``
    Build ensemble, spatial-statistical, well, and forward-seismic summaries.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .metrics import axial_angular_error
from .models import Generator, configure_generator_inference
from .simulations import LocalFFTMA, dss_la_unconditional
from .utils import resolve_device, seed_everything


CODE_VERSION = "0.16.0"
METHODS = ("dssla", "fftma", "cgan")
PILOT_STAGE = "pilot"
FULL_STAGE = "full"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def _write_csv(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> Path:
    records = list(rows)
    if not records and fieldnames is None:
        raise ValueError("fieldnames are required when writing an empty CSV")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    columns = fieldnames or list(records[0])
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(_json_ready(records))
    os.replace(temporary, target)
    return target


def _save_npy(path: str | Path, array: np.ndarray) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
    os.replace(temporary, target)
    return target


def _save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, target)
    return target


def wrap_axial(angle: np.ndarray | float) -> np.ndarray:
    values = np.asarray(angle, dtype=np.float64)
    return (values + np.pi / 2.0) % np.pi - np.pi / 2.0


def gaussian_sigma_samples(cutoff_hz: float, sample_interval_seconds: float) -> float:
    """Sigma whose Gaussian amplitude response is -3 dB at ``cutoff_hz``."""

    if cutoff_hz <= 0.0 or sample_interval_seconds <= 0.0:
        raise ValueError("cutoff_hz and sample_interval_seconds must be positive")
    return math.sqrt(math.log(2.0)) / (
        2.0 * math.pi * cutoff_hz * sample_interval_seconds
    )


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, values, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def gaussian_lowpass_masked(
    values: np.ndarray,
    valid_mask: np.ndarray,
    sigma_samples: float,
) -> np.ndarray:
    """Gaussian low-pass each contiguous vertical valid segment independently."""

    from scipy.ndimage import gaussian_filter1d

    data = np.asarray(values, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if data.shape != mask.shape:
        raise ValueError("values and valid_mask must have identical shapes")
    squeezed = data.ndim == 1
    if squeezed:
        data = data[:, None]
        mask = mask[:, None]
    if data.ndim != 2:
        raise ValueError("masked Gaussian filtering expects [time] or [time, trace]")
    output = np.full(data.shape, np.nan, dtype=np.float64)
    for trace_index in range(data.shape[1]):
        for start, stop in _contiguous_runs(mask[:, trace_index]):
            segment = data[start:stop, trace_index]
            if not np.isfinite(segment).all():
                raise ValueError("valid filter segments must contain only finite values")
            output[start:stop, trace_index] = gaussian_filter1d(
                segment,
                sigma=float(sigma_samples),
                mode="reflect",
            )
    return output[:, 0] if squeezed else output


def gaussian_highpass(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Zero-phase vertical high-pass for a complete one- or multi-trace array."""

    from scipy.ndimage import gaussian_filter1d

    data = np.asarray(values, dtype=np.float64)
    if data.ndim not in (1, 2, 3, 4):
        raise ValueError("Expected an array with a vertical axis at -2 or 0")
    axis = 0 if data.ndim <= 2 else -2
    return data - gaussian_filter1d(
        data,
        sigma=float(sigma_samples),
        axis=axis,
        mode="reflect",
    )


def structure_tensor_time_down(
    field: np.ndarray,
    *,
    gradient_sigma: float,
    tensor_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return axial tangent angles for arrays whose rows increase with time/depth."""

    from scipy.ndimage import gaussian_filter

    image = np.asarray(field, dtype=np.float64).squeeze()
    if image.ndim != 2:
        raise ValueError("field must be two-dimensional")
    smoothed = gaussian_filter(image, float(gradient_sigma))
    gradient_y, gradient_x = np.gradient(smoothed)
    j_xx = gaussian_filter(gradient_x * gradient_x, float(tensor_sigma))
    j_yy = gaussian_filter(gradient_y * gradient_y, float(tensor_sigma))
    j_xy = gaussian_filter(gradient_x * gradient_y, float(tensor_sigma))
    normal = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy)
    tangent = wrap_axial(normal + np.pi / 2.0)
    discriminant = np.sqrt((j_xx - j_yy) ** 2 + 4.0 * j_xy**2)
    coherence = discriminant / (j_xx + j_yy + 1e-12)
    return tangent.astype(np.float32), coherence.astype(np.float32)


def multiscale_structure_tensor_time_down(
    field: np.ndarray,
    scales: Iterable[Iterable[float]],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    angles: list[np.ndarray] = []
    coherences: list[np.ndarray] = []
    vector = np.zeros(np.asarray(field).shape, dtype=np.complex128)
    total_weight = np.zeros(np.asarray(field).shape, dtype=np.float64)
    for scale in scales:
        gradient_sigma, tensor_sigma = (float(item) for item in scale)
        angle, coherence = structure_tensor_time_down(
            field,
            gradient_sigma=gradient_sigma,
            tensor_sigma=tensor_sigma,
        )
        angles.append(angle)
        coherences.append(coherence)
        vector += coherence * np.exp(2j * angle)
        total_weight += coherence
    blended = 0.5 * np.angle(vector)
    consensus = np.abs(vector) / np.maximum(total_weight, 1e-12)
    fallback = angles[-1]
    blended = np.where(total_weight > 1e-12, blended, fallback)
    return (
        blended.astype(np.float32),
        consensus.astype(np.float32),
        angles,
        coherences,
    )


def model_coordinate_adapter(array_time_down: np.ndarray) -> np.ndarray:
    """Map time-down data to the frozen elevation-up model array convention."""

    return np.flip(np.asarray(array_time_down), axis=-2).copy()


def ricker_wavelet(
    dominant_frequency_hz: float,
    sample_interval_seconds: float,
    sample_count: int,
) -> np.ndarray:
    if sample_count < 3 or sample_count % 2 != 1:
        raise ValueError("Ricker sample_count must be an odd integer >= 3")
    center = sample_count // 2
    time = (
        np.arange(sample_count, dtype=np.float64) - float(center)
    ) * sample_interval_seconds
    argument = (np.pi * dominant_frequency_hz * time) ** 2
    wavelet = (1.0 - 2.0 * argument) * np.exp(-argument)
    wavelet /= np.max(np.abs(wavelet))
    return wavelet.astype(np.float64)


def final_impedance(
    background: np.ndarray,
    raw_standardized_field: np.ndarray,
    *,
    valid_mask: np.ndarray,
    physical_sigma: float,
    reference_scale: float,
    filter_sigma_samples: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    highpass = gaussian_highpass(
        np.asarray(raw_standardized_field, dtype=np.float64),
        filter_sigma_samples,
    )
    perturbation = physical_sigma * highpass / reference_scale
    result = np.full(np.asarray(background).shape, np.nan, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    result[mask] = np.asarray(background, dtype=np.float64)[mask] + perturbation[mask]
    return (
        highpass.astype(np.float32),
        perturbation.astype(np.float32),
        result.astype(np.float32),
    )


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_real_data_config(config_path: str | Path) -> tuple[dict[str, Any], dict[str, Path]]:
    source = Path(config_path).expanduser().resolve()
    config = _load_json(source)
    if int(config.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported real-data configuration schema")
    if str(config.get("code_version")) != CODE_VERSION:
        raise ValueError(
            f"Configuration requires code {config.get('code_version')}; "
            f"running {CODE_VERSION}"
        )
    base = source.parent
    data_dir = (base / config["data"]["directory_relative_to_config"]).resolve()
    paths = {
        "config": source,
        "data_dir": data_dir,
        "seismic": (data_dir / config["data"]["seismic_file"]).resolve(),
        "vp": (data_dir / config["data"]["vp_file"]).resolve(),
        "density": (data_dir / config["data"]["density_file"]).resolve(),
        "well_mapping": (
            data_dir / config["data"]["well_mapping_file"]
        ).resolve(),
        "reference_fields": (
            base / config["data"]["reference_fields_relative_to_config"]
        ).resolve(),
        "checkpoint": (
            base / config["data"]["checkpoint_relative_to_config"]
        ).resolve(),
        "output": (
            base / config["output"]["directory_relative_to_config"]
        ).resolve(),
    }
    for well in config["wells"]["used"]:
        paths[f"well:{well['name']}"] = (data_dir / well["file"]).resolve()
    for name, path in paths.items():
        if name != "output" and not path.is_file() and name != "data_dir":
            raise FileNotFoundError(path)
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    expected_checkpoint = config["data"]["checkpoint_sha256"].lower()
    observed_checkpoint = sha256_file(paths["checkpoint"])
    if observed_checkpoint != expected_checkpoint:
        raise ValueError(
            "Frozen checkpoint SHA-256 mismatch: "
            f"expected {expected_checkpoint}, observed {observed_checkpoint}"
        )
    return config, paths


def _input_identity(config: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        if name in {"output", "data_dir"}:
            continue
        files[name] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {
        "schema_version": 1,
        "code_version": CODE_VERSION,
        "created_at_utc": _utc_now(),
        "files": files,
        "frozen_domain": config["domain"],
        "frozen_methods": config["simulation"],
    }


def _identity_core(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in identity.items()
        if key not in {"created_at_utc"}
    }


def _runtime_environment() -> dict[str, Any]:
    gpu_devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpu_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "compute_capability": [
                        int(properties.major),
                        int(properties.minor),
                    ],
                }
            )
    return {
        "schema_version": 1,
        "created_at_utc": _utc_now(),
        "code_version": CODE_VERSION,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": (
            int(torch.backends.cudnn.version())
            if torch.backends.cudnn.is_available()
            else None
        ),
        "gpu_devices": gpu_devices,
    }


def _prepare_output_root(
    config: dict[str, Any],
    paths: dict[str, Path],
    *,
    stage: str,
    resume: bool,
) -> tuple[Path, dict[str, Any]]:
    root = paths["output"]
    current = _input_identity(config, paths)
    identity_path = root / "input_identity.json"
    if stage == "audit":
        if root.exists() and not resume:
            raise FileExistsError(
                f"Output already exists: {root}. Use --resume only for an "
                "identical interrupted or completed audit."
            )
        root.mkdir(parents=True, exist_ok=True)
        if identity_path.is_file():
            prior = _load_json(identity_path)
            if _identity_core(prior) != _identity_core(current):
                raise ValueError("Existing output identity does not match frozen inputs")
        else:
            _write_json(identity_path, current)
            _write_json(root / "resolved_config.json", config)
        environment_path = root / "runtime_environment.json"
        if not environment_path.is_file():
            _write_json(environment_path, _runtime_environment())
    else:
        if not identity_path.is_file():
            raise RuntimeError("Run the audit stage before later stages")
        prior = _load_json(identity_path)
        if _identity_core(prior) != _identity_core(current):
            raise ValueError("Input identity changed after audit")
    return root, current


def _state_path(root: Path) -> Path:
    return root / "state.json"


def _read_state(root: Path) -> dict[str, Any]:
    path = _state_path(root)
    if path.is_file():
        return _load_json(path)
    return {"schema_version": 1, "code_version": CODE_VERSION, "stages": {}}


def _set_stage_state(
    root: Path,
    stage: str,
    status: str,
    **details: Any,
) -> dict[str, Any]:
    state = _read_state(root)
    state["updated_at_utc"] = _utc_now()
    state.setdefault("stages", {})[stage] = {
        "status": status,
        "updated_at_utc": _utc_now(),
        **details,
    }
    _write_json(_state_path(root), state)
    return state


def _load_seismic(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    cdps = np.asarray([int(float(value)) for value in header[1:]], dtype=np.int32)
    matrix = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        dtype=np.float64,
        encoding="utf-8-sig",
    )
    times = matrix[:, 0]
    amplitudes = matrix[:, 1:]
    if amplitudes.shape != (times.size, cdps.size):
        raise ValueError("Seismic CSV header/data shape mismatch")
    if not np.isfinite(amplitudes).all():
        raise ValueError("Seismic data contain NaN or infinity")
    return times, cdps, amplitudes


def _load_inversion_grid(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = np.loadtxt(path, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 3:
        raise ValueError(f"Expected a three-column inversion table: {path}")
    trace = table[:, 0].astype(np.int64)
    time = -table[:, 1]
    order = np.lexsort((time, trace))
    trace = trace[order]
    time = time[order]
    values = table[order, 2]
    traces = np.unique(trace)
    times = np.unique(time)
    if table.shape[0] != traces.size * times.size:
        raise ValueError(f"Inversion table is not rectangular: {path}")
    expected_trace = np.repeat(traces, times.size)
    expected_time = np.tile(times, traces.size)
    if not np.array_equal(trace, expected_trace) or not np.allclose(
        time, expected_time
    ):
        raise ValueError(f"Inversion coordinates are incomplete or duplicated: {path}")
    return times, traces.astype(np.int32), values.reshape(traces.size, times.size).T


def _load_well_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times: list[float] = []
    impedance: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"time_ms", "P-Impedance"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"Missing time_ms or P-Impedance in {path}")
        for row in reader:
            try:
                time = float(row["time_ms"])
                value = float(row["P-Impedance"])
            except (TypeError, ValueError):
                continue
            if np.isfinite(time) and np.isfinite(value) and value > 0.0:
                times.append(time)
                impedance.append(value)
    if len(times) < 20:
        raise ValueError(f"Too few valid impedance samples in {path}")
    time_array = np.asarray(times, dtype=np.float64)
    impedance_array = np.asarray(impedance, dtype=np.float64)
    order = np.argsort(time_array)
    time_array = time_array[order]
    impedance_array = impedance_array[order]
    unique_time, unique_indices = np.unique(time_array, return_index=True)
    return unique_time, impedance_array[unique_indices]


def _anti_alias_well(
    time_ms: np.ndarray,
    impedance: np.ndarray,
    *,
    cutoff_hz: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import butter, sosfiltfilt

    median_step_ms = float(np.median(np.diff(time_ms)))
    if median_step_ms <= 0.0:
        raise ValueError("Well time samples must be strictly increasing")
    uniform_time = np.arange(
        float(time_ms[0]),
        float(time_ms[-1]) + 0.25 * median_step_ms,
        median_step_ms,
    )
    uniform_impedance = np.interp(uniform_time, time_ms, impedance)
    sampling_frequency = 1000.0 / median_step_ms
    if cutoff_hz >= 0.5 * sampling_frequency:
        raise ValueError("Anti-alias cutoff must be below the well-log Nyquist")
    sos = butter(
        int(order),
        float(cutoff_hz),
        btype="lowpass",
        fs=sampling_frequency,
        output="sos",
    )
    filtered = sosfiltfilt(sos, uniform_impedance)
    return uniform_time, filtered


def _align_well_to_grid(
    time_ms: np.ndarray,
    impedance: np.ndarray,
    target_time_ms: np.ndarray,
    time_shift_ms: float,
) -> np.ndarray:
    corrected_time = np.asarray(time_ms, dtype=np.float64) + float(time_shift_ms)
    output = np.full(target_time_ms.shape, np.nan, dtype=np.float64)
    supported = (target_time_ms >= corrected_time[0]) & (
        target_time_ms <= corrected_time[-1]
    )
    output[supported] = np.interp(
        target_time_ms[supported],
        corrected_time,
        impedance,
    )
    return output


def _correlation(first: np.ndarray, second: np.ndarray) -> tuple[float, int]:
    valid = np.isfinite(first) & np.isfinite(second)
    if int(valid.sum()) < 20:
        return float("nan"), int(valid.sum())
    return float(np.corrcoef(first[valid], second[valid])[0, 1]), int(valid.sum())


def _preprocess_seismic_for_angles(
    seismic: np.ndarray,
    *,
    sample_interval_ms: float,
    bandpass_hz: list[float],
    filter_order: int,
) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    data = np.asarray(seismic, dtype=np.float64)
    median = np.median(data, axis=0, keepdims=True)
    mad = np.median(np.abs(data - median), axis=0, keepdims=True)
    normalized = (data - median) / (1.4826 * mad + 1e-6)
    sampling_frequency = 1000.0 / float(sample_interval_ms)
    sos = butter(
        int(filter_order),
        [float(bandpass_hz[0]), float(bandpass_hz[1])],
        btype="bandpass",
        fs=sampling_frequency,
        output="sos",
    )
    return sosfiltfilt(sos, normalized, axis=0)


def _reference_scale(reference_fields: Path, sigma_samples: float) -> float:
    fields = np.load(reference_fields, allow_pickle=False).astype(np.float64)
    if fields.shape != (16, 8, 121, 121):
        raise ValueError(
            "Frozen validation-diversity reference fields must have shape "
            "[16, 8, 121, 121]"
        )
    highpass = gaussian_highpass(fields, sigma_samples)
    return float(np.std(highpass, ddof=1))


def _well_mapping_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _verify_mapping(
    config: dict[str, Any],
    mapping_rows: list[dict[str, str]],
) -> None:
    mapping = {row["well"]: int(row["cdp"]) for row in mapping_rows}
    expected_original = {
        "DF13-2-1": 2226,
        "DF13-2-3": 1605,
        "DF13-2-8D": 1862,
        "DF13-2-7": 918,
    }
    if mapping != expected_original:
        raise ValueError(
            f"well_to_cdp.csv changed: expected {expected_original}, observed {mapping}"
        )
    domain = config["domain"]
    for well in config["wells"]["used"]:
        if not domain["cdp_min"] <= int(well["cdp"]) <= domain["cdp_max"]:
            raise ValueError(f"Frozen selected CDP is outside domain: {well}")


def _crop_indices(
    values: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray:
    indices = np.flatnonzero((values >= lower) & (values <= upper))
    if not indices.size:
        raise ValueError(f"No coordinates fall within [{lower}, {upper}]")
    return indices


def _angle_synthetic_test(scales: list[list[float]]) -> dict[str, Any]:
    coordinates = np.arange(121, dtype=np.float64) - 60.0
    x_grid, depth_grid = np.meshgrid(coordinates, coordinates)
    rows: list[dict[str, Any]] = []
    for degrees in (-20.0, 0.0, 20.0):
        angle = np.deg2rad(degrees)
        phase = -x_grid * np.sin(angle) + depth_grid * np.cos(angle)
        field = np.sin(2.0 * np.pi * phase / 12.0)
        estimate, _, _, _ = multiscale_structure_tensor_time_down(field, scales)
        interior = np.s_[12:-12, 12:-12]
        error = axial_angular_error(angle, estimate[interior])
        rows.append(
            {
                "target_degrees": degrees,
                "median_absolute_error_degrees": float(
                    np.degrees(np.median(error))
                ),
                "estimated_median_degrees": float(
                    np.degrees(np.median(estimate[interior]))
                ),
            }
        )
    return {
        "rows": rows,
        "maximum_median_absolute_error_degrees": max(
            row["median_absolute_error_degrees"] for row in rows
        ),
    }


def _masked_run_statistics(mask: np.ndarray) -> dict[str, Any]:
    counts = mask.sum(axis=0)
    run_lengths: list[int] = []
    components: list[int] = []
    for trace in range(mask.shape[1]):
        runs = _contiguous_runs(mask[:, trace])
        components.append(len(runs))
        run_lengths.append(max((stop - start for start, stop in runs), default=0))
    return {
        "valid_fraction": float(mask.mean()),
        "valid_samples_per_trace_min": int(counts.min()),
        "valid_samples_per_trace_median": float(np.median(counts)),
        "valid_samples_per_trace_max": int(counts.max()),
        "longest_run_per_trace_min": int(min(run_lengths)),
        "longest_run_per_trace_median": float(np.median(run_lengths)),
        "longest_run_per_trace_max": int(max(run_lengths)),
        "component_counts": {
            str(count): int(components.count(count)) for count in sorted(set(components))
        },
    }


def _figure_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def _save_figure_bundle(figure: Any, base: Path, *, dpi: int = 300) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, options in (
        (".png", {"dpi": dpi}),
        (".pdf", {}),
        (".svg", {}),
    ):
        target = base.with_suffix(suffix)
        figure.savefig(target, bbox_inches="tight", facecolor="white", **options)
        outputs.append(target)
    return outputs


def _plot_input_qc(
    output_base: Path,
    *,
    time_ms: np.ndarray,
    cdps: np.ndarray,
    seismic: np.ndarray,
    angle: np.ndarray,
    coherence: np.ndarray,
    impedance_raw: np.ndarray,
    background: np.ndarray,
    valid_mask: np.ndarray,
    wells: list[dict[str, Any]],
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    extent = [cdps[0] - 0.5, cdps[-1] + 0.5, time_ms[-1] + 1.0, time_ms[0] - 1.0]
    seismic_limit = float(np.quantile(np.abs(seismic), 0.99))
    impedance_valid = impedance_raw[valid_mask]
    impedance_limits = np.quantile(impedance_valid, [0.01, 0.99]) / 1e6
    panels = [
        (
            seismic,
            "gray",
            (-seismic_limit, seismic_limit),
            "Post-stack seismic",
            "Amplitude",
        ),
        (
            np.degrees(angle),
            "twilight_shifted",
            (-45.0, 45.0),
            "Pixel-coordinate dip",
            "Angle (°)",
        ),
        (
            coherence,
            "viridis",
            (0.0, 1.0),
            "Multiscale consensus",
            "Coherence",
        ),
        (
            np.where(valid_mask, impedance_raw / 1e6, np.nan),
            "viridis",
            tuple(impedance_limits),
            "Deterministic impedance",
            r"AI ($10^6$ kg m$^{-2}$ s$^{-1}$)",
        ),
        (
            np.where(valid_mask, background / 1e6, np.nan),
            "viridis",
            tuple(impedance_limits),
            "10-Hz background",
            r"AI ($10^6$ kg m$^{-2}$ s$^{-1}$)",
        ),
        (
            valid_mask.astype(float),
            "Greys",
            (0.0, 1.0),
            "Frozen inversion mask",
            "Valid",
        ),
    ]
    for panel_index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        values, cmap, limits, title, colorbar_label = panel
        image = axis.imshow(
            values,
            aspect="auto",
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=float(limits[0]),
            vmax=float(limits[1]),
            interpolation="nearest",
        )
        for well in wells:
            axis.axvline(
                float(well["cdp"]),
                color="#D55E00",
                linewidth=0.7,
                alpha=0.9,
            )
        axis.set(title=title, xlabel="CDP")
        if panel_index % 3 == 0:
            axis.set_ylabel("Two-way time (ms)")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02, label=colorbar_label)
        axis.text(
            0.01,
            0.99,
            chr(ord("a") + panel_index),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
            color="white" if panel_index in {0, 1, 2, 3, 4} else "black",
        )
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _plot_estimated_angle_map(
    output_base: Path,
    *,
    time_ms: np.ndarray,
    cdps: np.ndarray,
    angle: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    axial_colormap = _axial_angle_colormap()
    figure, axis = plt.subplots(1, 1, figsize=(7.2, 2.45), constrained_layout=True)
    extent = [
        cdps[0] - 0.5,
        cdps[-1] + 0.5,
        time_ms[-1] + 1.0,
        time_ms[0] - 1.0,
    ]
    image = axis.imshow(
        np.degrees(angle),
        aspect="auto",
        extent=extent,
        origin="upper",
        cmap=axial_colormap,
        vmin=-90.0,
        vmax=90.0,
        interpolation="bilinear",
        interpolation_stage="rgba",
    )
    axis.set(
        title="Seismic-derived pixel-coordinate angle map",
        xlabel="CDP",
        ylabel="Two-way time (ms)",
    )
    axis.text(
        0.01,
        0.02,
        "0° horizontal; + right-down; − right-up",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=6,
        color="black",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.78,
            "pad": 1.5,
        },
    )
    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.025,
        pad=0.02,
        label="Axial angle (°)",
    )
    colorbar.set_ticks([-90, -60, -30, 0, 30, 60, 90])
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _axial_angle_colormap() -> Any:
    """Return a cyclic map whose -90 and +90 degree endpoints coincide."""

    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "axial_blue_orange_cyclic",
        [
            (0.00, "#3B0F70"),
            (0.20, "#5E3C99"),
            (0.36, "#2C7BB6"),
            (0.50, "#F7F7F7"),
            (0.64, "#D95F0E"),
            (0.80, "#B2182B"),
            (1.00, "#3B0F70"),
        ],
        N=256,
    )


def _plot_well_qc(
    output_base: Path,
    *,
    time_ms: np.ndarray,
    background: np.ndarray,
    cdps: np.ndarray,
    well_records: list[dict[str, Any]],
    aligned_wells: np.ndarray,
    residuals: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    colors = {"well": "#D55E00", "background": "#3B6FB6"}
    for index, record in enumerate(well_records):
        cdp_index = int(np.flatnonzero(cdps == int(record["cdp"]))[0])
        axis = axes[0, index]
        axis.plot(
            background[:, cdp_index] / 1e6,
            time_ms,
            color=colors["background"],
            linewidth=1.2,
            label="10-Hz background",
        )
        axis.plot(
            aligned_wells[index] / 1e6,
            time_ms,
            color=colors["well"],
            linewidth=1.0,
            label="Aligned well AI",
        )
        axis.invert_yaxis()
        axis.set(
            title=(
                f"{record['name']}: CDP {record['cdp']}, "
                f"shift {record['time_shift_ms']:+.0f} ms\n"
                f"low-pass r={record['tie_correlation']:.3f}"
            ),
            xlabel=r"AI ($10^6$ kg m$^{-2}$ s$^{-1}$)",
        )
        if index == 0:
            axis.set_ylabel("Two-way time (ms)")
            axis.legend(loc="best", fontsize=6)
        valid = np.isfinite(residuals[index])
        axes[1, index].hist(
            residuals[index, valid] / 1e6,
            bins=16,
            color="#7AA6C2",
            edgecolor="white",
            linewidth=0.4,
        )
        axes[1, index].axvline(0.0, color="#4D4D4D", linewidth=0.7)
        axes[1, index].set(
            title=rf"Residual SD={record['residual_std']/1e6:.3f}$\times 10^6$",
            xlabel=r"High-pass residual ($10^6$ kg m$^{-2}$ s$^{-1}$)",
            ylabel="Samples" if index == 0 else "",
        )
        axes[0, index].text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axes[0, index].transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
        )
        axes[1, index].text(
            0.01,
            0.99,
            chr(ord("d") + index),
            transform=axes[1, index].transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
        )
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _normalized_welch_spectrum(
    values: np.ndarray,
    *,
    sample_interval_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import welch

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < 8:
        raise ValueError("At least eight finite samples are required for a spectrum")
    finite = finite - np.mean(finite)
    frequencies, power = welch(
        finite,
        fs=1.0 / float(sample_interval_seconds),
        window="hann",
        nperseg=min(64, finite.size),
        nfft=256,
        detrend="constant",
        scaling="density",
    )
    area = float(np.trapezoid(power, frequencies))
    return frequencies, power / max(area, 1e-30)


def _normalized_autocorrelation(
    values: np.ndarray,
    *,
    maximum_lag: int,
) -> np.ndarray:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    finite = finite - np.mean(finite)
    correlation = np.correlate(finite, finite, mode="full")[finite.size - 1 :]
    if correlation[0] <= 0.0:
        raise ValueError("Residual autocorrelation has a non-positive zero lag")
    return correlation[: maximum_lag + 1] / correlation[0]


def _jensen_shannon_divergence(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    first_probability = np.asarray(first, dtype=np.float64)
    second_probability = np.asarray(second, dtype=np.float64)
    first_probability /= max(float(np.sum(first_probability)), 1e-30)
    second_probability /= max(float(np.sum(second_probability)), 1e-30)
    mixture = 0.5 * (first_probability + second_probability)

    def divergence(values: np.ndarray) -> float:
        valid = values > 0.0
        return float(
            np.sum(values[valid] * np.log(values[valid] / mixture[valid]))
        )

    return 0.5 * (
        divergence(first_probability) + divergence(second_probability)
    )


def _plot_well_residual_spectral_qc(
    output_base: Path,
    *,
    time_ms: np.ndarray,
    well_records: list[dict[str, Any]],
    residuals: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), constrained_layout=True)
    sample_interval_seconds = float(np.median(np.diff(time_ms))) / 1000.0
    maximum_lag = min(30, residuals.shape[1] - 1)
    for index, record in enumerate(well_records):
        frequencies, power = _normalized_welch_spectrum(
            residuals[index],
            sample_interval_seconds=sample_interval_seconds,
        )
        autocorrelation = _normalized_autocorrelation(
            residuals[index],
            maximum_lag=maximum_lag,
        )
        axes[0, index].plot(
            frequencies,
            power,
            color="#3B6FB6",
            linewidth=1.1,
        )
        axes[0, index].axvline(10.0, color="#D55E00", linewidth=0.8)
        axes[0, index].set(
            title=str(record["name"]),
            xlabel="Frequency (Hz)",
            ylabel="Normalized PSD" if index == 0 else "",
            xlim=(0.0, 250.0),
        )
        lag_ms = (
            np.arange(autocorrelation.size, dtype=np.float64)
            * sample_interval_seconds
            * 1000.0
        )
        axes[1, index].plot(
            lag_ms,
            autocorrelation,
            color="#7A5195",
            linewidth=1.1,
        )
        axes[1, index].axhline(0.0, color="#4D4D4D", linewidth=0.6)
        axes[1, index].set(
            xlabel="Lag (ms)",
            ylabel="Autocorrelation" if index == 0 else "",
            ylim=(-1.0, 1.0),
        )
        for row in range(2):
            axes[row, index].text(
                0.01,
                0.99,
                chr(ord("a") + row * 3 + index),
                transform=axes[row, index].transAxes,
                ha="left",
                va="top",
                fontweight="bold",
                fontsize=8,
            )
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _artifact_records(paths: Iterable[Path], root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(set(Path(item) for item in paths)):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def _verify_artifact_records(
    records: Iterable[dict[str, Any]],
    root: Path,
) -> None:
    resolved_root = root.resolve()
    for record in records:
        path = (root / str(record["path"])).resolve()
        if not path.is_relative_to(resolved_root):
            raise ValueError(f"Artifact path leaves the output root: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Recorded artifact is missing: {path}")
        if path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"Recorded artifact size changed: {path}")
        if sha256_file(path) != str(record["sha256"]):
            raise ValueError(f"Recorded artifact hash changed: {path}")


def run_audit(
    config_path: str | Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    config, paths = load_real_data_config(config_path)
    root, identity = _prepare_output_root(
        config,
        paths,
        stage="audit",
        resume=resume,
    )
    state = _read_state(root)
    existing = state.get("stages", {}).get("audit", {})
    summary_path = root / "audit" / "audit_summary.json"
    if resume and existing.get("status") == "pass" and summary_path.is_file():
        summary = _load_json(summary_path)
        recorded_paths = {
            str(record["path"]) for record in summary.get("artifacts", [])
        }
        required_paths = {
            "runtime_environment.json",
            "audit/figures/seismic_estimated_angle_map.png",
            "audit/figures/seismic_estimated_angle_map.pdf",
            "audit/figures/seismic_estimated_angle_map.svg",
            "audit/figures/well_residual_spectral_qc.png",
            "audit/figures/well_residual_spectral_qc.pdf",
            "audit/figures/well_residual_spectral_qc.svg",
        }
        if required_paths.issubset(recorded_paths):
            if existing.get("summary_sha256") != sha256_file(summary_path):
                raise ValueError("Completed audit summary hash changed")
            _verify_artifact_records(summary.get("artifacts", []), root)
            figure_contract = _load_json(
                root / "audit" / "figures" / "figure_contract.json"
            )
            angle_colormap = str(
                figure_contract.get("angle_map_display", {}).get(
                    "colormap", ""
                )
            )
            if "Custom axial blue-white-orange cyclic map" in angle_colormap:
                return summary
    _set_stage_state(root, "audit", "running")

    domain = config["domain"]
    time_seismic, cdp_seismic, seismic = _load_seismic(paths["seismic"])
    time_vp, cdp_vp, vp = _load_inversion_grid(paths["vp"])
    time_density, cdp_density, density = _load_inversion_grid(paths["density"])
    if not np.array_equal(cdp_vp, cdp_density) or not np.allclose(
        time_vp, time_density
    ):
        raise ValueError("VP and density inversion coordinates do not match")
    if not np.array_equal(cdp_seismic, cdp_vp):
        raise ValueError("Seismic and inversion CDP labels do not match")
    time_indices = _crop_indices(
        time_vp,
        float(domain["time_min_ms"]),
        float(domain["time_max_ms"]),
    )
    cdp_indices = _crop_indices(
        cdp_vp.astype(float),
        float(domain["cdp_min"]),
        float(domain["cdp_max"]),
    )
    seismic_time_indices = np.asarray(
        [int(np.flatnonzero(np.isclose(time_seismic, time))[0]) for time in time_vp],
        dtype=np.int64,
    )
    time_ms = time_vp[time_indices]
    cdps = cdp_vp[cdp_indices]
    vp_crop = vp[np.ix_(time_indices, cdp_indices)]
    density_crop = density[np.ix_(time_indices, cdp_indices)]
    seismic_full_crop = seismic[:, cdp_indices]
    seismic_crop = seismic[np.ix_(seismic_time_indices[time_indices], cdp_indices)]
    expected_shape = tuple(int(item) for item in domain["expected_shape"])
    if vp_crop.shape != expected_shape or seismic_crop.shape != expected_shape:
        raise ValueError(
            f"Frozen domain shape mismatch: {vp_crop.shape}, {seismic_crop.shape}"
        )
    if not np.allclose(np.diff(time_ms), float(domain["sample_interval_ms"])):
        raise ValueError("Inversion sample interval changed")
    if not np.array_equal(
        cdps, np.arange(domain["cdp_min"], domain["cdp_max"] + 1)
    ):
        raise ValueError("Frozen CDP labels are not contiguous")

    valid_mask = (vp_crop > float(domain["vp_valid_min"])) & (
        density_crop > float(domain["density_valid_min"])
    )
    impedance_raw = (
        vp_crop * density_crop * float(domain["density_to_kg_m3"])
    )
    impedance_raw = np.where(valid_mask, impedance_raw, np.nan)
    run_statistics = _masked_run_statistics(valid_mask)
    if (
        run_statistics["longest_run_per_trace_min"]
        != int(domain["expected_valid_run_min"])
        or run_statistics["longest_run_per_trace_max"]
        != int(domain["expected_valid_run_max"])
        or run_statistics["component_counts"] != {"1": int(expected_shape[1])}
    ):
        raise ValueError(f"Unexpected inversion-mask structure: {run_statistics}")

    separation = config["frequency_separation"]
    sigma_samples = gaussian_sigma_samples(
        float(separation["cutoff_hz"]),
        float(domain["sample_interval_ms"]) / 1000.0,
    )
    if not np.isclose(
        sigma_samples,
        float(separation["gaussian_sigma_samples"]),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Frozen Gaussian sigma no longer matches cutoff and dt")
    background = gaussian_lowpass_masked(
        impedance_raw,
        valid_mask,
        sigma_samples,
    )
    reconstruction = background + (impedance_raw - background)
    reconstruction_error = float(
        np.linalg.norm((reconstruction - impedance_raw)[valid_mask])
        / max(np.linalg.norm(impedance_raw[valid_mask]), 1e-12)
    )
    if reconstruction_error > float(
        config["gates"]["filter_reconstruction_relative_error_max"]
    ):
        raise ValueError(
            "Low/high-pass reconstruction error exceeds the frozen limit"
        )

    angle_options = config["angle"]
    filtered_full = _preprocess_seismic_for_angles(
        seismic_full_crop,
        sample_interval_ms=float(domain["sample_interval_ms"]),
        bandpass_hz=angle_options["bandpass_hz"],
        filter_order=int(angle_options["butterworth_order"]),
    )
    filtered_crop = filtered_full[seismic_time_indices[time_indices]]
    angle, coherence, scale_angles, scale_coherences = (
        multiscale_structure_tensor_time_down(
            filtered_crop,
            angle_options["structure_tensor_scales"],
        )
    )
    if not np.isfinite(angle).all() or not np.isfinite(coherence).all():
        raise ValueError("Real-data angle inference produced non-finite values")
    if float(coherence.min()) < 0.0 or float(coherence.max()) > 1.0 + 1e-6:
        raise ValueError("Structure-tensor consensus coherence left [0, 1]")
    angle_test = _angle_synthetic_test(angle_options["structure_tensor_scales"])
    if angle_test["maximum_median_absolute_error_degrees"] > float(
        config["gates"]["angle_synthetic_mae_deg_max"]
    ):
        raise ValueError("Synthetic pixel-coordinate angle test failed")

    mapping_rows = _well_mapping_rows(paths["well_mapping"])
    _verify_mapping(config, mapping_rows)
    well_records: list[dict[str, Any]] = []
    aligned_wells: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    search_rows: list[dict[str, Any]] = []
    for well_options in config["wells"]["used"]:
        from scipy.ndimage import gaussian_filter1d

        name = str(well_options["name"])
        raw_time, raw_impedance = _load_well_curve(paths[f"well:{name}"])
        anti_time, anti_impedance = _anti_alias_well(
            raw_time,
            raw_impedance,
            cutoff_hz=float(config["wells"]["anti_alias_cutoff_hz"]),
            order=int(config["wells"]["anti_alias_order"]),
        )
        # Filter on the complete, high-resolution well support before applying
        # candidate shifts. Filtering after shift/resampling would make the tie
        # score depend on the cropped 2-ms window and its reflect boundary.
        well_lowpass_sigma = gaussian_sigma_samples(
            float(separation["cutoff_hz"]),
            float(np.median(np.diff(anti_time))) / 1000.0,
        )
        anti_impedance_low = gaussian_filter1d(
            anti_impedance,
            sigma=well_lowpass_sigma,
            mode="reflect",
        )
        if well_options["selection"] == "search":
            candidate_rows: list[dict[str, Any]] = []
            shifts = np.arange(
                float(well_options["search_time_shift_min_ms"]),
                float(well_options["search_time_shift_max_ms"])
                + 0.25 * float(well_options["search_time_shift_step_ms"]),
                float(well_options["search_time_shift_step_ms"]),
            )
            for candidate_cdp in range(
                int(well_options["search_cdp_min"]),
                int(well_options["search_cdp_max"]) + 1,
            ):
                cdp_index = int(np.flatnonzero(cdps == candidate_cdp)[0])
                for shift in shifts:
                    candidate_low = _align_well_to_grid(
                        anti_time,
                        anti_impedance_low,
                        time_ms,
                        float(shift),
                    )
                    correlation, count = _correlation(
                        candidate_low,
                        background[:, cdp_index],
                    )
                    candidate_rows.append(
                        {
                            "well": name,
                            "cdp": candidate_cdp,
                            "delta_cdp": candidate_cdp - 1862,
                            "time_shift_ms": float(shift),
                            "correlation": correlation,
                            "joint_samples": count,
                        }
                    )
            candidate_rows.sort(
                key=lambda row: (
                    -float(row["correlation"]),
                    abs(int(row["cdp"]) - 1862),
                    abs(float(row["time_shift_ms"])),
                )
            )
            search_rows.extend(candidate_rows)
            best = candidate_rows[0]
            if (
                int(best["cdp"]) != int(well_options["cdp"])
                or not np.isclose(
                    float(best["time_shift_ms"]),
                    float(well_options["time_shift_ms"]),
                )
            ):
                raise ValueError(
                    "Frozen 8D tie no longer wins the search: "
                    f"observed CDP {best['cdp']}, shift {best['time_shift_ms']} ms"
                )
            if int(best["cdp"]) in {
                int(well_options["search_cdp_min"]),
                int(well_options["search_cdp_max"]),
            } or float(best["time_shift_ms"]) in {
                float(well_options["search_time_shift_min_ms"]),
                float(well_options["search_time_shift_max_ms"]),
            }:
                raise ValueError("8D well-tie optimum lies on a search boundary")
        cdp = int(well_options["cdp"])
        time_shift_ms = float(well_options["time_shift_ms"])
        cdp_index = int(np.flatnonzero(cdps == cdp)[0])
        aligned = _align_well_to_grid(
            anti_time,
            anti_impedance,
            time_ms,
            time_shift_ms,
        )
        aligned_low = _align_well_to_grid(
            anti_time,
            anti_impedance_low,
            time_ms,
            time_shift_ms,
        )
        tie_correlation, tie_count = _correlation(
            aligned_low,
            background[:, cdp_index],
        )
        difference = aligned - background[:, cdp_index]
        difference_mask = np.isfinite(difference)
        difference_low = gaussian_lowpass_masked(
            difference,
            difference_mask,
            sigma_samples,
        )
        residual = np.full(difference.shape, np.nan, dtype=np.float64)
        residual[difference_mask] = (
            difference[difference_mask] - difference_low[difference_mask]
        )
        residual_values = residual[difference_mask]
        residual_std = float(np.std(residual_values, ddof=1))
        residual_median = float(np.median(residual_values))
        residual_mad_scale = float(
            1.4826 * np.median(np.abs(residual_values - residual_median))
        )
        well_records.append(
            {
                "name": name,
                "file": well_options["file"],
                "cdp": cdp,
                "time_shift_ms": time_shift_ms,
                "selection": well_options["selection"],
                "tie_correlation": tie_correlation,
                "joint_samples": tie_count,
                "residual_samples": int(residual_values.size),
                "residual_mean": float(np.mean(residual_values)),
                "residual_std": residual_std,
                "residual_mad_scale": residual_mad_scale,
            }
        )
        aligned_wells.append(aligned)
        residuals.append(residual)

    minimum_correlation = float(config["wells"]["minimum_tie_correlation"])
    if min(float(row["tie_correlation"]) for row in well_records) < minimum_correlation:
        raise ValueError(f"At least one well tie is below {minimum_correlation}")
    residual_stds = np.asarray(
        [float(row["residual_std"]) for row in well_records],
        dtype=np.float64,
    )
    residual_std_ratio = float(residual_stds.max() / residual_stds.min())
    if residual_std_ratio > float(config["wells"]["maximum_residual_std_ratio"]):
        raise ValueError("Well residual standard deviations are not mutually consistent")
    physical_sigma = float(np.mean(residual_stds))
    reference_scale = _reference_scale(paths["reference_fields"], sigma_samples)
    if not np.isclose(
        reference_scale,
        float(separation["reference_scale_expected"]),
        rtol=0.0,
        atol=float(separation["reference_scale_tolerance"]),
    ):
        raise ValueError(
            f"Reference high-pass scale changed: observed {reference_scale}"
        )

    audit_dir = root / "audit"
    arrays_path = _save_npz(
        audit_dir / "audit_arrays.npz",
        time_ms=time_ms.astype(np.float64),
        cdps=cdps.astype(np.int32),
        seismic=seismic_crop.astype(np.float32),
        seismic_angle_input=filtered_crop.astype(np.float32),
        vp=vp_crop.astype(np.float32),
        density=density_crop.astype(np.float32),
        valid_mask=valid_mask.astype(np.uint8),
        impedance_raw=impedance_raw.astype(np.float32),
        background=background.astype(np.float32),
        angle=angle.astype(np.float32),
        coherence=coherence.astype(np.float32),
        aligned_wells=np.asarray(aligned_wells, dtype=np.float32),
        residuals=np.asarray(residuals, dtype=np.float32),
        **{
            f"angle_scale_{index}": values.astype(np.float32)
            for index, values in enumerate(scale_angles)
        },
        **{
            f"coherence_scale_{index}": values.astype(np.float32)
            for index, values in enumerate(scale_coherences)
        },
    )
    well_csv = _write_csv(audit_dir / "well_metrics.csv", well_records)
    search_csv = _write_csv(audit_dir / "well_tie_search_8d.csv", search_rows)
    figure_dir = audit_dir / "figures"
    input_figures = _plot_input_qc(
        figure_dir / "input_qc",
        time_ms=time_ms,
        cdps=cdps,
        seismic=seismic_crop,
        angle=angle,
        coherence=coherence,
        impedance_raw=impedance_raw,
        background=background,
        valid_mask=valid_mask,
        wells=well_records,
    )
    angle_figures = _plot_estimated_angle_map(
        figure_dir / "seismic_estimated_angle_map",
        time_ms=time_ms,
        cdps=cdps,
        angle=angle,
    )
    well_figures = _plot_well_qc(
        figure_dir / "well_tie_qc",
        time_ms=time_ms,
        background=background,
        cdps=cdps,
        well_records=well_records,
        aligned_wells=np.asarray(aligned_wells),
        residuals=np.asarray(residuals),
    )
    well_spectral_figures = _plot_well_residual_spectral_qc(
        figure_dir / "well_residual_spectral_qc",
        time_ms=time_ms,
        well_records=well_records,
        residuals=np.asarray(residuals),
    )
    figure_contract = _write_json(
        figure_dir / "figure_contract.json",
        {
            "backend": "python_matplotlib",
            "archetype": "image_plate_plus_quant",
            "input_qc_conclusion": (
                "The seismic, inversion mask, 10-Hz background, pixel-coordinate "
                "angle map, and three selected wells share one trace/time grid."
            ),
            "well_qc_conclusion": (
                "All three in-domain wells pass the frozen low-frequency tie and "
                "provide comparable high-frequency linear-impedance scales; their "
                "residual spectra and autocorrelations remain explicit diagnostics."
            ),
            "angle_map_conclusion": (
                "The seismic-derived axial angle field resolves the locally varying "
                "reflector orientation over the complete modeling rectangle under "
                "the frozen pixel-coordinate sign convention."
            ),
            "angle_map_display": {
                "range_degrees": [-90.0, 90.0],
                "colormap": (
                    "Custom axial blue-white-orange cyclic map; -90 and +90 "
                    "share the same purple endpoint"
                ),
                "interpolation": (
                    "Bilinear interpolation in RGBA display space only; the stored "
                    "angle array and all downstream simulations remain unchanged."
                ),
            },
            "image_integrity": {
                "crop": "CDP 1500-2300; 2226-2510 ms",
                "seismic_adjustment": (
                    "Per-trace median/MAD normalization and global 5-80 Hz "
                    "zero-phase filtering for angle inference only"
                ),
                "impedance_adjustment": (
                    "Sentinel masking and per-valid-segment 10-Hz Gaussian low-pass"
                ),
                "local_selective_adjustment": False,
            },
        },
    )
    artifacts = [
        root / "runtime_environment.json",
        arrays_path,
        well_csv,
        search_csv,
        figure_contract,
        *input_figures,
        *angle_figures,
        *well_figures,
        *well_spectral_figures,
    ]
    artifact_manifest = _write_json(
        audit_dir / "artifact_manifest.json",
        {"files": _artifact_records(artifacts, root)},
    )
    artifacts.append(artifact_manifest)

    summary = {
        "schema_version": 1,
        "code_version": CODE_VERSION,
        "stage": "audit",
        "status": "pass",
        "completed_at_utc": _utc_now(),
        "input_identity_sha256": sha256_file(root / "input_identity.json"),
        "shape": list(expected_shape),
        "time_ms": [float(time_ms[0]), float(time_ms[-1])],
        "cdp": [int(cdps[0]), int(cdps[-1])],
        "mask": run_statistics,
        "filter": {
            "cutoff_hz": float(separation["cutoff_hz"]),
            "gaussian_sigma_samples": sigma_samples,
            "reconstruction_relative_error": reconstruction_error,
            "reference_highpass_scale": reference_scale,
        },
        "angle": {
            "synthetic_sign_test": angle_test,
            "minimum_degrees": float(np.degrees(angle.min())),
            "maximum_degrees": float(np.degrees(angle.max())),
            "absolute_angle_quantiles_degrees": {
                str(quantile): float(
                    np.quantile(np.abs(np.degrees(angle)), quantile)
                )
                for quantile in (0.5, 0.9, 0.95, 0.99)
            },
            "coherence_quantiles": {
                str(quantile): float(np.quantile(coherence, quantile))
                for quantile in (0.1, 0.5, 0.9)
            },
        },
        "wells": well_records,
        "residual_std_ratio_max_over_min": residual_std_ratio,
        "physical_residual_sigma": physical_sigma,
        "excluded_well": "DF13-2-7",
        "artifacts": _artifact_records(artifacts, root),
    }
    _write_json(summary_path, summary)
    _set_stage_state(
        root,
        "audit",
        "pass",
        summary=str(summary_path.relative_to(root)),
        summary_sha256=sha256_file(summary_path),
    )
    return summary


def _dssla_worker(payload: tuple[np.ndarray, dict[str, Any], int]) -> tuple[int, np.ndarray]:
    angle_model, options, seed = payload
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    field_model = dss_la_unconditional(
        angle_model,
        range_major=float(options["range_major"]),
        range_minor=float(options["range_minor"]),
        search_radius=int(options["dssla_search_radius"]),
        exponent_parameter=float(options["exponent_parameter"]),
        max_neighbors=options["dssla_max_neighbors"],
        seed=int(seed),
    )
    return int(seed), model_coordinate_adapter(field_model).astype(np.float32)


def _load_audit_arrays(root: Path) -> dict[str, np.ndarray]:
    path = root / "audit" / "audit_arrays.npz"
    if not path.is_file():
        raise RuntimeError("Audit arrays are missing")
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def _orientation_prediction_time_down(
    reference_angle: np.ndarray,
    field: np.ndarray,
    *,
    minimum_coherence: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    estimated, coherence = structure_tensor_time_down(
        field,
        gradient_sigma=1.0,
        tensor_sigma=3.0,
    )
    valid = coherence >= minimum_coherence
    if not np.any(valid):
        return estimated, coherence, float("nan")
    error = axial_angular_error(reference_angle, estimated)
    weights = coherence[valid].astype(np.float64)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        return estimated, coherence, float("nan")
    mae = float(np.degrees(np.sum(error[valid] * weights) / weight_sum))
    return estimated, coherence, mae


def _orientation_mae_time_down(
    reference_angle: np.ndarray,
    field: np.ndarray,
    *,
    minimum_coherence: float,
) -> float:
    _, _, mae = _orientation_prediction_time_down(
        reference_angle,
        field,
        minimum_coherence=minimum_coherence,
    )
    return mae


def _save_realization(
    root: Path,
    *,
    method: str,
    seed: int,
    raw: np.ndarray,
    audit: dict[str, np.ndarray],
    physical_sigma: float,
    reference_scale: float,
    filter_sigma_samples: float,
    minimum_coherence: float,
) -> dict[str, Any]:
    method_dir = root / "realizations" / method
    method_dir.mkdir(parents=True, exist_ok=True)
    highpass, perturbation, impedance = final_impedance(
        audit["background"],
        raw,
        valid_mask=audit["valid_mask"].astype(bool),
        physical_sigma=physical_sigma,
        reference_scale=reference_scale,
        filter_sigma_samples=filter_sigma_samples,
    )
    prefix = method_dir / f"realization_{seed}"
    paths = {
        "raw": _save_npy(prefix.with_name(prefix.name + "_raw.npy"), raw),
        "highpass": _save_npy(
            prefix.with_name(prefix.name + "_highpass.npy"), highpass
        ),
        "perturbation": _save_npy(
            prefix.with_name(prefix.name + "_perturbation.npy"), perturbation
        ),
        "impedance": _save_npy(
            prefix.with_name(prefix.name + "_impedance.npy"), impedance
        ),
    }
    valid = audit["valid_mask"].astype(bool)
    finite = bool(
        np.isfinite(raw).all()
        and np.isfinite(highpass).all()
        and np.isfinite(perturbation).all()
        and np.isfinite(impedance[valid]).all()
        and np.isnan(impedance[~valid]).all()
    )
    positive = bool(np.all(impedance[valid] > 0.0))
    return {
        "method": method,
        "seed": int(seed),
        "finite": finite,
        "positive_impedance": positive,
        "raw_mean": float(np.mean(raw)),
        "raw_std": float(np.std(raw, ddof=1)),
        "highpass_mean": float(np.mean(highpass)),
        "highpass_std": float(np.std(highpass, ddof=1)),
        "perturbation_mean": float(np.mean(perturbation)),
        "perturbation_std": float(np.std(perturbation, ddof=1)),
        "impedance_min_valid": float(np.min(impedance[valid])),
        "impedance_max_valid": float(np.max(impedance[valid])),
        "orientation_mae_degrees": _orientation_mae_time_down(
            audit["angle"],
            highpass,
            minimum_coherence=minimum_coherence,
        ),
        "files": {
            name: {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        },
    }


def _existing_realization_record(
    root: Path,
    method: str,
    seed: int,
    prior_records: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any] | None:
    record = prior_records.get((method, seed))
    if record is None:
        return None
    for file_record in record["files"].values():
        path = root / file_record["path"]
        if not path.is_file() or sha256_file(path) != file_record["sha256"]:
            raise ValueError(f"Existing realization artifact changed: {path}")
    return record


def _load_generator(checkpoint_path: Path, device: torch.device, config: dict[str, Any]) -> Generator:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or "generator" not in checkpoint:
        raise ValueError("Frozen checkpoint does not contain generator weights")
    model = Generator(
        dropout=float(config["simulation"]["cgan_dropout"]),
        negative_slope=float(config["simulation"]["cgan_negative_slope"]),
    )
    model.load_state_dict(checkpoint["generator"], strict=True)
    model.to(device)
    configure_generator_inference(model, stochastic=True)
    return model


def _generate_cgan(
    model: Generator,
    angle_model: np.ndarray,
    *,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    seed_everything(int(seed), deterministic=True)
    input_tensor = torch.from_numpy(angle_model.astype(np.float32))[None, None].to(
        device
    )
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(input_tensor)
        else:
            output = model(input_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model_coordinate_adapter(
        output.detach().float().cpu().numpy()[0, 0]
    ).astype(np.float32)


def _generate_fftma(
    simulator: LocalFFTMA,
    angle_model_tensor: torch.Tensor,
    *,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    generator = torch.Generator(device=device).manual_seed(int(seed))
    with torch.inference_mode():
        output = simulator(angle_model_tensor, generator=generator)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model_coordinate_adapter(
        output.detach().float().cpu().numpy()
    ).astype(np.float32)


def _plot_pilot_grid(
    output_base: Path,
    *,
    root: Path,
    records: list[dict[str, Any]],
    cdps: np.ndarray,
    time_ms: np.ndarray,
    kind: str,
    valid_mask: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    figure, axes = plt.subplots(3, 3, figsize=(7.2, 4.0), constrained_layout=True)
    extent = [cdps[0] - 0.5, cdps[-1] + 0.5, time_ms[-1] + 1.0, time_ms[0] - 1.0]
    values: list[np.ndarray] = []
    ordered: list[tuple[str, int, np.ndarray]] = []
    for method in METHODS:
        method_records = sorted(
            (row for row in records if row["method"] == method),
            key=lambda row: int(row["seed"]),
        )[:3]
        for row in method_records:
            file_path = root / row["files"][kind]["path"]
            array = np.load(file_path, allow_pickle=False).astype(np.float64)
            if kind == "impedance":
                array = np.where(valid_mask, array / 1e6, np.nan)
                finite_values = array[valid_mask]
            else:
                array = array / 1e6
                finite_values = array.ravel()
            values.append(finite_values[np.isfinite(finite_values)])
            ordered.append((method, int(row["seed"]), array))
    pooled = np.concatenate(values)
    if kind == "impedance":
        limits = tuple(float(item) for item in np.quantile(pooled, [0.01, 0.99]))
        cmap = "viridis"
        colorbar_label = r"AI ($10^6$ kg m$^{-2}$ s$^{-1}$)"
    else:
        limit = float(np.quantile(np.abs(pooled), 0.99))
        limits = (-limit, limit)
        cmap = "RdBu_r"
        colorbar_label = r"Perturbation ($10^6$ kg m$^{-2}$ s$^{-1}$)"
    image = None
    for index, (method, seed, array) in enumerate(ordered):
        axis = axes.flat[index]
        image = axis.imshow(
            array,
            aspect="equal",
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
            interpolation="bilinear",
        )
        axis.set(title=f"{method.upper()} · {seed}", xlabel="CDP")
        if index % 3 == 0:
            axis.set_ylabel("Two-way time (ms)")
        axis.text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
            color="white",
        )
    if image is not None:
        figure.colorbar(
            image,
            ax=axes,
            fraction=0.02,
            pad=0.015,
            label=colorbar_label,
        )
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _derive_pilot_angle_predictions(
    output_dir: Path,
    *,
    root: Path,
    records: list[dict[str, Any]],
    reference_angle: np.ndarray,
    minimum_coherence: float,
) -> tuple[list[dict[str, Any]], Path, Path]:
    """Estimate output orientations from the nine saved pilot perturbations."""

    predictions: list[dict[str, Any]] = []
    source_arrays: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    for method in METHODS:
        method_records = sorted(
            (row for row in records if row["method"] == method),
            key=lambda row: int(row["seed"]),
        )[:3]
        if len(method_records) != 3:
            raise ValueError(
                f"Pilot angle figure requires three {method} realizations"
            )
        for row in method_records:
            seed = int(row["seed"])
            highpass_path = root / row["files"]["highpass"]["path"]
            highpass = np.load(highpass_path, allow_pickle=False)
            estimated, coherence, mae = _orientation_prediction_time_down(
                reference_angle,
                highpass,
                minimum_coherence=minimum_coherence,
            )
            recorded_mae = float(row["orientation_mae_degrees"])
            if not np.isclose(mae, recorded_mae, rtol=0.0, atol=1e-10):
                raise ValueError(
                    "Pilot orientation metric changed while preparing the angle "
                    f"figure for {method}/{seed}: {mae} versus {recorded_mae}"
                )
            if not np.isfinite(estimated).all() or not np.isfinite(coherence).all():
                raise ValueError(
                    f"Non-finite pilot angle prediction for {method}/{seed}"
                )
            valid = coherence >= minimum_coherence
            key = f"{method}_{seed}"
            source_arrays[f"{key}_angle_radians"] = estimated.astype(np.float32)
            source_arrays[f"{key}_coherence"] = coherence.astype(np.float32)
            prediction = {
                "method": method,
                "seed": seed,
                "angle": estimated,
                "coherence": coherence,
                "orientation_mae_degrees": mae,
            }
            predictions.append(prediction)
            metric_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "orientation_mae_degrees": mae,
                    "minimum_coherence": minimum_coherence,
                    "valid_fraction": float(np.mean(valid)),
                    "coherence_mean": float(np.mean(coherence)),
                    "coherence_median": float(np.median(coherence)),
                }
            )
    source_path = _save_npz(
        output_dir / "predicted_angle_maps.npz",
        **source_arrays,
    )
    metrics_path = _write_csv(
        output_dir / "predicted_angle_metrics.csv",
        metric_rows,
    )
    return predictions, source_path, metrics_path


def _plot_pilot_angle_grid(
    output_base: Path,
    *,
    predictions: list[dict[str, Any]],
    cdps: np.ndarray,
    time_ms: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    if len(predictions) != 9:
        raise ValueError("Pilot angle figure requires exactly nine predictions")
    _figure_style()
    figure, axes = plt.subplots(3, 3, figsize=(7.2, 4.0), constrained_layout=True)
    extent = [
        cdps[0] - 0.5,
        cdps[-1] + 0.5,
        time_ms[-1] + 1.0,
        time_ms[0] - 1.0,
    ]
    display_names = {"dssla": "DSS-LA", "fftma": "FFT-MA", "cgan": "cGAN"}
    image = None
    for index, prediction in enumerate(predictions):
        axis = axes.flat[index]
        image = axis.imshow(
            np.degrees(prediction["angle"]),
            aspect="equal",
            extent=extent,
            origin="upper",
            cmap=_axial_angle_colormap(),
            vmin=-90.0,
            vmax=90.0,
            interpolation="bilinear",
            interpolation_stage="rgba",
        )
        method = str(prediction["method"])
        seed = int(prediction["seed"])
        mae = float(prediction["orientation_mae_degrees"])
        axis.set(
            title=f"{display_names[method]} · {seed} · MAE {mae:.2f}°",
            xlabel="CDP",
        )
        if index % 3 == 0:
            axis.set_ylabel("Two-way time (ms)")
        axis.text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
            color="black",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 0.7,
            },
        )
    if image is not None:
        colorbar = figure.colorbar(
            image,
            ax=axes,
            fraction=0.02,
            pad=0.015,
            label="Realization-derived axial angle (°)",
        )
        colorbar.set_ticks([-90, -60, -30, 0, 30, 60, 90])
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _records_by_identity(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    payload = _load_json(path)
    return {
        (str(row["method"]), int(row["seed"])): row
        for row in payload.get("records", [])
    }


def run_simulation_stage(
    config_path: str | Path,
    *,
    stage: str,
    resume: bool = False,
    accept_pilot: bool = False,
) -> dict[str, Any]:
    if stage not in {PILOT_STAGE, FULL_STAGE}:
        raise ValueError("Simulation stage must be pilot or full")
    config, paths = load_real_data_config(config_path)
    root, _ = _prepare_output_root(config, paths, stage=stage, resume=resume)
    audit_summary_path = root / "audit" / "audit_summary.json"
    if not audit_summary_path.is_file():
        raise RuntimeError("Audit summary is missing")
    audit_summary = _load_json(audit_summary_path)
    if audit_summary.get("status") != "pass":
        raise RuntimeError("Audit stage did not pass")
    stage_dir = root / stage
    manifest_path = stage_dir / "realization_manifest.json"
    summary_path = stage_dir / f"{stage}_summary.json"
    artifact_manifest_path = stage_dir / "artifact_manifest.json"
    stage_state = _read_state(root).get("stages", {}).get(stage, {})
    if (
        resume
        and stage_state.get("status") == "pass"
        and summary_path.is_file()
        and artifact_manifest_path.is_file()
    ):
        if stage_state.get("summary_sha256") != sha256_file(summary_path):
            raise ValueError(f"Completed {stage} summary hash changed")
        completed_summary = _load_json(summary_path)
        _verify_artifact_records(completed_summary.get("artifacts", []), root)
        refresh_pilot_figures = False
        if stage == PILOT_STAGE:
            figure_contract_path = stage_dir / "figures" / "figure_contract.json"
            required_pilot_products = [
                stage_dir / "predicted_angle_maps.npz",
                stage_dir / "predicted_angle_metrics.csv",
                stage_dir / "figures" / "pilot_predicted_angles.png",
                stage_dir / "figures" / "pilot_predicted_angles.pdf",
                stage_dir / "figures" / "pilot_predicted_angles.svg",
            ]
            if not figure_contract_path.is_file() or any(
                not path.is_file() for path in required_pilot_products
            ):
                refresh_pilot_figures = True
            else:
                figure_contract = _load_json(figure_contract_path)
                refresh_pilot_figures = (
                    "Bilinear interpolation"
                    not in str(figure_contract.get("display_interpolation", ""))
                    or "Equal data-unit aspect"
                    not in str(figure_contract.get("axis_geometry", ""))
                    or figure_contract.get("figure_size_inches") != [7.2, 4.0]
                    or "structure_tensor_time_down"
                    not in str(
                        figure_contract.get("predicted_angle_maps", {}).get(
                            "estimator", ""
                        )
                    )
                )
        if not refresh_pilot_figures:
            return completed_summary
    if (
        stage_dir.exists()
        and any(stage_dir.iterdir())
        and not resume
    ):
        raise FileExistsError(
            f"{stage.capitalize()} output already exists: {stage_dir}. "
            "Use --resume only after verifying the frozen identity."
        )
    if stage == FULL_STAGE:
        pilot_summary_path = root / "pilot" / "pilot_summary.json"
        if not pilot_summary_path.is_file() or _load_json(pilot_summary_path).get(
            "status"
        ) != "pass":
            raise RuntimeError("Pilot stage must pass before full generation")
        acceptance_path = root / "pilot" / "manual_acceptance.json"
        acceptance_valid = False
        if acceptance_path.is_file():
            acceptance = _load_json(acceptance_path)
            acceptance_valid = bool(acceptance.get("accepted")) and (
                acceptance.get("pilot_summary_sha256")
                == sha256_file(pilot_summary_path)
            )
        if config["gates"]["require_manual_pilot_acceptance"]:
            if accept_pilot:
                _write_json(
                    acceptance_path,
                    {
                        "accepted": True,
                        "accepted_at_utc": _utc_now(),
                        "pilot_summary_sha256": sha256_file(pilot_summary_path),
                    },
                )
            elif not acceptance_valid:
                raise RuntimeError(
                    "Full generation requires explicit --accept-pilot after "
                    "visual review"
                )
    stage_dir.mkdir(parents=True, exist_ok=True)
    _set_stage_state(root, stage, "running")

    audit = _load_audit_arrays(root)
    simulation = config["simulation"]
    target_count = (
        int(simulation["pilot_count"])
        if stage == PILOT_STAGE
        else int(simulation["full_count"])
    )
    seeds = [int(item) for item in simulation["realization_seeds"][:target_count]]
    prior_records = _records_by_identity(manifest_path)
    if stage == FULL_STAGE:
        pilot_records = _records_by_identity(
            root / "pilot" / "realization_manifest.json"
        )
        prior_records.update(pilot_records)
    records: list[dict[str, Any]] = []
    physical_sigma = float(audit_summary["physical_residual_sigma"])
    reference_scale = float(
        audit_summary["filter"]["reference_highpass_scale"]
    )
    filter_sigma = float(audit_summary["filter"]["gaussian_sigma_samples"])
    minimum_coherence = float(config["angle"]["evaluation_minimum_coherence"])
    angle_model = model_coordinate_adapter(audit["angle"])

    missing_dssla: list[int] = []
    for seed in seeds:
        record = _existing_realization_record(
            root, "dssla", seed, prior_records
        )
        if record is None:
            missing_dssla.append(seed)
        else:
            records.append(record)
    if missing_dssla:
        workers = min(int(simulation["dssla_workers"]), len(missing_dssla))
        payloads = [(angle_model, simulation, seed) for seed in missing_dssla]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_dssla_worker, payload): payload[2]
                for payload in payloads
            }
            for future in as_completed(futures):
                seed, raw = future.result()
                record = _save_realization(
                    root,
                    method="dssla",
                    seed=seed,
                    raw=raw,
                    audit=audit,
                    physical_sigma=physical_sigma,
                    reference_scale=reference_scale,
                    filter_sigma_samples=filter_sigma,
                    minimum_coherence=minimum_coherence,
                )
                records.append(record)
                print(f"DSS-LA realization {seed} complete", flush=True)

    device = resolve_device(str(simulation["device"]))
    angle_model_tensor = torch.from_numpy(angle_model).to(device)
    fftma = LocalFFTMA(
        range_major=float(simulation["range_major"]),
        range_minor=float(simulation["range_minor"]),
        exponent_parameter=float(simulation["exponent_parameter"]),
        window_radius=int(simulation["fftma_window_radius"]),
        row_block=int(simulation["fftma_row_block"]),
    ).to(device)
    for seed in seeds:
        record = _existing_realization_record(root, "fftma", seed, prior_records)
        if record is None:
            raw = _generate_fftma(
                fftma,
                angle_model_tensor,
                seed=seed,
                device=device,
            )
            record = _save_realization(
                root,
                method="fftma",
                seed=seed,
                raw=raw,
                audit=audit,
                physical_sigma=physical_sigma,
                reference_scale=reference_scale,
                filter_sigma_samples=filter_sigma,
                minimum_coherence=minimum_coherence,
            )
            print(f"FFT-MA realization {seed} complete", flush=True)
        records.append(record)
    del fftma
    if device.type == "cuda":
        torch.cuda.empty_cache()

    generator = _load_generator(paths["checkpoint"], device, config)
    batch_norm_modules = [
        module
        for module in generator.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    dropout_modules = [
        module
        for module in generator.modules()
        if isinstance(
            module,
            (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d),
        )
    ]
    generator_state = {
        "batch_norm_module_count": len(batch_norm_modules),
        "batch_norm_all_evaluation": all(
            not module.training for module in batch_norm_modules
        ),
        "dropout_module_count": len(dropout_modules),
        "dropout_all_stochastic": bool(dropout_modules)
        and all(module.training for module in dropout_modules),
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    reproducibility_check: dict[str, Any] = {}
    first_generated: np.ndarray | None = None
    for index, seed in enumerate(seeds):
        record = _existing_realization_record(root, "cgan", seed, prior_records)
        if record is None:
            raw = _generate_cgan(
                generator,
                angle_model,
                seed=seed,
                device=device,
            )
            if index == 0:
                repeated = _generate_cgan(
                    generator,
                    angle_model,
                    seed=seed,
                    device=device,
                )
                reproducibility_check["same_seed_exact"] = bool(
                    np.array_equal(raw, repeated)
                )
            if first_generated is not None:
                reproducibility_check["different_seed_not_equal"] = bool(
                    not np.array_equal(raw, first_generated)
                )
            if first_generated is None:
                first_generated = raw.copy()
            record = _save_realization(
                root,
                method="cgan",
                seed=seed,
                raw=raw,
                audit=audit,
                physical_sigma=physical_sigma,
                reference_scale=reference_scale,
                filter_sigma_samples=filter_sigma,
                minimum_coherence=minimum_coherence,
            )
            print(f"cGAN realization {seed} complete", flush=True)
        records.append(record)
    if "same_seed_exact" not in reproducibility_check:
        first_seed = seeds[0]
        first_raw = np.load(
            root
            / prior_records[("cgan", first_seed)]["files"]["raw"]["path"],
            allow_pickle=False,
        )
        repeated = _generate_cgan(
            generator,
            angle_model,
            seed=first_seed,
            device=device,
        )
        reproducibility_check["same_seed_exact"] = bool(
            np.array_equal(first_raw, repeated)
        )
        if len(seeds) > 1:
            second_raw = np.load(
                root
                / (
                    prior_records.get(("cgan", seeds[1]))
                    or next(
                        row
                        for row in records
                        if row["method"] == "cgan" and row["seed"] == seeds[1]
                    )
                )["files"]["raw"]["path"],
                allow_pickle=False,
            )
            reproducibility_check["different_seed_not_equal"] = bool(
                not np.array_equal(first_raw, second_raw)
            )
    gpu = {
        "device": str(device),
        "name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
        "total_bytes": (
            int(torch.cuda.get_device_properties(device).total_memory)
            if device.type == "cuda"
            else 0
        ),
    }
    gpu["peak_fraction"] = (
        gpu["peak_allocated_bytes"] / gpu["total_bytes"]
        if gpu["total_bytes"]
        else 0.0
    )
    del generator
    if device.type == "cuda":
        torch.cuda.empty_cache()

    records.sort(key=lambda row: (METHODS.index(row["method"]), int(row["seed"])))
    _write_json(
        manifest_path,
        {
            "schema_version": 1,
            "stage": stage,
            "target_count_per_method": target_count,
            "records": records,
        },
    )
    metrics_csv = _write_csv(stage_dir / "realization_metrics.csv", [
        {
            key: value
            for key, value in row.items()
            if key != "files"
        }
        for row in records
    ])

    expected_records = len(METHODS) * target_count
    expected_shape = tuple(int(item) for item in config["domain"]["expected_shape"])
    whole_section_shapes = True
    for row in records:
        raw_path = root / row["files"]["raw"]["path"]
        raw_shape = tuple(np.load(raw_path, mmap_mode="r", allow_pickle=False).shape)
        if raw_shape != expected_shape:
            whole_section_shapes = False
            break
    all_finite = len(records) == expected_records and all(
        bool(row["finite"]) for row in records
    )
    all_positive = all(bool(row["positive_impedance"]) for row in records)
    orientation_maximum = max(
        float(row["orientation_mae_degrees"]) for row in records
    )
    gates = {
        "record_count": len(records) == expected_records,
        "all_finite": all_finite,
        "all_positive_impedance": all_positive,
        "orientation_mae": orientation_maximum
        <= float(config["gates"]["pilot_orientation_mae_deg_max"]),
        "cgan_same_seed_exact": bool(
            reproducibility_check.get("same_seed_exact", False)
        ),
        "cgan_different_seed_not_equal": bool(
            reproducibility_check.get("different_seed_not_equal", False)
        ),
        "cgan_batch_norm_fixed": bool(
            generator_state["batch_norm_all_evaluation"]
        ),
        "cgan_mc_dropout_enabled": bool(
            generator_state["dropout_all_stochastic"]
        ),
        "whole_section_shape_without_tiling": whole_section_shapes,
        "gpu_peak_fraction": float(gpu["peak_fraction"])
        <= float(config["gates"]["gpu_peak_fraction_max"]),
    }
    status = "pass" if all(gates.values()) else "fail"
    figure_paths: list[Path] = []
    derived_paths: list[Path] = []
    if stage == PILOT_STAGE:
        figure_dir = stage_dir / "figures"
        figure_paths.extend(
            _plot_pilot_grid(
                figure_dir / "pilot_perturbations",
                root=root,
                records=records,
                cdps=audit["cdps"],
                time_ms=audit["time_ms"],
                kind="perturbation",
                valid_mask=audit["valid_mask"].astype(bool),
            )
        )
        figure_paths.extend(
            _plot_pilot_grid(
                figure_dir / "pilot_impedance",
                root=root,
                records=records,
                cdps=audit["cdps"],
                time_ms=audit["time_ms"],
                kind="impedance",
                valid_mask=audit["valid_mask"].astype(bool),
            )
        )
        predictions, angle_source, angle_metrics = _derive_pilot_angle_predictions(
            stage_dir,
            root=root,
            records=records,
            reference_angle=audit["angle"],
            minimum_coherence=minimum_coherence,
        )
        derived_paths.extend([angle_source, angle_metrics])
        figure_paths.extend(
            _plot_pilot_angle_grid(
                figure_dir / "pilot_predicted_angles",
                predictions=predictions,
                cdps=audit["cdps"],
                time_ms=audit["time_ms"],
            )
        )
        figure_paths.append(
            _write_json(
                figure_dir / "figure_contract.json",
                {
                    "backend": "python_matplotlib",
                    "archetype": "image_plate_plus_quant",
                    "conclusion": (
                        "Under one physical scale and one input angle map, all "
                        "three methods produce finite positive impedance without "
                        "tiling, while genuine amplitude and texture differences "
                        "remain visible."
                    ),
                    "color_integrity": (
                        "All perturbation panels share one symmetric 99th-percentile "
                        "range; all impedance panels share one 1st-99th percentile "
                        "range. No panel-specific contrast was applied."
                    ),
                    "display_interpolation": (
                        "Bilinear interpolation, used only for rendering as the "
                        "Matplotlib analogue of MATLAB shading interp; source arrays, "
                        "physical scaling, color limits, and metrics are unchanged."
                    ),
                    "axis_geometry": (
                        "Equal data-unit aspect: one displayed CDP unit has the same "
                        "length as one displayed millisecond. Because the vertical "
                        "sampling interval is 2 ms, one array row is displayed twice "
                        "as high as one adjacent-CDP interval."
                    ),
                    "figure_size_inches": [7.2, 4.0],
                    "predicted_angle_maps": {
                        "estimator": (
                            "structure_tensor_time_down applied independently to "
                            "each saved high-pass pilot perturbation"
                        ),
                        "gradient_sigma_pixels": 1.0,
                        "tensor_sigma_pixels": 3.0,
                        "display_range_degrees": [-90.0, 90.0],
                        "colormap": (
                            "Custom axial blue-white-orange cyclic map; -90 and "
                            "+90 share the same purple endpoint"
                        ),
                        "panel_statistic": (
                            "Coherence-weighted axial MAE relative to the frozen "
                            "seismic-derived reference angle, evaluated where "
                            f"coherence >= {minimum_coherence:g}"
                        ),
                        "interpretation": (
                            "These are structure-tensor estimates from generated "
                            "fields, not outputs from the retired learned angle "
                            "regressor."
                        ),
                    },
                    "representations": {
                        "methods": list(METHODS),
                        "realization_seeds": seeds,
                        "training_checkpoint": "20k/seed42/epoch100 only",
                    },
                },
            )
        )
    stage_artifacts = [manifest_path, metrics_csv, *derived_paths, *figure_paths]
    if stage == FULL_STAGE:
        stage_artifacts.append(root / "pilot" / "manual_acceptance.json")
    artifact_manifest_path = _write_json(
        stage_dir / "artifact_manifest.json",
        {"files": _artifact_records(stage_artifacts, root)},
    )
    stage_artifacts.append(artifact_manifest_path)
    summary = {
        "schema_version": 1,
        "code_version": CODE_VERSION,
        "stage": stage,
        "status": status,
        "completed_at_utc": _utc_now(),
        "target_count_per_method": target_count,
        "record_count": len(records),
        "realization_seeds": seeds,
        "training_seed_comparison": False,
        "cgan_checkpoint_sha256": sha256_file(paths["checkpoint"]),
        "physical_residual_sigma": physical_sigma,
        "reference_highpass_scale": reference_scale,
        "gates": gates,
        "maximum_orientation_mae_degrees": orientation_maximum,
        "cgan_reproducibility": reproducibility_check,
        "cgan_module_state": generator_state,
        "gpu": gpu,
        "metrics_csv": metrics_csv.relative_to(root).as_posix(),
        "manifest": manifest_path.relative_to(root).as_posix(),
        "figures": _artifact_records(figure_paths, root) if figure_paths else [],
        "artifacts": _artifact_records(stage_artifacts, root),
        "manual_acceptance_required_before_full": (
            bool(config["gates"]["require_manual_pilot_acceptance"])
            if stage == PILOT_STAGE
            else False
        ),
    }
    _write_json(summary_path, summary)
    _set_stage_state(
        root,
        stage,
        status,
        summary=summary_path.relative_to(root).as_posix(),
        summary_sha256=sha256_file(summary_path),
    )
    if status != "pass":
        raise RuntimeError(f"{stage} safety gate failed: {gates}")
    return summary


def _reflectivity(impedance: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    result = np.full(np.asarray(impedance).shape, np.nan, dtype=np.float64)
    data = np.asarray(impedance, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    for trace in range(data.shape[1]):
        for start, stop in _contiguous_runs(mask[:, trace]):
            segment = data[start:stop, trace]
            if segment.size < 2:
                continue
            values = (segment[1:] - segment[:-1]) / (
                segment[1:] + segment[:-1] + 1e-12
            )
            result[start + 1 : stop, trace] = values
            result[start, trace] = 0.0
    return result


def _synthetic_seismic(
    impedance: np.ndarray,
    valid_mask: np.ndarray,
    wavelet: np.ndarray,
) -> np.ndarray:
    output = np.full(np.asarray(impedance).shape, np.nan, dtype=np.float64)
    reflectivity = _reflectivity(impedance, valid_mask)
    for trace in range(reflectivity.shape[1]):
        for start, stop in _contiguous_runs(valid_mask[:, trace]):
            segment = np.nan_to_num(reflectivity[start:stop, trace])
            output[start:stop, trace] = np.convolve(
                segment,
                wavelet,
                mode="same",
            )
    return output


def _eroded_mask(mask: np.ndarray, erosion_samples: int) -> np.ndarray:
    output = np.zeros(np.asarray(mask).shape, dtype=bool)
    for trace in range(mask.shape[1]):
        for start, stop in _contiguous_runs(mask[:, trace]):
            inner_start = start + int(erosion_samples)
            inner_stop = stop - int(erosion_samples)
            if inner_stop > inner_start:
                output[inner_start:inner_stop, trace] = True
    return output


def _pairwise_rmse_values(fields: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for first in range(fields.shape[0]):
        for second in range(first + 1, fields.shape[0]):
            values.append(
                float(np.sqrt(np.mean((fields[first] - fields[second]) ** 2)))
            )
    return np.asarray(values, dtype=np.float64)


def _pairwise_rmse(fields: np.ndarray) -> float:
    return float(np.mean(_pairwise_rmse_values(fields)))


def _mean_power_spectrum_2d(fields: np.ndarray) -> np.ndarray:
    return np.mean(
        np.abs(np.fft.fftshift(np.fft.fft2(fields, axes=(-2, -1)), axes=(-2, -1)))
        ** 2,
        axis=0,
    )


def _radial_power_spectrum(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spectra = _mean_power_spectrum_2d(fields)
    rows, columns = spectra.shape
    yy, xx = np.indices(spectra.shape)
    radius = np.sqrt((yy - rows // 2) ** 2 + (xx - columns // 2) ** 2).astype(int)
    maximum = int(radius.max())
    radial = np.bincount(radius.ravel(), spectra.ravel(), minlength=maximum + 1)
    counts = np.bincount(radius.ravel(), minlength=maximum + 1)
    radial /= np.maximum(counts, 1)
    return np.arange(radial.size, dtype=np.int32), radial.astype(np.float64)


def _semivariograms(fields: np.ndarray, maximum_lag: int = 30) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    directions = {
        "horizontal": (0, 1),
        "vertical": (1, 0),
        "diagonal_down": (1, 1),
        "diagonal_up": (-1, 1),
    }
    for name, (dy, dx) in directions.items():
        for lag in range(1, maximum_lag + 1):
            row_offset = dy * lag
            col_offset = dx * lag
            first_rows = slice(max(0, row_offset), fields.shape[-2] + min(0, row_offset))
            second_rows = slice(max(0, -row_offset), fields.shape[-2] + min(0, -row_offset))
            first_cols = slice(max(0, col_offset), fields.shape[-1] + min(0, col_offset))
            second_cols = slice(max(0, -col_offset), fields.shape[-1] + min(0, -col_offset))
            difference = (
                fields[:, first_rows, first_cols]
                - fields[:, second_rows, second_cols]
            )
            rows.append(
                {
                    "direction": name,
                    "lag_pixels": lag,
                    "semivariance": float(0.5 * np.mean(difference**2)),
                }
            )
    return rows


def _plot_power_spectrum_2d(
    output_base: Path,
    *,
    spectra: dict[str, np.ndarray],
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    log_spectra: dict[str, np.ndarray] = {}
    pooled: list[np.ndarray] = []
    for method in METHODS:
        spectrum = np.asarray(spectra[method], dtype=np.float64)
        floor = max(float(np.max(spectrum)) * 1e-12, 1e-30)
        values = np.log10(spectrum + floor)
        log_spectra[method] = values
        pooled.append(values.ravel())
    limits = np.quantile(np.concatenate(pooled), [0.01, 0.995])
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    image = None
    for index, method in enumerate(METHODS):
        image = axes[index].imshow(
            log_spectra[method],
            extent=(-0.5, 0.5, 0.5, -0.5),
            aspect="auto",
            origin="upper",
            cmap="magma",
            vmin=float(limits[0]),
            vmax=float(limits[1]),
            interpolation="nearest",
        )
        axes[index].set(
            title=method.upper(),
            xlabel="Horizontal frequency (cycles/pixel)",
            ylabel=(
                "Vertical frequency (cycles/pixel)" if index == 0 else ""
            ),
        )
        axes[index].text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axes[index].transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
            color="white",
        )
    if image is not None:
        figure.colorbar(
            image,
            ax=axes,
            fraction=0.025,
            pad=0.02,
            label=r"$\log_{10}$ mean power",
        )
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _plot_semivariogram_comparison(
    output_base: Path,
    *,
    rows_by_method: dict[str, list[dict[str, Any]]],
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    directions = (
        "horizontal",
        "vertical",
        "diagonal_down",
        "diagonal_up",
    )
    labels = {
        "horizontal": "Horizontal",
        "vertical": "Vertical",
        "diagonal_down": "Diagonal down",
        "diagonal_up": "Diagonal up",
    }
    colors = {
        "horizontal": "#0072B2",
        "vertical": "#D55E00",
        "diagonal_down": "#009E73",
        "diagonal_up": "#CC79A7",
    }
    maximum = max(
        float(row["semivariance"])
        for method_rows in rows_by_method.values()
        for row in method_rows
    ) / 1e12
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for index, method in enumerate(METHODS):
        method_rows = rows_by_method[method]
        for direction in directions:
            selected = [
                row for row in method_rows if row["direction"] == direction
            ]
            axes[index].plot(
                [int(row["lag_pixels"]) for row in selected],
                [float(row["semivariance"]) / 1e12 for row in selected],
                label=labels[direction],
                color=colors[direction],
                linewidth=1.0,
            )
        axes[index].set(
            title=method.upper(),
            xlabel="Lag (pixels)",
            ylabel=(
                r"Semivariance ($10^{12}$ AI$^2$)" if index == 0 else ""
            ),
            xlim=(1, 30),
            ylim=(0.0, maximum * 1.05),
        )
        axes[index].text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axes[index].transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
        )
    axes[-1].legend(loc="lower right", fontsize=5.5)
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _plot_diversity_comparison(
    output_base: Path,
    *,
    pairwise_rmse: dict[str, np.ndarray],
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    values = [pairwise_rmse[method] / 1e6 for method in METHODS]
    figure, axis = plt.subplots(1, 1, figsize=(4.0, 2.8), constrained_layout=True)
    boxplot = axis.boxplot(
        values,
        labels=[method.upper() for method in METHODS],
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202020", "linewidth": 1.0},
    )
    for patch, color in zip(
        boxplot["boxes"],
        ("#56B4E9", "#E69F00", "#009E73"),
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    means = [float(np.mean(item)) for item in values]
    axis.scatter(
        np.arange(1, len(METHODS) + 1),
        means,
        color="#202020",
        marker="D",
        s=15,
        zorder=3,
        label="Mean",
    )
    axis.set(
        ylabel=r"Pairwise perturbation RMSE ($10^6$ AI)",
        title="Inter-realization diversity (435 pairs per method)",
    )
    axis.legend(loc="best", fontsize=6)
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def _plot_ensemble_summary(
    output_base: Path,
    *,
    method: str,
    time_ms: np.ndarray,
    cdps: np.ndarray,
    fields: np.ndarray,
    valid_mask: np.ndarray,
) -> list[Path]:
    import matplotlib.pyplot as plt

    _figure_style()
    quantiles = np.nanquantile(fields, [0.1, 0.5, 0.9], axis=0) / 1e6
    standard_deviation = np.nanstd(fields, axis=0, ddof=1) / 1e6
    panels = [fields[0] / 1e6, *quantiles, standard_deviation]
    titles = ["Realization 42001", "P10", "P50", "P90", "Ensemble SD"]
    extent = [cdps[0] - 0.5, cdps[-1] + 0.5, time_ms[-1] + 1, time_ms[0] - 1]
    valid_values = fields[:, valid_mask] / 1e6
    limits = np.quantile(valid_values, [0.01, 0.99])
    sd_limit = float(np.nanquantile(standard_deviation[valid_mask], 0.99))
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), constrained_layout=True)
    for index, axis in enumerate(axes.flat):
        if index >= len(panels):
            axis.axis("off")
            continue
        panel = np.where(valid_mask, panels[index], np.nan)
        if index == 4:
            image = axis.imshow(
                panel,
                extent=extent,
                aspect="auto",
                origin="upper",
                cmap="magma",
                vmin=0.0,
                vmax=sd_limit,
                interpolation="nearest",
            )
        else:
            image = axis.imshow(
                panel,
                extent=extent,
                aspect="auto",
                origin="upper",
                cmap="viridis",
                vmin=float(limits[0]),
                vmax=float(limits[1]),
                interpolation="nearest",
            )
        axis.set(title=titles[index], xlabel="CDP")
        if index % 3 == 0:
            axis.set_ylabel("Two-way time (ms)")
        figure.colorbar(
            image,
            ax=axis,
            fraction=0.046,
            pad=0.02,
            label=r"AI ($10^6$ kg m$^{-2}$ s$^{-1}$)",
        )
        axis.text(
            0.01,
            0.99,
            chr(ord("a") + index),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=8,
            color="white",
        )
    figure.suptitle(f"{method.upper()} real-data impedance ensemble", fontsize=9)
    outputs = _save_figure_bundle(figure, output_base)
    plt.close(figure)
    return outputs


def run_evaluation(
    config_path: str | Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    config, paths = load_real_data_config(config_path)
    root, _ = _prepare_output_root(config, paths, stage="evaluate", resume=resume)
    full_summary_path = root / "full" / "full_summary.json"
    if not full_summary_path.is_file() or _load_json(full_summary_path).get(
        "status"
    ) != "pass":
        raise RuntimeError("Full 30-realization stage must pass before evaluation")
    evaluation_dir = root / "evaluation"
    summary_path = evaluation_dir / "evaluation_summary.json"
    artifact_manifest_path = evaluation_dir / "artifact_manifest.json"
    state = _read_state(root).get("stages", {}).get("evaluate", {})
    if (
        resume
        and state.get("status") == "pass"
        and summary_path.is_file()
        and artifact_manifest_path.is_file()
    ):
        if state.get("summary_sha256") != sha256_file(summary_path):
            raise ValueError("Completed evaluation summary hash changed")
        completed_summary = _load_json(summary_path)
        _verify_artifact_records(completed_summary.get("artifacts", []), root)
        return completed_summary
    if (
        evaluation_dir.exists()
        and any(evaluation_dir.iterdir())
        and not resume
    ):
        raise FileExistsError(
            f"Evaluation output already exists: {evaluation_dir}. "
            "Use --resume only after verifying the frozen identity."
        )
    _set_stage_state(root, "evaluate", "running")
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    audit = _load_audit_arrays(root)
    audit_summary = _load_json(root / "audit" / "audit_summary.json")
    full_manifest = _load_json(root / "full" / "realization_manifest.json")
    records = full_manifest["records"]
    valid_mask = audit["valid_mask"].astype(bool)
    wavelet_options = config["wavelet"]
    wavelet = ricker_wavelet(
        float(wavelet_options["dominant_frequency_hz"]),
        float(wavelet_options["sample_interval_ms"]) / 1000.0,
        int(wavelet_options["sample_count"]),
    )
    evaluation_mask = _eroded_mask(
        valid_mask,
        int(wavelet_options["evaluation_mask_erosion_samples"]),
    )
    background_synthetic = _synthetic_seismic(
        audit["background"],
        valid_mask,
        wavelet,
    )
    observed = audit["seismic"].astype(np.float64)
    scale_numerator = float(
        np.sum(observed[evaluation_mask] * background_synthetic[evaluation_mask])
    )
    scale_denominator = float(
        np.sum(background_synthetic[evaluation_mask] ** 2)
    )
    global_scale = scale_numerator / max(scale_denominator, 1e-12)
    scaled_background_synthetic = global_scale * background_synthetic
    observed_evaluation = observed[evaluation_mask]
    background_evaluation = scaled_background_synthetic[evaluation_mask]
    background_forward = {
        "correlation": float(
            np.corrcoef(observed_evaluation, background_evaluation)[0, 1]
        ),
        "normalized_rmse": float(
            np.sqrt(np.mean((observed_evaluation - background_evaluation) ** 2))
            / max(np.std(observed_evaluation, ddof=1), 1e-12)
        ),
    }

    method_summaries: dict[str, Any] = {}
    all_artifacts: list[Path] = []
    forward_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    semivariogram_rows: list[dict[str, Any]] = []
    power_spectra_2d: dict[str, np.ndarray] = {}
    semivariograms_by_method: dict[str, list[dict[str, Any]]] = {}
    diversity_by_method: dict[str, np.ndarray] = {}
    for method in METHODS:
        method_records = sorted(
            [row for row in records if row["method"] == method],
            key=lambda row: int(row["seed"]),
        )
        if len(method_records) != int(config["simulation"]["full_count"]):
            raise ValueError(f"{method} does not contain 30 realizations")
        impedance = np.stack(
            [
                np.load(
                    root / row["files"]["impedance"]["path"],
                    allow_pickle=False,
                )
                for row in method_records
            ]
        ).astype(np.float64)
        perturbations = np.stack(
            [
                np.load(
                    root / row["files"]["perturbation"]["path"],
                    allow_pickle=False,
                )
                for row in method_records
            ]
        ).astype(np.float64)
        power_spectra_2d[method] = _mean_power_spectrum_2d(perturbations)
        radius, power = _radial_power_spectrum(perturbations)
        for radius_value, power_value in zip(radius, power):
            spectrum_rows.append(
                {
                    "method": method,
                    "radial_frequency_index": int(radius_value),
                    "mean_power": float(power_value),
                }
            )
        method_semivariograms = _semivariograms(perturbations)
        semivariograms_by_method[method] = method_semivariograms
        for row in method_semivariograms:
            semivariogram_rows.append({"method": method, **row})
        correlations: list[float] = []
        normalized_rmse: list[float] = []
        for row, realization in zip(method_records, impedance):
            synthetic = global_scale * _synthetic_seismic(
                realization,
                valid_mask,
                wavelet,
            )
            observed_values = observed[evaluation_mask]
            synthetic_values = synthetic[evaluation_mask]
            correlation = float(
                np.corrcoef(observed_values, synthetic_values)[0, 1]
            )
            nrmse = float(
                np.sqrt(np.mean((observed_values - synthetic_values) ** 2))
                / max(np.std(observed_values, ddof=1), 1e-12)
            )
            correlations.append(correlation)
            normalized_rmse.append(nrmse)
            forward_rows.append(
                {
                    "method": method,
                    "seed": int(row["seed"]),
                    "correlation": correlation,
                    "normalized_rmse": nrmse,
                }
            )
        diversity_values = _pairwise_rmse_values(perturbations)
        diversity_by_method[method] = diversity_values
        method_summaries[method] = {
            "pairwise_perturbation_rmse": float(
                np.mean(diversity_values)
            ),
            "pairwise_perturbation_rmse_quantiles": {
                str(quantile): float(np.quantile(diversity_values, quantile))
                for quantile in (0.1, 0.5, 0.9)
            },
            "perturbation_std_mean": float(
                np.mean(np.std(perturbations, axis=(-2, -1), ddof=1))
            ),
            "forward_correlation_mean": float(np.mean(correlations)),
            "forward_correlation_std": float(np.std(correlations, ddof=1)),
            "forward_nrmse_mean": float(np.mean(normalized_rmse)),
            "forward_nrmse_std": float(np.std(normalized_rmse, ddof=1)),
            "minimum_impedance": float(np.nanmin(impedance)),
            "maximum_impedance": float(np.nanmax(impedance)),
        }
        all_artifacts.extend(
            _plot_ensemble_summary(
                evaluation_dir / "figures" / f"{method}_ensemble",
                method=method,
                time_ms=audit["time_ms"],
                cdps=audit["cdps"],
                fields=impedance,
                valid_mask=valid_mask,
            )
        )

    all_artifacts.extend(
        _plot_power_spectrum_2d(
            evaluation_dir / "figures" / "power_spectrum_2d",
            spectra=power_spectra_2d,
        )
    )
    all_artifacts.extend(
        _plot_semivariogram_comparison(
            evaluation_dir / "figures" / "semivariogram_comparison",
            rows_by_method=semivariograms_by_method,
        )
    )
    all_artifacts.extend(
        _plot_diversity_comparison(
            evaluation_dir / "figures" / "diversity_comparison",
            pairwise_rmse=diversity_by_method,
        )
    )

    forward_csv = _write_csv(evaluation_dir / "forward_seismic_metrics.csv", forward_rows)
    spectrum_csv = _write_csv(evaluation_dir / "radial_power_spectra.csv", spectrum_rows)
    semivariogram_csv = _write_csv(
        evaluation_dir / "semivariograms.csv",
        semivariogram_rows,
    )
    all_artifacts.extend([forward_csv, spectrum_csv, semivariogram_csv])

    well_stds = {
        row["name"]: float(row["residual_std"]) for row in audit_summary["wells"]
    }
    well_order = [str(row["name"]) for row in audit_summary["wells"]]
    residual_spectra: dict[str, np.ndarray] = {}
    residual_frequencies: np.ndarray | None = None
    well_spectrum_rows: list[dict[str, Any]] = []
    for index, name in enumerate(well_order):
        frequencies, normalized_power = _normalized_welch_spectrum(
            audit["residuals"][index],
            sample_interval_seconds=float(config["domain"]["sample_interval_ms"])
            / 1000.0,
        )
        if residual_frequencies is None:
            residual_frequencies = frequencies
        elif not np.array_equal(residual_frequencies, frequencies):
            raise ValueError("Well residual spectra do not share one frequency grid")
        residual_spectra[name] = normalized_power
        for frequency, power in zip(frequencies, normalized_power):
            well_spectrum_rows.append(
                {
                    "well": name,
                    "frequency_hz": float(frequency),
                    "normalized_power_density": float(power),
                }
            )
    loo_rows: list[dict[str, Any]] = []
    for held_out, held_out_std in well_stds.items():
        calibration = float(
            np.mean([value for name, value in well_stds.items() if name != held_out])
        )
        calibration_spectrum = np.mean(
            [
                spectrum
                for name, spectrum in residual_spectra.items()
                if name != held_out
            ],
            axis=0,
        )
        loo_rows.append(
            {
                "held_out_well": held_out,
                "held_out_residual_std": held_out_std,
                "calibration_std_from_other_two": calibration,
                "held_out_over_calibration": held_out_std / calibration,
                "spectral_jensen_shannon_divergence": (
                    _jensen_shannon_divergence(
                        residual_spectra[held_out],
                        calibration_spectrum,
                    )
                ),
            }
        )
    loo_csv = _write_csv(evaluation_dir / "leave_one_well_out.csv", loo_rows)
    well_spectrum_csv = _write_csv(
        evaluation_dir / "well_residual_spectra.csv",
        well_spectrum_rows,
    )
    all_artifacts.extend([loo_csv, well_spectrum_csv])

    report_path = evaluation_dir / "technical_report.md"
    report_lines = [
        "# Real-data stochastic acoustic-impedance application",
        "",
        "## Scope and evidence boundary",
        "",
        "The application uses pixel-coordinate seismic dip, a 10-Hz deterministic "
        "linear-impedance background, and three in-domain wells for amplitude "
        "calibration. It is stochastic geostatistical impedance modeling, not "
        "stochastic seismic inversion, and the wells are not hard constraints.",
        "",
        "## Frozen implementation",
        "",
        f"- Domain: CDP 1500–2300, 2226–2510 ms ({audit['angle'].shape[0]}×{audit['angle'].shape[1]}).",
        f"- Physical residual scale: {audit_summary['physical_residual_sigma']:.6g} kg m^-2 s^-1.",
        f"- Common reference high-pass scale: {audit_summary['filter']['reference_highpass_scale']:.9f}.",
        f"- Forward wavelet: 25-Hz zero-phase Ricker; common amplitude/polarity scalar {global_scale:.6g}.",
        f"- Scaled deterministic-background forward QC: correlation "
        f"{background_forward['correlation']:.4f}; normalized RMSE "
        f"{background_forward['normalized_rmse']:.4f}.",
        "- cGAN: one 20k/seed42/epoch100 model, 30 MC-dropout realizations; no training-seed comparison.",
        "",
        "## Ensemble and forward-seismic summaries",
        "",
    ]
    for method in METHODS:
        values = method_summaries[method]
        report_lines.append(
            f"- **{method.upper()}**: pairwise perturbation RMSE "
            f"{values['pairwise_perturbation_rmse']:.6g}; mean forward correlation "
            f"{values['forward_correlation_mean']:.4f}; mean normalized RMSE "
            f"{values['forward_nrmse_mean']:.4f}."
        )
    report_lines.extend(
        [
            "",
            "## Leave-one-well-out amplitude checks",
            "",
        ]
    )
    for row in loo_rows:
        report_lines.append(
            f"- **{row['held_out_well']}**: held-out/calibration SD ratio "
            f"{row['held_out_over_calibration']:.3f}; residual-spectrum "
            f"Jensen-Shannon divergence "
            f"{row['spectral_jensen_shannon_divergence']:.4f}."
        )
    report_lines.extend(
        [
            "",
            "## Required caveats",
            "",
            "- No independent impedance truth exists over the section.",
            "- The three wells did not enter the deterministic inversion, but they "
            "do enter the perturbation-amplitude calibration; leave-one-well-out "
            "checks therefore carry the external consistency evidence.",
            "- Forward seismic agreement is a fixed-wavelet ensemble QC and was not "
            "used to select or tune individual realizations.",
            "- Results outside the original inversion-valid mask are not reported.",
            "",
        ]
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    all_artifacts.append(report_path)
    figure_contract = _write_json(
        evaluation_dir / "figures" / "figure_contract.json",
        {
            "backend": "python_matplotlib",
            "archetype": "image_plate_plus_quant",
            "ensemble_conclusion": (
                "Each method is shown with realization 42001 and P10/P50/P90/"
                "ensemble-SD summaries under one method-specific impedance scale."
            ),
            "cross_method_conclusion": (
                "Two-dimensional power, directional semivariograms, and all unique "
                "within-method realization pairs quantify texture and diversity "
                "using direct field statistics."
            ),
            "image_integrity": {
                "local_selective_adjustment": False,
                "displayed_realization_seed": 42001,
                "ensemble_quantiles": [0.1, 0.5, 0.9],
                "shared_cross_method_scales": True,
            },
        },
    )
    all_artifacts.append(figure_contract)
    artifact_manifest_path = _write_json(
        evaluation_dir / "artifact_manifest.json",
        {"files": _artifact_records(all_artifacts, root)},
    )
    all_artifacts.append(artifact_manifest_path)

    summary = {
        "schema_version": 1,
        "code_version": CODE_VERSION,
        "stage": "evaluate",
        "status": "pass",
        "completed_at_utc": _utc_now(),
        "wavelet": {
            **wavelet_options,
            "samples": wavelet.tolist(),
            "global_amplitude_and_polarity_scale": global_scale,
        },
        "background_forward_qc": background_forward,
        "evaluation_mask_samples": int(evaluation_mask.sum()),
        "method_summaries": method_summaries,
        "leave_one_well_out": loo_rows,
        "artifacts": _artifact_records(all_artifacts, root),
        "evidence_boundary": (
            "External feasibility and consistency demonstration; not independent "
            "ground-truth accuracy and not stochastic seismic inversion."
        ),
    }
    _write_json(summary_path, summary)
    _set_stage_state(
        root,
        "evaluate",
        "pass",
        summary=summary_path.relative_to(root).as_posix(),
        summary_sha256=sha256_file(summary_path),
    )
    return summary


def run_real_data_application(
    config_path: str | Path,
    *,
    stage: str,
    resume: bool = False,
    accept_pilot: bool = False,
) -> dict[str, Any]:
    if stage == "audit":
        return run_audit(config_path, resume=resume)
    if stage in {PILOT_STAGE, FULL_STAGE}:
        return run_simulation_stage(
            config_path,
            stage=stage,
            resume=resume,
            accept_pilot=accept_pilot,
        )
    if stage == "evaluate":
        return run_evaluation(config_path, resume=resume)
    raise ValueError(f"Unsupported real-data stage: {stage}")
