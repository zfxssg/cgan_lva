"""Fixed 1,000-realization timing benchmark for the three methods."""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .analysis_protocol import (
    atomic_json,
    expand_realization_inputs,
    load_analysis_protocol,
    select_fixed_windows,
    sha256_file,
)
from .comprehensive_evaluation import _load_generator
from .simulations import LocalFFTMA


TIMING_METHODS = ("cgan", "fftma", "dssla_1worker", "dssla_16workers")
DIRECT_TIMING_METHODS = ("cgan", "fftma")
TIMING_MODES = ("generation_only", "end_to_end")
ESTIMATED_TIMING_MODE = "diversity_wall_clock_estimate"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_fixed_angles(
    dataset_root: Path, metadata: Sequence[dict[str, Any]]
) -> torch.Tensor:
    """Read only the selected manifest-backed shard rows for end-to-end timing."""

    open_shards: dict[Path, np.ndarray] = {}
    angles: list[torch.Tensor] = []
    try:
        for row in metadata:
            path = (dataset_root / str(row["shard"])).resolve()
            if not path.is_relative_to(dataset_root):
                raise ValueError("Selected timing shard leaves the frozen dataset")
            shard = open_shards.get(path)
            if shard is None:
                shard = np.load(path, mmap_mode="r", allow_pickle=False)
                open_shards[path] = shard
            sample = np.asarray(shard[int(row["shard_index"]), 0:1], dtype=np.float32)
            angles.append(torch.from_numpy(sample.copy()))
        return torch.stack(angles)
    finally:
        for shard in open_shards.values():
            memory_map = getattr(shard, "_mmap", None)
            if memory_map is not None:
                memory_map.close()


def _initialize_selection(
    output: Path,
    *,
    protocol_path: Path,
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "benchmark_identity.json"
    identity = {
        "schema_version": 1,
        "protocol": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "parent_count": len(metadata),
        "parent_ids": [row["parent_id"] for row in metadata],
        "window_id": [row["window_id"] for row in metadata],
        "angle_sha256": None,
    }
    angle_path = output / "angles.npy"
    selection_path = output / "selection.csv"
    if identity_path.exists():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing["protocol_sha256"] != identity["protocol_sha256"]:
            raise ValueError("Existing timing output uses a different protocol")
        existing_angles = np.load(angle_path)
        if not np.array_equal(existing_angles, angles.numpy()[:, 0]):
            raise ValueError("Existing timing angles differ")
        return
    disallowed = [path for path in output.iterdir() if path.name not in {"methods"}]
    if disallowed:
        raise FileExistsError(
            f"Timing output contains unrecognized artifacts: {disallowed}"
        )
    np.save(angle_path, angles.numpy()[:, 0], allow_pickle=False)
    _write_csv(selection_path, list(metadata))
    identity["angle_sha256"] = sha256_file(angle_path)
    atomic_json(identity_path, identity)


def _method_result_template(
    *,
    protocol_path: Path,
    method: str,
    total_realizations: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "running",
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "protocol": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "method": method,
        "samples_per_repeat": total_realizations,
        "timing_regions_measured_within_same_repeat": True,
        "method_metadata": metadata,
        "modes": {
            mode: {"repeat_seconds": [], "warmup_completed_for_process": False}
            for mode in TIMING_MODES
        },
    }


def _load_or_initialize_method_result(
    path: Path,
    *,
    protocol_path: Path,
    method: str,
    total_realizations: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if not path.exists():
        return _method_result_template(
            protocol_path=protocol_path,
            method=method,
            total_realizations=total_realizations,
            metadata=metadata,
        )
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["protocol_sha256"] != sha256_file(protocol_path):
        raise ValueError(f"Existing {method} timing uses a different protocol")
    if result["samples_per_repeat"] != total_realizations:
        raise ValueError(f"Existing {method} timing uses a different workload")
    return result


def _summarize_mode(record: dict[str, Any], samples: int) -> None:
    values = np.asarray(record["repeat_seconds"], dtype=np.float64)
    record.update(
        {
            "measured_repeats": int(values.size),
            "median_seconds": float(np.median(values)),
            "minimum_seconds": float(values.min()),
            "maximum_seconds": float(values.max()),
            "range_seconds": float(values.max() - values.min()),
            "median_seconds_per_realization": float(np.median(values) / samples),
            "median_realizations_per_second": float(samples / np.median(values)),
        }
    )


def _run_paired_repeats(
    *,
    result: dict[str, Any],
    result_path: Path,
    warmup: Callable[[], Any],
    measured: Callable[[], tuple[float, float]],
    warmup_repeats: int,
    measured_repeats: int,
) -> None:
    generation = result["modes"]["generation_only"]
    end_to_end = result["modes"]["end_to_end"]
    if len(generation["repeat_seconds"]) != len(end_to_end["repeat_seconds"]):
        raise ValueError("Paired timing records have unequal repeat counts")
    if len(generation["repeat_seconds"]) >= measured_repeats:
        for record in (generation, end_to_end):
            _summarize_mode(record, int(result["samples_per_repeat"]))
        return
    warmup_seconds = []
    for _ in range(warmup_repeats):
        started = time.perf_counter()
        output = warmup()
        elapsed = time.perf_counter() - started
        warmup_seconds.append(elapsed)
        del output
        gc.collect()
    for record in (generation, end_to_end):
        record["warmup_completed_for_process"] = True
        record["warmup_repeats_for_process"] = warmup_repeats
        record["warmup_seconds_for_process"] = warmup_seconds
    result["updated_at_utc"] = _utc_now()
    atomic_json(result_path, result)
    while len(generation["repeat_seconds"]) < measured_repeats:
        generation_seconds, end_to_end_seconds = measured()
        generation["repeat_seconds"].append(generation_seconds)
        end_to_end["repeat_seconds"].append(end_to_end_seconds)
        gc.collect()
        result["updated_at_utc"] = _utc_now()
        atomic_json(result_path, result)
        print(
            json.dumps(
                {
                    "event": "timing_repeat_complete",
                    "method": result["method"],
                    "timing_regions": ["generation_only", "end_to_end"],
                    "completed": len(generation["repeat_seconds"]),
                    "total": measured_repeats,
                    "generation_only_seconds": generation_seconds,
                    "end_to_end_seconds": end_to_end_seconds,
                }
            ),
            flush=True,
        )
    for record in (generation, end_to_end):
        _summarize_mode(record, int(result["samples_per_repeat"]))
    atomic_json(result_path, result)


def _run_cgan(
    *,
    protocol: dict[str, Any],
    protocol_path: Path,
    output: Path,
    main_config: dict[str, Any],
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    options = protocol["fair_timing"]
    device = torch.device(main_config["runtime"]["device"])
    training_seed = int(options["representative_generator_seed"])
    generator, checkpoint = _load_generator(
        main_config,
        protocol["_resolved"]["checkpoint_paths"][training_seed],
        device,
    )
    if int(checkpoint["epoch"]) != 100:
        raise ValueError("Timing requires the representative epoch-100 checkpoint")
    batch_size = int(options["generator_batch_size"])
    total = int(options["total_realizations"])
    method_dir = output / "methods"
    method_dir.mkdir(parents=True, exist_ok=True)
    result_path = method_dir / "cgan.json"
    result = _load_or_initialize_method_result(
        result_path,
        protocol_path=protocol_path,
        method="cgan",
        total_realizations=total,
        metadata={
            "label": "cGAN",
            "training_seed": training_seed,
            "checkpoint_sha256": sha256_file(
                protocol["_resolved"]["checkpoint_paths"][training_seed]
            ),
            "batch_size": batch_size,
            "precision": "float32 inference",
            "parallelization": "CUDA batches",
        },
    )
    torch.manual_seed(int(options["seed"]))
    torch.cuda.manual_seed_all(int(options["seed"]))

    def paired_run() -> tuple[float, float]:
        torch.cuda.synchronize(device)
        end_to_end_started = time.perf_counter()
        selected = _read_fixed_angles(Path(protocol["_resolved"]["dataset_root"]), metadata)
        batch, _ = expand_realization_inputs(
            selected, metadata, int(options["realizations_per_parent"])
        )
        batch_device = batch.to(device)
        torch.cuda.synchronize(device)
        generation_started = time.perf_counter()
        generated: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, total, batch_size):
                generated.append(
                    generator(batch_device[start : start + batch_size]).float()
                )
        torch.cuda.synchronize(device)
        generation_seconds = time.perf_counter() - generation_started
        values = torch.cat(generated, dim=0).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite cGAN timing output")
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        del values, generated, batch_device, batch, selected
        return generation_seconds, end_to_end_seconds

    try:
        _run_paired_repeats(
            result=result,
            result_path=result_path,
            warmup=paired_run,
            measured=paired_run,
            warmup_repeats=int(options["gpu_warmup_repeats"]),
            measured_repeats=int(options["measured_repeats"]),
        )
    finally:
        del generator
        torch.cuda.empty_cache()
    result["status"] = "pass"
    result["updated_at_utc"] = _utc_now()
    atomic_json(result_path, result)
    return result


def _run_fftma(
    *,
    protocol: dict[str, Any],
    protocol_path: Path,
    output: Path,
    dataset_config: dict[str, Any],
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    options = protocol["fair_timing"]
    device = torch.device("cuda")
    simulator = LocalFFTMA(
        range_major=float(dataset_config["range_major"]),
        range_minor=float(dataset_config["range_minor"]),
        exponent_parameter=float(dataset_config["exponent_parameter"]),
        window_radius=int(dataset_config["window_radius"]),
        row_block=int(options["fftma_row_block"]),
    ).to(device)
    batch_size = int(options["fftma_batch_size"])
    total = int(options["total_realizations"])
    torch_generator = torch.Generator(device=device)
    torch_generator.manual_seed(int(options["seed"]))
    method_dir = output / "methods"
    method_dir.mkdir(parents=True, exist_ok=True)
    result_path = method_dir / "fftma.json"
    result = _load_or_initialize_method_result(
        result_path,
        protocol_path=protocol_path,
        method="fftma",
        total_realizations=total,
        metadata={
            "label": "FFT-MA",
            "batch_size": batch_size,
            "row_block": int(options["fftma_row_block"]),
            "precision": "float32",
            "parallelization": "CUDA local filters",
        },
    )

    def paired_run() -> tuple[float, float]:
        torch.cuda.synchronize(device)
        end_to_end_started = time.perf_counter()
        selected = _read_fixed_angles(Path(protocol["_resolved"]["dataset_root"]), metadata)
        batch, _ = expand_realization_inputs(
            selected, metadata, int(options["realizations_per_parent"])
        )
        batch_device = batch.to(device)
        torch.cuda.synchronize(device)
        generation_started = time.perf_counter()
        generated: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, total, batch_size):
                generated.append(
                    simulator(
                        batch_device[start : start + batch_size],
                        generator=torch_generator,
                    )
                    .float()
                )
        torch.cuda.synchronize(device)
        generation_seconds = time.perf_counter() - generation_started
        values = torch.cat(generated, dim=0).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite FFT-MA timing output")
        end_to_end_seconds = time.perf_counter() - end_to_end_started
        del values, generated, batch_device, batch, selected
        return generation_seconds, end_to_end_seconds

    try:
        _run_paired_repeats(
            result=result,
            result_path=result_path,
            warmup=paired_run,
            measured=paired_run,
            warmup_repeats=int(options["gpu_warmup_repeats"]),
            measured_repeats=int(options["measured_repeats"]),
        )
    finally:
        del simulator
        torch.cuda.empty_cache()
    result["status"] = "pass"
    result["updated_at_utc"] = _utc_now()
    atomic_json(result_path, result)
    return result


def _parse_utc(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    normalized = re.sub(r"(\.\d{6})\d+([+-]\d{2}:\d{2})$", r"\1\2", normalized)
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("Timing observations must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _dssla_estimates_from_observation(
    *,
    start_completed_parents: int,
    start_utc: str,
    end_completed_parents: int,
    end_utc: str,
    realizations_per_parent: int,
    source_workers: int,
    target_realizations: int,
) -> dict[str, float | int]:
    """Normalize observed diversity-run throughput and estimate one-worker time."""

    observed_parents = end_completed_parents - start_completed_parents
    if observed_parents < 1:
        raise ValueError("Timing observation must span at least one parent")
    if realizations_per_parent < 1 or source_workers < 1 or target_realizations < 1:
        raise ValueError("Timing normalization values must be positive")
    elapsed_seconds = (_parse_utc(end_utc) - _parse_utc(start_utc)).total_seconds()
    if elapsed_seconds <= 0:
        raise ValueError("Timing observation must have positive elapsed time")
    observed_realizations = observed_parents * realizations_per_parent
    source_worker_seconds = elapsed_seconds * target_realizations / observed_realizations
    return {
        "observed_parent_count": observed_parents,
        "observed_realizations": observed_realizations,
        "observed_elapsed_seconds": elapsed_seconds,
        "target_realizations": target_realizations,
        "dssla_16workers_seconds": source_worker_seconds,
        "dssla_1worker_seconds": source_worker_seconds * source_workers,
    }


def estimate_dssla_timing_from_diversity_run(
    *,
    protocol_path: str | Path,
    output_dir: str | Path,
    completion_parent_count: int,
    completion_utc: str,
    capture_kind: str,
) -> dict[str, Any]:
    """Estimate DSS-LA timing from an observed diversity run."""

    protocol_file = Path(protocol_path).expanduser().resolve()
    protocol = load_analysis_protocol(protocol_file)
    options = protocol["fair_timing"]
    estimate_options = options["dssla_estimation"]
    source_protocol = (
        protocol_file.parent / estimate_options["source_protocol_relative_to_config"]
    ).resolve()
    expected_source_hash = str(estimate_options["source_protocol_sha256"]).lower()
    if sha256_file(source_protocol) != expected_source_hash:
        raise ValueError("Diversity source protocol hash mismatch")
    source_output = (
        protocol_file.parent / estimate_options["source_output_relative_to_config"]
    ).resolve()
    source_state = json.loads(
        (source_output / "state.json").read_text(encoding="utf-8")
    )
    if source_state["protocol_sha256"] != expected_source_hash:
        raise ValueError("Diversity state does not match the frozen source protocol")
    completed = len(source_state["stages"]["dssla"]["completed_parent_indices"])
    if completed < completion_parent_count:
        raise ValueError(
            "Diversity state has fewer completed parents than the observation"
        )

    observation_path = (
        protocol_file.parent / estimate_options["observation_relative_to_config"]
    ).resolve()
    observation = json.loads(observation_path.read_text(encoding="utf-8"))
    if observation["source_protocol_sha256"] != expected_source_hash:
        raise ValueError("Timing observation source hash mismatch")
    start = observation["start_observation"]
    observation["status"] = "pass"
    observation["completion_observation"] = {
        "completed_parent_count": completion_parent_count,
        "timestamp_utc": completion_utc,
        "capture_kind": capture_kind,
    }
    atomic_json(observation_path, observation)

    estimates = _dssla_estimates_from_observation(
        start_completed_parents=int(start["completed_parent_count"]),
        start_utc=str(start["timestamp_utc"]),
        end_completed_parents=completion_parent_count,
        end_utc=completion_utc,
        realizations_per_parent=int(estimate_options["source_realizations_per_parent"]),
        source_workers=int(estimate_options["source_workers"]),
        target_realizations=int(options["total_realizations"]),
    )
    estimates["start_completed_parent_count"] = int(start["completed_parent_count"])
    estimates["start_utc"] = str(start["timestamp_utc"])
    estimates["end_completed_parent_count"] = completion_parent_count
    estimates["end_utc"] = completion_utc
    estimates["capture_kind"] = capture_kind

    angles, metadata = select_fixed_windows(
        protocol["_resolved"]["dataset_root"],
        split=str(options["split"]),
        parents_per_scenario=int(options["parents_per_scenario"]),
        window_id=int(options["window_id"]),
        seed=int(options["parent_selection_seed"]),
    )
    output = Path(output_dir).expanduser().resolve()
    _initialize_selection(
        output,
        protocol_path=protocol_file,
        angles=angles,
        metadata=metadata,
    )
    method_dir = output / "methods"
    method_dir.mkdir(parents=True, exist_ok=True)
    source_workers = int(estimate_options["source_workers"])
    for method, workers in (("dssla_16workers", source_workers), ("dssla_1worker", 1)):
        estimate_seconds = float(estimates[f"{method}_seconds"])
        evidence_type = (
            "diversity_throughput_normalized_to_1000"
            if workers == source_workers
            else "linear_one_worker_scaling_from_16worker_diversity_throughput"
        )
        result = {
            "schema_version": 1,
            "status": "pass",
            "created_at_utc": _utc_now(),
            "updated_at_utc": _utc_now(),
            "protocol": str(protocol_file),
            "protocol_sha256": sha256_file(protocol_file),
            "method": method,
            "samples_per_repeat": int(options["total_realizations"]),
            "evidence_type": evidence_type,
            "direct_timing_generation_performed": False,
            "method_metadata": {
                "label": f"DSS-LA ({workers} worker{'s' if workers != 1 else ''})",
                "workers": workers,
                "source_workers": source_workers,
                "search_radius": int(estimate_options["search_radius"]),
                "max_neighbors": estimate_options["max_neighbors"],
            },
            "modes": {
                ESTIMATED_TIMING_MODE: {
                    "estimated_seconds": estimate_seconds,
                    "estimated_seconds_per_realization": estimate_seconds
                    / int(options["total_realizations"]),
                    "estimated_realizations_per_second": int(
                        options["total_realizations"]
                    )
                    / estimate_seconds,
                    "measured_repeats": 0,
                    "repeat_seconds": [],
                    "uncertainty_interval_available": False,
                }
            },
            "source_observation": estimates,
        }
        atomic_json(method_dir / f"{method}.json", result)
    final = _finalize(output, protocol)
    return final if final is not None else {
        "status": "dssla_estimates_ready",
        "output": str(output),
        "estimates": estimates,
    }


def _environment() -> dict[str, Any]:
    try:
        from threadpoolctl import threadpool_info

        threadpools = threadpool_info()
    except ImportError:
        threadpools = []
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_device_properties": (
            {
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "major": torch.cuda.get_device_properties(0).major,
                "minor": torch.cuda.get_device_properties(0).minor,
            }
            if torch.cuda.is_available()
            else None
        ),
        "threadpools": threadpools,
    }


def _finalize(output: Path, protocol: dict[str, Any]) -> dict[str, Any] | None:
    method_results = {}
    for method in TIMING_METHODS:
        path = output / "methods" / f"{method}.json"
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "pass":
            return None
        method_results[method] = value
    rows: list[dict[str, Any]] = []
    for method in TIMING_METHODS:
        result = method_results[method]
        modes = (
            TIMING_MODES
            if method in DIRECT_TIMING_METHODS
            else (ESTIMATED_TIMING_MODE,)
        )
        for mode in modes:
            record = result["modes"][mode]
            estimated = mode == ESTIMATED_TIMING_MODE
            reported_seconds = (
                float(record["estimated_seconds"])
                if estimated
                else float(record["median_seconds"])
            )
            rows.append(
                {
                    "method": method,
                    "label": result["method_metadata"]["label"],
                    "evidence_type": result.get(
                        "evidence_type", "direct_timing_measurement"
                    ),
                    "mode": mode,
                    "samples_per_repeat": result["samples_per_repeat"],
                    "measured_repeats": record["measured_repeats"],
                    "reported_statistic": (
                        "point_estimate_from_diversity_run"
                        if estimated
                        else "median_of_five_direct_repeats"
                    ),
                    "reported_seconds": reported_seconds,
                    "minimum_seconds": None if estimated else record["minimum_seconds"],
                    "maximum_seconds": None if estimated else record["maximum_seconds"],
                    "range_seconds": None if estimated else record["range_seconds"],
                    "seconds_per_realization": (
                        record["estimated_seconds_per_realization"]
                        if estimated
                        else record["median_seconds_per_realization"]
                    ),
                    "realizations_per_second": (
                        record["estimated_realizations_per_second"]
                        if estimated
                        else record["median_realizations_per_second"]
                    ),
                    "repeat_seconds": "|".join(
                        f"{value:.9f}" for value in record["repeat_seconds"]
                    ),
                }
            )
    _write_csv(output / "timing_summary.csv", rows)
    figures = _build_figure(output, rows)
    direct_generation = {
        row["method"]: float(row["reported_seconds"])
        for row in rows
        if row["mode"] == "generation_only"
    }
    dssla_estimates = {
        row["method"]: float(row["reported_seconds"])
        for row in rows
        if row["mode"] == ESTIMATED_TIMING_MODE
    }
    result = {
        "schema_version": 1,
        "status": "pass",
        "generated_at_utc": _utc_now(),
        "training_performed": False,
        "protocol_sha256": sha256_file(protocol["_resolved"]["config_path"]),
        "workload": {
            "parent_count": protocol["fair_timing"]["parent_count"],
            "realizations_per_parent": protocol["fair_timing"][
                "realizations_per_parent"
            ],
            "total_realizations": protocol["fair_timing"]["total_realizations"],
            "shape": [121, 121],
            "generation_only_definition": protocol["fair_timing"][
                "generation_only_definition"
            ],
            "end_to_end_definition": protocol["fair_timing"][
                "end_to_end_definition"
            ],
        },
        "evidence_boundary": {
            "directly_measured_methods": list(DIRECT_TIMING_METHODS),
            "estimated_methods": ["dssla_1worker", "dssla_16workers"],
            "dssla_direct_generation_performed": False,
            "dssla_uncertainty_range_available": False,
            "comparison_note": (
                "DSS-LA values are diversity-run wall-clock point estimates, not "
                "five-repeat direct measurements. Ratios involving DSS-LA are indicative."
            ),
        },
        "indicative_generation_time_ratios": {
            "cgan_vs_dssla_1worker": dssla_estimates["dssla_1worker"]
            / direct_generation["cgan"],
            "cgan_vs_dssla_16workers": dssla_estimates["dssla_16workers"]
            / direct_generation["cgan"],
            "fftma_vs_dssla_1worker": dssla_estimates["dssla_1worker"]
            / direct_generation["fftma"],
            "dssla_16workers_vs_1worker": dssla_estimates["dssla_1worker"]
            / dssla_estimates["dssla_16workers"],
        },
        "methods": method_results,
        "environment": _environment(),
        "figures": figures,
        "artifacts": {
            "selection": str(output / "selection.csv"),
            "angles": str(output / "angles.npy"),
            "summary_csv": str(output / "timing_summary.csv"),
            "summary_json": str(output / "timing_summary.json"),
        },
    }
    atomic_json(output / "timing_summary.json", result)
    return result


def _build_figure(output: Path, rows: Sequence[dict[str, Any]]) -> dict[str, str]:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    labels = {
        "cgan": "cGAN",
        "fftma": "FFT-MA",
        "dssla_1worker": "DSS-LA\n1 worker",
        "dssla_16workers": "DSS-LA\n16 workers",
    }
    colors = ["#3B6EA8", "#73995C", "#B56A55", "#D09A62"]
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 74 / 25.4))
    direct = {
        (row["method"], row["mode"]): row
        for row in rows
        if row["method"] in DIRECT_TIMING_METHODS
    }
    positions = np.arange(len(DIRECT_TIMING_METHODS))
    width = 0.34
    for mode_index, mode in enumerate(TIMING_MODES):
        selected = [direct[(method, mode)] for method in DIRECT_TIMING_METHODS]
        values = [float(row["reported_seconds"]) for row in selected]
        lower = [value - float(row["minimum_seconds"]) for value, row in zip(values, selected)]
        upper = [float(row["maximum_seconds"]) - value for value, row in zip(values, selected)]
        axes[0].bar(
            positions + (mode_index - 0.5) * width,
            values,
            width,
            yerr=[lower, upper],
            label="Generation only" if mode == "generation_only" else "End to end",
            color=("#3B6EA8" if mode == "generation_only" else "#9BB7D3"),
            edgecolor="#333333",
            linewidth=0.5,
            capsize=2.5,
        )
    axes[0].set_xticks(positions, [labels[method] for method in DIRECT_TIMING_METHODS])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Seconds per 1,000 realizations (log scale)")
    axes[0].set_title("Direct measurements (five repeats)", loc="left", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.5)

    comparison_rows = {}
    for row in rows:
        if row["mode"] == "generation_only" or row["mode"] == ESTIMATED_TIMING_MODE:
            comparison_rows[row["method"]] = row
    comparison_values = [
        float(comparison_rows[method]["reported_seconds"]) for method in TIMING_METHODS
    ]
    bars = axes[1].bar(
        np.arange(len(TIMING_METHODS)),
        comparison_values,
        color=colors,
        edgecolor="#333333",
        linewidth=0.5,
    )
    for index in (2, 3):
        bars[index].set_hatch("////")
    axes[1].set_yscale("log")
    axes[1].set_xticks(
        np.arange(len(TIMING_METHODS)), [labels[method] for method in TIMING_METHODS]
    )
    axes[1].set_ylabel("Seconds per 1,000 realizations (log scale)")
    axes[1].set_title(
        "Direct measurements vs diversity-run estimates", loc="left", fontsize=8
    )
    axes[1].legend(
        handles=[
            Patch(facecolor="#8AA6C4", edgecolor="#333333", label="Direct median"),
            Patch(
                facecolor="#C88A68",
                edgecolor="#333333",
                hatch="////",
                label="Diversity-run estimate",
            ),
        ],
        frameon=False,
        fontsize=6.5,
    )
    for panel_index, axis in enumerate(axes):
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.text(
            -0.12,
            1.04,
            chr(ord("a") + panel_index),
            transform=axis.transAxes,
            fontweight="bold",
        )
    fig.suptitle(
        "Timing: direct GPU measurements and diversity-run DSS-LA estimates",
        x=0.02,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    base = figure_dir / "fair_timing"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            base.with_suffix(f".{suffix}"),
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    return {
        "png": str(base.with_suffix(".png")),
        "pdf": str(base.with_suffix(".pdf")),
        "svg": str(base.with_suffix(".svg")),
    }


def run_fair_timing(
    *,
    protocol_path: str | Path,
    output_dir: str | Path,
    method: str,
) -> dict[str, Any]:
    """Directly time cGAN or FFT-MA and finalize when DSS estimates also exist."""

    if method not in DIRECT_TIMING_METHODS:
        raise ValueError(f"method must be one of {DIRECT_TIMING_METHODS}")
    protocol_file = Path(protocol_path).expanduser().resolve()
    protocol = load_analysis_protocol(protocol_file)
    resolved = protocol["_resolved"]
    options = protocol["fair_timing"]
    if int(options["parent_count"]) != int(options["parents_per_scenario"]) * 2:
        raise ValueError("Timing parent-count identity mismatch")
    if int(options["total_realizations"]) != int(options["parent_count"]) * int(
        options["realizations_per_parent"]
    ):
        raise ValueError("Timing benchmark must retain exactly 1,000 realizations")
    angles, metadata = select_fixed_windows(
        resolved["dataset_root"],
        split=str(options["split"]),
        parents_per_scenario=int(options["parents_per_scenario"]),
        window_id=int(options["window_id"]),
        seed=int(options["parent_selection_seed"]),
    )
    if len(metadata) != 20 or int(options["total_realizations"]) != 1000:
        raise ValueError("Frozen fair timing requires 20 parents and 1,000 outputs")
    output = Path(output_dir).expanduser().resolve()
    _initialize_selection(
        output,
        protocol_path=protocol_file,
        angles=angles,
        metadata=metadata,
    )
    main_config = json.loads(
        Path(resolved["main_training_config"]).read_text(encoding="utf-8")
    )
    if method == "cgan":
        result = _run_cgan(
            protocol=protocol,
            protocol_path=protocol_file,
            output=output,
            main_config=main_config,
            angles=angles,
            metadata=metadata,
        )
    else:
        dataset_config = json.loads(
            (Path(resolved["dataset_root"]) / "config.json").read_text(
                encoding="utf-8"
            )
        )
        result = _run_fftma(
            protocol=protocol,
            protocol_path=protocol_file,
            output=output,
            dataset_config=dataset_config,
            angles=angles,
            metadata=metadata,
        )
    final = _finalize(output, protocol)
    return final if final is not None else result
