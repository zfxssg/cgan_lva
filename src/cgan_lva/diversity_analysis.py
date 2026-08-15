"""Resumable parent-grouped multi-realization diversity analysis."""

from __future__ import annotations

import csv
import json
import math
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from .analysis_protocol import (
    atomic_json,
    derived_seed,
    load_analysis_protocol,
    select_fixed_windows,
    sha256_file,
)
from .comprehensive_evaluation import _batch_structure_tensor, _load_generator
from .metrics import axial_angular_error
from .simulations import LocalFFTMA, dss_la_unconditional


METHOD_ORDER = (
    "cgan_seed42",
    "cgan_seed43",
    "cgan_seed44",
    "fftma",
    "dssla",
)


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


def _bootstrap_mean(
    values: Iterable[float], *, seed: int, draws: int
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        raise ValueError("Cannot summarize an empty metric")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(draws, array.size))
    means = array[indices].mean(axis=1)
    return {
        "n_parents": int(array.size),
        "mean": float(array.mean()),
        "standard_deviation": (
            float(array.std(ddof=1)) if array.size > 1 else 0.0
        ),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def _dssla_worker(payload: tuple[np.ndarray, dict[str, Any]]) -> np.ndarray:
    angle, options = payload
    try:
        from threadpoolctl import threadpool_limits

        limiter = threadpool_limits(limits=1)
    except ImportError:
        limiter = nullcontext()
    with limiter:
        return dss_la_unconditional(angle, **options)


def _initialize_or_resume(
    output: Path,
    *,
    protocol_path: Path,
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
    shape: tuple[int, ...],
) -> dict[str, Any]:
    state_path = output / "state.json"
    protocol_hash = sha256_file(protocol_path)
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["protocol_sha256"] != protocol_hash:
            raise ValueError("Existing diversity state uses a different protocol")
        saved_angles = np.load(output / "angles.npy")
        if not np.array_equal(saved_angles, angles.numpy()[:, 0]):
            raise ValueError("Existing diversity angle selection differs from protocol")
        return state
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Diversity output is not resumable: {output}")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "angles.npy", angles.numpy()[:, 0], allow_pickle=False)
    _write_csv(output / "selection.csv", list(metadata))
    state = {
        "schema_version": 1,
        "status": "running",
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_hash,
        "field_shape": list(shape),
        "stages": {
            method: {"completed_parent_indices": []} for method in METHOD_ORDER
        },
    }
    atomic_json(state_path, state)
    return state


def _save_state(output: Path, state: dict[str, Any]) -> None:
    state["updated_at_utc"] = _utc_now()
    atomic_json(output / "state.json", state)


def _field_memmap(output: Path, method: str, shape: tuple[int, ...]) -> np.memmap:
    field_dir = output / "fields"
    field_dir.mkdir(parents=True, exist_ok=True)
    path = field_dir / f"{method}.npy"
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        if tuple(array.shape) != shape or array.dtype != np.float32:
            raise ValueError(f"Unexpected stored field identity for {method}")
        return array
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=shape
    )


def _generate_cgan_stage(
    *,
    output: Path,
    state: dict[str, Any],
    protocol: dict[str, Any],
    main_config: dict[str, Any],
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
    training_seed: int,
) -> None:
    method = f"cgan_seed{training_seed}"
    options = protocol["diversity"]
    shape = tuple(state["field_shape"])
    fields = _field_memmap(output, method, shape)
    completed = set(state["stages"][method]["completed_parent_indices"])
    device = torch.device(main_config["runtime"]["device"])
    generator, checkpoint = _load_generator(
        main_config,
        protocol["_resolved"]["checkpoint_paths"][training_seed],
        device,
    )
    if int(checkpoint["epoch"]) != 100:
        raise ValueError("Diversity analysis requires epoch-100 checkpoints")
    try:
        for parent_index, (angle, row) in enumerate(zip(angles, metadata)):
            if parent_index in completed:
                continue
            seed = derived_seed(
                int(options["simulation_seed"]), method, row["parent_id"]
            )
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            expanded = angle[None].repeat(
                int(options["realizations_per_parent"]), 1, 1, 1
            )
            generated: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(
                    0, expanded.shape[0], int(options["generator_batch_size"])
                ):
                    batch = expanded[
                        start : start + int(options["generator_batch_size"])
                    ].to(device)
                    generated.append(generator(batch).float().cpu().numpy()[:, 0])
            values = np.concatenate(generated, axis=0).astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite diversity output for {method}")
            fields[parent_index] = values
            fields.flush()
            completed.add(parent_index)
            state["stages"][method]["completed_parent_indices"] = sorted(completed)
            _save_state(output, state)
            print(
                json.dumps(
                    {
                        "event": "diversity_parent_complete",
                        "method": method,
                        "completed": len(completed),
                        "total": len(metadata),
                    }
                ),
                flush=True,
            )
    finally:
        del fields
        del generator
        torch.cuda.empty_cache()


def _generate_fftma_stage(
    *,
    output: Path,
    state: dict[str, Any],
    protocol: dict[str, Any],
    dataset_config: dict[str, Any],
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
) -> None:
    method = "fftma"
    options = protocol["diversity"]
    shape = tuple(state["field_shape"])
    fields = _field_memmap(output, method, shape)
    completed = set(state["stages"][method]["completed_parent_indices"])
    device = torch.device("cuda")
    simulator = LocalFFTMA(
        range_major=float(dataset_config["range_major"]),
        range_minor=float(dataset_config["range_minor"]),
        exponent_parameter=float(dataset_config["exponent_parameter"]),
        window_radius=int(dataset_config["window_radius"]),
        row_block=int(options["fftma_row_block"]),
    ).to(device)
    try:
        for parent_index, (angle, row) in enumerate(zip(angles, metadata)):
            if parent_index in completed:
                continue
            torch_generator = torch.Generator(device=device)
            torch_generator.manual_seed(
                derived_seed(
                    int(options["simulation_seed"]), method, row["parent_id"]
                )
            )
            expanded = angle[None].repeat(
                int(options["realizations_per_parent"]), 1, 1, 1
            )
            generated: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(
                    0, expanded.shape[0], int(options["fftma_batch_size"])
                ):
                    batch = expanded[
                        start : start + int(options["fftma_batch_size"])
                    ].to(device)
                    generated.append(
                        simulator(batch, generator=torch_generator)
                        .float()
                        .cpu()
                        .numpy()[:, 0]
                    )
            values = np.concatenate(generated, axis=0).astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise FloatingPointError("Non-finite FFT-MA diversity output")
            fields[parent_index] = values
            fields.flush()
            completed.add(parent_index)
            state["stages"][method]["completed_parent_indices"] = sorted(completed)
            _save_state(output, state)
            print(
                json.dumps(
                    {
                        "event": "diversity_parent_complete",
                        "method": method,
                        "completed": len(completed),
                        "total": len(metadata),
                    }
                ),
                flush=True,
            )
    finally:
        del fields
        del simulator
        torch.cuda.empty_cache()


def _generate_dssla_stage(
    *,
    output: Path,
    state: dict[str, Any],
    protocol: dict[str, Any],
    dataset_config: dict[str, Any],
    angles: torch.Tensor,
    metadata: Sequence[dict[str, Any]],
) -> None:
    method = "dssla"
    options = protocol["diversity"]
    shape = tuple(state["field_shape"])
    fields = _field_memmap(output, method, shape)
    completed = set(state["stages"][method]["completed_parent_indices"])
    workers = int(options["dssla_workers"])
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for parent_index, (angle, row) in enumerate(zip(angles, metadata)):
            if parent_index in completed:
                continue
            angle_numpy = angle.numpy()[0]
            payloads = []
            for realization in range(int(options["realizations_per_parent"])):
                payloads.append(
                    (
                        angle_numpy,
                        {
                            "range_major": float(dataset_config["range_major"]),
                            "range_minor": float(dataset_config["range_minor"]),
                            "exponent_parameter": float(
                                dataset_config["exponent_parameter"]
                            ),
                            "search_radius": int(options["dssla_search_radius"]),
                            "max_neighbors": options["dssla_max_neighbors"],
                            "seed": derived_seed(
                                int(options["simulation_seed"]),
                                method,
                                row["parent_id"],
                                realization,
                            ),
                        },
                    )
                )
            values = np.stack(
                list(executor.map(_dssla_worker, payloads, chunksize=1))
            ).astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise FloatingPointError("Non-finite DSS-LA diversity output")
            fields[parent_index] = values
            fields.flush()
            completed.add(parent_index)
            state["stages"][method]["completed_parent_indices"] = sorted(completed)
            _save_state(output, state)
            print(
                json.dumps(
                    {
                        "event": "diversity_parent_complete",
                        "method": method,
                        "completed": len(completed),
                        "total": len(metadata),
                    }
                ),
                flush=True,
            )
    del fields


def _parent_metrics(
    fields: np.ndarray,
    angle: np.ndarray,
) -> tuple[dict[str, float | bool], np.ndarray]:
    values = np.asarray(fields, dtype=np.float32)
    flattened = values.reshape(values.shape[0], -1).astype(np.float64)
    squared_norms = np.sum(flattened * flattened, axis=1, keepdims=True)
    squared = np.maximum(
        squared_norms + squared_norms.T - 2.0 * flattened @ flattened.T,
        0.0,
    ) / flattened.shape[1]
    pairwise = np.sqrt(squared)
    upper = pairwise[np.triu_indices(values.shape[0], k=1)]
    orientation, coherence = _batch_structure_tensor(values)
    errors = axial_angular_error(angle[None], orientation)
    orientation_values = []
    for index in range(values.shape[0]):
        mask = coherence[index] >= 0.1
        orientation_values.append(
            float(
                np.average(errors[index][mask], weights=coherence[index][mask])
                * 180.0
                / math.pi
            )
        )
    orientation_array = np.asarray(orientation_values)
    return (
        {
            "finite": bool(np.isfinite(values).all()),
            "pairwise_count": int(upper.size),
            "pairwise_rmse_mean": float(upper.mean()),
            "pairwise_rmse_standard_deviation": float(upper.std(ddof=1)),
            "pairwise_rmse_p05": float(np.quantile(upper, 0.05)),
            "pairwise_rmse_p95": float(np.quantile(upper, 0.95)),
            "ensemble_pixel_std_mean": float(values.std(axis=0).mean()),
            "realization_spatial_std_mean": float(
                values.std(axis=(1, 2)).mean()
            ),
            "orientation_mae_deg_mean": float(orientation_array.mean()),
            "orientation_mae_deg_standard_deviation": float(
                orientation_array.std(ddof=1)
            ),
        },
        pairwise,
    )


def _summarize_parent_metrics(
    rows: Sequence[dict[str, Any]], *, bootstrap_seed: int, draws: int
) -> list[dict[str, Any]]:
    metrics = (
        "pairwise_rmse_mean",
        "pairwise_rmse_ratio_to_fftma",
        "ensemble_pixel_std_mean",
        "realization_spatial_std_mean",
        "orientation_mae_deg_mean",
    )
    summaries: list[dict[str, Any]] = []
    methods = sorted({str(row["method_series"]) for row in rows})
    for method in methods:
        method_rows = [row for row in rows if row["method_series"] == method]
        for scenario in ("all", "fold", "fold_fault"):
            group = (
                method_rows
                if scenario == "all"
                else [row for row in method_rows if row["scenario"] == scenario]
            )
            for metric in metrics:
                statistics = _bootstrap_mean(
                    (float(row[metric]) for row in group),
                    seed=derived_seed(bootstrap_seed, method, scenario, metric),
                    draws=draws,
                )
                summaries.append(
                    {
                        "method_series": method,
                        "scenario": scenario,
                        "metric": metric,
                        **statistics,
                    }
                )
    return summaries


def _finalize(
    *,
    output: Path,
    state: dict[str, Any],
    protocol: dict[str, Any],
    metadata: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    angles = np.load(output / "angles.npy")
    parent_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    method_arrays: dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        method_arrays[method] = np.load(
            output / "fields" / f"{method}.npy", mmap_mode="r"
        )
        for parent_index, row in enumerate(metadata):
            values, pairwise = _parent_metrics(
                method_arrays[method][parent_index], angles[parent_index]
            )
            training_seed = (
                int(method.removeprefix("cgan_seed"))
                if method.startswith("cgan_seed")
                else ""
            )
            parent_rows.append(
                {
                    "method": "cgan" if method.startswith("cgan_seed") else method,
                    "method_series": method,
                    "training_seed": training_seed,
                    "parent_id": row["parent_id"],
                    "scenario": row["scenario"],
                    "realization_count": int(protocol["diversity"]["realizations_per_parent"]),
                    **values,
                }
            )
            for first, second in zip(
                *np.triu_indices(pairwise.shape[0], k=1)
            ):
                pairwise_rows.append(
                    {
                        "method_series": method,
                        "parent_id": row["parent_id"],
                        "scenario": row["scenario"],
                        "realization_i": int(first),
                        "realization_j": int(second),
                        "rmse": float(pairwise[first, second]),
                    }
                )

    fftma_by_parent = {
        str(row["parent_id"]): float(row["pairwise_rmse_mean"])
        for row in parent_rows
        if row["method_series"] == "fftma"
    }
    for row in parent_rows:
        row["pairwise_rmse_ratio_to_fftma"] = float(
            row["pairwise_rmse_mean"] / fftma_by_parent[str(row["parent_id"])]
        )

    cgan_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        if row["method"] == "cgan":
            cgan_by_parent[str(row["parent_id"])].append(row)
    collapsed_rows: list[dict[str, Any]] = []
    numeric_metrics = (
        "pairwise_rmse_mean",
        "pairwise_rmse_standard_deviation",
        "pairwise_rmse_p05",
        "pairwise_rmse_p95",
        "ensemble_pixel_std_mean",
        "realization_spatial_std_mean",
        "orientation_mae_deg_mean",
        "orientation_mae_deg_standard_deviation",
        "pairwise_rmse_ratio_to_fftma",
    )
    for parent_id, seed_rows in sorted(cgan_by_parent.items()):
        if len(seed_rows) != 3:
            raise ValueError(f"cGAN seed count mismatch for parent {parent_id}")
        collapsed_rows.append(
            {
                "method": "cgan",
                "method_series": "cgan_three_seed_mean",
                "training_seed": "42|43|44",
                "parent_id": parent_id,
                "scenario": seed_rows[0]["scenario"],
                "realization_count": seed_rows[0]["realization_count"],
                "finite": all(bool(row["finite"]) for row in seed_rows),
                "pairwise_count": seed_rows[0]["pairwise_count"],
                **{
                    metric: float(
                        np.mean([float(row[metric]) for row in seed_rows])
                    )
                    for metric in numeric_metrics
                },
            }
        )
    summary_input = [
        *parent_rows,
        *collapsed_rows,
    ]
    summary_rows = _summarize_parent_metrics(
        summary_input,
        bootstrap_seed=int(protocol["diversity"]["bootstrap_seed"]),
        draws=int(protocol["diversity"]["bootstrap_draws"]),
    )
    metrics_dir = output / "metrics"
    _write_csv(metrics_dir / "parent_metrics.csv", parent_rows)
    _write_csv(metrics_dir / "cgan_three_seed_parent_metrics.csv", collapsed_rows)
    _write_csv(metrics_dir / "pairwise_rmse.csv", pairwise_rows)
    _write_csv(metrics_dir / "summary.csv", summary_rows)
    figures = _build_figures(
        output,
        parent_rows=parent_rows,
        collapsed_rows=collapsed_rows,
        method_arrays=method_arrays,
        angles=angles,
        metadata=metadata,
    )
    field_hashes = {
        method: sha256_file(output / "fields" / f"{method}.npy")
        for method in METHOD_ORDER
    }
    result = {
        "schema_version": 1,
        "status": "pass",
        "generated_at_utc": _utc_now(),
        "training_performed": False,
        "protocol": state["protocol"],
        "protocol_sha256": state["protocol_sha256"],
        "selection": {
            "split": protocol["diversity"]["split"],
            "parents_per_scenario": protocol["diversity"]["parents_per_scenario"],
            "parent_count": len(metadata),
            "window_id": protocol["diversity"]["window_id"],
            "realizations_per_parent": protocol["diversity"]["realizations_per_parent"],
            "pairwise_comparisons_per_parent": math.comb(
                int(protocol["diversity"]["realizations_per_parent"]), 2
            ),
            "statistical_unit": "parent_id (angle_map_id)",
        },
        "methods": {
            "cgan": {
                "training_seeds": protocol["selected_model"]["training_seeds"],
                "stochasticity": "MC dropout with fixed batch-normalization statistics",
                "batch_size": protocol["diversity"]["generator_batch_size"],
            },
            "fftma": {
                "batch_size": protocol["diversity"]["fftma_batch_size"],
                "row_block": protocol["diversity"]["fftma_row_block"],
            },
            "dssla": {
                "workers": protocol["diversity"]["dssla_workers"],
                "search_radius": protocol["diversity"]["dssla_search_radius"],
                "max_neighbors": protocol["diversity"]["dssla_max_neighbors"],
                "parallelization": "processes across realizations only",
                "blas_threads_per_worker": 1,
            },
        },
        "field_sha256": field_hashes,
        "figures": figures,
        "artifacts": {
            "angles": str(output / "angles.npy"),
            "selection": str(output / "selection.csv"),
            "parent_metrics": str(metrics_dir / "parent_metrics.csv"),
            "cgan_three_seed_parent_metrics": str(
                metrics_dir / "cgan_three_seed_parent_metrics.csv"
            ),
            "pairwise_rmse": str(metrics_dir / "pairwise_rmse.csv"),
            "summary": str(metrics_dir / "summary.csv"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(0),
        },
    }
    result_path = output / "diversity_summary.json"
    result["artifacts"]["run_summary"] = str(result_path)
    atomic_json(result_path, result)
    state["status"] = "pass"
    state["summary"] = str(result_path)
    _save_state(output, state)
    return result


def _build_figures(
    output: Path,
    *,
    parent_rows: Sequence[dict[str, Any]],
    collapsed_rows: Sequence[dict[str, Any]],
    method_arrays: dict[str, np.ndarray],
    angles: np.ndarray,
    metadata: Sequence[dict[str, Any]],
) -> dict[str, str]:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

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
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = [
        row
        for row in parent_rows
        if row["method_series"] in {"fftma", "dssla"}
    ]
    plot_rows = [*collapsed_rows, *baseline_rows]
    method_names = ("cgan_three_seed_mean", "fftma", "dssla")
    labels = ("cGAN\n(3-seed mean)", "FFT-MA", "DSS-LA")
    scenario_offsets = {"fold": -0.13, "fold_fault": 0.13}
    colors = {"fold": "#3B6EA8", "fold_fault": "#D07A3A"}
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 78 / 25.4))
    for panel_index, (axis, metric, ylabel) in enumerate(
        (
            (axes[0], "pairwise_rmse_mean", "Within-parent pairwise RMSE"),
            (
                axes[1],
                "pairwise_rmse_ratio_to_fftma",
                "Pairwise RMSE / paired FFT-MA",
            ),
        )
    ):
        for method_index, method in enumerate(method_names):
            for scenario in ("fold", "fold_fault"):
                values = np.asarray(
                    [
                        float(row[metric])
                        for row in plot_rows
                        if row["method_series"] == method
                        and row["scenario"] == scenario
                    ]
                )
                position = method_index + scenario_offsets[scenario]
                jitter = rng.uniform(-0.035, 0.035, size=values.size)
                axis.scatter(
                    position + jitter,
                    values,
                    s=8,
                    alpha=0.35,
                    color=colors[scenario],
                    edgecolors="none",
                )
                mean = float(values.mean())
                bootstrap = _bootstrap_mean(
                    values,
                    seed=derived_seed(42, "figure", panel_index, method, scenario),
                    draws=2000,
                )
                axis.errorbar(
                    position,
                    mean,
                    yerr=[
                        [mean - float(bootstrap["ci95_low"])],
                        [float(bootstrap["ci95_high"]) - mean],
                    ],
                    fmt="o",
                    color=colors[scenario],
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    capsize=2.2,
                    markersize=4.5,
                    zorder=3,
                )
        if panel_index == 1:
            axis.axhline(1.0, color="#555555", linestyle="--", linewidth=0.8)
        axis.set_xticks(range(3), labels)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.text(
            -0.12,
            1.04,
            chr(ord("a") + panel_index),
            transform=axis.transAxes,
            fontweight="bold",
        )
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=colors[scenario],
            label="fold" if scenario == "fold" else "fold+fault",
        )
        for scenario in ("fold", "fold_fault")
    ]
    axes[0].legend(handles=handles, loc="best")
    fig.suptitle(
        "Diversity across 40 fixed ID parent angle maps (30 realizations each)",
        x=0.02,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    diversity_base = figure_dir / "diversity_summary"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            diversity_base.with_suffix(f".{suffix}"),
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)

    example_indices = [
        next(index for index, row in enumerate(metadata) if row["scenario"] == scenario)
        for scenario in ("fold", "fold_fault")
    ]
    fig, axes = plt.subplots(2, 4, figsize=(180 / 25.4, 91 / 25.4))
    titles = ("Target angle", "cGAN (seed 42)", "FFT-MA", "DSS-LA")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=8)
    for row_index, parent_index in enumerate(example_indices):
        angle_degrees = np.rad2deg(angles[parent_index])
        axes[row_index, 0].imshow(
            angle_degrees, cmap="coolwarm", vmin=-90, vmax=90, origin="lower"
        )
        example_fields = [
            method_arrays["cgan_seed42"][parent_index, 0],
            method_arrays["fftma"][parent_index, 0],
            method_arrays["dssla"][parent_index, 0],
        ]
        limit = float(
            np.quantile(np.abs(np.concatenate([item.ravel() for item in example_fields])), 0.99)
        )
        for column, field in enumerate(example_fields, start=1):
            axes[row_index, column].imshow(
                field, cmap="gray", vmin=-limit, vmax=limit, origin="lower"
            )
        axes[row_index, 0].set_ylabel(
            "fold" if row_index == 0 else "fold+fault", fontsize=8
        )
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    fig.tight_layout()
    examples_base = figure_dir / "ensemble_examples"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            examples_base.with_suffix(f".{suffix}"),
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    return {
        "diversity_summary_png": str(diversity_base.with_suffix(".png")),
        "diversity_summary_pdf": str(diversity_base.with_suffix(".pdf")),
        "diversity_summary_svg": str(diversity_base.with_suffix(".svg")),
        "ensemble_examples_png": str(examples_base.with_suffix(".png")),
        "ensemble_examples_pdf": str(examples_base.with_suffix(".pdf")),
        "ensemble_examples_svg": str(examples_base.with_suffix(".svg")),
    }


def run_diversity_analysis(
    *,
    protocol_path: str | Path,
    output_dir: str | Path,
    methods: Sequence[str] = METHOD_ORDER,
) -> dict[str, Any]:
    """Generate or resume fields, then finalize when all methods exist."""

    requested = tuple(methods)
    unknown = set(requested) - set(METHOD_ORDER)
    if unknown:
        raise ValueError(f"Unknown diversity methods: {sorted(unknown)}")
    if not torch.cuda.is_available() and any(
        method != "dssla" for method in requested
    ):
        raise RuntimeError("cGAN and FFT-MA diversity stages require CUDA")
    protocol_file = Path(protocol_path).expanduser().resolve()
    protocol = load_analysis_protocol(protocol_file)
    resolved = protocol["_resolved"]
    options = protocol["diversity"]
    angles, metadata = select_fixed_windows(
        resolved["dataset_root"],
        split=str(options["split"]),
        parents_per_scenario=int(options["parents_per_scenario"]),
        window_id=int(options["window_id"]),
        seed=int(options["parent_selection_seed"]),
    )
    realizations = int(options["realizations_per_parent"])
    shape = (
        len(metadata),
        realizations,
        int(angles.shape[-2]),
        int(angles.shape[-1]),
    )
    output = Path(output_dir).expanduser().resolve()
    state = _initialize_or_resume(
        output,
        protocol_path=protocol_file,
        angles=angles,
        metadata=metadata,
        shape=shape,
    )
    if state.get("status") == "pass":
        return json.loads(
            (output / "diversity_summary.json").read_text(encoding="utf-8")
        )
    main_config = json.loads(
        Path(resolved["main_training_config"]).read_text(encoding="utf-8")
    )
    dataset_config = json.loads(
        (Path(resolved["dataset_root"]) / "config.json").read_text(encoding="utf-8")
    )
    for method in METHOD_ORDER:
        if method not in requested:
            continue
        if method.startswith("cgan_seed"):
            _generate_cgan_stage(
                output=output,
                state=state,
                protocol=protocol,
                main_config=main_config,
                angles=angles,
                metadata=metadata,
                training_seed=int(method.removeprefix("cgan_seed")),
            )
        elif method == "fftma":
            _generate_fftma_stage(
                output=output,
                state=state,
                protocol=protocol,
                dataset_config=dataset_config,
                angles=angles,
                metadata=metadata,
            )
        else:
            _generate_dssla_stage(
                output=output,
                state=state,
                protocol=protocol,
                dataset_config=dataset_config,
                angles=angles,
                metadata=metadata,
            )
    complete = all(
        len(state["stages"][method]["completed_parent_indices"]) == len(metadata)
        for method in METHOD_ORDER
    )
    if complete:
        return _finalize(
            output=output,
            state=state,
            protocol=protocol,
            metadata=metadata,
        )
    return {
        "status": "running",
        "output": str(output),
        "completed": {
            method: len(state["stages"][method]["completed_parent_indices"])
            for method in METHOD_ORDER
        },
        "parent_count": len(metadata),
    }
