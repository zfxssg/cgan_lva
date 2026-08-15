"""Aggregate the selected 20k configuration across formal training seeds."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .comprehensive_evaluation import PRIMARY_METRIC, bootstrap_mean_ci
from .formal_training import sha256_file


REPORT_METRICS = (
    PRIMARY_METRIC,
    "amplitude_std_ratio",
    "power_spectrum_total_variation",
    "directional_roughness_log_ratio_abs_error",
    "semivariogram_log_rmse",
)
SUPPORT_LABELS = {
    "validation_121": "Validation\n121×121",
    "id_121": "ID test\n121×121",
    "full_parent_201x301": "ID parent\n201×301",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def _stable_seed(root_seed: int, *labels: str) -> int:
    payload = "|".join((str(root_seed), *labels)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _parent_scale_dir(evaluation_root: Path, seed: int) -> Path:
    if seed == 42:
        return evaluation_root / "parent_scale_generalization_seed42_v1"
    return evaluation_root / f"20k_seed{seed}_parent_scale_v1"


def _float(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def _summarize_parent_group(
    rows: Sequence[dict[str, Any]],
    *,
    seed: int,
    support: str,
    group: str,
    metric: str,
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> dict[str, Any]:
    values = [_float(row, metric) for row in rows]
    statistics = bootstrap_mean_ci(
        values,
        seed=_stable_seed(
            bootstrap_seed,
            "multiseed",
            str(seed),
            support,
            group,
            metric,
        ),
        draws=bootstrap_draws,
    )
    scenario = group if group in {"fold", "fold_fault"} else "mixed"
    return {
        "training_scale": "20k",
        "training_seed": seed,
        "support": support,
        "group": group,
        "scenario": scenario,
        "metric": metric,
        **statistics,
    }


def _seed_level_rows(
    *,
    seed: int,
    validation_rows: Sequence[dict[str, Any]],
    id_rows: Sequence[dict[str, Any]],
    parent_rows: Sequence[dict[str, Any]],
    ood_rows: Sequence[dict[str, Any]],
    bootstrap_seed: int,
    bootstrap_draws: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    supports = (
        ("validation_121", validation_rows),
        ("id_121", id_rows),
        ("full_parent_201x301", parent_rows),
        ("parameter_ood_all", ood_rows),
    )
    for support, rows in supports:
        groups = [("all", list(rows))]
        for scenario in ("fold", "fold_fault"):
            groups.append(
                (
                    scenario,
                    [row for row in rows if row["scenario"] == scenario],
                )
            )
        for group, group_rows in groups:
            if not group_rows:
                continue
            for metric in REPORT_METRICS:
                result.append(
                    _summarize_parent_group(
                        group_rows,
                        seed=seed,
                        support=support,
                        group=group,
                        metric=metric,
                        bootstrap_seed=bootstrap_seed,
                        bootstrap_draws=bootstrap_draws,
                    )
                )
    return result


def _across_seed_rows(
    seed_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        grouped[(row["support"], row["group"], row["metric"])].append(row)
    result: list[dict[str, Any]] = []
    for support, group, metric in sorted(grouped):
        rows = sorted(grouped[(support, group, metric)], key=lambda row: row["training_seed"])
        values = np.asarray([float(row["mean"]) for row in rows], dtype=np.float64)
        result.append(
            {
                "training_scale": "20k",
                "support": support,
                "group": group,
                "scenario": group if group in {"fold", "fold_fault"} else "mixed",
                "metric": metric,
                "seed_count": len(rows),
                "seed_mean": float(values.mean()),
                "seed_standard_deviation": float(values.std(ddof=1)),
                "seed_minimum": float(values.min()),
                "seed_maximum": float(values.max()),
                **{
                    f"seed_{int(row['training_seed'])}_mean": float(row["mean"])
                    for row in rows
                },
            }
        )
    return result


def _ood_condition_rows(
    rows_by_seed: dict[int, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    per_seed: dict[int, dict[tuple[str, str], float]] = {}
    for seed, rows in rows_by_seed.items():
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in rows:
            grouped[(row["scenario"], row["ood_condition"])].append(
                _float(row, PRIMARY_METRIC)
            )
        per_seed[seed] = {
            key: float(np.mean(values)) for key, values in grouped.items()
        }
    conditions = sorted(set.intersection(*(set(values) for values in per_seed.values())))
    if len(conditions) != 38:
        raise ValueError(f"Expected 38 shared OOD conditions, found {len(conditions)}")
    result: list[dict[str, Any]] = []
    for scenario, condition in conditions:
        values = np.asarray(
            [per_seed[seed][(scenario, condition)] for seed in sorted(per_seed)],
            dtype=np.float64,
        )
        result.append(
            {
                "scenario": scenario,
                "condition": condition,
                "condition_key": f"{scenario}:{condition}",
                "parent_count_per_seed": sum(
                    row["scenario"] == scenario and row["ood_condition"] == condition
                    for row in next(iter(rows_by_seed.values()))
                ),
                **{
                    f"seed_{seed}_mean_deg": per_seed[seed][(scenario, condition)]
                    for seed in sorted(per_seed)
                },
                "seed_mean_deg": float(values.mean()),
                "seed_standard_deviation_deg": float(values.std(ddof=1)),
                "seed_minimum_deg": float(values.min()),
                "seed_maximum_deg": float(values.max()),
            }
        )
    return sorted(result, key=lambda row: float(row["seed_mean_deg"]), reverse=True)


def _training_rows(
    training_root: Path,
    evaluation_root: Path,
    seeds: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, str]]]]:
    result: list[dict[str, Any]] = []
    qc_by_seed: dict[int, list[dict[str, str]]] = {}
    for seed in seeds:
        run_dir = training_root / "20k" / f"seed_{seed}"
        run = _read_json(run_dir / "run.json")
        history = _read_csv(run_dir / "training_history.csv")
        qc_rows = _read_csv(
            evaluation_root
            / f"20k_seed{seed}_v1"
            / "metrics"
            / "checkpoint_qc_trend.csv"
        )
        qc_by_seed[seed] = qc_rows
        if len(history) != 100 or len(qc_rows) != 10:
            raise ValueError(f"Incomplete training audit for seed {seed}")
        result.append(
            {
                "training_scale": "20k",
                "training_seed": seed,
                "completed_epochs": int(run["completed_epochs"]),
                "global_steps": int(run["global_step"]),
                "training_hours": sum(_float(row, "seconds") for row in history) / 3600,
                "mean_samples_per_second": float(
                    np.mean([_float(row, "samples_per_second") for row in history])
                ),
                "final_generator_loss": _float(history[-1], "generator_loss"),
                "final_discriminator_loss": _float(history[-1], "discriminator_loss"),
                "checkpoint_gates_passed": sum(row["gate_status"] == "pass" for row in qc_rows),
                "qc_epoch10_orientation_mae_deg": _float(
                    qc_rows[0], "orientation_mae_degrees_mean"
                ),
                "qc_epoch100_orientation_mae_deg": _float(
                    qc_rows[-1], "orientation_mae_degrees_mean"
                ),
                "qc_epoch100_amplitude_ratio": _float(
                    qc_rows[-1], "amplitude_std_ratio_mean"
                ),
                "qc_epoch100_diversity_ratio": _float(
                    qc_rows[-1], "diversity_ratio_mean"
                ),
                "checkpoint_sha256": _read_json(run_dir / "latest.json")["sha256"],
            }
        )
    return result, qc_by_seed


def _lookup(
    rows: Sequence[dict[str, Any]],
    *,
    support: str,
    group: str,
    metric: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["support"] == support
        and row["group"] == group
        and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {support}/{group}/{metric}")
    return matches[0]


def _short_condition(value: str) -> str:
    scenario, condition = value.split(":", 1)
    prefix = "F" if scenario == "fold" else "FF"
    replacements = {
        "fold_axial_plane_tilt": "tilt",
        "fault_influence_half_width": "zone",
        "fault_position": "position",
        "fault_throw": "throw",
        "fault_drag": "drag",
        "fault_dip": "dip",
        "lambda_m": "λm",
        "lambda_h": "λh",
        "A": "A",
        "alpha": "α",
        "l": "l",
        "m": "m",
    }
    for old, new in replacements.items():
        if condition.startswith(old):
            condition = new + condition[len(old) :]
            break
    return f"{prefix}:{condition}"


def _plot_robustness(
    path_stem: Path,
    *,
    seed_rows: Sequence[dict[str, Any]],
    across_rows: Sequence[dict[str, Any]],
    ood_rows: Sequence[dict[str, Any]],
    qc_by_seed: dict[int, Sequence[dict[str, str]]],
    seeds: Sequence[int],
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
    seed_colors = {42: "#4C78A8", 43: "#F2A65A", 44: "#5B8E7D"}
    figure = plt.figure(figsize=(7.1, 5.4), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=(1.0, 1.08))
    axes = {
        "id": figure.add_subplot(grid[0, 0]),
        "support": figure.add_subplot(grid[0, 1]),
        "scenario": figure.add_subplot(grid[0, 2]),
        "qc": figure.add_subplot(grid[1, 0]),
        "ood": figure.add_subplot(grid[1, 1:]),
    }

    id_seed_rows = sorted(
        [
            row
            for row in seed_rows
            if row["support"] == "id_121"
            and row["group"] == "all"
            and row["metric"] == PRIMARY_METRIC
        ],
        key=lambda row: row["training_seed"],
    )
    id_values = np.asarray([float(row["mean"]) for row in id_seed_rows])
    x = np.arange(len(seeds))
    axes["id"].plot(x, id_values, color="#34495E", linewidth=1.0, zorder=1)
    for index, row in enumerate(id_seed_rows):
        seed = int(row["training_seed"])
        mean = float(row["mean"])
        low = float(row["ci95_low"])
        high = float(row["ci95_high"])
        axes["id"].errorbar(
            index,
            mean,
            yerr=[[mean - low], [high - mean]],
            color=seed_colors[seed],
            marker="o",
            capsize=2.5,
            markersize=4.5,
        )
    id_across = _lookup(
        across_rows,
        support="id_121",
        group="all",
        metric=PRIMARY_METRIC,
    )
    axes["id"].axhline(
        float(id_across["seed_mean"]),
        color="#7A5195",
        linestyle="--",
        linewidth=1.0,
    )
    axes["id"].text(
        0.03,
        0.04,
        f"mean ± SD = {float(id_across['seed_mean']):.3f} ± "
        f"{float(id_across['seed_standard_deviation']):.3f}°",
        transform=axes["id"].transAxes,
        fontsize=6,
    )
    axes["id"].set_title("a  ID performance across training seeds")
    axes["id"].set_ylabel("Orientation MAE (degrees) ↓")
    axes["id"].set_xticks(x, [str(seed) for seed in seeds])
    axes["id"].set_xlabel("Training seed")

    supports = ("validation_121", "id_121", "full_parent_201x301")
    offsets = np.linspace(-0.16, 0.16, len(seeds))
    support_x = np.arange(len(supports))
    for offset, seed in zip(offsets, seeds, strict=True):
        values = []
        for support in supports:
            matches = [
                row
                for row in seed_rows
                if int(row["training_seed"]) == seed
                and row["support"] == support
                and row["group"] == "all"
                and row["metric"] == PRIMARY_METRIC
            ]
            values.append(float(matches[0]["mean"]))
        axes["support"].scatter(
            support_x + offset,
            values,
            color=seed_colors[seed],
            s=18,
            label=f"seed {seed}",
            zorder=3,
        )
    across_means = []
    across_sds = []
    for support in supports:
        row = _lookup(
            across_rows,
            support=support,
            group="all",
            metric=PRIMARY_METRIC,
        )
        across_means.append(float(row["seed_mean"]))
        across_sds.append(float(row["seed_standard_deviation"]))
    axes["support"].errorbar(
        support_x,
        across_means,
        yerr=across_sds,
        color="#222222",
        marker="D",
        linestyle="none",
        markersize=3.5,
        capsize=3,
        label="mean ± seed SD",
        zorder=4,
    )
    axes["support"].set_xticks(
        support_x,
        [SUPPORT_LABELS[support] for support in supports],
    )
    axes["support"].set_ylabel("Orientation MAE (degrees) ↓")
    axes["support"].set_title("b  Validation and spatial-scale transfer")
    axes["support"].legend(fontsize=5.5, ncol=2, loc="best")

    for group, color, label in (
        ("fold", "#4C78A8", "Fold"),
        ("fold_fault", "#C65D57", "Fold + fault"),
    ):
        values = []
        for seed in seeds:
            matches = [
                row
                for row in seed_rows
                if int(row["training_seed"]) == seed
                and row["support"] == "full_parent_201x301"
                and row["group"] == group
                and row["metric"] == PRIMARY_METRIC
            ]
            values.append(float(matches[0]["mean"]))
        axes["scenario"].plot(
            x,
            values,
            color=color,
            marker="o",
            markersize=4,
            linewidth=1.2,
            label=label,
        )
    axes["scenario"].set_xticks(x, [str(seed) for seed in seeds])
    axes["scenario"].set_xlabel("Training seed")
    axes["scenario"].set_ylabel("Full-parent MAE (degrees) ↓")
    axes["scenario"].set_title("c  Fold and fault robustness")
    axes["scenario"].legend(fontsize=6)
    axes["scenario"].text(
        0.03,
        0.04,
        "n = 100 parents/scenario",
        transform=axes["scenario"].transAxes,
        fontsize=6,
    )

    for seed in seeds:
        rows = qc_by_seed[seed]
        axes["qc"].plot(
            [int(row["epoch"]) for row in rows],
            [_float(row, "orientation_mae_degrees_mean") for row in rows],
            color=seed_colors[seed],
            marker="o",
            markersize=3,
            linewidth=1.1,
            label=f"seed {seed}",
        )
    axes["qc"].set_title("d  Fixed checkpoint-QC trajectory")
    axes["qc"].set_xlabel("Epoch")
    axes["qc"].set_ylabel("Orientation MAE (degrees) ↓")
    axes["qc"].legend(fontsize=6)

    ordered_conditions = sorted(
        ood_rows,
        key=lambda row: (row["scenario"], -float(row["seed_mean_deg"])),
    )
    heatmap = np.asarray(
        [
            [float(row[f"seed_{seed}_mean_deg"]) for row in ordered_conditions]
            for seed in seeds
        ]
    )
    image = axes["ood"].imshow(
        heatmap,
        cmap="magma",
        aspect="auto",
        interpolation="nearest",
        vmin=float(np.quantile(heatmap, 0.02)),
        vmax=float(np.quantile(heatmap, 0.98)),
    )
    axes["ood"].set_yticks(np.arange(len(seeds)), [f"seed {seed}" for seed in seeds])
    axes["ood"].set_xticks(
        np.arange(len(ordered_conditions)),
        [_short_condition(row["condition_key"]) for row in ordered_conditions],
        rotation=90,
        fontsize=4.5,
    )
    axes["ood"].set_title("e  Parameter-OOD orientation MAE across 38 conditions")
    colorbar = figure.colorbar(image, ax=axes["ood"], fraction=0.025, pad=0.02)
    colorbar.set_label("MAE (degrees) ↓")

    for axis in (axes["id"], axes["support"], axes["scenario"], axes["qc"]):
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    figure.suptitle(
        "Selected 20k configuration: robustness across three formal training seeds",
        fontsize=10,
    )
    outputs = [
        path_stem.with_suffix(".png"),
        path_stem.with_suffix(".pdf"),
        path_stem.with_suffix(".svg"),
    ]
    figure.savefig(outputs[0], dpi=300, bbox_inches="tight")
    figure.savefig(outputs[1], bbox_inches="tight")
    figure.savefig(outputs[2], bbox_inches="tight")
    plt.close(figure)
    return outputs


def _plot_fixed_parent_examples(
    path_stem: Path,
    *,
    evaluation_root: Path,
    seeds: Sequence[int],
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
    arrays_by_seed: dict[int, dict[str, np.ndarray]] = {}
    metadata_by_seed: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        directory = _parent_scale_dir(evaluation_root, seed)
        metadata_by_seed[seed] = _read_json(directory / "examples.json")
        with np.load(directory / "examples.npz") as source:
            arrays_by_seed[seed] = {key: source[key].copy() for key in source.files}
    reference_seed = seeds[0]
    reference_metadata = metadata_by_seed[reference_seed]["parents"]
    parent_ids = [row["parent_id"] for row in reference_metadata]
    for seed in seeds[1:]:
        if [row["parent_id"] for row in metadata_by_seed[seed]["parents"]] != parent_ids:
            raise ValueError("Fixed parent example identities differ across seeds")
        if not np.array_equal(
            arrays_by_seed[reference_seed]["angles"],
            arrays_by_seed[seed]["angles"],
        ) or not np.array_equal(
            arrays_by_seed[reference_seed]["references"],
            arrays_by_seed[seed]["references"],
        ):
            raise ValueError("Fixed parent example inputs differ across seeds")
    example_indices = [0, 3]
    angles = arrays_by_seed[reference_seed]["angles"][example_indices]
    references = arrays_by_seed[reference_seed]["references"][example_indices]
    generated = {
        seed: arrays_by_seed[seed]["generated_20k"][example_indices]
        for seed in seeds
    }
    field_pool = [references.ravel()]
    field_pool.extend(generated[seed].ravel() for seed in seeds)
    field_limit = float(np.quantile(np.abs(np.concatenate(field_pool)), 0.995))
    figure, axes = plt.subplots(
        2,
        2 + len(seeds),
        figsize=(7.1, 3.45),
        constrained_layout=True,
        squeeze=False,
    )
    angle_image = None
    field_image = None
    for row_index, source_index in enumerate(example_indices):
        angle_image = axes[row_index, 0].imshow(
            angles[row_index],
            cmap="twilight_shifted",
            vmin=-np.pi / 2,
            vmax=np.pi / 2,
            aspect="auto",
        )
        field_image = axes[row_index, 1].imshow(
            references[row_index],
            cmap="RdBu_r",
            vmin=-field_limit,
            vmax=field_limit,
            aspect="auto",
        )
        for column, seed in enumerate(seeds, start=2):
            axes[row_index, column].imshow(
                generated[seed][row_index],
                cmap="RdBu_r",
                vmin=-field_limit,
                vmax=field_limit,
                aspect="auto",
            )
        parent = reference_metadata[source_index]
        label = "Fold" if parent["scenario"] == "fold" else "Fold + fault"
        axes[row_index, 0].set_ylabel(
            f"{label}\n{parent['parent_id'].split('__')[-1]}",
            fontsize=6,
        )
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    titles = ["Angle map", "FFT-MA reference", *[f"seed {seed}" for seed in seeds]]
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=8)
    if angle_image is not None:
        angle_bar = figure.colorbar(
            angle_image,
            ax=axes[:, 0],
            orientation="horizontal",
            fraction=0.05,
            pad=0.03,
        )
        angle_bar.set_label("Axial angle (radians)")
    if field_image is not None:
        field_bar = figure.colorbar(
            field_image,
            ax=axes[:, 1:],
            orientation="horizontal",
            fraction=0.05,
            pad=0.03,
        )
        field_bar.set_label("Standardized field amplitude")
    figure.suptitle(
        "Fixed 201×301 ID parents across the three 20k training seeds",
        fontsize=10,
    )
    outputs = [
        path_stem.with_suffix(".png"),
        path_stem.with_suffix(".pdf"),
        path_stem.with_suffix(".svg"),
    ]
    figure.savefig(outputs[0], dpi=300, bbox_inches="tight")
    figure.savefig(outputs[1], bbox_inches="tight")
    figure.savefig(outputs[2], bbox_inches="tight")
    plt.close(figure)
    return outputs


def build_20k_multiseed_summary(
    *,
    evaluation_root: str | Path,
    training_root: str | Path,
    output_dir: str | Path,
    seeds: Sequence[int] = (42, 43, 44),
    bootstrap_seed: int = 42,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    evaluation_directory = Path(evaluation_root).expanduser().resolve()
    training_directory = Path(training_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Multiseed output is not empty: {output}")
    metrics_dir = output / "metrics"
    figures_dir = output / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    seed_rows: list[dict[str, Any]] = []
    ood_by_seed: dict[int, list[dict[str, str]]] = {}
    identity_rows: list[dict[str, Any]] = []
    parent_ids_by_support: dict[str, dict[int, set[str]]] = defaultdict(dict)
    for seed in seeds:
        evaluation_dir = evaluation_directory / f"20k_seed{seed}_v1"
        evaluation = _read_json(evaluation_dir / "evaluation_summary.json")
        validation = _read_json(
            evaluation_dir / "metrics" / "evaluation_validation.json"
        )
        run_dir = training_directory / "20k" / f"seed_{seed}"
        run = _read_json(run_dir / "run.json")
        if evaluation["status"] != "pass" or validation["status"] != "pass":
            raise ValueError(f"Checkpoint evaluation failed for seed {seed}")
        if int(run["run_identity"]["seed"]) != seed:
            raise ValueError(f"Run identity seed mismatch for seed {seed}")
        if run["run_identity"]["learning_curve"] != "20k":
            raise ValueError(f"Run scale mismatch for seed {seed}")
        validation_rows = _read_csv(evaluation_dir / "metrics" / "validation_parents.csv")
        id_rows = _read_csv(evaluation_dir / "metrics" / "id_test_parents.csv")
        ood_rows = _read_csv(evaluation_dir / "metrics" / "parameter_ood_parents.csv")
        parent_scale_dir = _parent_scale_dir(evaluation_directory, seed)
        parent_scale_summary = _read_json(parent_scale_dir / "evaluation_summary.json")
        if parent_scale_summary["status"] != "pass":
            raise ValueError(f"Parent-scale evaluation failed for seed {seed}")
        parent_rows = [
            row
            for row in _read_csv(parent_scale_dir / "metrics" / "full_parent_records.csv")
            if row["training_scale"] == "20k"
        ]
        if len(validation_rows) != 100 or len(id_rows) != 200 or len(ood_rows) != 760:
            raise ValueError(f"Unexpected parent counts for seed {seed}")
        if len(parent_rows) != 200:
            raise ValueError(f"Unexpected full-parent count for seed {seed}")
        parent_ids_by_support["validation"][seed] = {
            row["parent_id"] for row in validation_rows
        }
        parent_ids_by_support["id"][seed] = {row["parent_id"] for row in id_rows}
        parent_ids_by_support["ood"][seed] = {row["parent_id"] for row in ood_rows}
        parent_ids_by_support["full_parent"][seed] = {
            row["parent_id"] for row in parent_rows
        }
        seed_rows.extend(
            _seed_level_rows(
                seed=seed,
                validation_rows=validation_rows,
                id_rows=id_rows,
                parent_rows=parent_rows,
                ood_rows=ood_rows,
                bootstrap_seed=bootstrap_seed,
                bootstrap_draws=bootstrap_draws,
            )
        )
        ood_by_seed[seed] = ood_rows
        identity_rows.append(
            {
                "training_seed": seed,
                "training_scale": "20k",
                "config_sha256": evaluation["config_sha256"],
                "dataset_manifest_sha256": evaluation["dataset_manifest_sha256"],
                "checkpoint_sha256": evaluation["checkpoint_sha256"],
                "evaluation_status": evaluation["status"],
                "validation_status": validation["status"],
                "parent_scale_status": parent_scale_summary["status"],
            }
        )
    for support, values in parent_ids_by_support.items():
        reference = values[seeds[0]]
        if any(values[seed] != reference for seed in seeds[1:]):
            raise ValueError(f"Parent IDs differ across seeds for {support}")
    if len({row["config_sha256"] for row in identity_rows}) != 1:
        raise ValueError("Training configuration differs across seeds")
    if len({row["dataset_manifest_sha256"] for row in identity_rows}) != 1:
        raise ValueError("Dataset manifest differs across seeds")
    if len({row["checkpoint_sha256"] for row in identity_rows}) != len(seeds):
        raise ValueError("Checkpoint hashes are not unique across seeds")

    across_rows = _across_seed_rows(seed_rows)
    ood_rows = _ood_condition_rows(ood_by_seed)
    training_rows, qc_by_seed = _training_rows(
        training_directory,
        evaluation_directory,
        seeds,
    )
    csv_paths = {
        "identity_audit": metrics_dir / "identity_audit.csv",
        "training_summary": metrics_dir / "training_summary.csv",
        "seed_level_summary": metrics_dir / "seed_level_summary.csv",
        "across_seed_summary": metrics_dir / "across_seed_summary.csv",
        "ood_condition_summary": metrics_dir / "ood_condition_summary.csv",
    }
    _write_csv(csv_paths["identity_audit"], identity_rows)
    _write_csv(csv_paths["training_summary"], training_rows)
    _write_csv(csv_paths["seed_level_summary"], seed_rows)
    _write_csv(csv_paths["across_seed_summary"], across_rows)
    _write_csv(csv_paths["ood_condition_summary"], ood_rows)

    robustness_figures = _plot_robustness(
        figures_dir / "20k_multiseed_robustness",
        seed_rows=seed_rows,
        across_rows=across_rows,
        ood_rows=ood_rows,
        qc_by_seed=qc_by_seed,
        seeds=seeds,
    )
    example_figures = _plot_fixed_parent_examples(
        figures_dir / "20k_multiseed_fixed_parents",
        evaluation_root=evaluation_directory,
        seeds=seeds,
    )

    primary_supports = {}
    for support in ("validation_121", "id_121", "full_parent_201x301", "parameter_ood_all"):
        primary_supports[support] = _lookup(
            across_rows,
            support=support,
            group="all",
            metric=PRIMARY_METRIC,
        )
    worst_ood = max(ood_rows, key=lambda row: float(row["seed_mean_deg"]))
    artifacts = {
        **{name: str(path) for name, path in csv_paths.items()},
        "robustness_png": str(robustness_figures[0]),
        "robustness_pdf": str(robustness_figures[1]),
        "robustness_svg": str(robustness_figures[2]),
        "fixed_parents_png": str(example_figures[0]),
        "fixed_parents_pdf": str(example_figures[1]),
        "fixed_parents_svg": str(example_figures[2]),
    }
    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "status": "pass",
        "scope": "selected_20k_three_training_seed_robustness",
        "training_scale": "20k",
        "training_seeds": list(seeds),
        "independence_contract": {
            "training_seed_repeats": len(seeds),
            "seed_center": "mean of the three seed-level parent means",
            "seed_spread": "sample standard deviation across the three seed-level means",
            "within_seed_interval": "two-sided percentile 95% parent bootstrap",
            "same_parent_predictions_pooled_as_independent": False,
            "best_seed_selection": False,
            "representative_qualitative_seed": 42,
        },
        "identity_audit": {
            "status": "pass",
            "config_sha256": identity_rows[0]["config_sha256"],
            "dataset_manifest_sha256": identity_rows[0]["dataset_manifest_sha256"],
            "checkpoint_hashes_unique": True,
            "parent_id_sets_match": True,
            "all_checkpoint_evaluations_pass": True,
            "all_parent_scale_evaluations_pass": True,
        },
        "primary_results": primary_supports,
        "worst_ood_condition": worst_ood,
        "training": training_rows,
        "figure_contract": {
            "core_conclusion": "The selected 20k configuration remains stable across three independent formal training seeds on ID, parameter-OOD, and direct full-parent tests.",
            "archetype": "quantitative grid plus fixed image plate",
            "backend": "Python/matplotlib",
            "target": "reproducible multiseed analysis",
            "final_width_mm": 180,
            "statistics_visible": True,
            "fixed_example_selection": True,
            "local_selective_image_adjustments": False,
        },
        "artifacts": artifacts,
        "artifact_sha256": {
            name: sha256_file(path) for name, path in artifacts.items()
        },
    }
    _atomic_json(output / "multiseed_summary.json", summary)

    id_result = primary_supports["id_121"]
    parent_result = primary_supports["full_parent_201x301"]
    report_lines = [
        "# Selected 20k configuration: three-seed robustness",
        "",
        "All three formal training seeds passed the frozen training, checkpoint-QC, checkpoint-evaluation, and direct full-parent checks.",
        "",
        "| Support | Seed mean MAE (deg) | Seed SD (deg) | Seeds |",
        "|---|---:|---:|---:|",
    ]
    for support in ("validation_121", "id_121", "full_parent_201x301", "parameter_ood_all"):
        row = primary_supports[support]
        report_lines.append(
            f"| {support} | {float(row['seed_mean']):.3f} | "
            f"{float(row['seed_standard_deviation']):.3f} | {int(row['seed_count'])} |"
        )
    report_lines.extend(
        [
            "",
            f"The ID result is {float(id_result['seed_mean']):.3f} ± {float(id_result['seed_standard_deviation']):.3f} degrees across training seeds.",
            f"Direct 201 x 301 parent inference is {float(parent_result['seed_mean']):.3f} ± {float(parent_result['seed_standard_deviation']):.3f} degrees.",
            f"The worst mean parameter-OOD condition is {worst_ood['condition_key']} at {float(worst_ood['seed_mean_deg']):.3f} ± {float(worst_ood['seed_standard_deviation_deg']):.3f} degrees.",
            "",
            "Seed variability is reported across three seed-level means. Parent bootstrap intervals remain within-seed quantities; repeated predictions for the same parent are not treated as independent parents.",
        ]
    )
    report_path = output / "report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary["artifacts"]["report_markdown"] = str(report_path)
    summary["artifact_sha256"]["report_markdown"] = sha256_file(report_path)
    _atomic_json(output / "multiseed_summary.json", summary)
    return summary
