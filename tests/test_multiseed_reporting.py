from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cgan_lva.comprehensive_evaluation import PRIMARY_METRIC
from cgan_lva.multiseed_reporting import (
    REPORT_METRICS,
    _across_seed_rows,
    _ood_condition_rows,
    build_20k_multiseed_summary,
)


class MultiseedReportingTests(unittest.TestCase):
    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _metric_row(
        *,
        parent_id: str,
        scenario: str,
        value: float,
        ood_condition: str | None = None,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "parent_id": parent_id,
            "scenario": scenario,
            **{metric: value for metric in REPORT_METRICS},
        }
        if ood_condition is not None:
            row["ood_condition"] = ood_condition
        return row

    def test_across_seed_summary_uses_seed_level_means(self) -> None:
        rows = [
            {
                "training_seed": seed,
                "support": "id_121",
                "group": "all",
                "metric": PRIMARY_METRIC,
                "mean": value,
            }
            for seed, value in ((42, 8.0), (43, 9.0), (44, 10.0))
        ]
        summary = _across_seed_rows(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["seed_count"], 3)
        self.assertAlmostEqual(summary[0]["seed_mean"], 9.0)
        self.assertAlmostEqual(summary[0]["seed_standard_deviation"], 1.0)

    def test_ood_conditions_remain_separate_by_scenario(self) -> None:
        condition_keys = [
            ("fold", f"condition_{index:02d}") for index in range(14)
        ] + [
            ("fold_fault", f"condition_{index:02d}") for index in range(24)
        ]
        rows_by_seed = {}
        for seed_offset, seed in enumerate((42, 43, 44)):
            rows_by_seed[seed] = [
                {
                    "parent_id": f"{seed}_{scenario}_{condition}",
                    "scenario": scenario,
                    "ood_condition": condition,
                    PRIMARY_METRIC: 8.0 + seed_offset + index / 100,
                }
                for index, (scenario, condition) in enumerate(condition_keys)
            ]
        rows = _ood_condition_rows(rows_by_seed)
        self.assertEqual(len(rows), 38)
        self.assertEqual(
            len({(row["scenario"], row["condition"]) for row in rows}),
            38,
        )
        self.assertTrue(all(row["parent_count_per_seed"] == 1 for row in rows))

    def test_end_to_end_summary_builds_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evaluation_root = root / "evaluations"
            training_root = root / "training"
            condition_keys = [
                ("fold", f"condition_{index:02d}") for index in range(14)
            ] + [
                ("fold_fault", f"condition_{index:02d}") for index in range(24)
            ]
            for seed_offset, seed in enumerate((42, 43, 44)):
                evaluation_dir = evaluation_root / f"20k_seed{seed}_v1"
                metrics_dir = evaluation_dir / "metrics"
                metrics_dir.mkdir(parents=True)
                checkpoint_hash = f"checkpoint-{seed}"
                (evaluation_dir / "evaluation_summary.json").write_text(
                    json.dumps(
                        {
                            "status": "pass",
                            "config_sha256": "shared-config",
                            "dataset_manifest_sha256": "shared-dataset",
                            "checkpoint_sha256": checkpoint_hash,
                        }
                    ),
                    encoding="utf-8",
                )
                (metrics_dir / "evaluation_validation.json").write_text(
                    json.dumps({"status": "pass"}),
                    encoding="utf-8",
                )
                validation_rows = [
                    self._metric_row(
                        parent_id=f"validation-{index:03d}",
                        scenario="fold" if index < 50 else "fold_fault",
                        value=7.0 + seed_offset + index / 1000,
                    )
                    for index in range(100)
                ]
                id_rows = [
                    self._metric_row(
                        parent_id=f"id-{index:03d}",
                        scenario="fold" if index < 100 else "fold_fault",
                        value=8.0 + seed_offset + index / 1000,
                    )
                    for index in range(200)
                ]
                ood_rows = []
                for condition_index, (scenario, condition) in enumerate(condition_keys):
                    for parent_index in range(20):
                        ood_rows.append(
                            self._metric_row(
                                parent_id=(
                                    f"ood-{scenario}-{condition}-{parent_index:02d}"
                                ),
                                scenario=scenario,
                                ood_condition=condition,
                                value=(
                                    9.0
                                    + seed_offset
                                    + condition_index / 100
                                    + parent_index / 1000
                                ),
                            )
                        )
                self._write_csv(
                    metrics_dir / "validation_parents.csv", validation_rows
                )
                self._write_csv(metrics_dir / "id_test_parents.csv", id_rows)
                self._write_csv(
                    metrics_dir / "parameter_ood_parents.csv", ood_rows
                )
                qc_rows = [
                    {
                        "epoch": epoch,
                        "gate_status": "pass",
                        "orientation_mae_degrees_mean": 20 - epoch / 10 + seed_offset,
                        "amplitude_std_ratio_mean": 1.0,
                        "diversity_ratio_mean": 0.9,
                    }
                    for epoch in range(10, 101, 10)
                ]
                self._write_csv(metrics_dir / "checkpoint_qc_trend.csv", qc_rows)

                parent_dir = (
                    evaluation_root / "parent_scale_generalization_seed42_v1"
                    if seed == 42
                    else evaluation_root / f"20k_seed{seed}_parent_scale_v1"
                )
                (parent_dir / "metrics").mkdir(parents=True)
                (parent_dir / "evaluation_summary.json").write_text(
                    json.dumps({"status": "pass"}), encoding="utf-8"
                )
                parent_rows = [
                    {
                        "training_scale": "20k",
                        **self._metric_row(
                            parent_id=f"id-{index:03d}",
                            scenario="fold" if index < 100 else "fold_fault",
                            value=8.5 + seed_offset + index / 1000,
                        ),
                    }
                    for index in range(200)
                ]
                self._write_csv(
                    parent_dir / "metrics" / "full_parent_records.csv",
                    parent_rows,
                )
                example_parents = [
                    {
                        "parent_id": f"example-{index}",
                        "scenario": "fold" if index < 2 else "fold_fault",
                    }
                    for index in range(4)
                ]
                (parent_dir / "examples.json").write_text(
                    json.dumps({"parents": example_parents}), encoding="utf-8"
                )
                base = np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
                np.savez_compressed(
                    parent_dir / "examples.npz",
                    angles=base / 1000,
                    references=base / 100,
                    generated_20k=base / 100 + seed_offset / 10,
                )

                run_dir = training_root / "20k" / f"seed_{seed}"
                run_dir.mkdir(parents=True)
                (run_dir / "run.json").write_text(
                    json.dumps(
                        {
                            "completed_epochs": 100,
                            "global_step": 1000,
                            "run_identity": {
                                "seed": seed,
                                "learning_curve": "20k",
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                (run_dir / "latest.json").write_text(
                    json.dumps({"sha256": checkpoint_hash}), encoding="utf-8"
                )
                history_rows = [
                    {
                        "epoch": epoch,
                        "seconds": 1.0,
                        "samples_per_second": 10.0,
                        "generator_loss": 0.2,
                        "discriminator_loss": 0.1,
                    }
                    for epoch in range(1, 101)
                ]
                self._write_csv(run_dir / "training_history.csv", history_rows)

            output = root / "summary"
            summary = build_20k_multiseed_summary(
                evaluation_root=evaluation_root,
                training_root=training_root,
                output_dir=output,
                bootstrap_seed=42,
                bootstrap_draws=20,
            )
            self.assertEqual(summary["status"], "pass")
            self.assertFalse(
                summary["independence_contract"][
                    "same_parent_predictions_pooled_as_independent"
                ]
            )
            self.assertEqual(len(summary["artifact_sha256"]), 12)
            self.assertTrue(
                all(Path(path).is_file() for path in summary["artifacts"].values())
            )


if __name__ == "__main__":
    unittest.main()
