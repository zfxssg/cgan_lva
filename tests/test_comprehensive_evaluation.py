import unittest

import numpy as np

from cgan_lva.comprehensive_evaluation import (
    _batch_metrics,
    _batch_structure_tensor,
    aggregate_parent_rows,
    bootstrap_mean_ci,
    summarize_parent_metrics,
)
from cgan_lva.metrics import structure_tensor_orientation


class ComprehensiveEvaluationTests(unittest.TestCase):
    def test_batch_structure_tensor_matches_frozen_scalar_metric(self) -> None:
        rng = np.random.default_rng(42)
        fields = rng.normal(size=(3, 64, 64)).astype(np.float32)

        batched_angles, batched_coherence = _batch_structure_tensor(fields)

        for index, field in enumerate(fields):
            angles, coherence = structure_tensor_orientation(field)
            np.testing.assert_allclose(batched_angles[index], angles, atol=1e-6)
            np.testing.assert_allclose(
                batched_coherence[index], coherence, atol=1e-6
            )

    def test_identical_fields_have_zero_secondary_discrepancy(self) -> None:
        coordinates = np.arange(64, dtype=np.float32) - 31.5
        x_grid, elevation_grid = np.meshgrid(coordinates, coordinates)
        angles = np.full((2, 64, 64), np.deg2rad(12.0), dtype=np.float32)
        fields = np.stack(
            [
                np.sin(
                    2.0
                    * np.pi
                    * (
                        x_grid * np.sin(np.deg2rad(12.0))
                        + elevation_grid * np.cos(np.deg2rad(12.0))
                    )
                    / wavelength
                )
                for wavelength in (9.0, 13.0)
            ]
        ).astype(np.float32)

        rows = _batch_metrics(angles, fields, fields.copy())

        zero_metrics = (
            "orientation_mae_delta_vs_reference_deg",
            "orientation_mae_reference_weighted_delta_deg",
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
        for row in rows:
            self.assertTrue(row["finite"])
            self.assertAlmostEqual(float(row["amplitude_std_ratio"]), 1.0)
            for metric in zero_metrics:
                self.assertAlmostEqual(float(row[metric]), 0.0, places=6)

    def test_parent_aggregation_uses_all_windows(self) -> None:
        rows = []
        for parent_id, values in (("p0", (1.0, 3.0)), ("p1", (4.0, 8.0))):
            for window_id, value in enumerate(values):
                rows.append(
                    {
                        "sample_id": f"{parent_id}_{window_id}",
                        "parent_id": parent_id,
                        "angle_map_id": parent_id,
                        "split": "id_test",
                        "scenario": "fold",
                        "ood_condition": "",
                        "ood_parameter": "",
                        "ood_side": "",
                        "window_id": window_id,
                        "finite": True,
                        "metric": value,
                    }
                )

        parents = aggregate_parent_rows(rows)

        self.assertEqual([row["window_count"] for row in parents], [2, 2])
        self.assertEqual([row["metric"] for row in parents], [2.0, 6.0])

    def test_bootstrap_constant_values_have_exact_interval(self) -> None:
        result = bootstrap_mean_ci([2.5] * 20, seed=42, draws=2000)

        self.assertEqual(result["n"], 20)
        self.assertEqual(result["mean"], 2.5)
        self.assertEqual(result["ci95_low"], 2.5)
        self.assertEqual(result["ci95_high"], 2.5)

    def test_ood_summary_keeps_same_condition_separate_by_scenario(self) -> None:
        rows = []
        for scenario, value in (("fold", 1.0), ("fold_fault", 2.0)):
            row = {
                "parent_id": f"{scenario}_p0",
                "scenario": scenario,
                "ood_condition": "l_low",
            }
            for metric in (
                "generated_orientation_mae_own_weighted_deg",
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
            ):
                row[metric] = value
            rows.append(row)

        summaries = summarize_parent_metrics(
            rows,
            split="parameter_ood",
            bootstrap_seed=42,
            bootstrap_draws=10,
        )

        self.assertEqual(len(summaries), 40)
        self.assertEqual(
            {row["group"] for row in summaries},
            {"fold:l_low", "fold_fault:l_low"},
        )


if __name__ == "__main__":
    unittest.main()
