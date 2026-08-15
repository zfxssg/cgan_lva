import unittest
from unittest.mock import patch

import torch

from cgan_lva.checkpoint_qc import (
    _balanced_parent_indices,
    _evaluate_gate,
    run_checkpoint_qc,
)


class _RowsOnlyDataset:
    def __init__(self) -> None:
        self.rows = []
        for scenario in ("fold", "fold_fault"):
            for parent in range(3):
                for window in (0, 24):
                    self.rows.append(
                        {
                            "scenario": scenario,
                            "parent_id": f"{scenario}_{parent}",
                            "window_id": str(window),
                        }
                    )


class CheckpointQCTests(unittest.TestCase):
    def test_parent_selection_is_scenario_balanced_and_uses_fixed_window(self) -> None:
        dataset = _RowsOnlyDataset()
        indices = _balanced_parent_indices(dataset, 4, preferred_window_id=24)
        rows = [dataset.rows[index] for index in indices]
        self.assertEqual([row["scenario"] for row in rows], ["fold", "fold", "fold_fault", "fold_fault"])
        self.assertTrue(all(int(row["window_id"]) == 24 for row in rows))

    def test_gate_rejects_random_orientation_even_when_amplitude_passes(self) -> None:
        summary = {
            "finite": True,
            "amplitude_std_ratio_mean": 1.0,
            "amplitude_std_ratio_max": 1.2,
            "diversity_ratio_mean": 0.8,
            "orientation_mae_degrees_mean": 55.0,
        }
        checkpoint = {
            "history": [
                {"discriminator_loss": 0.1},
                {"discriminator_loss": 0.08},
                {"discriminator_loss": 0.06},
            ]
        }
        gate = {
            "thresholds": {
                "amplitude_ratio_mean_min": 0.5,
                "amplitude_ratio_mean_max": 1.5,
                "amplitude_ratio_parent_max": 2.0,
                "diversity_ratio_mean_min": 0.5,
                "diversity_ratio_mean_max": 2.0,
                "orientation_mae_degrees_max": 40.0,
                "recent_discriminator_loss_min": 0.01,
                "recent_loss_epochs": 3,
            }
        }
        result = _evaluate_gate(summary, checkpoint, gate)
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["orientation_mae_degrees_max"])

    def test_qc_wrapper_restores_torch_rng_state(self) -> None:
        torch.manual_seed(1122)
        initial_state = torch.random.get_rng_state().clone()

        def consume_rng(**_kwargs):
            torch.rand(16)
            return {"status": "complete"}

        with patch(
            "cgan_lva.checkpoint_qc._run_checkpoint_qc",
            side_effect=consume_rng,
        ):
            result = run_checkpoint_qc(
                config_path="unused.json",
                checkpoint_path="unused.pt",
                output_json="unused.json",
            )

        self.assertEqual(result["status"], "complete")
        self.assertTrue(torch.equal(initial_state, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
