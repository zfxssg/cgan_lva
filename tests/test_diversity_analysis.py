import unittest

import numpy as np

from cgan_lva.diversity_analysis import _parent_metrics


class DiversityAnalysisTests(unittest.TestCase):
    def test_parent_pairwise_rmse_uses_unique_realization_pairs(self) -> None:
        coordinates = np.arange(32, dtype=np.float32)
        base = np.sin(2.0 * np.pi * coordinates[None, :] / 8.0)
        base = np.repeat(base, 32, axis=0)
        fields = np.stack([base, base + 1.0, base + 2.0]).astype(np.float32)
        angle = np.zeros((32, 32), dtype=np.float32)

        metrics, matrix = _parent_metrics(fields, angle)

        self.assertEqual(metrics["pairwise_count"], 3)
        self.assertAlmostEqual(metrics["pairwise_rmse_mean"], 4.0 / 3.0)
        np.testing.assert_allclose(
            matrix,
            np.asarray([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]),
            atol=1e-6,
        )
        self.assertTrue(metrics["finite"])


if __name__ == "__main__":
    unittest.main()
