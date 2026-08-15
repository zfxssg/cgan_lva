import unittest

import numpy as np

from cgan_lva.metrics import (
    axial_angular_error,
    mse,
    off_diagonal_mean,
    pairwise_distance_matrix,
    rmse,
    structure_tensor_orientation,
)


class MetricTests(unittest.TestCase):
    def test_structure_tensor_uses_frozen_dip_sign(self) -> None:
        coordinates = np.arange(121, dtype=np.float64) - 60.0
        x_grid, elevation_grid = np.meshgrid(coordinates, coordinates)
        for angle_degrees in (-30.0, 0.0, 30.0):
            angle = np.deg2rad(angle_degrees)
            phase = (
                x_grid * np.sin(angle) + elevation_grid * np.cos(angle)
            )
            field = np.sin(2.0 * np.pi * phase / 12.0)
            estimated, coherence = structure_tensor_orientation(field)
            interior = np.s_[12:-12, 12:-12]
            error = 0.5 * np.angle(
                np.exp(2j * (estimated[interior] - angle))
            )
            self.assertLess(float(np.median(np.abs(error))), 0.02)
            self.assertGreater(float(np.median(coherence[interior])), 0.9)

    def test_mse_and_rmse_are_not_interchanged(self) -> None:
        first = np.array([0.0, 0.0])
        second = np.array([2.0, 0.0])
        self.assertAlmostEqual(mse(first, second), 2.0)
        self.assertAlmostEqual(rmse(first, second), np.sqrt(2.0))

    def test_pairwise_rmse(self) -> None:
        samples = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        matrix = pairwise_distance_matrix(samples, metric="rmse")
        self.assertAlmostEqual(matrix[0, 1], np.sqrt(2.0))
        self.assertAlmostEqual(matrix[1, 2], 2.0)
        self.assertGreater(off_diagonal_mean(matrix), 0.0)

    def test_axial_orientation_equivalence(self) -> None:
        reference = np.array([0.0])
        estimate = np.array([np.pi])
        self.assertAlmostEqual(float(axial_angular_error(reference, estimate)[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
