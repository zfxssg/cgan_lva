import unittest

import numpy as np
import torch

from cgan_lva.simulations import (
    LocalFFTMA,
    dss_la_unconditional,
    generalized_covariance,
)


class SimulationTests(unittest.TestCase):
    def test_fftma_is_finite_and_seeded(self) -> None:
        model = LocalFFTMA(
            range_major=3.0,
            range_minor=1.0,
            window_radius=2,
            row_block=2,
        )
        angle = torch.zeros(7, 7)
        first_generator = torch.Generator().manual_seed(11)
        second_generator = torch.Generator().manual_seed(11)
        first = model(angle, generator=first_generator)
        second = model(angle, generator=second_generator)
        self.assertEqual(tuple(first.shape), (7, 7))
        self.assertTrue(torch.isfinite(first).all())
        torch.testing.assert_close(first, second)

    def test_fftma_row_blocking_does_not_change_result(self) -> None:
        unblocked = LocalFFTMA(
            range_major=3.0,
            range_minor=1.0,
            window_radius=2,
            row_block=7,
        )
        bounded = LocalFFTMA(
            range_major=3.0,
            range_minor=1.0,
            window_radius=2,
            row_block=2,
        )
        angle = torch.linspace(-0.5, 0.5, 49).reshape(7, 7)
        unblocked_generator = torch.Generator().manual_seed(17)
        bounded_generator = torch.Generator().manual_seed(17)
        reference = unblocked(angle, generator=unblocked_generator)
        candidate = bounded(angle, generator=bounded_generator)
        torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)

    def test_fftma_frozen_angle_orientation(self) -> None:
        model = LocalFFTMA(
            range_major=4.0,
            range_minor=1.0,
            window_radius=4,
        )
        center = model.window_radius
        zero, positive, negative = model._autocorrelation(
            torch.tensor([0.0, torch.pi / 4.0, -torch.pi / 4.0])
        )

        # zero: horizontal; positive: down-right; negative: up-right when
        # arrays are displayed with origin="lower".
        self.assertGreater(zero[center, center + 2], zero[center + 2, center])
        self.assertGreater(
            positive[center - 2, center + 2],
            positive[center + 2, center + 2],
        )
        self.assertGreater(
            negative[center + 2, center + 2],
            negative[center - 2, center + 2],
        )

    def test_generalized_covariance_uses_depth_positive_down(self) -> None:
        along_positive_dip = generalized_covariance(
            np.asarray([2.0]),
            np.asarray([2.0]),
            np.pi / 4.0,
            4.0,
            1.0,
        )
        across_positive_dip = generalized_covariance(
            np.asarray([2.0]),
            np.asarray([-2.0]),
            np.pi / 4.0,
            4.0,
            1.0,
        )
        self.assertGreater(along_positive_dip[0], across_positive_dip[0])

    def test_dssla_is_finite_and_seeded(self) -> None:
        angle = np.zeros((5, 5), dtype=np.float32)
        first = dss_la_unconditional(angle, search_radius=1, seed=9)
        second = dss_la_unconditional(angle, search_radius=1, seed=9)
        self.assertEqual(first.shape, (5, 5))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second)


if __name__ == "__main__":
    unittest.main()
