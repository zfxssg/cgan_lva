import unittest

import numpy as np

from cgan_lva.cli import build_parser
from cgan_lva.metrics import axial_angular_error
from cgan_lva.real_data_application import (
    _jensen_shannon_divergence,
    _normalized_welch_spectrum,
    _pairwise_rmse_values,
    final_impedance,
    gaussian_highpass,
    gaussian_lowpass_masked,
    gaussian_sigma_samples,
    model_coordinate_adapter,
    multiscale_structure_tensor_time_down,
    ricker_wavelet,
)


class RealDataApplicationTests(unittest.TestCase):
    def test_pixel_coordinate_angle_sign_and_accuracy(self) -> None:
        coordinates = np.arange(121, dtype=np.float64) - 60.0
        x_grid, depth_grid = np.meshgrid(coordinates, coordinates)
        scales = ((1.0, 3.0), (2.0, 6.0), (3.0, 9.0))
        for angle_degrees in (-20.0, 0.0, 20.0):
            with self.subTest(angle_degrees=angle_degrees):
                angle = np.deg2rad(angle_degrees)
                phase = -x_grid * np.sin(angle) + depth_grid * np.cos(angle)
                field = np.sin(2.0 * np.pi * phase / 12.0)
                estimate, coherence, _, _ = (
                    multiscale_structure_tensor_time_down(field, scales)
                )
                interior = np.s_[12:-12, 12:-12]
                error = axial_angular_error(angle, estimate[interior])
                self.assertLess(
                    float(np.degrees(np.median(error))),
                    1.0,
                )
                self.assertGreater(float(np.median(coherence[interior])), 0.9)
                self.assertAlmostEqual(
                    float(np.degrees(np.median(estimate[interior]))),
                    angle_degrees,
                    delta=1.0,
                )

    def test_masked_lowpass_does_not_cross_invalid_samples(self) -> None:
        values = np.asarray([1.0, 2.0, 3.0, -999.0, 10.0, 11.0, 12.0])
        mask = np.asarray([True, True, True, False, True, True, True])
        lowpass = gaussian_lowpass_masked(values, mask, sigma_samples=1.0)
        self.assertTrue(np.isnan(lowpass[3]))
        self.assertTrue(np.isfinite(lowpass[mask]).all())
        reconstructed = lowpass[mask] + (values[mask] - lowpass[mask])
        np.testing.assert_allclose(reconstructed, values[mask], rtol=0.0, atol=1e-12)
        self.assertGreater(lowpass[4], 9.0)

    def test_frozen_gaussian_sigma(self) -> None:
        self.assertAlmostEqual(
            gaussian_sigma_samples(10.0, 0.002),
            6.625259087984921,
            places=12,
        )

    def test_model_coordinate_adapter_is_its_own_inverse(self) -> None:
        array = np.arange(20).reshape(4, 5)
        np.testing.assert_array_equal(
            model_coordinate_adapter(model_coordinate_adapter(array)),
            array,
        )

    def test_linear_impedance_composition_and_mask(self) -> None:
        background = np.full((9, 7), 9.0e6)
        raw = np.zeros((9, 7))
        raw[:, 0] = np.linspace(-1.0, 1.0, 9)
        mask = np.ones((9, 7), dtype=bool)
        mask[:2, -1] = False
        highpass, perturbation, impedance = final_impedance(
            background,
            raw,
            valid_mask=mask,
            physical_sigma=4.0e5,
            reference_scale=0.75,
            filter_sigma_samples=1.0,
        )
        np.testing.assert_allclose(
            perturbation,
            4.0e5 * gaussian_highpass(raw, 1.0) / 0.75,
        )
        np.testing.assert_allclose(
            impedance[mask],
            background[mask] + perturbation[mask],
        )
        self.assertTrue(np.isnan(impedance[~mask]).all())
        self.assertTrue((impedance[mask] > 0.0).all())
        self.assertEqual(highpass.shape, background.shape)

    def test_ricker_wavelet_is_zero_phase_unit_peak(self) -> None:
        wavelet = ricker_wavelet(25.0, 0.002, 41)
        self.assertEqual(wavelet.shape, (41,))
        np.testing.assert_allclose(wavelet, wavelet[::-1], atol=1e-14)
        self.assertAlmostEqual(float(wavelet[20]), 1.0)
        self.assertEqual(int(np.argmax(wavelet)), 20)

    def test_spectral_diagnostics_are_normalized_and_symmetric(self) -> None:
        time = np.arange(128, dtype=np.float64) * 0.002
        first = np.sin(2.0 * np.pi * 40.0 * time)
        second = np.sin(2.0 * np.pi * 60.0 * time)
        frequencies, first_power = _normalized_welch_spectrum(
            first,
            sample_interval_seconds=0.002,
        )
        _, second_power = _normalized_welch_spectrum(
            second,
            sample_interval_seconds=0.002,
        )
        self.assertAlmostEqual(
            float(np.trapezoid(first_power, frequencies)),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            _jensen_shannon_divergence(first_power, first_power),
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            _jensen_shannon_divergence(first_power, second_power),
            _jensen_shannon_divergence(second_power, first_power),
            places=12,
        )

    def test_pairwise_diversity_uses_each_unique_pair_once(self) -> None:
        fields = np.asarray([[[0.0]], [[1.0]], [[3.0]]])
        np.testing.assert_allclose(
            _pairwise_rmse_values(fields),
            np.asarray([1.0, 3.0, 2.0]),
        )

    def test_cli_exposes_staged_real_data_command(self) -> None:
        args = build_parser().parse_args(
            [
                "real-data-application",
                "--config",
                "config.json",
                "--stage",
                "pilot",
                "--resume",
            ]
        )
        self.assertEqual(args.command, "real-data-application")
        self.assertEqual(args.stage, "pilot")
        self.assertTrue(args.resume)
        self.assertFalse(args.accept_pilot)


if __name__ == "__main__":
    unittest.main()
