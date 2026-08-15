import unittest
from dataclasses import replace

import numpy as np

from cgan_lva.angle_maps import (
    FoldParameters,
    apply_fault_axial_angle_displacement,
    apply_fault_block_displacement,
    dip_angle_from_elevation_slope,
    fault_displacement_components,
    fault_influence_mask,
    fault_heave,
    fault_slip,
    fold_layer_paths,
    fold_layer_surfaces,
    generate_fold_angle_map,
    iter_patches,
    signed_fault_dip_degrees,
)


class AngleMapTests(unittest.TestCase):
    def test_rigid_fault_displacement_uses_throw_and_heave(self) -> None:
        parameters = FoldParameters(
            amplitude=20.0,
            carrier_length_factor=10.0,
            wavelength=200.0,
            amplitude_modulation=0.6,
            amplitude_modulation_wavelength=100.0,
            thickness=4.0,
            thickness_modulation=0.8,
            thickness_modulation_wavelength=100.0,
            fold_axial_plane_tilt_degrees=0.0,
            fault_enabled=True,
            fault_center_x=10.0,
            fault_throw=4.0,
            fault_dip_degrees=45.0,
            fault_dip_direction="right",
            fault_type="reverse",
            fault_influence_half_width=3.0,
            fault_drag_fraction=0.0,
        )
        row, column = np.meshgrid(
            np.arange(21, dtype=np.float32),
            np.arange(21, dtype=np.float32),
            indexing="ij",
        )
        field = 100.0 * row + column
        displaced = apply_fault_block_displacement(field, parameters)
        self.assertAlmostEqual(fault_heave(parameters), -4.0)
        self.assertAlmostEqual(fault_slip(parameters), -4.0 * np.sqrt(2.0))
        self.assertAlmostEqual(float(displaced[10, 5]), float(field[10, 5]))
        self.assertAlmostEqual(float(displaced[10, 15]), float(field[6, 19]))

    def test_fault_drag_has_compact_symmetric_influence_zone(self) -> None:
        _, parameters = generate_fold_angle_map(
            seed=21,
            include_fault=True,
            fault_type="normal",
            fault_dip_direction="right",
            parameter_ranges={
                "fault_dip_degrees": (45.0, 45.0),
                "fault_influence_half_width": (10.0, 10.0),
                "fault_drag_fraction": (0.25, 0.25),
            },
        )
        theta = np.deg2rad(45.0)
        distances = np.asarray([-10.0, -5.0, 0.0, 5.0, 10.0])
        x = parameters.fault_center_x + distances * np.sin(theta)
        z = distances * np.cos(theta)
        displacement_x, displacement_z, hanging_wall, drag_weight = (
            fault_displacement_components(x, z, parameters)
        )
        np.testing.assert_allclose(
            drag_weight, [0.0, 0.25, 1.0, 0.25, 0.0], atol=1e-12
        )
        np.testing.assert_array_equal(
            hanging_wall, [False, False, True, True, True]
        )
        along_fault_displacement = (
            displacement_x * np.cos(theta)
            - displacement_z * np.sin(theta)
        )
        rigid_slip = fault_slip(parameters)
        expected = rigid_slip * np.asarray(
            [
                0.0,
                0.25 * 0.25,
                1.0 - 0.25,
                1.0 - 0.25 * 0.25,
                1.0,
            ]
        )
        np.testing.assert_allclose(
            along_fault_displacement, expected, atol=1e-12
        )
        footwall_drag = along_fault_displacement[1]
        hanging_wall_drag = along_fault_displacement[3] - rigid_slip
        self.assertAlmostEqual(footwall_drag, -hanging_wall_drag)
        self.assertLess(footwall_drag * hanging_wall_drag, 0.0)

        epsilon = 1e-4
        gradient_distances = np.asarray(
            [0.0, epsilon, 5.0, 5.0 + epsilon, 10.0 - epsilon, 10.0]
        )
        gradient_x = (
            parameters.fault_center_x
            + gradient_distances * np.sin(theta)
        )
        gradient_z = gradient_distances * np.cos(theta)
        _, _, _, gradient_weights = fault_displacement_components(
            gradient_x, gradient_z, parameters
        )
        trace_gradient = abs(
            (gradient_weights[1] - gradient_weights[0]) / epsilon
        )
        middle_gradient = abs(
            (gradient_weights[3] - gradient_weights[2]) / epsilon
        )
        boundary_gradient = abs(
            (gradient_weights[5] - gradient_weights[4]) / epsilon
        )
        self.assertAlmostEqual(trace_gradient, 2.0 / 10.0, places=5)
        self.assertGreater(trace_gradient, middle_gradient)
        self.assertGreater(middle_gradient, boundary_gradient)
        self.assertLess(boundary_gradient, 2e-6)

        invalid = replace(parameters, fault_drag_fraction=0.5)
        with self.assertRaisesRegex(ValueError, r"\[0, 0\.5\)"):
            fault_displacement_components(x, z, invalid)

    def test_fold_axial_plane_tilt_is_a_vertical_reference_shear(self) -> None:
        _, parameters = generate_fold_angle_map(
            seed=12,
            parameter_ranges={
                "fold_axial_plane_tilt_degrees": (20.0, 20.0)
            },
        )
        base_x, layers = fold_layer_surfaces(parameters, width=31)
        path_x, path_z = fold_layer_paths(parameters, width=31)
        np.testing.assert_array_equal(path_z, layers)
        np.testing.assert_allclose(
            path_x - base_x[None, :],
            layers * np.tan(np.deg2rad(20.0)),
            atol=1e-12,
        )

    def test_normal_reverse_and_left_right_fault_signs(self) -> None:
        expected = {
            ("normal", "right"): (-1, 1, 1),
            ("normal", "left"): (-1, -1, -1),
            ("reverse", "right"): (1, 1, -1),
            ("reverse", "left"): (1, -1, 1),
        }
        for (fault_type, direction), (
            throw_sign,
            dip_sign,
            heave_sign,
        ) in expected.items():
            with self.subTest(fault_type=fault_type, direction=direction):
                _, parameters = generate_fold_angle_map(
                    seed=31,
                    include_fault=True,
                    fault_type=fault_type,
                    fault_dip_direction=direction,
                )
                self.assertEqual(np.sign(parameters.fault_throw), throw_sign)
                self.assertEqual(
                    np.sign(signed_fault_dip_degrees(parameters)), dip_sign
                )
                self.assertEqual(np.sign(fault_heave(parameters)), heave_sign)

    def test_frozen_dip_sign_convention(self) -> None:
        angle = dip_angle_from_elevation_slope(
            np.asarray([-1.0, 0.0, 1.0])
        )
        self.assertGreater(angle[0], 0.0)  # falls left-to-right
        self.assertEqual(float(angle[1]), 0.0)
        self.assertLess(angle[2], 0.0)  # rises left-to-right

    def test_fold_shape_range_and_no_fault_default(self) -> None:
        angle, parameters = generate_fold_angle_map(seed=4)
        self.assertEqual(angle.shape, (201, 301))
        self.assertTrue(np.isfinite(angle).all())
        self.assertGreaterEqual(float(angle.min()), -np.pi / 2)
        self.assertLess(float(angle.max()), np.pi / 2)
        self.assertFalse(parameters.fault_enabled)
        self.assertFalse(fault_influence_mask(parameters).any())

    def test_fold_fault_is_reproducible_and_has_visible_band(self) -> None:
        angle_1, parameters_1 = generate_fold_angle_map(
            seed=9, include_fault=True
        )
        angle_2, parameters_2 = generate_fold_angle_map(
            seed=9, include_fault=True
        )
        np.testing.assert_array_equal(angle_1, angle_2)
        self.assertEqual(parameters_1, parameters_2)
        self.assertTrue(parameters_1.fault_enabled)
        self.assertIn(parameters_1.fault_type, {"normal", "reverse"})
        self.assertIn(parameters_1.fault_dip_direction, {"left", "right"})
        self.assertGreaterEqual(abs(parameters_1.fault_throw), 8.0)
        self.assertLessEqual(abs(parameters_1.fault_throw), 24.0)
        self.assertGreaterEqual(parameters_1.fault_influence_half_width, 8.0)
        self.assertLessEqual(parameters_1.fault_influence_half_width, 20.0)
        self.assertGreater(fault_influence_mask(parameters_1).sum(), 0)

    def test_fault_angle_map_is_axially_displaced_without_wedge_artifact(
        self,
    ) -> None:
        base_angle, _ = generate_fold_angle_map(seed=9, include_fault=False)
        fault_angle, parameters = generate_fold_angle_map(
            seed=9, include_fault=True
        )
        expected = apply_fault_axial_angle_displacement(
            base_angle, parameters
        )
        np.testing.assert_allclose(fault_angle, expected, atol=1e-7, rtol=0.0)
        self.assertLess(float(np.max(np.abs(fault_angle))), np.pi / 2.0)

    def test_frozen_sliding_window_count(self) -> None:
        source = np.zeros((201, 301), dtype=np.float32)
        patches = list(iter_patches(source, patch_size=121, stride=20))
        self.assertEqual(len(patches), 50)


if __name__ == "__main__":
    unittest.main()
