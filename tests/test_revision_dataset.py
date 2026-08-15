import math
import unittest

from cgan_lva.angle_maps import FOLD_PARAMETER_RANGES
from cgan_lva.revision_dataset import (
    FOLD_OOD_CONDITIONS,
    FAULT_OOD_CONDITIONS,
    RevisionDatasetConfig,
    frozen_partitions,
)


class RevisionDatasetProtocolTests(unittest.TestCase):
    def test_formal_profile_matches_frozen_counts(self) -> None:
        config = RevisionDatasetConfig.for_profile("formal")
        partitions = frozen_partitions(config)
        parents = sum(partition.parent_count for partition in partitions)
        ood = [partition for partition in partitions if partition.split == "parameter_ood"]

        self.assertEqual(len(FOLD_OOD_CONDITIONS), 14)
        self.assertEqual(len(FAULT_OOD_CONDITIONS), 10)
        self.assertEqual(len(ood), 38)
        self.assertEqual(parents, 1460)
        self.assertEqual(parents * 50, 73000)
        fault_ood = {
            condition.condition_id: condition.bounds
            for condition in FAULT_OOD_CONDITIONS
        }
        self.assertEqual(fault_ood["fault_throw_low"], (2.0, 6.0))
        self.assertEqual(fault_ood["fault_throw_high"], (28.0, 40.0))
        maximum_id_throw = FOLD_PARAMETER_RANGES["fault_throw_abs"][1]
        maximum_low_dip_heave = maximum_id_throw / math.tan(math.radians(10.0))
        self.assertGreaterEqual(
            config.fault_padding_x, maximum_low_dip_heave + 2.0
        )
        self.assertGreaterEqual(config.fault_padding_z, 40.0 + 2.0)

    def test_smoke_profile_has_three_qc_parents_per_scenario(self) -> None:
        config = RevisionDatasetConfig.for_profile("smoke")
        self.assertEqual(
            config.angle_convention,
            "axial_radians_from_horizontal_depth_positive_down",
        )
        self.assertEqual(
            config.fault_displacement_mode,
            "rigid_hanging_wall_plus_opposed_quadratic_distance_fault_drag",
        )
        self.assertEqual(config.fault_interpolation_order, 3)
        self.assertEqual(
            config.fault_angle_displacement_mode,
            "axial_double_angle_rigid_plus_opposed_quadratic_distance_fault_drag",
        )
        self.assertEqual(config.fault_angle_interpolation_order, 1)
        self.assertEqual(config.fault_boundary_mode, "reflect")
        self.assertEqual(config.fault_angle_boundary_mode, "nearest")
        self.assertEqual(config.fault_padding_x, 160)
        self.assertEqual(config.fault_padding_z, 48)
        partitions = frozen_partitions(config)
        self.assertEqual(
            [(item.scenario, item.parent_count) for item in partitions],
            [("fold", 3), ("fold_fault", 3)],
        )
        self.assertEqual(sum(item.parent_count for item in partitions) * 50, 300)


if __name__ == "__main__":
    unittest.main()
