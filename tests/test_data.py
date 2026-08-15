import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from torch.utils.data import TensorDataset
import torch

from cgan_lva.data import (
    PairedFieldDataset,
    ShardedPairedFieldDataset,
    csv_shape,
    split_dataset,
)


class DataTests(unittest.TestCase):
    def test_random_access_pair_csv(self) -> None:
        path = Path(__file__).parent / "fixtures" / "pairs_2x2.csv"
        rows = np.arange(16, dtype=np.float32).reshape(2, 8)
        self.assertEqual(csv_shape(path), (2, 8))
        dataset = PairedFieldDataset(path, image_size=2)
        self.assertEqual(len(dataset), 2)
        angle, field = dataset[1]
        self.assertEqual(tuple(angle.shape), (1, 2, 2))
        self.assertEqual(tuple(field.shape), (1, 2, 2))
        np.testing.assert_allclose(angle.numpy().ravel(), rows[1, :4])
        np.testing.assert_allclose(field.numpy().ravel(), rows[1, 4:])

    def test_sharded_pair_reader_and_learning_curve_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            values = np.arange(32, dtype=np.float32).reshape(4, 2, 2, 2)
            np.save(shard_dir / "pairs.npy", values, allow_pickle=False)
            manifest = root / "manifest.csv"
            fields = (
                "shard",
                "shard_index",
                "split",
                "scenario",
                "ood_condition",
                "learning_curve_min",
            )
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, tier in enumerate(("5k", "5k", "10k", "")):
                    writer.writerow(
                        {
                            "shard": "shards/pairs.npy",
                            "shard_index": index,
                            "split": "train" if index < 3 else "validation",
                            "scenario": "fold",
                            "ood_condition": "",
                            "learning_curve_min": tier,
                        }
                    )

            dataset = ShardedPairedFieldDataset(root, learning_curve="5k")
            self.assertEqual(len(dataset), 2)
            angle, field = dataset[1]
            np.testing.assert_array_equal(angle.numpy(), values[1, 0:1])
            np.testing.assert_array_equal(field.numpy(), values[1, 1:2])
            dataset.close()

    def test_group_split_has_no_parent_overlap(self) -> None:
        manifest = Path(__file__).parent / "fixtures" / "manifest_12.csv"
        dataset = TensorDataset(torch.arange(12))
        split = split_dataset(
            dataset,
            strategy="group",
            seed=7,
            validation_fraction=1 / 6,
            test_fraction=1 / 6,
            manifest_path=manifest,
        )
        groups = {}
        for name, subset in (
            ("train", split.train),
            ("validation", split.validation),
            ("test", split.test),
        ):
            groups[name] = {index // 2 for index in subset.indices}
        self.assertTrue(groups["train"].isdisjoint(groups["validation"]))
        self.assertTrue(groups["train"].isdisjoint(groups["test"]))
        self.assertTrue(groups["validation"].isdisjoint(groups["test"]))

    def test_sharded_reader_rejects_invalidated_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "INVALID_DO_NOT_USE.md").write_text(
                "invalid", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "invalidated dataset"):
                ShardedPairedFieldDataset(root)

    def test_explicit_split_rejects_parent_leakage(self) -> None:
        manifest = Path(__file__).parent / "fixtures" / "manifest_leaking.csv"
        dataset = TensorDataset(torch.arange(3))
        with self.assertRaisesRegex(ValueError, "same provenance group"):
            split_dataset(
                dataset,
                strategy="group",
                seed=7,
                manifest_path=manifest,
            )


if __name__ == "__main__":
    unittest.main()
