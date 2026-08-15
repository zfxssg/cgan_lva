import tempfile
import unittest
from pathlib import Path

import numpy as np

from cgan_lva.fair_timing import (
    _dssla_estimates_from_observation,
    _parse_utc,
    _read_fixed_angles,
    _run_paired_repeats,
    _summarize_mode,
)


class FairTimingTests(unittest.TestCase):
    def test_parse_utc_accepts_powershell_seven_digit_fraction(self) -> None:
        parsed = _parse_utc("2026-07-22T21:47:18.7528905+00:00")

        self.assertEqual(parsed.microsecond, 752890)

    def test_dssla_observation_is_normalized_without_fake_repeats(self) -> None:
        result = _dssla_estimates_from_observation(
            start_completed_parents=5,
            start_utc="2026-07-22T20:00:00+00:00",
            end_completed_parents=7,
            end_utc="2026-07-22T20:01:00+00:00",
            realizations_per_parent=30,
            source_workers=16,
            target_realizations=1000,
        )

        self.assertEqual(result["observed_realizations"], 60)
        self.assertEqual(result["observed_elapsed_seconds"], 60.0)
        self.assertEqual(result["dssla_16workers_seconds"], 1000.0)
        self.assertEqual(result["dssla_1worker_seconds"], 16000.0)

    def test_fixed_angle_reader_reads_only_selected_shard_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            shard = np.zeros((3, 2, 4, 4), dtype=np.float32)
            shard[1, 0] = 7.0
            shard[2, 0] = 9.0
            np.save(shard_dir / "test.npy", shard, allow_pickle=False)
            metadata = [
                {"shard": "shards/test.npy", "shard_index": 2},
                {"shard": "shards/test.npy", "shard_index": 1},
            ]

            angles = _read_fixed_angles(root.resolve(), metadata)

            self.assertEqual(tuple(angles.shape), (2, 1, 4, 4))
            self.assertTrue(np.all(angles[0].numpy() == 9.0))
            self.assertTrue(np.all(angles[1].numpy() == 7.0))

    def test_timing_summary_reports_median_range_and_per_sample(self) -> None:
        record = {"repeat_seconds": [5.0, 1.0, 3.0, 2.0, 4.0]}

        _summarize_mode(record, samples=1000)

        self.assertEqual(record["measured_repeats"], 5)
        self.assertEqual(record["median_seconds"], 3.0)
        self.assertEqual(record["minimum_seconds"], 1.0)
        self.assertEqual(record["maximum_seconds"], 5.0)
        self.assertEqual(record["range_seconds"], 4.0)
        self.assertEqual(record["median_seconds_per_realization"], 0.003)

    def test_paired_runner_records_both_regions_from_five_workloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = {
                "method": "test",
                "samples_per_repeat": 1000,
                "modes": {
                    "generation_only": {"repeat_seconds": []},
                    "end_to_end": {"repeat_seconds": []},
                },
            }
            calls = {"measured": 0}

            def measured() -> tuple[float, float]:
                calls["measured"] += 1
                return float(calls["measured"]), float(calls["measured"] + 0.5)

            _run_paired_repeats(
                result=result,
                result_path=Path(directory) / "timing.json",
                warmup=lambda: None,
                measured=measured,
                warmup_repeats=2,
                measured_repeats=5,
            )

            self.assertEqual(calls["measured"], 5)
            self.assertEqual(
                result["modes"]["generation_only"]["repeat_seconds"],
                [1.0, 2.0, 3.0, 4.0, 5.0],
            )
            self.assertEqual(
                result["modes"]["end_to_end"]["repeat_seconds"],
                [1.5, 2.5, 3.5, 4.5, 5.5],
            )


if __name__ == "__main__":
    unittest.main()
