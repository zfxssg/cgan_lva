"""CSV datasets and leakage-aware split utilities.

The original paired training CSV is approximately 5 GB. Loading it with
``pandas.read_csv`` duplicates the entire dataset in memory. These datasets
index newline byte offsets once and parse only the requested row.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


INDEX_CHUNK_BYTES = 8 * 1024 * 1024


def csv_shape(path: str | Path) -> tuple[int, int]:
    """Return row and first-row column counts without materializing the file."""

    source = Path(path)
    rows = 0
    final_byte = b""
    with source.open("rb", buffering=INDEX_CHUNK_BYTES) as handle:
        first_line = handle.readline()
        columns = first_line.count(b",") + 1 if first_line.strip() else 0
        rows = 1 if first_line else 0
        while True:
            chunk = handle.read(INDEX_CHUNK_BYTES)
            if not chunk:
                break
            rows += chunk.count(b"\n")
            final_byte = chunk[-1:]
    # ``readline`` consumed the first newline. Subsequent newline counts equal
    # subsequent rows, except when the last row has no newline.
    if source.stat().st_size and rows == 0:
        rows = 1
    elif source.stat().st_size and final_byte and final_byte != b"\n":
        rows += 1
    return rows, columns


def build_line_offsets(path: str | Path) -> np.ndarray:
    """Build byte offsets for every non-empty CSV row."""

    source = Path(path)
    offsets = [0]
    absolute = 0
    last_byte = b""
    with source.open("rb", buffering=INDEX_CHUNK_BYTES) as handle:
        while True:
            chunk = handle.read(INDEX_CHUNK_BYTES)
            if not chunk:
                break
            start = 0
            while True:
                newline = chunk.find(b"\n", start)
                if newline < 0:
                    break
                offsets.append(absolute + newline + 1)
                start = newline + 1
            absolute += len(chunk)
            last_byte = chunk[-1:]
    if not source.stat().st_size:
        return np.empty(0, dtype=np.int64)
    if last_byte == b"\n" and offsets[-1] == source.stat().st_size:
        offsets.pop()
    return np.asarray(offsets, dtype=np.int64)


def _index_cache_path(source: Path, cache_dir: Path) -> Path:
    stat = source.stat()
    fingerprint = f"{source.name}.{stat.st_size}.{stat.st_mtime_ns}"
    return cache_dir / f"{fingerprint}.offsets.npy"


class CsvRowDataset(Dataset[np.ndarray]):
    """Random-access, one-row-at-a-time numeric CSV dataset."""

    def __init__(
        self,
        csv_path: str | Path,
        expected_columns: int | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.csv_path = Path(csv_path).expanduser().resolve()
        if not self.csv_path.is_file():
            raise FileNotFoundError(self.csv_path)
        self.expected_columns = expected_columns
        self._handle: Any = None

        if cache_dir is None:
            self.offsets = build_line_offsets(self.csv_path)
        else:
            cache = Path(cache_dir).expanduser().resolve()
            cache.mkdir(parents=True, exist_ok=True)
            index_path = _index_cache_path(self.csv_path, cache)
            if index_path.exists():
                self.offsets = np.load(index_path, allow_pickle=False)
            else:
                self.offsets = build_line_offsets(self.csv_path)
                np.save(index_path, self.offsets, allow_pickle=False)

    def __len__(self) -> int:
        return int(self.offsets.size)

    def _open(self) -> Any:
        if self._handle is None or self._handle.closed:
            self._handle = self.csv_path.open("rb")
        return self._handle

    def __getitem__(self, index: int) -> np.ndarray:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        handle = self._open()
        handle.seek(int(self.offsets[index]))
        line = handle.readline().decode("ascii")
        values = np.fromstring(line, dtype=np.float32, sep=",")
        if self.expected_columns is not None and values.size != self.expected_columns:
            raise ValueError(
                f"Row {index} in {self.csv_path.name} has {values.size} values; "
                f"expected {self.expected_columns}"
            )
        return values

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and not handle.closed:
            handle.close()


class PairedFieldDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Rows containing a flattened angle map followed by a property field."""

    def __init__(
        self,
        csv_path: str | Path,
        image_size: int = 121,
        cache_dir: str | Path | None = None,
        reverse: bool = False,
    ) -> None:
        self.image_size = image_size
        self.reverse = reverse
        pixels = image_size * image_size
        self.rows = CsvRowDataset(
            csv_path,
            expected_columns=2 * pixels,
            cache_dir=cache_dir,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        pixels = self.image_size * self.image_size
        angle = row[:pixels].reshape(1, self.image_size, self.image_size)
        field = row[pixels:].reshape(1, self.image_size, self.image_size)
        if self.reverse:
            angle, field = field, angle
        return torch.from_numpy(angle.copy()), torch.from_numpy(field.copy())


def _optional_string_set(
    value: str | Sequence[str] | None,
) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return {value}
    return {str(item) for item in value}


class ShardedPairedFieldDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Random-access reader for paired-field NPY shards.

    Each shard has shape ``[samples, 2, height, width]``. The first channel is
    the angle map and the second is the paired FFT-MA realization. Shards are
    memory-mapped lazily, so training does not materialize the full dataset in
    RAM.
    """

    _LEARNING_CURVE_MEMBERS = {
        "5k": {"5k"},
        "10k": {"5k", "10k"},
        "20k": {"5k", "10k", "20k"},
    }

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        splits: str | Sequence[str] | None = None,
        scenarios: str | Sequence[str] | None = None,
        ood_conditions: str | Sequence[str] | None = None,
        learning_curve: str | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        invalidation_marker = self.dataset_dir / "INVALID_DO_NOT_USE.md"
        if invalidation_marker.is_file():
            raise ValueError(
                "Refusing to load an invalidated dataset; see "
                f"{invalidation_marker}"
            )
        manifest_path = self.dataset_dir / "manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)

        selected_splits = _optional_string_set(splits)
        selected_scenarios = _optional_string_set(scenarios)
        selected_conditions = _optional_string_set(ood_conditions)
        if learning_curve is not None:
            if learning_curve not in self._LEARNING_CURVE_MEMBERS:
                raise ValueError("learning_curve must be '5k', '10k', or '20k'")
            if selected_splits is None:
                selected_splits = {"train"}
            elif selected_splits != {"train"}:
                raise ValueError("learning_curve filtering is defined only for train")

        rows = read_manifest(manifest_path)
        required = {"shard", "shard_index", "split", "scenario", "ood_condition"}
        if not rows or not required.issubset(rows[0]):
            missing = sorted(required - (set(rows[0]) if rows else set()))
            raise ValueError(f"Manifest is empty or missing columns: {missing}")

        allowed_curve_members = (
            self._LEARNING_CURVE_MEMBERS[learning_curve]
            if learning_curve is not None
            else None
        )
        self.rows: list[dict[str, str]] = []
        self.records: list[tuple[Path, int]] = []
        for row in rows:
            if selected_splits is not None and row["split"] not in selected_splits:
                continue
            if (
                selected_scenarios is not None
                and row["scenario"] not in selected_scenarios
            ):
                continue
            if (
                selected_conditions is not None
                and row["ood_condition"] not in selected_conditions
            ):
                continue
            if (
                allowed_curve_members is not None
                and row.get("learning_curve_min", "") not in allowed_curve_members
            ):
                continue
            shard = (self.dataset_dir / row["shard"]).resolve()
            if not shard.is_relative_to(self.dataset_dir):
                raise ValueError(f"Shard path leaves dataset directory: {row['shard']}")
            self.rows.append(row)
            self.records.append((shard, int(row["shard_index"])))
        if not self.records:
            raise ValueError("No samples match the requested dataset filters")
        self._shards: dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        path, shard_index = self.records[index]
        shard = self._shards.get(path)
        if shard is None:
            shard = np.load(path, mmap_mode="r", allow_pickle=False)
            if shard.ndim != 4 or shard.shape[1] != 2:
                raise ValueError(f"Invalid paired shard shape {shard.shape}: {path}")
            self._shards[path] = shard
        sample = np.asarray(shard[shard_index], dtype=np.float32)
        return (
            torch.from_numpy(sample[0:1].copy()),
            torch.from_numpy(sample[1:2].copy()),
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_shards"] = {}
        return state

    def close(self) -> None:
        """Close open memory maps, which is required before deletion on Windows."""

        shards = getattr(self, "_shards", {})
        for shard in shards.values():
            memory_map = getattr(shard, "_mmap", None)
            if memory_map is not None:
                memory_map.close()
        shards.clear()

    def __del__(self) -> None:
        self.close()


class ImageCsvDataset(Dataset[torch.Tensor]):
    """Rows containing one flattened image each."""

    def __init__(
        self,
        csv_path: str | Path,
        image_size: int = 121,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.image_size = image_size
        self.rows = CsvRowDataset(
            csv_path,
            expected_columns=image_size * image_size,
            cache_dir=cache_dir,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self.rows[index]
        image = row.reshape(1, self.image_size, self.image_size)
        return torch.from_numpy(image.copy())


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read a dataset provenance manifest."""

    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class DatasetSplit:
    train: Subset[Any]
    validation: Subset[Any]
    test: Subset[Any]
    summary: dict[str, Any]


def _fraction_counts(total: int, validation_fraction: float, test_fraction: float) -> tuple[int, int]:
    if validation_fraction < 0 or test_fraction < 0:
        raise ValueError("Split fractions must be non-negative")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than one")
    validation = int(round(total * validation_fraction))
    test = int(round(total * test_fraction))
    if total >= 3:
        validation = max(1, validation) if validation_fraction else 0
        test = max(1, test) if test_fraction else 0
    return validation, test


def split_dataset(
    dataset: Dataset[Any],
    *,
    strategy: str,
    seed: int,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    manifest_path: str | Path | None = None,
    group_column: str = "parent_id",
) -> DatasetSplit:
    """Split rows deterministically, preferably by provenance group.

    ``strategy='row'`` is available for row-wise baselines. New experiments should
    use ``group`` or an explicit ``split`` column in the manifest.
    """

    rng = np.random.default_rng(seed)
    n_rows = len(dataset)
    indices = np.arange(n_rows, dtype=np.int64)

    if strategy == "row":
        rng.shuffle(indices)
        n_val, n_test = _fraction_counts(n_rows, validation_fraction, test_fraction)
        test_idx = indices[:n_test]
        val_idx = indices[n_test : n_test + n_val]
        train_idx = indices[n_test + n_val :]
        summary = {
            "strategy": "row",
            "warning": "Overlapping windows may leak across splits.",
        }
    elif strategy == "group":
        if manifest_path is None:
            raise ValueError("A provenance manifest is required for group splitting")
        manifest = read_manifest(manifest_path)
        if len(manifest) != n_rows:
            raise ValueError(
                f"Manifest has {len(manifest)} rows but dataset has {n_rows} rows"
            )
        if not manifest or group_column not in manifest[0]:
            raise ValueError(f"Manifest is missing group column {group_column!r}")

        explicit = [row.get("split", "").strip().lower() for row in manifest]
        if explicit and all(value in {"train", "validation", "val", "test"} for value in explicit):
            group_splits: dict[str, set[str]] = {}
            for row, split_name in zip(manifest, explicit, strict=True):
                normalized_split = (
                    "validation" if split_name == "val" else split_name
                )
                group_splits.setdefault(row[group_column], set()).add(
                    normalized_split
                )
            leaking_groups = sorted(
                group
                for group, split_names in group_splits.items()
                if len(split_names) > 1
            )
            if leaking_groups:
                preview = ", ".join(leaking_groups[:5])
                raise ValueError(
                    "Explicit splits place the same provenance group in "
                    f"multiple subsets: {preview}"
                )
            train_idx = np.asarray([i for i, value in enumerate(explicit) if value == "train"])
            val_idx = np.asarray([i for i, value in enumerate(explicit) if value in {"validation", "val"}])
            test_idx = np.asarray([i for i, value in enumerate(explicit) if value == "test"])
            groups = set(group_splits)
        else:
            group_to_rows: dict[str, list[int]] = {}
            for i, row in enumerate(manifest):
                group_to_rows.setdefault(row[group_column], []).append(i)
            groups = set(group_to_rows)
            group_ids = np.asarray(sorted(groups), dtype=object)
            rng.shuffle(group_ids)
            n_val_groups, n_test_groups = _fraction_counts(
                len(group_ids), validation_fraction, test_fraction
            )
            test_groups = set(group_ids[:n_test_groups])
            val_groups = set(group_ids[n_test_groups : n_test_groups + n_val_groups])
            train_groups = set(group_ids[n_test_groups + n_val_groups :])
            train_idx = np.asarray(
                [i for group in train_groups for i in group_to_rows[str(group)]],
                dtype=np.int64,
            )
            val_idx = np.asarray(
                [i for group in val_groups for i in group_to_rows[str(group)]],
                dtype=np.int64,
            )
            test_idx = np.asarray(
                [i for group in test_groups for i in group_to_rows[str(group)]],
                dtype=np.int64,
            )
        summary = {
            "strategy": "group",
            "group_column": group_column,
            "group_count": len(groups),
        }
    else:
        raise ValueError("strategy must be 'group' or 'row'")

    for split_indices in (train_idx, val_idx, test_idx):
        split_indices.sort()
    summary.update(
        {
            "train_rows": int(train_idx.size),
            "validation_rows": int(val_idx.size),
            "test_rows": int(test_idx.size),
            "seed": seed,
        }
    )
    return DatasetSplit(
        train=Subset(dataset, train_idx.tolist()),
        validation=Subset(dataset, val_idx.tolist()),
        test=Subset(dataset, test_idx.tolist()),
        summary=summary,
    )


def write_split_summary(path: str | Path, summary: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
