from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import numpy.typing as npt
import pandas as pd

PATTERN_NAMES: tuple[str, ...] = (
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
)
LABEL_UNLABELED = -1
LABEL_NONE = 0
SPLIT_TAGS: tuple[str, ...] = ("Training", "Test")
N_RINGS = 4
CACHE_VERSION = 1

_MODULE_RENAMES: dict[str, str] = {
    "pandas.indexes": "pandas.core.indexes",
}


def default_pkl_path() -> Path:
    return Path(os.environ.get("WM811K_PKL", str(Path.home() / "datasets" / "wm811k" / "LSWMD.pkl")))


def default_cache_dir() -> Path:
    return Path(os.environ.get("WM811K_CACHE", str(Path.home() / "datasets" / "wm811k" / "cache")))


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        for old, new in _MODULE_RENAMES.items():
            if module == old or module.startswith(old + "."):
                module = new + module[len(old) :]
                break
        return super().find_class(module, name)


def _unpickle(handle: BinaryIO) -> object:
    return _CompatUnpickler(handle, encoding="latin1").load()


def read_raw(pkl_path: Path) -> pd.DataFrame:
    import pandas.core.indexes

    sys.modules.setdefault("pandas.indexes", pandas.core.indexes)
    with open(pkl_path, "rb") as handle:
        obj = _unpickle(handle)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"expected a DataFrame in {pkl_path}, got {type(obj).__name__}")
    return obj


def _cell_text(value: object) -> str | None:
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return str(arr.reshape(-1)[0]).strip()


def _encode_label(value: object) -> int:
    text = _cell_text(value)
    if text is None:
        return LABEL_UNLABELED
    return PATTERN_NAMES.index(text)


def _encode_split(value: object) -> int:
    text = _cell_text(value)
    if text is None:
        return -1
    return SPLIT_TAGS.index(text)


def _ring_counts(wafer: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    rows, cols = np.nonzero(wafer > 0)
    die_counts = np.zeros(N_RINGS, dtype=np.int32)
    fail_counts = np.zeros(N_RINGS, dtype=np.int32)
    if rows.size == 0:
        return die_counts, fail_counts
    cy = (rows.min() + rows.max()) / 2.0
    cx = (cols.min() + cols.max()) / 2.0
    ry = max((rows.max() - rows.min()) / 2.0, 0.5)
    rx = max((cols.max() - cols.min()) / 2.0, 0.5)
    radius = np.sqrt(((rows - cy) / ry) ** 2 + ((cols - cx) / rx) ** 2)
    ring = np.minimum((radius * N_RINGS).astype(np.int64), N_RINGS - 1)
    failed = wafer[rows, cols] == 2
    die_counts += np.bincount(ring, minlength=N_RINGS).astype(np.int32)
    fail_counts += np.bincount(ring[failed], minlength=N_RINGS).astype(np.int32)
    return die_counts, fail_counts


def build_cache(pkl_path: Path, cache_dir: Path) -> Path:
    df = read_raw(pkl_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    lot_codes, lot_names = pd.factorize(df["lotName"].astype(str), sort=False)
    wafer_index = df["waferIndex"].to_numpy(dtype=np.float64).astype(np.int16)
    die_size = df["dieSize"].to_numpy(dtype=np.float64).astype(np.float32)
    label = np.fromiter((_encode_label(v) for v in df["failureType"]), dtype=np.int8, count=n)
    split_tag = np.fromiter((_encode_split(v) for v in df["trianTestLabel"]), dtype=np.int8, count=n)
    height = np.zeros(n, dtype=np.int16)
    width = np.zeros(n, dtype=np.int16)
    n_die = np.zeros(n, dtype=np.int32)
    n_fail = np.zeros(n, dtype=np.int32)
    ring_die = np.zeros((n, N_RINGS), dtype=np.int32)
    ring_fail = np.zeros((n, N_RINGS), dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    maps_path = cache_dir / "maps.u8"
    with open(maps_path, "wb") as out:
        for i, raw in enumerate(df["waferMap"]):
            wafer = np.ascontiguousarray(np.asarray(raw), dtype=np.uint8)
            height[i], width[i] = wafer.shape
            n_die[i] = int(np.count_nonzero(wafer))
            n_fail[i] = int(np.count_nonzero(wafer == 2))
            ring_die[i], ring_fail[i] = _ring_counts(wafer)
            out.write(wafer.tobytes())
            offsets[i + 1] = offsets[i] + wafer.size
    np.savez(
        cache_dir / "meta.npz",
        lot=lot_codes.astype(np.int32),
        lot_names=np.asarray(lot_names, dtype=str),
        wafer_index=wafer_index,
        label=label,
        split_tag=split_tag,
        die_size=die_size,
        height=height,
        width=width,
        n_die=n_die,
        n_fail=n_fail,
        ring_die=ring_die,
        ring_fail=ring_fail,
        offsets=offsets,
    )
    (cache_dir / "VERSION.json").write_text(json.dumps({"version": CACHE_VERSION, "source": str(pkl_path), "n": n}))
    return cache_dir


@dataclass(frozen=True)
class WaferStore:
    lot: npt.NDArray[np.int32]
    lot_names: npt.NDArray[np.str_]
    wafer_index: npt.NDArray[np.int16]
    label: npt.NDArray[np.int8]
    split_tag: npt.NDArray[np.int8]
    die_size: npt.NDArray[np.float32]
    height: npt.NDArray[np.int16]
    width: npt.NDArray[np.int16]
    n_die: npt.NDArray[np.int32]
    n_fail: npt.NDArray[np.int32]
    ring_die: npt.NDArray[np.int32]
    ring_fail: npt.NDArray[np.int32]
    offsets: npt.NDArray[np.int64]
    maps: np.memmap = field(repr=False)

    @classmethod
    def open(cls, cache_dir: Path | None = None, pkl_path: Path | None = None) -> WaferStore:
        directory = cache_dir if cache_dir is not None else default_cache_dir()
        version_file = directory / "VERSION.json"
        stale = not version_file.exists() or json.loads(version_file.read_text()).get("version") != CACHE_VERSION
        if stale:
            build_cache(pkl_path if pkl_path is not None else default_pkl_path(), directory)
        with np.load(directory / "meta.npz") as meta:
            arrays = {key: meta[key] for key in meta.files}
        maps = np.memmap(directory / "maps.u8", dtype=np.uint8, mode="r")
        return cls(maps=maps, **arrays)

    def __len__(self) -> int:
        return int(self.lot.shape[0])

    @property
    def n_lots(self) -> int:
        return int(self.lot_names.shape[0])

    @property
    def fail_rate(self) -> npt.NDArray[np.float64]:
        return self.n_fail / np.maximum(self.n_die, 1)

    @property
    def is_labeled(self) -> npt.NDArray[np.bool_]:
        labeled: npt.NDArray[np.bool_] = self.label != LABEL_UNLABELED
        return labeled

    def wafer_map(self, i: int) -> npt.NDArray[np.uint8]:
        start, stop = int(self.offsets[i]), int(self.offsets[i + 1])
        return np.asarray(self.maps[start:stop]).reshape(int(self.height[i]), int(self.width[i]))

    def product_codes(self) -> tuple[npt.NDArray[np.int64], list[tuple[int, int]]]:
        keys = self.height.astype(np.int64) * 10_000 + self.width.astype(np.int64)
        codes, uniques = pd.factorize(keys, sort=True)
        shapes = [(int(k) // 10_000, int(k) % 10_000) for k in uniques]
        return codes.astype(np.int64), shapes
