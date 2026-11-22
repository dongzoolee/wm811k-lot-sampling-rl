from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from wm811k import LABEL_UNLABELED, PATTERN_NAMES, WaferStore, default_cache_dir, split_lots

DefectRule = Literal["label", "failrate"]
N_PATTERNS = len(PATTERN_NAMES) - 1
N_RINGS = 4


@dataclass(frozen=True)
class Setting:
    name: str
    rule: DefectRule
    threshold: float = 0.2
    lot_size: int = 25
    split_seed: int = 0
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)


SETTINGS: dict[str, Setting] = {
    "label": Setting(name="label", rule="label"),
    "failrate": Setting(name="failrate", rule="failrate", threshold=0.2),
}


@dataclass(frozen=True)
class LotData:
    lot_ids: npt.NDArray[np.int64]
    defect: npt.NDArray[np.bool_]
    pattern: npt.NDArray[np.int8]
    fail_rate: npt.NDArray[np.float32]
    ring_rate: npt.NDArray[np.float32]
    wafer_index: npt.NDArray[np.int16]
    product: npt.NDArray[np.int64]
    product_dies: npt.NDArray[np.float32]
    product_prior: npt.NDArray[np.float32]

    @property
    def n_lots(self) -> int:
        return int(self.lot_ids.shape[0])

    @property
    def lot_size(self) -> int:
        return int(self.defect.shape[1])

    @property
    def defect_counts(self) -> npt.NDArray[np.int64]:
        return self.defect.sum(axis=1).astype(np.int64)

    def take(self, rows: npt.NDArray[np.int64]) -> LotData:
        return LotData(
            lot_ids=self.lot_ids[rows],
            defect=self.defect[rows],
            pattern=self.pattern[rows],
            fail_rate=self.fail_rate[rows],
            ring_rate=self.ring_rate[rows],
            wafer_index=self.wafer_index[rows],
            product=self.product[rows],
            product_dies=self.product_dies[rows],
            product_prior=self.product_prior[rows],
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            lot_ids=self.lot_ids,
            defect=self.defect,
            pattern=self.pattern,
            fail_rate=self.fail_rate,
            ring_rate=self.ring_rate,
            wafer_index=self.wafer_index,
            product=self.product,
            product_dies=self.product_dies,
            product_prior=self.product_prior,
        )

    @classmethod
    def load(cls, path: Path) -> LotData:
        with np.load(path) as f:
            return cls(
                lot_ids=f["lot_ids"],
                defect=f["defect"],
                pattern=f["pattern"],
                fail_rate=f["fail_rate"],
                ring_rate=f["ring_rate"],
                wafer_index=f["wafer_index"],
                product=f["product"],
                product_dies=f["product_dies"],
                product_prior=f["product_prior"],
            )


@dataclass(frozen=True)
class SplitLots:
    setting: Setting
    train: LotData
    val: LotData
    test: LotData

    def get(self, name: str) -> LotData:
        if name == "train":
            return self.train
        if name == "val":
            return self.val
        if name == "test":
            return self.test
        raise KeyError(name)


def wafer_defect(store: WaferStore, setting: Setting) -> npt.NDArray[np.bool_]:
    if setting.rule == "label":
        return store.label > 0
    return store.fail_rate > setting.threshold


def eligible_lots(store: WaferStore, setting: Setting) -> npt.NDArray[np.int64]:
    counts = np.bincount(store.lot, minlength=store.n_lots)
    ok = counts == setting.lot_size
    if setting.rule == "label":
        unlabeled = np.bincount(store.lot, weights=(store.label == LABEL_UNLABELED).astype(np.float64), minlength=store.n_lots)
        ok &= unlabeled == 0
    return np.flatnonzero(ok).astype(np.int64)


def _product_prior(product: npt.NDArray[np.int64], defect: npt.NDArray[np.bool_], train_rows: npt.NDArray[np.int64], strength: float = 25.0) -> npt.NDArray[np.float32]:
    n_products = int(product.max()) + 1
    wafers = np.bincount(product[train_rows], minlength=n_products).astype(np.float64) * defect.shape[1]
    bad = np.bincount(product[train_rows], weights=defect[train_rows].sum(axis=1).astype(np.float64), minlength=n_products)
    global_rate = bad.sum() / max(wafers.sum(), 1.0)
    rate = (bad + strength * global_rate) / (wafers + strength)
    prior: npt.NDArray[np.float32] = rate[product].astype(np.float32)
    return prior


def build_lots(store: WaferStore, setting: Setting) -> SplitLots:
    lots = eligible_lots(store, setting)
    is_defect = wafer_defect(store, setting)
    order = np.lexsort((store.wafer_index, store.lot))
    keep = np.isin(store.lot[order], lots)
    rows = order[keep].reshape(lots.shape[0], setting.lot_size)
    lot_of_row = store.lot[rows[:, 0]].astype(np.int64)
    pattern = np.where(store.label[rows] >= 0, store.label[rows], -1).astype(np.int8)
    ring_rate = (store.ring_fail[rows] / np.maximum(store.ring_die[rows], 1)).astype(np.float32)
    dies = store.n_die[rows]
    product_dies = np.median(dies, axis=1).astype(np.float32)
    _, product = np.unique(product_dies, return_inverse=True)
    product = product.astype(np.int64)
    split = split_lots(lot_of_row, setting.fractions, setting.split_seed)
    position = {name: np.flatnonzero(np.isin(lot_of_row, split.lots(name))) for name in ("train", "val", "test")}
    defect = is_defect[rows]
    prior = _product_prior(product, defect, position["train"])
    full = LotData(
        lot_ids=lot_of_row,
        defect=defect,
        pattern=pattern,
        fail_rate=store.fail_rate[rows].astype(np.float32),
        ring_rate=ring_rate,
        wafer_index=store.wafer_index[rows],
        product=product,
        product_dies=product_dies,
        product_prior=prior,
    )
    return SplitLots(setting=setting, train=full.take(position["train"]), val=full.take(position["val"]), test=full.take(position["test"]))


def load_split_lots(setting: Setting, cache_dir: Path | None = None) -> SplitLots:
    key = f"{setting.name}-{setting.rule}-{setting.threshold}-{setting.lot_size}-{setting.split_seed}-{'_'.join(map(str, setting.fractions))}"
    directory = (cache_dir if cache_dir is not None else default_cache_dir()) / "lotrl" / key
    paths = {name: directory / f"{name}.npz" for name in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        return SplitLots(setting=setting, **{name: LotData.load(p) for name, p in paths.items()})
    split = build_lots(WaferStore.open(), setting)
    directory.mkdir(parents=True, exist_ok=True)
    for name, p in paths.items():
        split.get(name).save(p)
    return split
