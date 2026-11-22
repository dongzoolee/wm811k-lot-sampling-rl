from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class LotSplit:
    train: npt.NDArray[np.int64]
    val: npt.NDArray[np.int64]
    test: npt.NDArray[np.int64]

    def lots(self, name: str) -> npt.NDArray[np.int64]:
        if name not in SPLIT_NAMES:
            raise KeyError(name)
        result: npt.NDArray[np.int64] = getattr(self, name)
        return result

    def wafer_mask(self, wafer_lot: npt.NDArray[np.integer], name: str) -> npt.NDArray[np.bool_]:
        return np.isin(wafer_lot, self.lots(name))


def split_lots(
    lot_ids: npt.NDArray[np.integer],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
    strata: npt.NDArray[np.integer] | None = None,
) -> LotSplit:
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    lots = np.asarray(lot_ids, dtype=np.int64)
    if np.unique(lots).shape[0] != lots.shape[0]:
        raise ValueError("lot_ids must be unique")
    groups = np.zeros_like(lots) if strata is None else np.asarray(strata, dtype=np.int64)
    rng = np.random.default_rng(seed)
    parts: list[list[npt.NDArray[np.int64]]] = [[], [], []]
    for group in np.unique(groups):
        members = rng.permutation(lots[groups == group])
        cut_train = int(round(fractions[0] * members.shape[0]))
        cut_val = cut_train + int(round(fractions[1] * members.shape[0]))
        parts[0].append(members[:cut_train])
        parts[1].append(members[cut_train:cut_val])
        parts[2].append(members[cut_val:])
    train, val, test = (np.sort(np.concatenate(p)) if p else np.zeros(0, dtype=np.int64) for p in parts)
    return LotSplit(train=train, val=val, test=test)
