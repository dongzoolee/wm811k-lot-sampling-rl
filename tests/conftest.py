from __future__ import annotations

import numpy as np
import pytest

from lotrl.data import N_PATTERNS, N_RINGS, LotData

LOT_SIZE = 25


def synthetic_lots(n_lots: int, seed: int, lot_size: int = LOT_SIZE) -> LotData:
    rng = np.random.default_rng(seed)
    theta = np.where(rng.random(n_lots) < 0.35, 0.0, rng.beta(0.3, 1.5, size=n_lots))
    defect = rng.random((n_lots, lot_size)) < theta[:, None]
    pattern = np.where(defect, rng.integers(1, N_PATTERNS + 1, size=defect.shape), 0).astype(np.int8)
    fail = np.where(defect, rng.uniform(0.15, 0.6, size=defect.shape), rng.uniform(0.0, 0.15, size=defect.shape)).astype(np.float32)
    ring = rng.uniform(0.0, 0.3, size=(n_lots, lot_size, N_RINGS)).astype(np.float32)
    product = rng.integers(0, 5, size=n_lots).astype(np.int64)
    return LotData(
        lot_ids=np.arange(n_lots, dtype=np.int64),
        defect=defect,
        pattern=pattern,
        fail_rate=fail,
        ring_rate=ring,
        wafer_index=np.tile(np.arange(1, lot_size + 1, dtype=np.int16), (n_lots, 1)),
        product=product,
        product_dies=(500.0 + 300.0 * product).astype(np.float32),
        product_prior=(0.05 + 0.05 * product).astype(np.float32),
    )


@pytest.fixture
def lots() -> LotData:
    return synthetic_lots(300, seed=7)
