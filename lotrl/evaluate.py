from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy import stats

from lotrl.data import LotData
from lotrl.env import ALL_GROUPS, FeatureGroup, IntArray, LotBatch, Order, Outcomes, order_for


class BatchPolicy(Protocol):
    @property
    def name(self) -> str: ...

    def act_batch(self, batch: LotBatch, idx: IntArray) -> IntArray: ...


@dataclass(frozen=True)
class Metrics:
    cost_per_lot: float
    inspection_rate: float
    mean_inspected: float
    escape_rate: float
    lot_escape_rate: float
    full_inspection_rate: float
    episodes: int

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def summarize(out: Outcomes) -> Metrics:
    defect_lots = out.defects > 0
    return Metrics(
        cost_per_lot=float(out.cost.mean()),
        inspection_rate=float(out.inspected.sum() / (out.inspected.shape[0] * out.lot_size)),
        mean_inspected=float(out.inspected.mean()),
        escape_rate=float(out.escaped.sum() / max(int(out.defects.sum()), 1)),
        lot_escape_rate=float((out.escaped[defect_lots] > 0).mean()) if defect_lots.any() else 0.0,
        full_inspection_rate=float((out.inspected == out.lot_size).mean()),
        episodes=int(out.inspected.shape[0]),
    )


def evaluation_episodes(lots: LotData, n_orders: int, seed: int, order: Order = "random") -> tuple[IntArray, IntArray]:
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(lots.n_lots, dtype=np.int64), n_orders)
    return rows, order_for(lots, rows, order, rng)


def run_batch(
    policy: BatchPolicy,
    lots: LotData,
    cost_ratio: float,
    rows: IntArray,
    orders: IntArray,
    groups: tuple[FeatureGroup, ...] = ALL_GROUPS,
) -> Outcomes:
    batch = LotBatch(lots, cost_ratio, groups=groups)
    batch.reset(rows, orders)
    for _ in range(lots.lot_size + 1):
        idx = np.flatnonzero(batch.active)
        if idx.size == 0:
            break
        actions = np.full(rows.shape[0], -1, dtype=np.int64)
        actions[idx] = policy.act_batch(batch, idx)
        batch.step(actions)
    if batch.active.any():
        raise RuntimeError(f"{policy.name} did not finish every episode")
    return batch.outcomes()


def evaluate(
    policy: BatchPolicy,
    lots: LotData,
    cost_ratio: float,
    n_orders: int = 4,
    seed: int = 0,
    order: Order = "random",
    groups: tuple[FeatureGroup, ...] = ALL_GROUPS,
) -> Metrics:
    rows, orders = evaluation_episodes(lots, n_orders, seed, order)
    return summarize(run_batch(policy, lots, cost_ratio, rows, orders, groups))


def mean_ci(values: npt.ArrayLike, confidence: float = 0.95) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(x.mean()), 0.0
    half = stats.t.ppf(0.5 + confidence / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(half)
