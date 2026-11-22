from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from lotrl.env import HOLD, INSPECT, RELEASE, IntArray, LotBatch


@dataclass(frozen=True)
class TablePolicy:
    name: str
    table: IntArray

    def act(self, t: int, d: int, last: int = 0) -> int:
        if self.table.ndim == 3:
            return int(self.table[t, d, last])
        return int(self.table[t, d])

    def act_batch(self, batch: LotBatch, idx: IntArray) -> IntArray:
        if self.table.ndim == 3:
            result: IntArray = self.table[batch.t[idx], batch.d[idx], batch.last[idx]]
        else:
            result = self.table[batch.t[idx], batch.d[idx]]
        return result


def table_from_rule(lot_size: int, rule: Callable[[int, int], int]) -> IntArray:
    table = np.full((lot_size + 1, lot_size + 1), INSPECT, dtype=np.int64)
    for t in range(lot_size + 1):
        for d in range(t + 1):
            table[t, d] = rule(t, d)
    return table


def release_all(lot_size: int) -> TablePolicy:
    return TablePolicy("release_all", table_from_rule(lot_size, lambda t, d: RELEASE))


def hold_all(lot_size: int) -> TablePolicy:
    return TablePolicy("full_inspection", table_from_rule(lot_size, lambda t, d: HOLD))


def sample_then_decide(lot_size: int, k: int, r: int = 1, react: bool = True) -> TablePolicy:
    def rule(t: int, d: int) -> int:
        if react and d >= r:
            return HOLD
        if t >= k:
            return RELEASE
        return INSPECT

    name = f"sample(k={k},r={r})" if react else f"monitor(k={k})"
    return TablePolicy(name, table_from_rule(lot_size, rule))


@dataclass(frozen=True)
class SprtParams:
    theta0: float
    theta1: float
    alpha: float
    beta: float
    max_inspect: int

    def bounds(self) -> tuple[float, float]:
        return math.log((1 - self.beta) / self.alpha), math.log(self.beta / (1 - self.alpha))


def sprt(lot_size: int, params: SprtParams) -> TablePolicy:
    upper, lower = params.bounds()
    step_bad = math.log(params.theta1 / params.theta0)
    step_good = math.log((1 - params.theta1) / (1 - params.theta0))

    def rule(t: int, d: int) -> int:
        llr = d * step_bad + (t - d) * step_good
        if llr >= upper:
            return HOLD
        if llr <= lower:
            return RELEASE
        if t >= params.max_inspect:
            return HOLD if llr > 0 else RELEASE
        return INSPECT

    name = f"sprt(t1={params.theta1:.3g},a={params.alpha:g},b={params.beta:g},n={params.max_inspect})"
    return TablePolicy(name, table_from_rule(lot_size, rule))


@dataclass(frozen=True)
class ContextTablePolicy:
    name: str
    tables: IntArray
    edges: npt.NDArray[np.float64]

    def context(self, product_prior: npt.NDArray[np.float32]) -> IntArray:
        bins: IntArray = np.searchsorted(self.edges, product_prior, side="right").astype(np.int64)
        return bins

    def act_batch(self, batch: LotBatch, idx: IntArray) -> IntArray:
        bins = self.context(batch.lots.product_prior[batch.rows[idx]])
        result: IntArray = self.tables[bins, batch.t[idx], batch.d[idx]]
        return result
