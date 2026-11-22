from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, SupportsFloat

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from lotrl.data import N_PATTERNS, N_RINGS, LotData

INSPECT, RELEASE, HOLD = 0, 1, 2
ACTION_NAMES: tuple[str, str, str] = ("INSPECT", "RELEASE", "HOLD")
LAST_NONE, LAST_GOOD, LAST_DEFECT = 0, 1, 2

FeatureGroup = Literal["count", "pattern", "failrate", "product"]
ALL_GROUPS: tuple[FeatureGroup, ...] = ("count", "pattern", "failrate", "product")
GROUP_DIMS: dict[FeatureGroup, int] = {"count": 7, "pattern": N_PATTERNS, "failrate": 2 + N_RINGS, "product": 2}
ObsMode = Literal["tabular", "vector"]
Order = Literal["random", "index"] | tuple[int, ...]

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]


def vector_dim(groups: tuple[FeatureGroup, ...]) -> int:
    return sum(GROUP_DIMS[g] for g in groups)


def n_tabular_states(lot_size: int, use_last: bool) -> int:
    return (lot_size + 1) * (lot_size + 1) * (3 if use_last else 1)


def tabular_index(t: IntArray | int, d: IntArray | int, last: IntArray | int, lot_size: int, use_last: bool) -> IntArray:
    base = np.asarray(t, dtype=np.int64) * (lot_size + 1) + np.asarray(d, dtype=np.int64)
    if use_last:
        return base * 3 + np.asarray(last, dtype=np.int64)
    return base


def encode_features(
    groups: tuple[FeatureGroup, ...],
    lot_size: int,
    t: IntArray,
    d: IntArray,
    last: IntArray,
    pattern_seen: FloatArray,
    fail_sum: FloatArray,
    fail_max: FloatArray,
    ring_sum: FloatArray,
    product_prior: FloatArray,
    product_dies: FloatArray,
) -> FloatArray:
    t_f = t.astype(np.float32)
    seen = np.maximum(t_f, 1.0)
    parts: list[FloatArray] = []
    for group in groups:
        if group == "count":
            last_onehot = np.eye(3, dtype=np.float32)[last]
            parts.append(np.column_stack([t_f / lot_size, d / lot_size, d / seen, (t == 0).astype(np.float32)]).astype(np.float32))
            parts.append(last_onehot)
        elif group == "pattern":
            parts.append(pattern_seen.astype(np.float32))
        elif group == "failrate":
            parts.append(np.column_stack([fail_sum / seen, fail_max]).astype(np.float32))
            parts.append((ring_sum / seen[:, None]).astype(np.float32))
        elif group == "product":
            parts.append(np.column_stack([product_prior, (np.log(product_dies) - 6.5) / 1.5]).astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def order_for(lots: LotData, rows: IntArray, order: Order, rng: np.random.Generator) -> IntArray:
    n = lots.lot_size
    if order == "random":
        return rng.permuted(np.tile(np.arange(n), (rows.shape[0], 1)), axis=1)
    if order == "index":
        return np.tile(np.arange(n), (rows.shape[0], 1))
    slots = [s - 1 for s in order]
    rest = [p for p in range(n) if p not in slots]
    return np.tile(np.asarray(slots + rest, dtype=np.int64), (rows.shape[0], 1))


@dataclass(frozen=True)
class Outcomes:
    inspected: IntArray
    defects: IntArray
    escaped: IntArray
    cost: npt.NDArray[np.float64]
    final_action: IntArray
    lot_size: int


class LotBatch:
    def __init__(self, lots: LotData, cost_ratio: float, c_insp: float = 1.0, groups: tuple[FeatureGroup, ...] = ALL_GROUPS) -> None:
        self.lots = lots
        self.n = lots.lot_size
        self.c_insp = c_insp
        self.c_escape = cost_ratio * c_insp
        self.groups = groups

    def reset(self, rows: IntArray, orders: IntArray) -> None:
        m = rows.shape[0]
        self.rows = rows
        self.defect = np.take_along_axis(self.lots.defect[rows], orders, axis=1)
        self.pattern = np.take_along_axis(self.lots.pattern[rows], orders, axis=1)
        self.fail = np.take_along_axis(self.lots.fail_rate[rows], orders, axis=1)
        self.ring = np.take_along_axis(self.lots.ring_rate[rows], orders[:, :, None], axis=1)
        self.total_defects = self.defect.sum(axis=1).astype(np.int64)
        self.t = np.zeros(m, dtype=np.int64)
        self.d = np.zeros(m, dtype=np.int64)
        self.last = np.zeros(m, dtype=np.int64)
        self.pattern_seen = np.zeros((m, N_PATTERNS), dtype=np.float32)
        self.fail_sum = np.zeros(m, dtype=np.float32)
        self.fail_max = np.zeros(m, dtype=np.float32)
        self.ring_sum = np.zeros((m, N_RINGS), dtype=np.float32)
        self.active = np.ones(m, dtype=bool)
        self.inspected = np.zeros(m, dtype=np.int64)
        self.escaped = np.zeros(m, dtype=np.int64)
        self.cost = np.zeros(m, dtype=np.float64)
        self.final_action = np.full(m, -1, dtype=np.int64)

    def tabular_obs(self, use_last: bool = False) -> IntArray:
        return tabular_index(self.t, self.d, self.last, self.n, use_last)

    def vector_obs(self) -> FloatArray:
        return encode_features(
            self.groups,
            self.n,
            self.t,
            self.d,
            self.last,
            self.pattern_seen,
            self.fail_sum,
            self.fail_max,
            self.ring_sum,
            self.lots.product_prior[self.rows],
            self.lots.product_dies[self.rows],
        )

    def step(self, actions: IntArray) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        reward = np.zeros(self.t.shape[0], dtype=np.float64)
        done = ~self.active.copy()
        act = np.where(self.active, actions, -1)
        inspect = act == INSPECT
        if inspect.any():
            idx = np.flatnonzero(inspect)
            pos = self.t[idx]
            is_defect = self.defect[idx, pos]
            pat = self.pattern[idx, pos]
            self.d[idx] += is_defect
            self.last[idx] = np.where(is_defect, LAST_DEFECT, LAST_GOOD)
            has_pattern = pat > 0
            self.pattern_seen[idx[has_pattern], pat[has_pattern] - 1] = 1.0
            wafer_fail = self.fail[idx, pos]
            self.fail_sum[idx] += wafer_fail
            self.fail_max[idx] = np.maximum(self.fail_max[idx], wafer_fail)
            self.ring_sum[idx] += self.ring[idx, pos]
            self.t[idx] += 1
            reward[idx] = -self.c_insp
            finished = idx[self.t[idx] == self.n]
            self.inspected[finished] = self.n
            self.final_action[finished] = INSPECT
            self.active[finished] = False
            done[finished] = True
        release = act == RELEASE
        if release.any():
            idx = np.flatnonzero(release)
            missed = self.total_defects[idx] - self.d[idx]
            reward[idx] = -self.c_escape * missed
            self.escaped[idx] = missed
            self.inspected[idx] = self.t[idx]
            self.final_action[idx] = RELEASE
            self.active[idx] = False
            done[idx] = True
        hold = act == HOLD
        if hold.any():
            idx = np.flatnonzero(hold)
            reward[idx] = -self.c_insp * (self.n - self.t[idx])
            self.inspected[idx] = self.n
            self.final_action[idx] = HOLD
            self.active[idx] = False
            done[idx] = True
        self.cost -= reward
        return reward, done

    def outcomes(self) -> Outcomes:
        return Outcomes(
            inspected=self.inspected.copy(),
            defects=self.total_defects.copy(),
            escaped=self.escaped.copy(),
            cost=self.cost.copy(),
            final_action=self.final_action.copy(),
            lot_size=self.n,
        )


class LotInspectionEnv(gym.Env[np.int64 | FloatArray, np.int64]):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        lots: LotData,
        cost_ratio: float,
        c_insp: float = 1.0,
        order: Order = "random",
        obs_mode: ObsMode = "tabular",
        use_last: bool = False,
        groups: tuple[FeatureGroup, ...] = ALL_GROUPS,
        render_mode: str | None = None,
    ) -> None:
        self.lots = lots
        self.n = lots.lot_size
        self.order = order
        self.obs_mode = obs_mode
        self.use_last = use_last
        self.render_mode = render_mode
        self.batch = LotBatch(lots, cost_ratio, c_insp, groups)
        self.action_space = spaces.Discrete(3)
        if obs_mode == "tabular":
            self.observation_space = spaces.Discrete(n_tabular_states(self.n, use_last))
        else:
            dim = vector_dim(groups)
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32)

    @property
    def t(self) -> int:
        return int(self.batch.t[0])

    @property
    def d(self) -> int:
        return int(self.batch.d[0])

    @property
    def last(self) -> int:
        return int(self.batch.last[0])

    def tabular_obs(self) -> int:
        return int(self.batch.tabular_obs(self.use_last)[0])

    def vector_obs(self) -> FloatArray:
        obs: FloatArray = self.batch.vector_obs()[0]
        return obs

    def _obs(self) -> np.int64 | FloatArray:
        return np.int64(self.tabular_obs()) if self.obs_mode == "tabular" else self.vector_obs()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.int64 | FloatArray, dict[str, Any]]:
        super().reset(seed=seed)
        if options is not None and "lot" in options:
            row = int(options["lot"])
        else:
            row = int(self.np_random.integers(self.lots.n_lots))
        rows = np.array([row], dtype=np.int64)
        self.batch.reset(rows, order_for(self.lots, rows, self.order, self.np_random))
        return self._obs(), {"lot": row}

    def step(self, action: int | np.int64) -> tuple[np.int64 | FloatArray, SupportsFloat, bool, bool, dict[str, Any]]:
        if not self.batch.active[0]:
            raise RuntimeError("step() called on a finished episode; call reset()")
        reward, done = self.batch.step(np.array([int(action)], dtype=np.int64))
        info: dict[str, Any] = {"t": self.t, "d": self.d}
        if done[0]:
            info["inspected"] = int(self.batch.inspected[0])
            info["escaped"] = int(self.batch.escaped[0])
            info["defects"] = int(self.batch.total_defects[0])
        return self._obs(), float(reward[0]), bool(done[0]), False, info

    def render(self) -> str:
        seen = "".join("X" if x else "o" for x in self.batch.defect[0, : self.t])
        return f"inspected {self.t}/{self.n} [{seen}] defects found {self.d}"
