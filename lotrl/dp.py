from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from lotrl.data import LotData
from lotrl.env import HOLD, INSPECT, RELEASE
from lotrl.models import LotModel, empirical_model
from lotrl.policies import ContextTablePolicy, TablePolicy

Transition = tuple[float, int, float, bool]


@dataclass(frozen=True)
class TabularMDP:
    lot_size: int
    P: list[list[list[Transition]]]

    @property
    def n_states(self) -> int:
        return len(self.P)

    @property
    def n_actions(self) -> int:
        return len(self.P[0])

    def state(self, t: int, d: int) -> int:
        return t * (self.lot_size + 1) + d


def build_mdp(model: LotModel, cost_ratio: float, c_insp: float = 1.0) -> TabularMDP:
    n = model.lot_size
    c_escape = cost_ratio * c_insp
    n_states = (n + 1) * (n + 1)
    P: list[list[list[Transition]]] = [[[(1.0, s, 0.0, True)] for _ in range(3)] for s in range(n_states)]
    for t in range(n):
        for d in range(t + 1):
            s = t * (n + 1) + d
            p_defect = model.next_defect_prob(t, d)
            last_step = t + 1 == n
            inspect: list[Transition] = [
                (p_defect, (t + 1) * (n + 1) + d + 1, -c_insp, last_step),
                (1.0 - p_defect, (t + 1) * (n + 1) + d, -c_insp, last_step),
            ]
            release: list[Transition] = [(1.0, s, -c_escape * model.expected_remaining(t, d), True)]
            hold: list[Transition] = [(1.0, s, -c_insp * (n - t), True)]
            actions: list[list[Transition]] = [[], [], []]
            actions[INSPECT] = inspect
            actions[RELEASE] = release
            actions[HOLD] = hold
            P[s] = actions
    return TabularMDP(lot_size=n, P=P)


def q_values(mdp: TabularMDP, value: npt.NDArray[np.float64], s: int, gamma: float) -> npt.NDArray[np.float64]:
    return np.array([sum(prob * (r + gamma * value[s_] * (not done)) for prob, s_, r, done in mdp.P[s][a]) for a in range(mdp.n_actions)])


def value_iteration(mdp: TabularMDP, gamma: float = 1.0, threshold: float = 1e-10, max_iterations: int = 10_000) -> tuple[npt.NDArray[np.float64], int]:
    value = np.zeros(mdp.n_states)
    for iteration in range(1, max_iterations + 1):
        previous = value.copy()
        for s in range(mdp.n_states):
            value[s] = q_values(mdp, previous, s, gamma).max()
        if np.abs(previous - value).sum() <= threshold:
            return value, iteration
    return value, max_iterations


def extract_policy(mdp: TabularMDP, value: npt.NDArray[np.float64], gamma: float = 1.0, name: str = "dp") -> TablePolicy:
    n = mdp.lot_size
    table = np.full((n + 1, n + 1), INSPECT, dtype=np.int64)
    for t in range(n):
        for d in range(t + 1):
            table[t, d] = int(np.argmax(q_values(mdp, value, mdp.state(t, d), gamma)))
    return TablePolicy(name, table)


def solve(model: LotModel, cost_ratio: float, gamma: float = 1.0, name: str | None = None) -> tuple[TablePolicy, npt.NDArray[np.float64]]:
    mdp = build_mdp(model, cost_ratio)
    value, _ = value_iteration(mdp, gamma)
    return extract_policy(mdp, value, gamma, name if name is not None else f"dp[{model.name}]"), value


def solve_by_product_risk(train: LotData, cost_ratio: float, n_bins: int = 4, gamma: float = 1.0) -> ContextTablePolicy:
    prior = train.product_prior.astype(np.float64)
    edges = np.unique(np.quantile(prior, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bins = np.searchsorted(edges, prior, side="right")
    tables = np.stack([solve(empirical_model(train.defect_counts[bins == b], train.lot_size), cost_ratio, gamma)[0].table for b in range(edges.shape[0] + 1)])
    return ContextTablePolicy(f"dp[product-risk x{edges.shape[0] + 1}]", tables, edges)
