from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from lotrl.env import LotInspectionEnv, n_tabular_states
from lotrl.policies import TablePolicy

Algorithm = Literal["mc", "sarsa", "qlearning", "double_q"]


@dataclass(frozen=True)
class TabularConfig:
    episodes: int = 100_000
    alpha: float = 0.1
    gamma: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.8
    sample_average: bool = False
    eval_every: int = 5_000


def epsilon_at(cfg: TabularConfig, episode: int) -> float:
    horizon = max(int(cfg.episodes * cfg.epsilon_decay_fraction), 1)
    frac = min(episode / horizon, 1.0)
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


class TabularAgent:
    def __init__(self, algorithm: Algorithm, lot_size: int, use_last: bool, cfg: TabularConfig, seed: int) -> None:
        self.algorithm = algorithm
        self.lot_size = lot_size
        self.use_last = use_last
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_tabular_states(lot_size, use_last), 3), dtype=np.float64)
        self.q2 = np.zeros_like(self.q)
        self.visits = np.zeros_like(self.q)

    @property
    def name(self) -> str:
        return {"mc": "MC control", "sarsa": "SARSA", "qlearning": "Q-learning", "double_q": "Double Q-learning"}[self.algorithm]

    def estimate(self) -> npt.NDArray[np.float64]:
        if self.algorithm == "double_q":
            result: npt.NDArray[np.float64] = (self.q + self.q2) / 2.0
            return result
        return self.q

    def greedy(self, s: int) -> int:
        row = self.q[s] + self.q2[s] if self.algorithm == "double_q" else self.q[s]
        best = np.flatnonzero(row == row.max())
        return int(best[0]) if best.size == 1 else int(self.rng.choice(best))

    def select(self, s: int, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(3))
        return self.greedy(s)

    def update(self, s: int, a: int, target: float, table: npt.NDArray[np.float64] | None = None) -> None:
        q = self.q if table is None else table
        self.visits[s, a] += 1
        step = 1.0 / self.visits[s, a] if self.cfg.sample_average else self.cfg.alpha
        q[s, a] += step * (target - q[s, a])

    def update_double(self, s: int, a: int, reward: float, s_next: int, done: bool) -> None:
        first = self.rng.random() < 0.5
        learn, judge = (self.q, self.q2) if first else (self.q2, self.q)
        bootstrap = 0.0 if done else float(judge[s_next, int(np.argmax(learn[s_next]))])
        self.update(s, a, reward + self.cfg.gamma * bootstrap, learn)

    def episode_td(self, env: LotInspectionEnv, epsilon: float) -> float:
        s, _ = env.reset()
        a = self.select(int(s), epsilon)
        total = 0.0
        done = False
        while not done:
            s_next, r, done, _, _ = env.step(a)
            reward = float(r)
            total += reward
            if self.algorithm == "double_q":
                self.update_double(int(s), a, reward, int(s_next), done)
                if done:
                    break
                s, a = s_next, self.select(int(s_next), epsilon)
                continue
            if done:
                self.update(int(s), a, reward)
                break
            a_next = self.select(int(s_next), epsilon)
            if self.algorithm == "qlearning":
                bootstrap = float(self.q[int(s_next)].max())
            else:
                bootstrap = float(self.q[int(s_next), a_next])
            self.update(int(s), a, reward + self.cfg.gamma * bootstrap)
            s, a = s_next, a_next
        return total

    def episode_mc(self, env: LotInspectionEnv, epsilon: float) -> float:
        s, _ = env.reset()
        trajectory: list[tuple[int, int, float]] = []
        done = False
        while not done:
            a = self.select(int(s), epsilon)
            s_next, r, done, _, _ = env.step(a)
            trajectory.append((int(s), a, float(r)))
            s = s_next
        g = 0.0
        for state, action, reward in reversed(trajectory):
            g = reward + self.cfg.gamma * g
            self.update(state, action, g)
        return float(sum(r for _, _, r in trajectory))

    def train(self, env: LotInspectionEnv, evaluate: Callable[[TablePolicy], float] | None = None) -> tuple[npt.NDArray[np.float64], list[tuple[int, float]]]:
        env.reset(seed=int(self.rng.integers(2**31)))
        returns = np.zeros(self.cfg.episodes, dtype=np.float64)
        curve: list[tuple[int, float]] = []
        run = self.episode_mc if self.algorithm == "mc" else self.episode_td
        for episode in range(self.cfg.episodes):
            returns[episode] = run(env, epsilon_at(self.cfg, episode))
            if evaluate is not None and (episode + 1) % self.cfg.eval_every == 0:
                curve.append((episode + 1, evaluate(self.policy())))
        return returns, curve

    def policy(self) -> TablePolicy:
        n = self.lot_size
        t, d = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        if self.use_last:
            base = (t * (n + 1) + d)[:, :, None] * 3 + np.arange(3)[None, None, :]
        else:
            base = t * (n + 1) + d
        table = np.argmax(self.estimate()[base], axis=-1).astype(np.int64)
        return TablePolicy(self.name, table)
