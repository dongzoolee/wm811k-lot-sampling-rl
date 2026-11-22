from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from lotrl.data import LotData
from lotrl.env import ALL_GROUPS, FeatureGroup, IntArray, LotBatch, LotInspectionEnv, order_for, vector_dim

DeepAlgorithm = Literal["dqn", "reinforce", "a2c"]


def mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


@dataclass(frozen=True)
class DeepConfig:
    groups: tuple[FeatureGroup, ...] = ALL_GROUPS
    hidden: int = 128
    gamma: float = 1.0
    lr: float = 5e-4
    episodes: int = 40_000
    eval_every: int = 2_000
    batch_size: int = 128
    buffer_size: int = 100_000
    warmup: int = 2_000
    target_sync: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_fraction: float = 0.5
    double: bool = True
    episodes_per_update: int = 64
    value_lr: float = 1e-3
    entropy_coef: float = 0.01
    normalize_advantage: bool = True


@dataclass
class TrainLog:
    curve: list[tuple[int, float]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)


class NetPolicy:
    def __init__(self, name: str, net: nn.Module, groups: tuple[FeatureGroup, ...]) -> None:
        self.name = name
        self.net = net
        self.groups = groups

    def act_batch(self, batch: LotBatch, idx: IntArray) -> IntArray:
        with torch.no_grad():
            scores = self.net(torch.from_numpy(batch.vector_obs()[idx]))
        result: IntArray = scores.argmax(dim=1).numpy().astype(np.int64)
        return result


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.not_done = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def put(self, obs: npt.NDArray[np.float32], action: int, reward: float, next_obs: npt.NDArray[np.float32], done: bool) -> None:
        i = self.cursor
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.not_done[i] = 0.0 if done else 1.0
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=n)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.action[idx]),
            torch.from_numpy(self.reward[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.not_done[idx]),
        )


def _epsilon(cfg: DeepConfig, episode: int) -> float:
    horizon = max(int(cfg.episodes * cfg.epsilon_decay_fraction), 1)
    return cfg.epsilon_start + min(episode / horizon, 1.0) * (cfg.epsilon_end - cfg.epsilon_start)


def train_dqn(lots: LotData, cost_ratio: float, cfg: DeepConfig, seed: int, evaluate: Callable[[NetPolicy], float] | None = None) -> tuple[NetPolicy, TrainLog]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = vector_dim(cfg.groups)
    q = mlp(dim, 3, cfg.hidden)
    q_target = mlp(dim, 3, cfg.hidden)
    q_target.load_state_dict(q.state_dict())
    optimizer = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    memory = ReplayBuffer(cfg.buffer_size, dim)
    env = LotInspectionEnv(lots, cost_ratio, obs_mode="vector", groups=cfg.groups)
    scale = 1.0 / cost_ratio
    policy = NetPolicy("DQN", q, cfg.groups)
    log = TrainLog()
    updates = 0
    env.reset(seed=seed)
    for episode in range(cfg.episodes):
        env.reset()
        obs = env.vector_obs()
        epsilon = _epsilon(cfg, episode)
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(3))
            else:
                with torch.no_grad():
                    action = int(q(torch.from_numpy(obs).unsqueeze(0)).argmax(dim=1).item())
            _, reward, done, _, _ = env.step(action)
            next_obs = env.vector_obs()
            memory.put(obs, action, float(reward) * scale, next_obs, done)
            obs = next_obs
            if memory.size >= cfg.warmup:
                s, a, r, s_next, not_done = memory.sample(cfg.batch_size, rng)
                q_sa = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    if cfg.double:
                        best = q(s_next).argmax(dim=1, keepdim=True)
                        q_next = q_target(s_next).gather(1, best).squeeze(1)
                    else:
                        q_next = q_target(s_next).max(dim=1).values
                    target = r + cfg.gamma * q_next * not_done
                loss = F.smooth_l1_loss(q_sa, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % cfg.target_sync == 0:
                    q_target.load_state_dict(q.state_dict())
                if updates % 200 == 0:
                    log.losses.append(float(loss.item()))
        if evaluate is not None and (episode + 1) % cfg.eval_every == 0:
            log.curve.append((episode + 1, evaluate(policy)))
    return policy, log


@dataclass
class Rollout:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    mask: torch.Tensor
    done: torch.Tensor
    next_obs: torch.Tensor


def collect(policy_net: nn.Module, lots: LotData, cost_ratio: float, cfg: DeepConfig, rng: np.random.Generator) -> Rollout:
    batch = LotBatch(lots, cost_ratio, groups=cfg.groups)
    rows = rng.integers(0, lots.n_lots, size=cfg.episodes_per_update).astype(np.int64)
    batch.reset(rows, order_for(lots, rows, "random", rng))
    scale = 1.0 / cost_ratio
    obs_l: list[torch.Tensor] = []
    act_l: list[torch.Tensor] = []
    rew_l: list[torch.Tensor] = []
    mask_l: list[torch.Tensor] = []
    done_l: list[torch.Tensor] = []
    next_l: list[torch.Tensor] = []
    for _ in range(lots.lot_size + 1):
        active = batch.active.copy()
        if not active.any():
            break
        obs = torch.from_numpy(batch.vector_obs())
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=policy_net(obs))
            actions = dist.sample().numpy().astype(np.int64)
        actions[~active] = -1
        reward, done = batch.step(actions)
        obs_l.append(obs)
        act_l.append(torch.from_numpy(np.maximum(actions, 0)))
        rew_l.append(torch.from_numpy((reward * scale).astype(np.float32)))
        mask_l.append(torch.from_numpy(active.astype(np.float32)))
        done_l.append(torch.from_numpy((done & active).astype(np.float32)))
        next_l.append(torch.from_numpy(batch.vector_obs()))
    return Rollout(
        obs=torch.stack(obs_l),
        actions=torch.stack(act_l),
        rewards=torch.stack(rew_l),
        mask=torch.stack(mask_l),
        done=torch.stack(done_l),
        next_obs=torch.stack(next_l),
    )


def returns_to_go(rollout: Rollout, gamma: float) -> torch.Tensor:
    returns = torch.zeros_like(rollout.rewards)
    running = torch.zeros(rollout.rewards.shape[1])
    for t in reversed(range(rollout.rewards.shape[0])):
        running = rollout.rewards[t] + gamma * running * (1.0 - rollout.done[t])
        returns[t] = running * rollout.mask[t]
    return returns


def train_policy_gradient(
    algorithm: Literal["reinforce", "a2c"],
    lots: LotData,
    cost_ratio: float,
    cfg: DeepConfig,
    seed: int,
    evaluate: Callable[[NetPolicy], float] | None = None,
) -> tuple[NetPolicy, TrainLog]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = vector_dim(cfg.groups)
    actor = mlp(dim, 3, cfg.hidden)
    critic = mlp(dim, 1, cfg.hidden)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)
    policy = NetPolicy("REINFORCE" if algorithm == "reinforce" else "A2C", actor, cfg.groups)
    log = TrainLog()
    n_updates = max(cfg.episodes // cfg.episodes_per_update, 1)
    eval_stride = max(cfg.eval_every // cfg.episodes_per_update, 1)
    for update in range(n_updates):
        ro = collect(actor, lots, cost_ratio, cfg, rng)
        mask = ro.mask
        count = mask.sum()
        values = critic(ro.obs).squeeze(-1)
        if algorithm == "reinforce":
            target = returns_to_go(ro, cfg.gamma)
        else:
            with torch.no_grad():
                next_values = critic(ro.next_obs).squeeze(-1)
            target = ro.rewards + cfg.gamma * next_values * (1.0 - ro.done)
        advantage = (target - values).detach()
        if cfg.normalize_advantage:
            mean = (advantage * mask).sum() / count
            std = torch.sqrt((((advantage - mean) * mask) ** 2).sum() / count + 1e-8)
            advantage = (advantage - mean) / std
        dist = torch.distributions.Categorical(logits=actor(ro.obs))
        log_prob = dist.log_prob(ro.actions)
        entropy = dist.entropy()
        actor_loss = -((log_prob * advantage + cfg.entropy_coef * entropy) * mask).sum() / count
        critic_loss = (((target.detach() - values) ** 2) * mask).sum() / count
        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()
        critic_opt.zero_grad()
        critic_loss.backward()
        critic_opt.step()
        if update % 20 == 0:
            log.losses.append(float(critic_loss.item()))
        if evaluate is not None and (update + 1) % eval_stride == 0:
            log.curve.append(((update + 1) * cfg.episodes_per_update, evaluate(policy)))
    return policy, log


def train_deep(
    algorithm: DeepAlgorithm,
    lots: LotData,
    cost_ratio: float,
    cfg: DeepConfig,
    seed: int,
    evaluate: Callable[[NetPolicy], float] | None = None,
) -> tuple[NetPolicy, TrainLog]:
    if algorithm == "dqn":
        return train_dqn(lots, cost_ratio, cfg, seed, evaluate)
    return train_policy_gradient(algorithm, lots, cost_ratio, cfg, seed, evaluate)


def save_policy(policy: NetPolicy, path: Path, meta: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.net.state_dict(), "groups": list(policy.groups), "name": policy.name, "meta": meta}, path)


def load_policy(path: Path, hidden: int = 128) -> NetPolicy:
    blob = torch.load(path, weights_only=False)
    groups: tuple[FeatureGroup, ...] = tuple(blob["groups"])
    net = mlp(vector_dim(groups), 3, hidden)
    net.load_state_dict(blob["state_dict"])
    return NetPolicy(str(blob["name"]), net, groups)
