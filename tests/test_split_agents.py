from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lotrl import dp
from lotrl.data import LotData
from lotrl.deep import DeepAlgorithm, DeepConfig, load_policy, save_policy, train_deep
from lotrl.env import LotInspectionEnv
from lotrl.evaluate import evaluate
from lotrl.models import empirical_model
from lotrl.tabular import Algorithm, TabularAgent, TabularConfig
from wm811k import split_lots


def test_lot_split_is_disjoint_complete_and_seeded() -> None:
    lots = np.arange(1000) * 3
    a = split_lots(lots, seed=4)
    b = split_lots(lots, seed=4)
    c = split_lots(lots, seed=5)
    parts = [a.train, a.val, a.test]
    assert sum(p.size for p in parts) == lots.size
    assert np.unique(np.concatenate(parts)).size == lots.size
    assert not np.intersect1d(a.train, a.test).size and not np.intersect1d(a.val, a.test).size
    assert a.train.size == 600 and a.val.size == 200
    np.testing.assert_array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)


def test_lot_split_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        split_lots(np.array([1, 2, 2]))


@pytest.mark.parametrize(("algorithm", "episodes"), [("mc", 30_000), ("sarsa", 30_000), ("double_q", 100_000), ("qlearning", 100_000)])
def test_tabular_agents_approach_dp(lots: LotData, algorithm: Algorithm, episodes: int) -> None:
    ratio = 6.0
    dp_policy, _ = dp.solve(empirical_model(lots.defect_counts, 25), ratio)
    dp_cost = evaluate(dp_policy, lots, ratio, n_orders=8).cost_per_lot
    agent = TabularAgent(algorithm, 25, False, TabularConfig(episodes=episodes, alpha=0.05), seed=0)
    agent.train(LotInspectionEnv(lots, ratio))
    learned = evaluate(agent.policy(), lots, ratio, n_orders=8).cost_per_lot
    release = 6.0 * lots.defect.sum() / lots.n_lots
    assert learned < min(25.0, release)
    assert learned <= dp_cost * 1.15


@pytest.mark.parametrize("algorithm", ["dqn", "reinforce", "a2c"])
def test_deep_agents_train_and_roundtrip(lots: LotData, algorithm: DeepAlgorithm, tmp_path: Path) -> None:
    ratio = 6.0
    cfg = DeepConfig(episodes=1_500, warmup=200, eval_every=500, episodes_per_update=32)
    policy, log = train_deep(algorithm, lots, ratio, cfg, seed=0, evaluate=lambda p: evaluate(p, lots, ratio, n_orders=1).cost_per_lot)
    assert len(log.curve) >= 1
    path = tmp_path / "model.pt"
    save_policy(policy, path, {"ratio": ratio})
    restored = load_policy(path)
    a = evaluate(policy, lots, ratio, n_orders=2, seed=3)
    b = evaluate(restored, lots, ratio, n_orders=2, seed=3)
    assert a.cost_per_lot == pytest.approx(b.cost_per_lot)
