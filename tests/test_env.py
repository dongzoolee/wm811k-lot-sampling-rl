from __future__ import annotations

import numpy as np
import pytest

from lotrl.data import LotData
from lotrl.env import HOLD, INSPECT, RELEASE, LotInspectionEnv, order_for, vector_dim
from lotrl.evaluate import evaluate, run_batch, summarize
from lotrl.policies import hold_all, release_all, sample_then_decide


def test_release_at_start_escapes_every_defect(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=7.0)
    for row in range(20):
        env.reset(seed=row, options={"lot": row})
        _, reward, done, truncated, info = env.step(RELEASE)
        k = int(lots.defect[row].sum())
        assert done and not truncated
        assert reward == pytest.approx(-7.0 * k)
        assert info["escaped"] == k and info["inspected"] == 0


def test_hold_charges_remaining_wafers_and_catches_all(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=7.0)
    env.reset(seed=0, options={"lot": 3})
    for _ in range(4):
        _, reward, done, _, _ = env.step(INSPECT)
        assert reward == -1.0 and not done
    _, reward, done, _, info = env.step(HOLD)
    assert done and reward == pytest.approx(-21.0)
    assert info["escaped"] == 0 and info["inspected"] == 25


def test_inspecting_every_wafer_ends_without_escape(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=3.0)
    env.reset(seed=1, options={"lot": 5})
    total = 0.0
    done = False
    steps = 0
    while not done:
        _, reward, done, _, info = env.step(INSPECT)
        total += float(reward)
        steps += 1
    assert steps == 25 and total == -25.0
    assert info["escaped"] == 0 and env.d == int(lots.defect[5].sum())


def test_step_after_termination_raises(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=3.0)
    env.reset(seed=0)
    env.step(RELEASE)
    with pytest.raises(RuntimeError):
        env.step(INSPECT)


def test_release_after_partial_inspection_escapes_only_uninspected(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=5.0, order="index")
    row = int(np.flatnonzero(lots.defect.sum(axis=1) >= 5)[0])
    env.reset(seed=0, options={"lot": row})
    for _ in range(10):
        env.step(INSPECT)
    found = int(lots.defect[row, :10].sum())
    assert env.d == found
    _, reward, _, _, info = env.step(RELEASE)
    assert info["escaped"] == int(lots.defect[row, 10:].sum())
    assert reward == pytest.approx(-5.0 * info["escaped"])


def reference_step(seq: np.ndarray, t: int, d: int, action: int, ratio: float) -> tuple[float, bool, int, int]:
    n = seq.shape[0]
    if action == INSPECT:
        d += int(seq[t])
        t += 1
        return -1.0, t == n, t, d
    if action == RELEASE:
        return -ratio * float(seq[t:].sum()), True, t, d
    return -float(n - t), True, t, d


def test_env_matches_scalar_reference(lots: LotData) -> None:
    rng = np.random.default_rng(0)
    env = LotInspectionEnv(lots, cost_ratio=4.0, obs_mode="vector", groups=("count", "pattern", "failrate"))
    for episode in range(200):
        env.reset(seed=episode)
        seq = env.batch.defect[0].copy()
        pattern = env.batch.pattern[0].copy()
        fail = env.batch.fail[0].copy()
        ring = env.batch.ring[0].copy()
        row = int(env.batch.rows[0])
        assert sorted(seq.tolist()) == sorted(lots.defect[row].tolist())
        t, d, done = 0, 0, False
        while not done:
            action = int(rng.choice([INSPECT, INSPECT, INSPECT, INSPECT, RELEASE, HOLD]))
            obs, reward, done, _, _ = env.step(action)
            assert isinstance(obs, np.ndarray)
            ref_reward, ref_done, t, d = reference_step(seq, t, d, action, 4.0)
            assert float(reward) == pytest.approx(ref_reward)
            assert done == ref_done
            assert (env.t, env.d) == (t, d)
            seen = max(t, 1)
            expected_pattern = np.zeros(8, dtype=np.float32)
            for k in pattern[:t]:
                if k > 0:
                    expected_pattern[k - 1] = 1.0
            np.testing.assert_allclose(obs[:4], [t / 25, d / 25, d / seen, float(t == 0)], rtol=1e-6)
            np.testing.assert_allclose(obs[7:15], expected_pattern)
            np.testing.assert_allclose(obs[15], fail[:t].sum() / seen, rtol=1e-5)
            np.testing.assert_allclose(obs[16], fail[:t].max() if t else 0.0, rtol=1e-6)
            np.testing.assert_allclose(obs[17:21], ring[:t].sum(axis=0) / seen, rtol=1e-5, atol=1e-7)


def test_vector_obs_has_declared_dimension(lots: LotData) -> None:
    env = LotInspectionEnv(lots, cost_ratio=4.0, obs_mode="vector", groups=("count", "product"))
    obs, _ = env.reset(seed=0)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (vector_dim(("count", "product")),)
    assert env.observation_space.contains(obs)


def test_batch_costs_add_up(lots: LotData) -> None:
    rng = np.random.default_rng(1)
    rows = np.repeat(np.arange(lots.n_lots), 2)
    out = run_batch(sample_then_decide(25, k=4, r=2), lots, 6.0, rows, order_for(lots, rows, "random", rng))
    np.testing.assert_allclose(out.cost, out.inspected * 1.0 + out.escaped * 6.0)
    assert np.all(out.escaped <= out.defects)


def test_trivial_policies_bound_metrics(lots: LotData) -> None:
    full = evaluate(hold_all(25), lots, 9.0)
    none = evaluate(release_all(25), lots, 9.0)
    assert full.cost_per_lot == pytest.approx(25.0)
    assert full.escape_rate == 0.0 and full.inspection_rate == 1.0
    assert none.inspection_rate == 0.0 and none.escape_rate == 1.0
    assert none.cost_per_lot == pytest.approx(9.0 * lots.defect.sum() / lots.n_lots)


def test_fixed_slot_order_inspects_requested_wafers_first(lots: LotData) -> None:
    rows = np.arange(10)
    orders = order_for(lots, rows, (1, 13, 25), np.random.default_rng(0))
    assert orders[0, :3].tolist() == [0, 12, 24]
    assert sorted(orders[0].tolist()) == list(range(25))
    out = summarize(run_batch(sample_then_decide(25, k=3, r=1), lots, 2.0, rows, orders))
    assert out.episodes == 10
