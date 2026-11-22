from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from lotrl import dp
from lotrl.env import HOLD, INSPECT, RELEASE
from lotrl.models import LotModel, beta_binomial_model, beta_binomial_pmf, empirical_model, fit_beta_binomial
from lotrl.policies import SprtParams, TablePolicy, sample_then_decide, sprt

N = 25


def simulate_cost(policy: TablePolicy, model: LotModel, ratio: float, episodes: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(episodes):
        k = int(rng.choice(N + 1, p=model.prior))
        seq = rng.permutation(np.r_[np.ones(k, dtype=bool), np.zeros(N - k, dtype=bool)])
        t = d = 0
        while True:
            action = policy.act(t, d) if t < N else INSPECT
            if t == N:
                break
            if action == INSPECT:
                d += int(seq[t])
                t += 1
                total += 1.0
            elif action == RELEASE:
                total += ratio * float(seq[t:].sum())
                break
            else:
                total += float(N - t)
                break
    return total / episodes


def test_beta_binomial_predictive_matches_polya_urn() -> None:
    alpha, beta = 0.4, 1.7
    model = LotModel("bb", N, beta_binomial_pmf(N, alpha, beta))
    for t, d in [(0, 0), (3, 1), (10, 0), (20, 7)]:
        assert model.next_defect_prob(t, d) == pytest.approx((alpha + d) / (alpha + beta + t), rel=1e-6)


def test_beta_binomial_fit_recovers_parameters() -> None:
    rng = np.random.default_rng(0)
    theta = rng.beta(0.5, 2.0, size=20_000)
    counts = rng.binomial(N, theta)
    alpha, beta = fit_beta_binomial(counts, N)
    assert alpha == pytest.approx(0.5, rel=0.08)
    assert beta == pytest.approx(2.0, rel=0.08)


def test_posterior_is_normalized_and_consistent() -> None:
    counts = np.array([0, 0, 0, 1, 2, 25, 25, 3, 0, 4])
    model = empirical_model(counts, N)
    post = model.posterior(5, 2)
    assert post.sum() == pytest.approx(1.0)
    assert post[:2].sum() == pytest.approx(0.0)
    assert post[N - 2 :].sum() == pytest.approx(0.0)
    assert post[2] > 0.0


def test_value_iteration_value_matches_simulated_cost() -> None:
    model = beta_binomial_model(stats.betabinom.rvs(N, 0.3, 1.4, size=5_000, random_state=1), N)
    for ratio in (3.0, 12.0):
        policy, value = dp.solve(model, ratio)
        simulated = simulate_cost(policy, model, ratio, episodes=40_000, seed=2)
        assert -value[0] == pytest.approx(simulated, rel=0.03)


def test_dp_beats_or_ties_every_rule_under_its_own_model() -> None:
    model = empirical_model(stats.betabinom.rvs(N, 0.25, 1.2, size=5_000, random_state=3), N)
    ratio = 8.0
    _, value = dp.solve(model, ratio)
    best = -value[0]
    for k in range(0, 8):
        rule = sample_then_decide(N, k=k, r=1)
        assert best <= simulate_cost(rule, model, ratio, episodes=20_000, seed=k) * 1.02


def test_dp_extremes() -> None:
    clean = LotModel("clean", N, np.r_[1.0 - 1e-9, np.full(N, 1e-9 / N)])
    policy, _ = dp.solve(clean, 10.0)
    assert policy.act(0, 0) == RELEASE
    dirty = LotModel("dirty", N, np.r_[np.full(N, 1e-9 / N), 1.0 - 1e-9])
    policy, value = dp.solve(dirty, 10.0)
    assert policy.act(0, 0) in (INSPECT, HOLD)
    assert -value[0] == pytest.approx(25.0, rel=1e-6)


def test_rule_and_sprt_tables() -> None:
    rule = sample_then_decide(N, k=3, r=2)
    assert [rule.act(0, 0), rule.act(2, 1), rule.act(3, 1), rule.act(2, 2)] == [INSPECT, INSPECT, RELEASE, HOLD]
    monitor = sample_then_decide(N, k=2, react=False)
    assert [monitor.act(1, 1), monitor.act(2, 2)] == [INSPECT, RELEASE]
    test = sprt(N, SprtParams(theta0=0.03, theta1=0.6, alpha=0.05, beta=0.05, max_inspect=10))
    assert test.act(0, 0) == INSPECT
    assert test.act(2, 2) == HOLD
    assert test.act(10, 0) == RELEASE
