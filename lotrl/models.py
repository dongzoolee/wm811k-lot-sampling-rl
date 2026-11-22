from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize, special, stats


@dataclass(frozen=True)
class LotModel:
    name: str
    lot_size: int
    prior: npt.NDArray[np.float64]

    def posterior(self, t: int, d: int) -> npt.NDArray[np.float64]:
        k = np.arange(self.lot_size + 1)
        weight: npt.NDArray[np.float64] = np.asarray(self.prior * stats.hypergeom.pmf(d, self.lot_size, k, t), dtype=np.float64)
        total = weight.sum()
        if total <= 0.0:
            raise ValueError(f"state (t={t}, d={d}) has zero probability under {self.name}")
        result: npt.NDArray[np.float64] = weight / total
        return result

    def expected_remaining(self, t: int, d: int) -> float:
        k = np.arange(self.lot_size + 1)
        return float(np.dot(self.posterior(t, d), np.maximum(k - d, 0)))

    def next_defect_prob(self, t: int, d: int) -> float:
        if t >= self.lot_size:
            return 0.0
        return self.expected_remaining(t, d) / (self.lot_size - t)

    def reachable(self, t: int, d: int) -> bool:
        k = np.arange(self.lot_size + 1)
        return bool(np.dot(self.prior, stats.hypergeom.pmf(d, self.lot_size, k, t)) > 0.0)


def beta_binomial_pmf(n: int, alpha: float, beta: float) -> npt.NDArray[np.float64]:
    k = np.arange(n + 1)
    log_pmf = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
    log_pmf += special.betaln(k + alpha, n - k + beta) - special.betaln(alpha, beta)
    pmf: npt.NDArray[np.float64] = np.exp(np.asarray(log_pmf, dtype=np.float64))
    return pmf


def fit_beta_binomial(counts: npt.NDArray[np.integer], n: int) -> tuple[float, float]:
    hist = np.bincount(np.asarray(counts, dtype=np.int64), minlength=n + 1).astype(np.float64)

    def negative_log_likelihood(params: npt.NDArray[np.float64]) -> float:
        alpha, beta = np.exp(params)
        return float(-np.dot(hist, np.log(beta_binomial_pmf(n, alpha, beta) + 1e-300)))

    mean = float(np.dot(hist, np.arange(n + 1)) / hist.sum() / n)
    start = np.log(np.array([max(mean, 1e-3), max(1.0 - mean, 1e-3)]))
    result = optimize.minimize(negative_log_likelihood, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    alpha, beta = np.exp(result.x)
    return float(alpha), float(beta)


def fit_binomial_mixture(counts: npt.NDArray[np.integer], n: int, iterations: int = 500) -> tuple[float, float, float]:
    k = np.asarray(counts, dtype=np.float64)
    weight, low, high = 0.5, 0.02, 0.5
    for _ in range(iterations):
        like_low = (1.0 - weight) * stats.binom.pmf(k, n, low)
        like_high = weight * stats.binom.pmf(k, n, high)
        resp = like_high / np.maximum(like_low + like_high, 1e-300)
        weight = float(resp.mean())
        high = float(np.dot(resp, k) / max(resp.sum() * n, 1e-12))
        low = float(np.dot(1.0 - resp, k) / max((1.0 - resp).sum() * n, 1e-12))
    return min(max(low, 1e-4), 1 - 1e-4), min(max(high, 1e-4), 1 - 1e-4), weight


def beta_binomial_model(counts: npt.NDArray[np.integer], n: int) -> LotModel:
    alpha, beta = fit_beta_binomial(counts, n)
    return LotModel(name=f"BetaBinomial(a={alpha:.3f}, b={beta:.3f})", lot_size=n, prior=beta_binomial_pmf(n, alpha, beta))


def empirical_model(counts: npt.NDArray[np.integer], n: int, pseudo_count: float = 0.5) -> LotModel:
    hist = np.bincount(np.asarray(counts, dtype=np.int64), minlength=n + 1).astype(np.float64) + pseudo_count
    return LotModel(name="Empirical", lot_size=n, prior=hist / hist.sum())


def binomial_model(counts: npt.NDArray[np.integer], n: int) -> LotModel:
    p = float(np.mean(counts) / n)
    return LotModel(name=f"Binomial(p={p:.4f})", lot_size=n, prior=stats.binom.pmf(np.arange(n + 1), n, p))
