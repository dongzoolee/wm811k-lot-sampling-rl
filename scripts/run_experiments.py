from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from lotrl import dp
from lotrl.data import SETTINGS, SplitLots, load_split_lots
from lotrl.deep import DeepAlgorithm
from lotrl.env import ALL_GROUPS, FeatureGroup, LotInspectionEnv, Order
from lotrl.evaluate import BatchPolicy, Metrics, evaluate
from lotrl.models import beta_binomial_model, binomial_model, empirical_model, fit_binomial_mixture
from lotrl.policies import SprtParams, TablePolicy, hold_all, release_all, sample_then_decide, sprt
from lotrl.tabular import Algorithm, TabularAgent, TabularConfig

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RATIOS: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 50.0)
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
TEST_ORDERS = 4
VAL_ORDERS = 2
CURVE_ORDERS = 1
SPRT_ERRORS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
SPRT_MAX: tuple[int, ...] = (2, 3, 5, 8, 12, 25)
SPRT_THETA1: tuple[float, ...] = (0.25, 0.5)
FRONTIER_RATIOS: tuple[float, ...] = tuple(float(x) for x in np.round(np.geomspace(1.0, 100.0, 25), 3))
NO_PATTERN_GROUPS: tuple[FeatureGroup, ...] = ("count", "failrate", "product")
SLOW_TABULAR = "a0.01-500k"


TABULAR: dict[str, Algorithm] = {"mc": "mc", "sarsa": "sarsa", "qlearning": "qlearning", "double_q": "double_q"}
DEEP: dict[str, DeepAlgorithm] = {"dqn": "dqn", "reinforce": "reinforce", "a2c": "a2c"}


@dataclass(frozen=True)
class Job:
    exp: str
    setting: str
    method: str
    ratio: float
    seed: int
    variant: str = "default"
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def job_id(self) -> str:
        return f"{self.method}__{self.variant}__r{self.ratio:g}__s{self.seed}"

    def path(self) -> Path:
        return RESULTS / self.exp / "runs" / f"{self.job_id}.json"

    @property
    def cost(self) -> float:
        heavy = {"dqn": 40.0, "reinforce": 6.0, "a2c": 6.0, "qlearning": 4.0, "double_q": 4.0, "sarsa": 2.0, "mc": 2.0}
        return heavy.get(self.method, 0.1) * (1.0 + self.ratio / 25.0)


def split_for(setting_name: str, seed: int) -> SplitLots:
    return load_split_lots(replace(SETTINGS[setting_name], split_seed=seed))


def metrics_pair(policy: BatchPolicy, split: SplitLots, ratio: float, seed: int, order: Order = "random", groups: tuple[FeatureGroup, ...] = ALL_GROUPS) -> dict[str, Any]:
    return {
        "test": evaluate(policy, split.test, ratio, TEST_ORDERS, seed, order, groups).as_dict(),
        "val": evaluate(policy, split.val, ratio, VAL_ORDERS, seed + 1000, order, groups).as_dict(),
    }


def tune(candidates: list[TablePolicy], split: SplitLots, ratio: float, seed: int) -> tuple[TablePolicy, Metrics]:
    scored = [(evaluate(p, split.val, ratio, VAL_ORDERS, seed + 1000), p) for p in candidates]
    best_metrics, best = min(scored, key=lambda item: item[0].cost_per_lot)
    return best, best_metrics


def sprt_candidates(split: SplitLots) -> list[TablePolicy]:
    low, high, _ = fit_binomial_mixture(split.train.defect_counts, split.train.lot_size)
    n = split.train.lot_size
    alternatives = sorted({round(high, 4), *SPRT_THETA1})
    return [sprt(n, SprtParams(low, h, a, b, m)) for h, a, b, m in itertools.product(alternatives, SPRT_ERRORS, SPRT_ERRORS, SPRT_MAX) if h > low]


def rule_candidates(n: int) -> list[TablePolicy]:
    return [sample_then_decide(n, k, r) for k in range(n + 1) for r in (1, 2, 3)]


def table_result(policy: TablePolicy, split: SplitLots, job: Job, order: Order = "random") -> dict[str, Any]:
    return {"name": policy.name, "table": policy.table.tolist(), **metrics_pair(policy, split, job.ratio, job.seed, order)}


def run_baseline(job: Job, split: SplitLots) -> dict[str, Any]:
    n = split.train.lot_size
    counts = split.train.defect_counts
    method = job.method
    if method == "release_all":
        return table_result(release_all(n), split, job)
    if method == "full_inspection":
        return table_result(hold_all(n), split, job)
    if method == "monitor":
        return table_result(sample_then_decide(n, int(job.params["k"]), react=False), split, job)
    if method == "fixed_slots":
        slots = tuple(int(s) for s in job.params["slots"])
        return table_result(sample_then_decide(n, len(slots), 1), split, job, order=slots)
    if method == "random_k":
        return table_result(sample_then_decide(n, int(job.params["k"]), 1), split, job)
    if method == "rule_tuned":
        best, _ = tune(rule_candidates(n), split, job.ratio, job.seed)
        return table_result(best, split, job)
    if method == "sprt_tuned":
        best, _ = tune(sprt_candidates(split), split, job.ratio, job.seed)
        return table_result(best, split, job)
    if method in ("dp_binomial", "dp_betabinom", "dp_empirical"):
        fitter = {"dp_binomial": binomial_model, "dp_betabinom": beta_binomial_model, "dp_empirical": empirical_model}[method]
        model = fitter(counts, n)
        policy, value = dp.solve(model, job.ratio)
        return {**table_result(policy, split, job), "model": model.name, "v0": float(value[0])}
    if method == "dp_product":
        ctx = dp.solve_by_product_risk(split.train, job.ratio)
        return {"name": ctx.name, "edges": ctx.edges.tolist(), "tables": ctx.tables.tolist(), **metrics_pair(ctx, split, job.ratio, job.seed)}
    raise KeyError(method)


def run_tabular(job: Job, split: SplitLots) -> dict[str, Any]:
    p = job.params
    cfg = TabularConfig(
        episodes=int(p.get("episodes", 150_000)),
        alpha=float(p.get("alpha", 0.05)),
        gamma=float(p.get("gamma", 1.0)),
        epsilon_start=float(p.get("epsilon_start", 1.0)),
        epsilon_end=float(p.get("epsilon_end", 0.05)),
        epsilon_decay_fraction=float(p.get("epsilon_decay_fraction", 0.8)),
        eval_every=int(p.get("eval_every", 5_000)),
    )
    use_last = bool(p.get("use_last", False))
    order: Order = p.get("order", "random")
    agent = TabularAgent(TABULAR[job.method], split.train.lot_size, use_last, cfg, seed=job.seed)
    env = LotInspectionEnv(split.train, job.ratio, order=order, use_last=use_last)
    returns, curve = agent.train(env, lambda pol: evaluate(pol, split.val, job.ratio, CURVE_ORDERS, job.seed + 2000, order).cost_per_lot)
    policy = agent.policy()
    window = returns[-10_000:]
    return {
        "name": policy.name,
        "table": policy.table.tolist(),
        "curve": curve,
        "q_s0": agent.estimate()[0].tolist(),
        "train_return_last": float(window.mean()),
        **metrics_pair(policy, split, job.ratio, job.seed, order),
    }


def run_deep(job: Job, split: SplitLots) -> dict[str, Any]:
    import torch

    from lotrl.deep import DeepConfig, save_policy, train_deep

    torch.set_num_threads(1)
    p = job.params
    groups: tuple[FeatureGroup, ...] = tuple(p.get("groups", ALL_GROUPS))
    defaults = DeepConfig()
    episodes_default = 40_000 if job.method == "dqn" else 150_000
    cfg = DeepConfig(
        groups=groups,
        lr=float(p.get("lr", defaults.lr)),
        episodes=int(p.get("episodes", episodes_default)),
        eval_every=int(p.get("eval_every", 2_000 if job.method == "dqn" else 5_000)),
        double=bool(p.get("double", True)),
        entropy_coef=float(p.get("entropy_coef", defaults.entropy_coef)),
        gamma=float(p.get("gamma", 1.0)),
    )
    policy, log = train_deep(
        DEEP[job.method],
        split.train,
        job.ratio,
        cfg,
        job.seed,
        lambda pol: evaluate(pol, split.val, job.ratio, CURVE_ORDERS, job.seed + 2000, "random", groups).cost_per_lot,
    )
    model_path = RESULTS / "models" / job.exp / f"{job.job_id}.pt"
    save_policy(policy, model_path, {"job": asdict(job), "config": asdict(cfg)})
    return {
        "name": policy.name,
        "curve": log.curve,
        "losses": log.losses,
        "model": str(model_path.relative_to(ROOT)),
        **metrics_pair(policy, split, job.ratio, job.seed, "random", groups),
    }


def run_frontier(job: Job, split: SplitLots) -> dict[str, Any]:
    n = split.train.lot_size
    counts = split.train.defect_counts
    model = empirical_model(counts, n)
    rows: list[dict[str, Any]] = []
    for ratio in FRONTIER_RATIOS:
        policy, _ = dp.solve(model, ratio)
        rows.append({"family": "dp_empirical", "param": ratio, **evaluate(policy, split.test, ratio, TEST_ORDERS, job.seed).as_dict()})
        ctx = dp.solve_by_product_risk(split.train, ratio)
        rows.append({"family": "dp_product", "param": ratio, **evaluate(ctx, split.test, ratio, TEST_ORDERS, job.seed).as_dict()})
    for k in range(n + 1):
        rows.append({"family": "random_k", "param": k, **evaluate(sample_then_decide(n, k, 1), split.test, 1.0, TEST_ORDERS, job.seed).as_dict()})
    for policy in sprt_candidates(split):
        rows.append({"family": "sprt", "param": policy.name, **evaluate(policy, split.test, 1.0, TEST_ORDERS, job.seed).as_dict()})
    return {"points": rows}


def execute(job: Job) -> tuple[str, float]:
    started = time.time()
    split = split_for(job.setting, job.seed)
    if job.method == "frontier":
        body = run_frontier(job, split)
    elif job.method in TABULAR:
        body = run_tabular(job, split)
    elif job.method in DEEP:
        body = run_deep(job, split)
    else:
        body = run_baseline(job, split)
    record = {"job": asdict(job), "seconds": time.time() - started, **body}
    path = job.path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    return job.job_id, record["seconds"]


BASELINE_METHODS: list[tuple[str, dict[str, Any], str]] = [
    ("release_all", {}, "default"),
    ("full_inspection", {}, "default"),
    ("monitor", {"k": 3}, "k3"),
    ("random_k", {"k": 1}, "k1"),
    ("random_k", {"k": 3}, "k3"),
    ("random_k", {"k": 5}, "k5"),
    ("fixed_slots", {"slots": [1, 13, 25]}, "1-13-25"),
    ("rule_tuned", {}, "default"),
    ("sprt_tuned", {}, "default"),
    ("dp_binomial", {}, "default"),
    ("dp_betabinom", {}, "default"),
    ("dp_empirical", {}, "default"),
    ("dp_product", {}, "default"),
]


def jobs_main(setting: str, exp: str, deep_groups: tuple[FeatureGroup, ...] = ALL_GROUPS) -> list[Job]:
    jobs: list[Job] = []
    for ratio, seed in itertools.product(RATIOS, SEEDS):
        for method, params, variant in BASELINE_METHODS:
            jobs.append(Job(exp, setting, method, ratio, seed, variant, params))
        for method in ("mc", "sarsa", "qlearning", "double_q"):
            jobs.append(Job(exp, setting, method, ratio, seed))
            jobs.append(Job(exp, setting, method, ratio, seed, SLOW_TABULAR, {"alpha": 0.01, "episodes": 500_000, "eval_every": 20_000}))
        for method in ("dqn", "reinforce", "a2c"):
            jobs.append(Job(exp, setting, method, ratio, seed, params={"groups": list(deep_groups)}))
    for seed in SEEDS:
        jobs.append(Job(exp, setting, "frontier", 0.0, seed))
    return jobs


FEATURE_SETS: dict[str, tuple[FeatureGroup, ...]] = {
    "count": ("count",),
    "count+product": ("count", "product"),
    "count+pattern": ("count", "pattern"),
    "count+failrate": ("count", "failrate"),
    "count+pattern+failrate": ("count", "pattern", "failrate"),
    "all": ALL_GROUPS,
}


def jobs_features(method: str) -> list[Job]:
    return [
        Job("features", "label", method, ratio, seed, name, {"groups": list(groups)})
        for ratio, seed, (name, groups) in itertools.product((5.0, 10.0, 20.0), SEEDS, FEATURE_SETS.items())
    ]


def jobs_hparams() -> list[Job]:
    ratio = 10.0
    grid: list[tuple[str, str, dict[str, Any]]] = []
    for alpha in (0.01, 0.05, 0.2):
        grid.append(("qlearning", f"alpha{alpha:g}", {"alpha": alpha}))
        grid.append(("double_q", f"alpha{alpha:g}", {"alpha": alpha}))
    for frac, end in ((0.3, 0.05), (0.8, 0.05), (0.8, 0.2)):
        grid.append(("qlearning", f"eps{frac:g}-{end:g}", {"epsilon_decay_fraction": frac, "epsilon_end": end}))
    for gamma in (1.0, 0.95, 0.8):
        grid.append(("qlearning", f"gamma{gamma:g}", {"gamma": gamma}))
    for lr in (1e-4, 5e-4, 2e-3):
        grid.append(("dqn", f"lr{lr:g}", {"lr": lr}))
    grid.append(("dqn", "vanilla", {"double": False}))
    for coef in (0.0, 0.01, 0.05):
        grid.append(("reinforce", f"ent{coef:g}", {"entropy_coef": coef}))
        grid.append(("a2c", f"ent{coef:g}", {"entropy_coef": coef}))
    return [Job("hparams", "label", m, ratio, seed, v, p) for (m, v, p), seed in itertools.product(grid, SEEDS)]


def jobs_order() -> list[Job]:
    jobs: list[Job] = []
    for seed in SEEDS:
        for order in ("random", "index"):
            for use_last in (False, True):
                jobs.append(Job("order", "label", "qlearning", 10.0, seed, f"{order}-last{int(use_last)}", {"order": order, "use_last": use_last}))
    return jobs


def build_jobs(name: str, feature_method: str) -> list[Job]:
    if name == "main":
        return jobs_main("label", "main")
    if name == "failrate":
        return jobs_main("failrate", "failrate", NO_PATTERN_GROUPS)
    if name == "features":
        return jobs_features(feature_method)
    if name == "hparams":
        return jobs_hparams()
    if name == "order":
        return jobs_order()
    raise KeyError(name)


def run_all(jobs: list[Job], workers: int, rerun: bool, log: Callable[[str], None]) -> None:
    todo = [j for j in jobs if rerun or not j.path().exists()]
    todo.sort(key=lambda j: -j.cost)
    for setting, seed in sorted({(j.setting, j.seed) for j in todo}):
        split_for(setting, seed)
    log(f"{len(todo)} of {len(jobs)} jobs to run with {workers} workers")
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, job): job for job in todo}
        for done, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                job_id, seconds = future.result()
                log(f"[{done}/{len(todo)}] {job.exp}/{job_id} {seconds:.0f}s (elapsed {time.time() - started:.0f}s)")
            except Exception as exc:
                log(f"[{done}/{len(todo)}] FAILED {job.exp}/{job.job_id}: {exc!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+", choices=["main", "failrate", "features", "hparams", "order"])
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    parser.add_argument("--feature-method", default="reinforce", choices=sorted(DEEP))
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    jobs = [job for name in args.experiments for job in build_jobs(name, args.feature_method)]
    if args.only:
        jobs = [j for j in jobs if j.method in set(args.only)]
    run_all(jobs, args.workers, args.rerun, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
