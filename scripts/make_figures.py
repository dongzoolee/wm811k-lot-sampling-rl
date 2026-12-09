from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from lotrl import plotstyle
from lotrl.data import SETTINGS, SplitLots, load_split_lots
from lotrl.deep import NetPolicy, load_policy
from lotrl.env import HOLD, INSPECT, RELEASE, LotBatch
from lotrl.evaluate import evaluation_episodes, mean_ci
from wm811k import PATTERN_NAMES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
REFERENCE = "dp_empirical"
LIMIT = 45.0
COMPACT_KEYS: list[str] = [
    "fixed_slots:1-13-25",
    "rule_tuned",
    "sprt_tuned",
    "dp_betabinom",
    "dp_product",
    "qlearning",
    "double_q",
    "mc:a0.01-500k",
    "qlearning:a0.01-500k",
    "double_q:a0.01-500k",
    "dqn",
    "reinforce",
    "a2c",
]

LABELS: dict[str, str] = {
    "release_all": "검사 안 함",
    "full_inspection": "전수 검사",
    "monitor:k3": "고정 3장 (반응 없음)",
    "random_k:k1": "무작위 1장 + HOLD",
    "random_k:k3": "무작위 3장 + HOLD",
    "random_k:k5": "무작위 5장 + HOLD",
    "fixed_slots:1-13-25": "1·13·25번 고정 + HOLD",
    "rule_tuned": "규칙 (m장, r개) 튜닝",
    "sprt_tuned": "SPRT 튜닝",
    "dp_binomial": "DP (독립 이항)",
    "dp_betabinom": "DP (베타-이항)",
    "dp_empirical": "DP(경험적)",
    "dp_product": "DP (제품 위험군 4)",
    "mc": "MC control (α 0.05, 15만)",
    "sarsa": "SARSA (α 0.05, 15만)",
    "qlearning": "Q-learning (α 0.05, 15만)",
    "double_q": "Double Q (α 0.05, 15만)",
    "mc:a0.01-500k": "MC control (α 0.01, 50만)",
    "sarsa:a0.01-500k": "SARSA (α 0.01, 50만)",
    "qlearning:a0.01-500k": "Q-learning (α 0.01, 50만)",
    "double_q:a0.01-500k": "Double Q (α 0.01, 50만)",
    "dqn": "DQN (확장 state)",
    "reinforce": "REINFORCE (확장 state)",
    "a2c": "A2C (확장 state)",
}
GROUPS: dict[str, str] = {
    "release_all": "고정 규칙",
    "full_inspection": "고정 규칙",
    "monitor:k3": "고정 규칙",
    "random_k:k1": "고정 규칙",
    "random_k:k3": "고정 규칙",
    "random_k:k5": "고정 규칙",
    "fixed_slots:1-13-25": "고정 규칙",
    "rule_tuned": "튜닝 규칙",
    "sprt_tuned": "튜닝 규칙",
    "dp_binomial": "모델 기반 DP",
    "dp_betabinom": "모델 기반 DP",
    "dp_empirical": "모델 기반 DP",
    "dp_product": "모델 기반 DP",
    "mc": "Tabular RL",
    "sarsa": "Tabular RL",
    "qlearning": "Tabular RL",
    "double_q": "Tabular RL",
    "mc:a0.01-500k": "Tabular RL",
    "sarsa:a0.01-500k": "Tabular RL",
    "qlearning:a0.01-500k": "Tabular RL",
    "double_q:a0.01-500k": "Tabular RL",
    "dqn": "Deep RL",
    "reinforce": "Deep RL",
    "a2c": "Deep RL",
}
METRICS = ("cost_per_lot", "inspection_rate", "escape_rate", "lot_escape_rate", "full_inspection_rate")
ACTION_COLORS: tuple[str, str, str] = (plotstyle.SERIES[0], plotstyle.SERIES[2], plotstyle.SERIES[1])
ACTION_KO: tuple[str, str, str] = ("INSPECT (다음 웨이퍼 검사)", "RELEASE (통과)", "HOLD (전수 검사)")


def key_of(method: str, variant: str) -> str:
    return method if variant == "default" else f"{method}:{variant}"


def load_runs(exp: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted((RESULTS / exp / "runs").glob("*.json")):
        record = json.loads(path.read_text())
        job = record["job"]
        if job["method"] == "frontier":
            continue
        row: dict[str, Any] = {
            "exp": job["exp"],
            "method": job["method"],
            "variant": job["variant"],
            "key": key_of(job["method"], job["variant"]),
            "ratio": float(job["ratio"]),
            "seed": int(job["seed"]),
            "seconds": float(record["seconds"]),
            "name": record.get("name", ""),
            "curve": record.get("curve"),
            "q_s0": record.get("q_s0"),
            "table": record.get("table"),
            "model": record.get("model"),
        }
        for split in ("test", "val"):
            for metric, value in record[split].items():
                row[f"{split}_{metric}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def load_frontier(exp: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted((RESULTS / exp / "runs").glob("frontier__*.json")):
        record = json.loads(path.read_text())
        for point in record["points"]:
            rows.append({"seed": record["job"]["seed"], **point})
    return pd.DataFrame(rows)


def ci_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    out = df.groupby(["key", "ratio"])[f"test_{metric}"].apply(lambda s: mean_ci(s.to_numpy())).reset_index()
    out["mean"] = out[f"test_{metric}"].map(lambda x: x[0])
    out["ci"] = out[f"test_{metric}"].map(lambda x: x[1])
    return out.drop(columns=[f"test_{metric}"])


def relative_to_reference(df: pd.DataFrame, reference: str = REFERENCE) -> pd.DataFrame:
    ref = df[df["key"] == reference].set_index(["ratio", "seed"])["test_cost_per_lot"]
    rows: list[dict[str, Any]] = []
    for (key, ratio), group in df.groupby(["key", "ratio"]):
        diffs = [100.0 * (row.test_cost_per_lot / ref.loc[(ratio, row.seed)] - 1.0) for row in group.itertuples() if (ratio, row.seed) in ref.index]
        mean, half = mean_ci(np.asarray(diffs))
        rows.append({"key": key, "ratio": ratio, "rel_mean": mean, "rel_ci": half, "n": len(diffs)})
    return pd.DataFrame(rows)


def write_main_table(df: pd.DataFrame, out: Path, title: str) -> pd.DataFrame:
    cost = ci_table(df, "cost_per_lot")
    rel = relative_to_reference(df)
    ratios = sorted(df["ratio"].unique())
    order = [k for k in LABELS if k in set(df["key"])]
    lines = [f"### {title}", "", "| 방법 | " + " | ".join(f"비율 {r:g}" for r in ratios) + " |", "| --- | " + " | ".join("---" for _ in ratios) + " |"]
    csv_rows: list[dict[str, Any]] = []
    for key in order:
        cells = []
        for r in ratios:
            c = cost[(cost["key"] == key) & (cost["ratio"] == r)]
            d = rel[(rel["key"] == key) & (rel["ratio"] == r)]
            if c.empty:
                cells.append("-")
                continue
            mean, half = float(c["mean"].iloc[0]), float(c["ci"].iloc[0])
            delta = float(d["rel_mean"].iloc[0]) if not d.empty else float("nan")
            cells.append(f"{mean:.2f} ± {half:.2f} ({delta:+.1f}%)")
            csv_rows.append({"method": LABELS[key], "key": key, "ratio": r, "cost_mean": mean, "cost_ci95": half, "vs_dp_empirical_pct": delta})
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    lines += ["", "값: test 로트당 평균 비용 (검사 1장 = 1) ± 95% 신뢰구간 (seed 5개, t-분포). 괄호: 같은 seed의 DP(경험적) 대비 비용 차이 평균.", ""]
    out.write_text("\n".join(lines))
    table = pd.DataFrame(csv_rows)
    table.to_csv(out.with_suffix(".csv"), index=False)
    return table


def write_vs_product(rel: pd.DataFrame, path: Path, title: str) -> None:
    ratios = sorted(rel["ratio"].unique())
    lines = [
        f"### {title}: DP (제품 위험군) 대비 비용 %",
        "",
        "| 방법 | " + " | ".join(f"비율 {r:g}" for r in ratios) + " |",
        "| --- | " + " | ".join("---" for _ in ratios) + " |",
    ]
    for key in ("dp_empirical", "dqn", "reinforce", "a2c"):
        cells = []
        for r in ratios:
            row = rel[(rel["key"] == key) & (rel["ratio"] == r)]
            cells.append("-" if row.empty else f"{float(row['rel_mean'].iloc[0]):+.1f} ± {float(row['rel_ci'].iloc[0]):.1f}")
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    lines += ["", "같은 seed의 DP (제품 위험군 4) 대비 test 비용 차이 %, 평균 ± 95% CI (seed 5개). 음수 = 더 쌈.", ""]
    path.write_text("\n".join(lines))


def plot_pareto(df: pd.DataFrame, frontier: pd.DataFrame, path: Path, title: str, keys: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fam = frontier.groupby(["family", "param"])[["inspection_rate", "escape_rate"]].mean().reset_index()
    rk = fam[fam["family"] == "random_k"].sort_values("inspection_rate")
    ax.plot(rk["inspection_rate"], rk["escape_rate"], color=plotstyle.MUTED, linewidth=1.2, linestyle=":", label="무작위 k장 + HOLD (k=0..25)")
    sp = fam[fam["family"] == "sprt"].sort_values("inspection_rate")
    hull = pareto_front(sp["inspection_rate"].to_numpy(), sp["escape_rate"].to_numpy())
    ax.plot(hull[:, 0], hull[:, 1], color=plotstyle.MUTED, linewidth=1.2, linestyle="-.", label="SPRT 파라미터 전체의 파레토 경계")
    for family, style, label in (("dp_empirical", "--", "DP(경험적), 비율 1~100"), ("dp_product", "-", "DP (제품 위험군), 비율 1~100")):
        curve = fam[fam["family"] == family].sort_values("param")
        ax.plot(curve["inspection_rate"], curve["escape_rate"], color=plotstyle.INK_2, linewidth=1.2, linestyle=style, label=label)
    means = df.groupby(["key", "ratio"])[["test_inspection_rate", "test_escape_rate"]].mean().reset_index()
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    for i, key in enumerate(keys):
        sub = means[means["key"] == key].sort_values("ratio")
        if sub.empty:
            continue
        color = plotstyle.SERIES[i % len(plotstyle.SERIES)]
        ax.plot(sub["test_inspection_rate"], sub["test_escape_rate"], color=color, linewidth=1.0, alpha=0.6)
        ax.scatter(
            sub["test_inspection_rate"], sub["test_escape_rate"], color=color, marker=markers[i % len(markers)], s=58, label=LABELS[key], zorder=3, edgecolor="white", linewidth=0.8
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("검사율 (검사한 웨이퍼 / 전체 웨이퍼)")
    ax.set_ylabel("escape rate (통과된 불량 웨이퍼 / 전체 불량 웨이퍼)")
    ax.set_title(title)
    ax.legend(fontsize=8.5, loc="upper right", ncol=2)
    ax.text(
        0.99, 0.62, "각 방법의 점: 비용 비율 2 → 5 → 10 → 20 → 50\n(비율이 클수록 오른쪽 아래)", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=plotstyle.INK_2
    )
    plotstyle.save(fig, path)


def pareto_front(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    order = np.lexsort((y, x))
    best = np.inf
    keep: list[tuple[float, float]] = []
    for i in order:
        if y[i] < best - 1e-12:
            best = float(y[i])
            keep.append((float(x[i]), float(y[i])))
    return np.asarray(keep)


def plot_relative(df: pd.DataFrame, path: Path, title: str, keys: list[str], row_height: float = 0.42) -> None:
    rel = relative_to_reference(df)
    ratios = sorted(df["ratio"].unique())
    fig, axes = plt.subplots(1, len(ratios), figsize=(3.1 * len(ratios), row_height * len(keys) + 1.6), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), ratios, strict=True):
        sub = rel[rel["ratio"] == r].set_index("key")
        ys = np.arange(len(keys))[::-1]
        for y, key in zip(ys, keys, strict=True):
            if key not in sub.index:
                continue
            m, h = float(sub.loc[key, "rel_mean"]), float(sub.loc[key, "rel_ci"])
            group = GROUPS[key]
            color = {
                "고정 규칙": plotstyle.MUTED,
                "튜닝 규칙": plotstyle.SERIES[3],
                "모델 기반 DP": plotstyle.INK_2,
                "Tabular RL": plotstyle.SERIES[0],
                "Deep RL": plotstyle.SERIES[1],
            }[group]
            if m > LIMIT:
                ax.plot(LIMIT * 0.97, y, marker=">", color=color, markersize=6)
                ax.text(LIMIT * 0.9, y + 0.28, f"+{m:.0f}%", ha="right", va="bottom", fontsize=7.5, color=plotstyle.INK_2)
                continue
            ax.errorbar(m, y, xerr=h, fmt="o", color=color, markersize=5, capsize=2, linewidth=1.2)
        ax.axvline(0, color=plotstyle.INK_2, linewidth=0.8)
        ax.set_title(f"비용 비율 {r:g}")
        ax.set_xlim(-LIMIT, LIMIT)
        ax.set_yticks(np.arange(len(keys))[::-1], [LABELS[k] for k in keys])
        ax.set_xlabel("DP(경험적) 대비 비용 %")
    handles = [
        Patch(color=c, label=g)
        for g, c in (("튜닝 규칙", plotstyle.SERIES[3]), ("모델 기반 DP", plotstyle.INK_2), ("Tabular RL", plotstyle.SERIES[0]), ("Deep RL", plotstyle.SERIES[1]))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=9)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.03)
    plotstyle.save(fig, path)


def curve_frame(df: pd.DataFrame, key: str, ratio: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    sub = df[(df["key"] == key) & (df["ratio"] == ratio)]
    curves = [np.asarray(c, dtype=np.float64) for c in sub["curve"] if c]
    length = min(c.shape[0] for c in curves)
    stack = np.stack([c[:length, 1] for c in curves])
    x = curves[0][:length, 0]
    stats = [mean_ci(stack[:, i]) for i in range(length)]
    return x, np.array([s[0] for s in stats]), np.array([s[1] for s in stats])


def plot_learning_curves(df: pd.DataFrame, path: Path, ratio: float) -> None:
    ref = df[(df["key"] == REFERENCE) & (df["ratio"] == ratio)]["val_cost_per_lot"].mean()
    ctx = df[(df["key"] == "dp_product") & (df["ratio"] == ratio)]["val_cost_per_lot"].mean()
    slow = [f"{m}:a0.01-500k" for m in ("mc", "sarsa", "qlearning", "double_q")]
    panels = [
        (["mc", "sarsa", "qlearning", "double_q"], "Tabular RL (α 0.05, 15만 에피소드)"),
        (slow, "Tabular RL (α 0.01, 50만 에피소드)"),
        (["dqn", "reinforce", "a2c"], "Deep RL (확장 state)"),
    ]
    panels = [(keys, title) for keys, title in panels if any(not df[(df["key"] == k) & (df["ratio"] == ratio)].empty for k in keys)]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (keys, title) in zip(axes[0], panels, strict=True):
        for i, key in enumerate(keys):
            if df[(df["key"] == key) & (df["ratio"] == ratio)].empty:
                continue
            x, m, h = curve_frame(df, key, ratio)
            color = plotstyle.SERIES[i]
            ax.plot(x, m, color=color, label=LABELS[key].split(" (")[0])
            ax.fill_between(x, m - h, m + h, color=color, alpha=0.15, linewidth=0)
        ax.axhline(ref, color=plotstyle.INK_2, linestyle="--", linewidth=1.2, label="DP(경험적)")
        ax.axhline(ctx, color=plotstyle.INK_2, linestyle=":", linewidth=1.2, label="DP (제품 위험군)")
        ax.set_title(title)
        ax.set_xlabel("학습 에피소드 (상자) 수")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.legend(fontsize=8.5)
    axes[0, 0].set_ylabel(f"val 상자당 평균 비용 (비율 {ratio:g})")
    axes[0, 0].set_ylim(min(ref, ctx) * 0.85, 25.5 if ratio >= 10 else ref * 1.6)
    plotstyle.save(fig, path)


def plot_policy_maps(df: pd.DataFrame, path: Path, ratios: list[float], keys: list[str]) -> None:
    cmap = ListedColormap(list(ACTION_COLORS))
    fig, axes = plt.subplots(len(keys), len(ratios), figsize=(3.4 * len(ratios), 3.2 * len(keys)), squeeze=False)
    for i, key in enumerate(keys):
        for j, ratio in enumerate(ratios):
            ax = axes[i, j]
            sub = df[(df["key"] == key) & (df["ratio"] == ratio) & (df["seed"] == 0)]
            table = np.asarray(sub["table"].iloc[0], dtype=np.float64)
            masked = np.ma.masked_where(np.tril(np.ones_like(table), 0).T == 0, table.T)
            ax.imshow(masked[:11, :16], cmap=cmap, vmin=0, vmax=2, origin="lower", aspect="auto", interpolation="nearest")
            ax.set_xticks(range(0, 16, 3))
            ax.set_yticks(range(0, 11, 2))
            ax.grid(False)
            if i == len(keys) - 1:
                ax.set_xlabel("검사한 웨이퍼 수 t")
            if j == 0:
                ax.set_ylabel(f"{LABELS[key]}\n찾은 불량 수 d")
            if i == 0:
                ax.set_title(f"비용 비율 {ratio:g}")
    handles = [Patch(color=c, label=text) for c, text in zip(ACTION_COLORS, ACTION_KO, strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), fontsize=10)
    plotstyle.save(fig, path)


def rollout_frame(policy: NetPolicy, split: SplitLots, ratio: float, seed: int) -> pd.DataFrame:
    rows, orders = evaluation_episodes(split.test, 4, seed)
    batch = LotBatch(split.test, ratio, groups=policy.groups)
    batch.reset(rows, orders)
    first_pattern = batch.pattern[:, 0].copy()
    first_action = np.full(rows.shape[0], -1, dtype=np.int64)
    for step in range(split.test.lot_size + 1):
        idx = np.flatnonzero(batch.active)
        if idx.size == 0:
            break
        actions = np.full(rows.shape[0], -1, dtype=np.int64)
        actions[idx] = policy.act_batch(batch, idx)
        if step == 0:
            first_action[:] = actions
        batch.step(actions)
    out = batch.outcomes()
    return pd.DataFrame(
        {
            "product_prior": split.test.product_prior[rows],
            "first_action": first_action,
            "first_pattern": first_pattern,
            "inspected": out.inspected,
            "full": out.inspected == split.test.lot_size,
            "escaped": out.escaped,
            "defects": out.defects,
        }
    )


def plot_deep_policy(df: pd.DataFrame, key: str, ratio: float, path: Path) -> dict[str, Any]:
    sub = df[(df["key"] == key) & (df["ratio"] == ratio) & (df["seed"] == 0)]
    policy = load_policy(ROOT / str(sub["model"].iloc[0]))
    split = load_split_lots(SETTINGS["label"])
    frame = rollout_frame(policy, split, ratio, 0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.45})
    ax = axes[0]
    bins = np.quantile(frame["product_prior"], np.linspace(0, 1, 9))
    frame["prior_bin"] = np.clip(np.searchsorted(bins, frame["product_prior"], side="right") - 1, 0, 7)
    share = frame.groupby("prior_bin")["first_action"].value_counts(normalize=True).unstack(fill_value=0.0)
    bottom = np.zeros(len(share))
    for a in (INSPECT, RELEASE, HOLD):
        vals = share[a].to_numpy() if a in share.columns else np.zeros(len(share))
        ax.bar(np.arange(len(share)), vals, bottom=bottom, color=ACTION_COLORS[a], label=ACTION_KO[a], width=0.8, edgecolor="white", linewidth=1)
        bottom += vals
    ax.set_xticks(np.arange(len(share)), [f"{bins[i]:.3f}" for i in share.index], rotation=30)
    ax.set_xlabel("제품의 과거 불량률 (8분위 구간 하한)")
    ax.set_ylabel("t=0 첫 행동 비율")
    ax.set_ylim(0, 1.18)
    ax.set_title("검사 전: 제품의 과거 불량률에 따른 첫 행동")
    ax.legend(fontsize=8.5, loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.8)
    ax = axes[1]
    inspected = frame[frame["first_action"] == INSPECT]
    rows: list[tuple[str, int, float, float]] = []
    for k in range(len(PATTERN_NAMES)):
        g = inspected[inspected["first_pattern"] == k]
        if len(g) >= 15:
            rows.append((PATTERN_NAMES[k], len(g), float(g["full"].mean()), float(g["inspected"].mean())))
    rows.sort(key=lambda r: r[2])
    ys = np.arange(len(rows))
    full = np.array([r[2] for r in rows])
    ax.barh(ys, full, color=ACTION_COLORS[HOLD], height=0.7, label="25장 모두 검사 (HOLD)")
    ax.barh(ys, 1.0 - full, left=full, color=ACTION_COLORS[RELEASE], height=0.7, label="중간에 통과")
    for y, (_, _, _, m) in zip(ys, rows, strict=True):
        ax.text(1.02, y, f"평균 {m:.1f}장 검사", va="center", fontsize=9, color=plotstyle.INK_2)
    ax.set_yticks(ys, [f"{name} (n={n})" for name, n, _, _ in rows])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("상자 비율")
    ax.set_title("첫 웨이퍼의 패턴에 따른 상자 최종 처리")
    ax.legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=2, borderaxespad=0)
    ax.title.set_position((0.5, 1.14))
    fig.suptitle(f"{LABELS[key]}이 배운 정책 (비용 비율 {ratio:g}, seed 0 test 상자)", fontsize=12, fontweight="bold", y=1.06)
    plotstyle.save(fig, path)
    return {
        "first_action_by_prior_bin": {f"{bins[int(i)]:.3f}": [float(v) for v in share.loc[i]] for i in share.index},
        "full_inspection_by_first_pattern": {name: {"n": n, "full": f, "mean_inspected": m} for name, n, f, m in rows},
    }


def hparam_label(name: str) -> str:
    if name == "vanilla":
        return "Double 없음"
    prefixes = (("alpha", "α "), ("gamma", "γ "), ("ent", "엔트로피 "), ("lr", "lr "))
    for prefix, label in prefixes:
        if name.startswith(prefix):
            return label + name[len(prefix):]
    if name.startswith("eps"):
        return "ε " + name[3:].replace("-", "→")
    return name


def plot_variants(df: pd.DataFrame, path: Path, title: str, label_of: dict[str, str], panels: list[tuple[str, list[str]]]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), sharey=False)
    for ax, (panel_title, keys) in zip(np.atleast_1d(axes), panels, strict=True):
        for i, key in enumerate(keys):
            vals = df[df["key"] == key]["test_cost_per_lot"].to_numpy()
            if vals.size == 0:
                continue
            m, h = mean_ci(vals)
            ax.errorbar(i, m, yerr=h, fmt="o", color=plotstyle.SERIES[0], capsize=3, markersize=6)
            ax.text(i + 0.12, m, f"{m:.2f}", ha="left", va="center", fontsize=8.5, color=plotstyle.INK_2)
        ax.set_xticks(range(len(keys)), [label_of.get(k, k) for k in keys], rotation=25, ha="right")
        ax.set_title(panel_title, pad=10)
        ax.set_xlim(-0.6, len(keys) - 0.1)
    np.atleast_1d(axes)[0].set_ylabel("상자당 평균 비용")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.08)
    plotstyle.save(fig, path)


def plot_bias(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for key in ("mc", "sarsa", "qlearning", "double_q"):
        for ratio in sorted(df["ratio"].unique()):
            sub = df[(df["key"] == key) & (df["ratio"] == ratio)]
            bias = [100.0 * (-max(q) - c) / c for q, c in zip(sub["q_s0"], sub["val_cost_per_lot"], strict=True)]
            m, h = mean_ci(np.asarray(bias))
            rows.append({"key": key, "ratio": ratio, "mean": m, "ci": h})
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ratios = sorted(frame["ratio"].unique())
    width = 0.2
    for i, key in enumerate(("mc", "sarsa", "qlearning", "double_q")):
        sub = frame[frame["key"] == key].set_index("ratio").loc[ratios]
        x = np.arange(len(ratios)) + (i - 1.5) * width
        ax.bar(x, sub["mean"], width=width * 0.92, color=plotstyle.SERIES[i], label=LABELS[key].split(" (")[0], yerr=sub["ci"], capsize=2, error_kw={"linewidth": 1, "ecolor": plotstyle.INK_2})
    ax.axhline(0, color=plotstyle.INK_2, linewidth=0.8)
    ax.set_xticks(np.arange(len(ratios)), [f"비율 {r:g}" for r in ratios])
    ax.set_ylabel("(추정 비용 - 실제 비용) / 실제 비용 %")
    ax.set_title("시작 상태 가치 추정 오차 (α 0.05·15만 에피소드): 음수 = 비용을 낮게 봄")
    ax.legend(fontsize=9, ncol=4)
    plotstyle.save(fig, path)
    return {f"{r.key}@{r.ratio:g}": [r.mean, r.ci] for r in frame.itertuples()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    plotstyle.apply()
    summary: dict[str, Any] = {}
    focus = ["rule_tuned", "sprt_tuned", "dp_empirical", "dp_product", "qlearning", "dqn", "reinforce", "a2c"]
    rel_keys = [
        "full_inspection",
        "random_k:k1",
        "random_k:k3",
        "fixed_slots:1-13-25",
        "rule_tuned",
        "sprt_tuned",
        "dp_binomial",
        "dp_betabinom",
        "dp_product",
        "mc",
        "sarsa",
        "qlearning",
        "double_q",
        "mc:a0.01-500k",
        "sarsa:a0.01-500k",
        "qlearning:a0.01-500k",
        "double_q:a0.01-500k",
        "dqn",
        "reinforce",
        "a2c",
    ]
    for exp, title in (("main", "라벨 기준"), ("failrate", "불량 칩 비율 > 0.2 기준")):
        if not (RESULTS / exp / "runs").exists():
            continue
        df = load_runs(exp)
        if df.empty:
            continue
        table = write_main_table(df, out / f"table_{exp}.md", title)
        summary[exp] = table.to_dict(orient="records")
        vs_product = relative_to_reference(df[df["key"].isin(["dp_product", "dqn", "reinforce", "a2c", "dp_empirical"])], "dp_product")
        summary[f"{exp}_vs_dp_product"] = vs_product.to_dict(orient="records")
        write_vs_product(vs_product, out / f"table_{exp}_vs_dp_product.md", title)
        summary[f"{exp}_metrics"] = {f"{key}@{ratio:g}": {m: mean_ci(g[f"test_{m}"].to_numpy()) for m in METRICS} for (key, ratio), g in df.groupby(["key", "ratio"])}
        frontier = load_frontier(exp)
        if not frontier.empty:
            plot_pareto(df, frontier, out / f"fig_pareto_{exp}.png", f"검사율 대 escape rate ({title}, test, seed 5개 평균)", focus)
        keys = [k for k in rel_keys if k in set(df["key"])]
        plot_relative(df, out / f"fig_relative_{exp}.png", f"DP(경험적) 대비 비용 ({title}, 평균 ± 95% CI)", keys)
        compact = [k for k in COMPACT_KEYS if k in set(df["key"])]
        plot_relative(df, out / f"fig_relative_{exp}_compact.png", f"DP(경험적) 대비 비용 ({title})", compact, row_height=0.3)
        complete = {
            k
            for k in ("mc", "sarsa", "qlearning", "double_q", "qlearning:a0.01-500k", "double_q:a0.01-500k", "dqn", "reinforce", "a2c")
            if not df[(df["key"] == k) & (df["ratio"] == 10.0)].empty
        }
        if complete:
            plot_learning_curves(df, out / f"fig_learning_{exp}.png", 10.0)
        if exp == "main":
            if {"qlearning", "double_q"} <= complete:
                plot_policy_maps(df, out / "fig_policy_maps.png", [5.0, 10.0, 20.0], ["dp_empirical", "qlearning", "double_q"])
                summary["bias"] = plot_bias(df, out / "fig_value_bias.png")
            for key in ("reinforce", "dqn", "a2c"):
                if key in complete:
                    summary[f"deep_policy_{key}"] = plot_deep_policy(df, key, 10.0, out / f"fig_policy_{key}.png")
    if (RESULTS / "features" / "runs").exists():
        df = load_runs("features")
        main_df = load_runs("main")
        refs = main_df[main_df["key"].isin(["dp_empirical", "dp_product"])]
        combined = pd.concat([df, refs[refs["ratio"].isin(df["ratio"].unique())]])
        rel = relative_to_reference(combined)
        summary["features"] = rel.to_dict(orient="records")
        feature_keys = [k for k in combined["key"].unique() if k.startswith(df["method"].iloc[0])]
        feature_names = {
            "count": "검사·불량 장수만",
            "count+product": "+ 제품",
            "count+pattern": "+ 패턴",
            "count+failrate": "+ 불량 칩 비율",
            "count+pattern+failrate": "+ 패턴·불량 칩 비율",
            "all": "전부 (패턴·불량 칩 비율·제품)",
        }
        label_of = {k: feature_names[k.split(":", 1)[1]] for k in feature_keys} | {"dp_product": LABELS["dp_product"]}
        method_label = LABELS[str(df["method"].iloc[0])].split(" (")[0]
        plot_feature_ablation(rel, feature_keys + ["dp_product"], label_of, out / "fig_features.png", method_label)
    if (RESULTS / "hparams" / "runs").exists():
        df = load_runs("hparams")
        label_of = {k: hparam_label(k.split(":", 1)[1]) for k in df["key"].unique()}
        panels = [
            ("Q-learning 학습률 α", ["qlearning:alpha0.01", "qlearning:alpha0.05", "qlearning:alpha0.2"]),
            ("Double Q 학습률 α", ["double_q:alpha0.01", "double_q:alpha0.05", "double_q:alpha0.2"]),
            ("Q-learning ε 스케줄", ["qlearning:eps0.3-0.05", "qlearning:eps0.8-0.05", "qlearning:eps0.8-0.2"]),
            ("Q-learning 할인율 γ", ["qlearning:gamma1", "qlearning:gamma0.95", "qlearning:gamma0.8"]),
            ("DQN 학습률 / Double", ["dqn:lr0.0001", "dqn:lr0.0005", "dqn:lr0.002", "dqn:vanilla"]),
            ("REINFORCE 엔트로피 계수", ["reinforce:ent0", "reinforce:ent0.01", "reinforce:ent0.05"]),
            ("A2C 엔트로피 계수", ["a2c:ent0", "a2c:ent0.01", "a2c:ent0.05"]),
        ]
        plot_variants(df, out / "fig_hparams.png", "하이퍼파라미터 비교 (라벨 기준, 비용 비율 10, test, 평균 ± 95% CI)", label_of, panels)
        summary["hparams"] = {key: mean_ci(g["test_cost_per_lot"].to_numpy()) for key, g in df.groupby("key")}
    if (RESULTS / "order" / "runs").exists():
        df = load_runs("order")
        summary["order"] = {key: mean_ci(g["test_cost_per_lot"].to_numpy()) for key, g in df.groupby("key")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))


def plot_feature_ablation(rel: pd.DataFrame, keys: list[str], label_of: dict[str, str], path: Path, method_label: str) -> None:
    ratios = sorted(rel["ratio"].unique())
    fig, axes = plt.subplots(1, len(ratios), figsize=(4.2 * len(ratios), 0.45 * len(keys) + 1.6), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), ratios, strict=True):
        sub = rel[rel["ratio"] == r].set_index("key")
        ys = np.arange(len(keys))[::-1]
        for y, key in zip(ys, keys, strict=True):
            if key not in sub.index:
                continue
            color = plotstyle.INK_2 if key == "dp_product" else plotstyle.SERIES[1]
            ax.errorbar(float(sub.loc[key, "rel_mean"]), y, xerr=float(sub.loc[key, "rel_ci"]), fmt="o", color=color, capsize=2, markersize=5)
        ax.axvline(0, color=plotstyle.INK_2, linewidth=0.8)
        ax.set_yticks(np.arange(len(keys))[::-1], [label_of[k] for k in keys])
        ax.set_title(f"비용 비율 {r:g}")
        ax.set_xlabel("DP(경험적) 대비 비용 %")
    fig.suptitle(f"확장 state 구성별 {method_label} 성능 (평균 ± 95% CI)", fontsize=12, fontweight="bold")
    plotstyle.save(fig, path)


if __name__ == "__main__":
    main()
