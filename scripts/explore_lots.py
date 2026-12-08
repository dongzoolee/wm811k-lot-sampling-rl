from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import stats

from lotrl import plotstyle
from lotrl.data import SETTINGS, eligible_lots, wafer_defect
from lotrl.models import beta_binomial_pmf, fit_beta_binomial
from wm811k import LABEL_UNLABELED, PATTERN_NAMES, WaferStore

LOT_SIZE = 25


def wafer_frame(store: WaferStore) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lot": store.lot,
            "idx": store.wafer_index,
            "label": store.label,
            "n_die": store.n_die,
            "fail_rate": store.fail_rate,
            "height": store.height,
            "width": store.width,
        }
    )


def lot_matrix(store: WaferStore, setting_name: str) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    setting = SETTINGS[setting_name]
    lots = eligible_lots(store, setting)
    order = np.lexsort((store.wafer_index, store.lot))
    keep = np.isin(store.lot[order], lots)
    rows = order[keep].reshape(lots.shape[0], LOT_SIZE)
    return wafer_defect(store, setting)[rows], store.label[rows], store.lot[rows[:, 0]].astype(np.int64)


def correlation_summary(defect: npt.NDArray[np.bool_]) -> dict[str, float]:
    counts = defect.sum(axis=1).astype(np.float64)
    n = defect.shape[1]
    p = float(counts.sum() / defect.size)
    pair_cond = float((counts * (counts - 1)).sum() / max((counts * (n - 1)).sum(), 1.0))
    alpha, beta = fit_beta_binomial(counts.astype(np.int64), n)
    var_ratio = float(counts.var() / (n * p * (1 - p)))
    nxt = defect[:, 1:][defect[:, :-1]]
    return {
        "lots": int(defect.shape[0]),
        "wafers": int(defect.size),
        "p_defect": p,
        "p_defect_given_same_lot_defect": pair_cond,
        "lift": pair_cond / p,
        "p_next_given_defect_index_order": float(nxt.mean()),
        "p_lot_zero_observed": float((counts == 0).mean()),
        "p_lot_zero_binomial": float((1 - p) ** n),
        "p_lot_all_observed": float((counts == n).mean()),
        "variance_ratio_vs_binomial": var_ratio,
        "beta_alpha": alpha,
        "beta_beta": beta,
        "icc": 1.0 / (alpha + beta + 1.0),
        "mean_defects_per_lot": float(counts.mean()),
        "defective_lot_fraction": float((counts > 0).mean()),
    }


def plot_lot_sizes(frame: pd.DataFrame, out: Path) -> dict[str, float]:
    sizes = frame.groupby("lot").size()
    hist = sizes.value_counts().reindex(range(1, LOT_SIZE + 1), fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(hist.index, hist.values, color=plotstyle.SERIES[0], width=0.8)
    ax.set_xlabel("상자당 웨이퍼 수")
    ax.set_ylabel("상자 수")
    ax.set_title(f"상자 크기 분포 (전체 {sizes.size:,}개 상자, 25장 상자 {np.mean(sizes == LOT_SIZE):.1%})")
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    plotstyle.save(fig, out / "fig_lot_size.png")
    return {"lots": int(sizes.size), "mean": float(sizes.mean()), "median": float(sizes.median()), "frac_25": float(np.mean(sizes == LOT_SIZE))}


def plot_label_coverage(frame: pd.DataFrame, out: Path) -> dict[str, float]:
    per_lot = frame.assign(labeled=frame["label"] != LABEL_UNLABELED).groupby("lot")["labeled"].mean()
    full = int((per_lot == 1).sum())
    none = int((per_lot == 0).sum())
    partial = per_lot[(per_lot > 0) & (per_lot < 1)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.4]})
    names = ["전부 라벨", "일부 라벨", "라벨 없음"]
    values = [full, int(partial.size), none]
    axes[0].barh(names[::-1], values[::-1], color=[plotstyle.MUTED, plotstyle.MUTED, plotstyle.SERIES[0]])
    for i, v in enumerate(values[::-1]):
        axes[0].text(v, i, f" {v:,}", va="center", color=plotstyle.INK_2)
    axes[0].set_title("상자별 라벨 상태")
    axes[0].set_xlabel("상자 수")
    axes[0].set_xlim(0, max(values) * 1.25)
    axes[1].hist(partial.values, bins=np.linspace(0, 1, 26), color=plotstyle.SERIES[1])
    axes[1].set_title("일부 라벨 상자의 라벨 비율")
    axes[1].set_xlabel("상자 안에서 라벨이 붙은 웨이퍼 비율")
    axes[1].set_ylabel("상자 수")
    plotstyle.save(fig, out / "fig_label_coverage.png")
    return {"fully_labeled_lots": full, "partially_labeled_lots": int(partial.size), "unlabeled_lots": none, "partial_labeled_fraction_median": float(partial.median())}


def plot_defects_per_lot(results: dict[str, npt.NDArray[np.bool_]], titles: dict[str, str], out: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 3.9), sharey=False)
    for ax, (name, defect) in zip(np.atleast_1d(axes), results.items(), strict=True):
        counts = defect.sum(axis=1)
        n = defect.shape[1]
        k = np.arange(n + 1)
        observed = np.bincount(counts, minlength=n + 1) / counts.size
        p = counts.mean() / n
        alpha, beta = fit_beta_binomial(counts, n)
        ax.bar(k, observed, color=plotstyle.SERIES[0], width=0.8, label="실제 상자")
        ax.plot(k, stats.binom.pmf(k, n, p), color=plotstyle.SERIES[1], marker="o", markersize=4, label=f"이항분포 (p={p:.3f}, 독립 가정)")
        ax.plot(k, beta_binomial_pmf(n, alpha, beta), color=plotstyle.SERIES[2], marker="s", markersize=4, label=f"베타-이항 적합 (a={alpha:.2f}, b={beta:.2f})")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.0)
        ax.set_xlabel("상자(25장) 안의 불량 웨이퍼 수")
        ax.set_ylabel("상자 비율 (로그)")
        ax.set_title(titles[name])
        ax.legend(loc="upper right", fontsize=9)
    plotstyle.save(fig, out / "fig_defects_per_lot.png")


def plot_conditional(
    summaries: dict[str, dict[str, float]],
    titles: dict[str, str],
    defect: npt.NDArray[np.bool_],
    label: npt.NDArray[np.int8],
    out: Path,
) -> dict[str, dict[str, float]]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    names = list(summaries)
    x = np.arange(len(names))
    base = [summaries[n]["p_defect"] for n in names]
    cond = [summaries[n]["p_defect_given_same_lot_defect"] for n in names]
    ax.bar(x - 0.18, base, width=0.34, color=plotstyle.MUTED, label="P(불량)")
    ax.bar(x + 0.18, cond, width=0.34, color=plotstyle.SERIES[0], label="P(불량 | 같은 상자 다른 웨이퍼 불량)")
    for xi, b, c in zip(x, base, cond, strict=True):
        ax.text(xi - 0.18, b, f"{b:.1%}", ha="center", va="bottom", fontsize=9, color=plotstyle.INK_2)
        ax.text(xi + 0.18, c, f"{c:.1%}", ha="center", va="bottom", fontsize=9, color=plotstyle.INK_2)
    ax.set_xticks(x, [titles[n].split(" (")[0] for n in names])
    ax.set_ylim(0, 1)
    ax.set_title("같은 상자 안 불량 상관")
    ax.legend(loc="upper left", fontsize=9)
    counts = defect.sum(axis=1, keepdims=True)
    rest = (counts - defect) / (defect.shape[1] - 1)
    rows: dict[str, dict[str, float]] = {}
    for k in range(1, len(PATTERN_NAMES)):
        mask = label == k
        if mask.any():
            rows[PATTERN_NAMES[k]] = {"p_other_defect": float(rest[mask].mean()), "wafers": int(mask.sum())}
    good = label == 0
    rows["none"] = {"p_other_defect": float(rest[good].mean()), "wafers": int(good.sum())}
    ordered = sorted(rows.items(), key=lambda kv: kv[1]["p_other_defect"])
    ax = axes[1]
    ys = np.arange(len(ordered))
    colors = [plotstyle.MUTED if name == "none" else plotstyle.SERIES[0] for name, _ in ordered]
    ax.barh(ys, [v["p_other_defect"] for _, v in ordered], color=colors)
    for y, (_, v) in zip(ys, ordered, strict=True):
        ax.text(v["p_other_defect"], y, f" {v['p_other_defect']:.1%}  (n={v['wafers']:,})", va="center", fontsize=9, color=plotstyle.INK_2)
    ax.set_yticks(ys, [name for name, _ in ordered])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("같은 상자 나머지 24장 중 불량 비율")
    ax.set_title("웨이퍼 i의 패턴별 같은 상자 나머지 불량률 (라벨 기준)")
    plotstyle.save(fig, out / "fig_conditional.png")
    return rows


def plot_order_offset(defect: npt.NDArray[np.bool_], out: Path, seed: int = 0) -> dict[str, list[float]]:
    n = defect.shape[1]
    offsets = np.arange(1, n)
    by_index = [float(defect[:, k:][defect[:, :-k]].mean()) for k in offsets]
    rng = np.random.default_rng(seed)
    shuffled = np.take_along_axis(defect, rng.permuted(np.tile(np.arange(n), (defect.shape[0], 1)), axis=1), axis=1)
    by_random = [float(shuffled[:, k:][shuffled[:, :-k]].mean()) for k in offsets]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(offsets, by_index, color=plotstyle.SERIES[0], marker="o", markersize=4, label="waferIndex 순서")
    ax.plot(offsets, by_random, color=plotstyle.SERIES[1], marker="s", markersize=4, label="상자마다 무작위로 섞은 순서")
    ax.axhline(float(defect.mean()), color=plotstyle.MUTED, linestyle="--", linewidth=1.2, label="P(불량)")
    ax.set_xlabel("웨이퍼 간격 k")
    ax.set_ylabel("P(웨이퍼 i+k 불량 | 웨이퍼 i 불량)")
    ax.set_ylim(0, 1)
    ax.set_title("웨이퍼 순서에 따른 불량 상관 (라벨 기준)")
    ax.legend(fontsize=9)
    plotstyle.save(fig, out / "fig_order_offset.png")
    return {"index_order": by_index, "random_order": by_random}


def plot_map_sizes(frame: pd.DataFrame, out: Path) -> dict[str, float]:
    shapes = frame.groupby(["height", "width"]).size().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].hist(frame["n_die"], bins=np.logspace(np.log10(max(frame["n_die"].min(), 1)), np.log10(frame["n_die"].max()), 50), color=plotstyle.SERIES[0])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("웨이퍼당 die 수 (로그)")
    axes[0].set_ylabel("웨이퍼 수")
    axes[0].set_title(f"웨이퍼맵 크기 분포 (서로 다른 맵 크기 {shapes.size}종)")
    top = shapes.head(12)
    axes[1].barh([f"{h}x{w}" for h, w in top.index][::-1], top.values[::-1], color=plotstyle.SERIES[0])
    axes[1].set_xlabel("웨이퍼 수")
    axes[1].set_title("가장 흔한 맵 크기 12종 (세로x가로 die)")
    plotstyle.save(fig, out / "fig_map_size.png")
    return {
        "distinct_shapes": int(shapes.size),
        "top_shape_share": float(shapes.iloc[0] / len(frame)),
        "die_count_median": float(frame["n_die"].median()),
        "die_count_min": float(frame["n_die"].min()),
        "die_count_max": float(frame["n_die"].max()),
    }


def plot_fail_rate(frame: pd.DataFrame, threshold: float, out: Path) -> dict[str, dict[str, float]]:
    groups = [("라벨 없음", frame.loc[frame["label"] == LABEL_UNLABELED, "fail_rate"].to_numpy())]
    groups += [(PATTERN_NAMES[k], frame.loc[frame["label"] == k, "fail_rate"].to_numpy()) for k in range(len(PATTERN_NAMES))]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    parts = ax.boxplot([g for _, g in groups], tick_labels=[name for name, _ in groups], showfliers=False, patch_artist=True, widths=0.6)
    for i, box in enumerate(parts["boxes"]):
        box.set_facecolor(plotstyle.MUTED if i < 2 else plotstyle.SERIES[0])
        box.set_alpha(0.85)
        box.set_edgecolor("white")
    for median in parts["medians"]:
        median.set_color(plotstyle.INK)
    ax.axhline(threshold, color=plotstyle.NEGATIVE, linestyle="--", linewidth=1.2, label=f"die 불량률 임계값 {threshold:.2f}")
    ax.set_ylabel("웨이퍼의 die 불량률")
    ax.set_title("패턴 라벨별 die 불량률 (상자: 25~75%, 수염: 1.5 IQR)")
    ax.legend(fontsize=9, loc="upper left")
    plt.setp(ax.get_xticklabels(), rotation=20)
    plotstyle.save(fig, out / "fig_failrate_by_label.png")
    return {name: {"median": float(np.median(g)), "p90": float(np.quantile(g, 0.9)), "n": int(g.size)} for name, g in groups}


def plot_pattern_examples(store: WaferStore, out: Path, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    cmap = ListedColormap(list(plotstyle.WAFER_COLORS))
    fig, axes = plt.subplots(1, len(PATTERN_NAMES), figsize=(2.0 * len(PATTERN_NAMES), 2.4))
    for k, ax in enumerate(axes):
        candidates = np.flatnonzero((store.label == k) & (store.n_die > 400))
        i = int(rng.choice(candidates))
        ax.imshow(store.wafer_map(i), cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(PATTERN_NAMES[k], fontsize=11)
        ax.axis("off")
    plotstyle.save(fig, out / "fig_pattern_examples.png")


def plot_example_lot(store: WaferStore, lot_ids: npt.NDArray[np.int64], defect: npt.NDArray[np.bool_], out: Path) -> int:
    counts = defect.sum(axis=1)
    candidates = np.flatnonzero((counts >= 8) & (counts <= 17))
    pick = int(candidates[len(candidates) // 2])
    lot = int(lot_ids[pick])
    rows = np.flatnonzero(store.lot == lot)
    rows = rows[np.argsort(store.wafer_index[rows])]
    cmap = ListedColormap(list(plotstyle.WAFER_COLORS))
    fig, axes = plt.subplots(3, 9, figsize=(14, 5.2))
    for ax in axes.ravel():
        ax.axis("off")
    for j, i in enumerate(rows):
        ax = axes.ravel()[j]
        ax.imshow(store.wafer_map(int(i)), cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        name = PATTERN_NAMES[int(store.label[i])]
        ax.set_title(f"#{int(store.wafer_index[i])} {name}", fontsize=9, color=plotstyle.NEGATIVE if store.label[i] > 0 else plotstyle.INK_2)
    fig.suptitle(f"한 상자({store.lot_names[lot]})의 웨이퍼 25장: 불량 {int(counts[pick])}장", fontsize=13, fontweight="bold")
    plotstyle.save(fig, out / "fig_example_lot.png")
    return lot


def write_markdown(summary: dict[str, object], out: Path) -> None:
    corr = summary["correlation"]
    assert isinstance(corr, dict)
    lines = [
        "| 항목 | 라벨 기준 (전부 라벨된 25장 로트) | die 불량률 > 0.2 기준 (25장 로트) |",
        "| --- | --- | --- |",
    ]
    keys = [
        ("lots", "로트 수", "{:,}"),
        ("p_defect", "P(불량 웨이퍼)", "{:.3f}"),
        ("p_defect_given_same_lot_defect", "P(불량 \\| 같은 로트 다른 웨이퍼 불량)", "{:.3f}"),
        ("lift", "상승 배수", "{:.2f}x"),
        ("p_next_given_defect_index_order", "P(다음 번호 웨이퍼 불량 \\| 불량)", "{:.3f}"),
        ("p_lot_zero_observed", "불량 0장 로트 비율 (실제)", "{:.3f}"),
        ("p_lot_zero_binomial", "불량 0장 로트 비율 (이항분포 예측)", "{:.3f}"),
        ("p_lot_all_observed", "25장 모두 불량인 로트 비율", "{:.3f}"),
        ("variance_ratio_vs_binomial", "로트 불량 장수 분산 / 이항분산", "{:.1f}"),
        ("icc", "급내상관 ICC = 1/(a+b+1)", "{:.3f}"),
        ("defective_lot_fraction", "불량 1장 이상 로트 비율", "{:.3f}"),
    ]
    for key, name, fmt in keys:
        lines.append(f"| {name} | {fmt.format(corr['label'][key])} | {fmt.format(corr['failrate'][key])} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "eda")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    plotstyle.apply()
    store = WaferStore.open()
    frame = wafer_frame(store)
    summary: dict[str, object] = {
        "wafers": len(store),
        "lots": store.n_lots,
        "labeled_wafers": int((store.label != LABEL_UNLABELED).sum()),
        "lot_size": plot_lot_sizes(frame, out),
        "labels": plot_label_coverage(frame, out),
        "map_size": plot_map_sizes(frame, out),
    }
    label_defect, label_label, label_lots = lot_matrix(store, "label")
    fail_defect, _, _ = lot_matrix(store, "failrate")
    titles = {
        "label": f"라벨 기준 (패턴 있음 = 불량, {label_defect.shape[0]:,}개 상자)",
        "failrate": f"die 불량률 > {SETTINGS['failrate'].threshold} 기준 ({fail_defect.shape[0]:,}개 상자)",
    }
    matrices = {"label": label_defect, "failrate": fail_defect}
    correlation = {name: correlation_summary(m) for name, m in matrices.items()}
    summary["correlation"] = correlation
    plot_defects_per_lot(matrices, titles, out)
    summary["pattern_conditional"] = plot_conditional(correlation, titles, label_defect, label_label, out)
    summary["order_offset"] = plot_order_offset(label_defect, out)
    summary["fail_rate_by_label"] = plot_fail_rate(frame, SETTINGS["failrate"].threshold, out)
    plot_pattern_examples(store, out)
    summary["example_lot"] = plot_example_lot(store, label_lots, label_defect, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_markdown(summary, out)
    print(json.dumps(correlation, indent=2))


if __name__ == "__main__":
    main()
