from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

SERIES: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
ACCENT = "#2563EB"
NEGATIVE = "#e34948"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#9a9993"
GRID = "#e6e5e0"
WAFER_COLORS: tuple[str, str, str] = ("#ffffff", "#c9d8ee", "#e34948")


def apply() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Pretendard", "Apple SD Gothic Neo", "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "lines.linewidth": 2.0,
            "axes.unicode_minus": False,
        }
    )


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
