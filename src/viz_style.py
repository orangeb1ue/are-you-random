"""Unified publication-grade Matplotlib/Seaborn styling with crisp CJK + English rendering."""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Colorblind-safe Okabe-Ito inspired academic palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#5A6772",
    "light_gray": "#E6EAEE",
    "dark_text": "#1F2933",
}

BOT_SHORT_ZH = {
    "prev_move_positive": "L1: 自转移(+)",
    "prev_move_negative": "L1: 自转移(−)",
    "opponent_prev_move_positive": "L2: 对手转移(+)",
    "opponent_prev_move_nil": "L2: 对手模仿(0)",
    "win_nil_lose_positive": "L3: 胜负条件A",
    "win_positive_lose_negative": "L3: 胜负条件B",
    "outcome_transition_dual_dependency": "L4: 双重依赖",
    "human_dyad": "人类vs人类",
}


def setup_publication_style() -> None:
    """Configure Matplotlib for clean, projection-ready academic figures with CJK support."""
    # Register Noto Sans CJK SC explicitly if present
    noto_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for p in noto_paths:
        if Path(p).exists():
            font_manager.fontManager.addfont(p)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "SimHei",
                "PingFang SC",
                "WenQuanYi Zen Hei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelsize": 11,
            "axes.labelcolor": "#1E293B",
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    """Export figure in high-res PNG (300 DPI), vector PDF, and vector SVG."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
