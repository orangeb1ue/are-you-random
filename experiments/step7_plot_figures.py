"""Step 7: Publication Figure Suite (fig01–fig13) with Individual Figure Functions & CLI.

Every figure lives in its own named function (`plot_fig01_*` .. `plot_fig13_*`) and is
registered in `FIGURE_SPECS` along with its exact input result files.

Examples:
  python experiments/step7_plot_figures.py --list
  python experiments/step7_plot_figures.py --fig fig04 fig10
  python experiments/step7_plot_figures.py --group core
  python experiments/step7_plot_figures.py --group deepening
  python experiments/step7_plot_figures.py --group all
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data_loader import BOT_STRATEGY_ORDER
from src.metrics import calibration_curve_data

plt = None
sns = None
BOT_SHORT_ZH: dict = {}
PALETTE: dict = {}
save_figure = None
setup_publication_style = None


def _ensure_plotting_deps() -> None:
    global plt, sns, BOT_SHORT_ZH, PALETTE, save_figure, setup_publication_style
    if plt is None:
        import matplotlib.pyplot as _plt
        import seaborn as _sns
        from src.viz_style import (
            BOT_SHORT_ZH as _BOT_SHORT_ZH,
            PALETTE as _PALETTE,
            save_figure as _save_figure,
            setup_publication_style as _setup_publication_style,
        )

        plt = _plt
        sns = _sns
        BOT_SHORT_ZH = _BOT_SHORT_ZH
        PALETTE = _PALETTE
        save_figure = _save_figure
        setup_publication_style = _setup_publication_style


class FigureContext:
    """Lazy cached loader for result CSVs/JSONs shared across figure functions."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        self.res_dir = root / "results"
        self.preds_dir = self.res_dir / "preds"
        self.proc_dir = root / "data" / "processed"
        self.fig_dir = root / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, object] = {}

    def csv(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = pd.read_csv(self.res_dir / name)
        return self._cache[name]  # type: ignore[return-value]

    def json(self, name: str) -> dict:
        if name not in self._cache:
            with open(self.res_dir / name, "r", encoding="utf-8") as f:
                self._cache[name] = json.load(f)
        return self._cache[name]  # type: ignore[return-value]


@dataclass(frozen=True)
class FigureSpec:
    fig_id: str
    stem: str
    group: str
    title: str
    inputs: tuple[str, ...]
    plot_fn: Callable[[FigureContext], None]


def plot_fig01_behavior_landscape(ctx: FigureContext) -> None:
    """Generate `fig01_behavior_landscape`: Human behavior landscape: marginal illusion, WSLS & entropy."""
    fig_dir = ctx.fig_dir
    eda_p = ctx.csv("s1_player_eda_primary.csv")
    eda_d = ctx.csv("s1_player_eda_dyads.csv")
    print("Generating fig01_behavior_landscape...")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Round-1 Opening vs Overall Marginal Distribution
    ax = axes[0]
    moves_lbl = ["石头\n(Rock)", "布\n(Paper)", "剪刀\n(Scissors)"]
    x = np.arange(3)
    w = 0.20
    r1_p = eda_p[eda_p["round1_move"] >= 0]["round1_move"].value_counts(normalize=True).reindex([0, 1, 2]).values
    r1_d = eda_d[eda_d["round1_move"] >= 0]["round1_move"].value_counts(normalize=True).reindex([0, 1, 2]).values
    ov_p = [eda_p["p_rock"].mean(), eda_p["p_paper"].mean(), eda_p["p_scissors"].mean()]
    ov_d = [eda_d["p_rock"].mean(), eda_d["p_paper"].mean(), eda_d["p_scissors"].mean()]

    ax.bar(x - 1.5 * w, r1_p * 100, w, label="首轮 (人机 N=180)", color=PALETTE["navy"])
    ax.bar(x - 0.5 * w, r1_d * 100, w, label="首轮 (人人 N=103)", color=PALETTE["sky"])
    ax.bar(x + 0.5 * w, np.array(ov_p) * 100, w, label="全局300轮 (人机)", color=PALETTE["amber"])
    ax.bar(x + 1.5 * w, np.array(ov_d) * 100, w, label="全局300轮 (人人)", color=PALETTE["teal"])
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.2, label="均匀基准 (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels(moves_lbl)
    ax.set_ylabel("选择比例 (%)")
    ax.set_ylim(0, 63)
    ax.set_title("(a) 首轮显著偏差 vs. 全局近似均匀")
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Panel B: Outcome-Conditioned Transition Matrix (Human-vs-Human Dyads vs L4 Complex Bot)
    ax = axes[1]
    mat_d = np.array(
        [
            [eda_d["win_stay"].mean(), eda_d["win_up"].mean(), eda_d["win_down"].mean()],
            [eda_d["tie_stay"].mean(), eda_d["tie_up"].mean(), eda_d["tie_down"].mean()],
            [eda_d["loss_stay"].mean(), eda_d["loss_up"].mean(), eda_d["loss_down"].mean()],
        ]
    ) * 100
    sns.heatmap(
        mat_d,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=15,
        vmax=45,
        cbar_kws={"label": "条件转移概率 (%)"},
        xticklabels=["保持 (Stay 0)", "顺移 (Up +)", "逆移 (Down −)"],
        yticklabels=["赢后 (Win)", "平后 (Tie)", "输后 (Loss)"],
        ax=ax,
        linewidths=0.8,
    )
    ax.set_title("(b) 人类对人类博弈胜负条件转移矩阵")
    ax.set_xlabel("下一轮相对转移方向")

    # Panel C: Marginal Entropy vs Conditional Entropy across 7 bots + Dyads
    ax = axes[2]
    cats = BOT_STRATEGY_ORDER + ["human_dyad"]
    h_marg_vals = [eda_p[eda_p["bot_strategy"] == b]["h_marginal"].mean() for b in BOT_STRATEGY_ORDER] + [eda_d["h_marginal"].mean()]
    h_cond_vals = [eda_p[eda_p["bot_strategy"] == b]["h_given_both"].mean() for b in BOT_STRATEGY_ORDER] + [eda_d["h_given_both"].mean()]
    y_pos = np.arange(len(cats))
    ax.hlines(y_pos, h_cond_vals, h_marg_vals, color="#94A3B8", lw=2.2, zorder=2)
    ax.scatter(h_marg_vals, y_pos, color=PALETTE["amber"], s=65, zorder=3, label="边际熵 H(X)")
    ax.scatter(h_cond_vals, y_pos, color=PALETTE["blue"], s=65, zorder=3, label="条件熵 H(X_t|X_{t-1},Y_{t-1})")
    ax.axvline(np.log2(3.0), color="#DC2626", ls="--", lw=1.1, label="理论随机上限 (1.585 bits)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([BOT_SHORT_ZH[c] for c in cats], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("信息熵 (bits)")
    ax.set_xlim(0.45, 1.68)
    ax.set_title("(c) 边际随机假象与条件熵塌缩")
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("图1：人类石头剪刀布决策行为的统计结构与条件可预测性来源", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig01_behavior_landscape")


def _load_combined_leaderboard(ctx: FigureContext) -> pd.DataFrame:
    """Merge S2 (19 models) + S3 (15 models) + Fixed-Share (#35) into the full 35-model table."""
    s2_df = ctx.csv("s2_baseline_and_default_ml.csv")
    s3_df = ctx.csv("s3_tuned_ml_and_dl.csv")
    s5_meta = ctx.json("s5_innovations_summary.json")
    fs_m = s5_meta["fixed_share_test_metrics"]
    fs_row = pd.DataFrame(
        [
            {
                "model": "Fixed-Share Adaptive Meta (Ours)",
                "family": "Online-Meta",
                "frame": "Z3+Online",
                "test_acc": fs_m["accuracy"],
                "test_acc_ci_lo": fs_m["player_acc_ci95_lo"],
                "test_acc_ci_hi": fs_m["player_acc_ci95_hi"],
                "test_log_loss": fs_m["log_loss"],
                "test_ll_ci_lo": fs_m["player_ll_ci95_lo"],
                "test_ll_ci_hi": fs_m["player_ll_ci95_hi"],
                "test_brier": fs_m["brier_score"],
                "test_ece": fs_m["ece"],
            }
        ]
    )
    return pd.concat([s2_df, s3_df, fs_row], ignore_index=True)


def plot_fig02_model_benchmark(ctx: FigureContext) -> None:
    """Generate `fig02_model_benchmark`: Master 35-model benchmark (accuracy, log loss & 95% cluster CI)."""
    fig_dir = ctx.fig_dir
    print("Generating fig02_model_benchmark...")
    comb = _load_combined_leaderboard(ctx)

    selected_models = [
        "Uniform Random",
        "Player Online Frequency",
        "WSLS Heuristic Rule",
        "Markov-1 (Joint Own+Opp)",
        "Markov-2 (Joint Own+Opp)",
        "Variable-Order Markov (VMM-Z3)",
        "Online Individual VMM",
        "LogisticRegression (Default)",
        "LinearSVM-Calibrated (Default)",
        "RandomForest (Z3-Tuned)",
        "LogisticRegression (Z3-Tuned)",
        "Residual-MLP (Z3-Equiv)",
        "XGBoost (Abs-Tuned)",
        "LightGBM (Abs-Tuned)",
        "Causal-Transformer (Z3-Equiv)",
        "Causal-LSTM (Z3-Equiv)",
        "Causal-GRU (Z3-Equiv)",
        "XGBoost (Z3-Tuned)",
        "LightGBM (Z3-Tuned)",
        "Multi-Family Ensemble (Z3+TempCal)",
        "Fixed-Share Adaptive Meta (Ours)",
    ]
    sub_m = comb[comb["model"].isin(selected_models)].copy()
    # Fix Uniform Random theoretical expected accuracy = 1/3 for visual clarity (log_loss=1.0986 unchanged)
    sub_m.loc[sub_m["model"] == "Uniform Random", ["test_acc", "test_acc_ci_lo", "test_acc_ci_hi"]] = 1.0 / 3.0
    sub_m = sub_m.sort_values("test_log_loss", ascending=False).reset_index(drop=True)

    fam_colors = {
        "Baseline": "#64748B",
        "Markov": "#0EA5E9",
        "Online-Only": "#14B8A6",
        "Traditional-ML": "#F59E0B",
        "Tuned-ML": "#D97706",
        "Deep-Tabular": "#8B5CF6",
        "Deep-Sequence": "#2563EB",
        "Ensemble": "#059669",
        "Online-Meta": "#DC2626",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.8), sharey=True)
    y = np.arange(len(sub_m))
    colors = [fam_colors.get(f, PALETTE["navy"]) for f in sub_m["family"]]

    # Panel A: Test Accuracy with 95% cluster bootstrap CI
    ax = axes[0]
    ax.barh(y, sub_m["test_acc"] * 100, color=colors, alpha=0.86, height=0.68)
    ax.errorbar(
        sub_m["test_acc"] * 100,
        y,
        xerr=[
            (sub_m["test_acc"] - sub_m["test_acc_ci_lo"]).clip(lower=0) * 100,
            (sub_m["test_acc_ci_hi"] - sub_m["test_acc"]).clip(lower=0) * 100,
        ],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.1,
        capsize=2.5,
    )
    ax.axvline(33.33, color="#DC2626", ls="--", lw=1.0, alpha=0.8)
    ax.axvline(38.14, color="#64748B", ls=":", lw=1.1, alpha=0.9)
    for idx_r, row in sub_m.iterrows():
        ax.text(row["test_acc_ci_hi"] * 100 + 0.8, idx_r, f"{row['test_acc']*100:.1f}%", va="center", fontsize=8.4)
    ax.set_yticks(y)
    ax.set_yticklabels(sub_m["model"], fontsize=9.0)
    ax.set_xlabel("独立测试集准确率 Accuracy (%) [含95%玩家聚类置信区间]")
    ax.set_xlim(25, 86)
    ax.set_title("(a) 测试集分类准确率对比 (越高越好)")

    # Panel B: Test Log Loss with 95% cluster bootstrap CI
    ax = axes[1]
    ax.barh(y, sub_m["test_log_loss"], color=colors, alpha=0.86, height=0.68)
    ax.errorbar(
        sub_m["test_log_loss"],
        y,
        xerr=[
            (sub_m["test_log_loss"] - sub_m["test_ll_ci_lo"]).clip(lower=0),
            (sub_m["test_ll_ci_hi"] - sub_m["test_log_loss"]).clip(lower=0),
        ],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.1,
        capsize=2.5,
    )
    ax.axvline(np.log(3.0), color="#DC2626", ls="--", lw=1.0, alpha=0.8, label="均匀随机 (1.0986)")
    for idx_r, row in sub_m.iterrows():
        ax.text(row["test_ll_ci_hi"] + 0.015, idx_r, f"{row['test_log_loss']:.4f}", va="center", fontsize=8.4)
    ax.set_xlabel("独立测试集对数损失 Log Loss (nats) [越低越好]")
    ax.set_xlim(0.42, 1.24)
    ax.set_title("(b) 测试集概率质量 Log Loss 对比 (越低越好)")

    # Legend for families
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=c, label=k) for k, c in fam_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=8.8)
    fig.suptitle("图2：独立测试集（37名未见玩家，11,033轮）全模型家族性能阶梯对比", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig02_model_benchmark")


def plot_fig03_z3_equivariance_innovation(ctx: FigureContext) -> None:
    """Generate `fig03_z3_equivariance_innovation`: Z3 cyclic equivariance across architectures & sample efficiency."""
    fig_dir = ctx.fig_dir
    se_df = ctx.csv("s5_z3_sample_efficiency.csv")
    comb = _load_combined_leaderboard(ctx)
    print("Generating fig03_z3_equivariance_innovation...")
    pairs = [
        ("Logistic\nRegression", "LogisticRegression (Default)", "LogisticRegression (Z3-Equiv Default)"),
        ("Random\nForest", "RandomForest (Default)", "RandomForest (Z3-Equiv Default)"),
        ("LightGBM\n(Tuned)", "LightGBM (Abs-Tuned)", "LightGBM (Z3-Tuned)"),
        ("XGBoost\n(Tuned)", "XGBoost (Abs-Tuned)", "XGBoost (Z3-Tuned)"),
        ("Residual\nMLP", "Residual-MLP (Absolute)", "Residual-MLP (Z3-Equiv)"),
        ("Causal\nGRU", "Causal-GRU (Absolute)", "Causal-GRU (Z3-Equiv)"),
        ("Causal\nTransformer", "Causal-Transformer (Absolute)", "Causal-Transformer (Z3-Equiv)"),
    ]
    abs_ll, z3_ll, abs_acc, z3_acc, lbls = [], [], [], [], []
    for lbl, ma, mz in pairs:
        ra = comb[comb["model"] == ma]
        rz = comb[comb["model"] == mz]
        if len(ra) > 0 and len(rz) > 0:
            lbls.append(lbl)
            abs_ll.append(float(ra["test_log_loss"].iloc[0]))
            z3_ll.append(float(rz["test_log_loss"].iloc[0]))
            abs_acc.append(float(ra["test_acc"].iloc[0]) * 100)
            z3_acc.append(float(rz["test_acc"].iloc[0]) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    ax = axes[0]
    xp = np.arange(len(lbls))
    bw = 0.36
    ax.bar(xp - bw / 2, abs_ll, bw, label="标准绝对坐标系 (R/P/S)", color=PALETTE["slate"], alpha=0.82)
    ax.bar(xp + bw / 2, z3_ll, bw, label="Z3 循环群等变表示 (Stay/+/-)", color=PALETTE["blue"], alpha=0.92)
    for i in range(len(lbls)):
        diff = z3_ll[i] - abs_ll[i]
        ax.text(
            xp[i],
            max(abs_ll[i], z3_ll[i]) + 0.006,
            f"{diff:+.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#047857" if diff < 0 else "#C2410C",
            fontweight="bold",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(lbls, fontsize=8.8)
    ax.set_ylabel("测试集 Log Loss (越低越好)")
    ax.set_ylim(0.50, 0.775)
    ax.set_title("(a) 跨7类模型架构的 Z3 循环群等变一致性增益")
    ax.legend()

    ax = axes[1]
    se_agg = se_df.groupby("n_train_players").agg(
        abs_mean=("abs_ll", "mean"),
        abs_std=("abs_ll", "std"),
        z3_mean=("z3_ll", "mean"),
        z3_std=("z3_ll", "std"),
    ).reset_index()
    ax.errorbar(se_agg["n_train_players"], se_agg["abs_mean"], yerr=se_agg["abs_std"].fillna(0), marker="o", lw=2.2, color=PALETTE["slate"], label="LightGBM (绝对坐标系)")
    ax.errorbar(se_agg["n_train_players"], se_agg["z3_mean"], yerr=se_agg["z3_std"].fillna(0), marker="s", lw=2.2, color=PALETTE["blue"], label="LightGBM (Z3循环群等变)")
    ax.set_xlabel("训练集玩家数量 (N_train players)")
    ax.set_ylabel("独立测试集 Log Loss (越低越好)")
    ax.set_title("(b) 样本效率曲线：Z3对称性在低样本下优势更大")
    ax.legend()

    fig.suptitle("图3：自主创新一 —— Z3 循环群等变表示对泛化性能与样本效率的提升", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig03_z3_equivariance_innovation")


def plot_fig04_optuna_and_dl_convergence(ctx: FigureContext) -> None:
    """Generate `fig04_optuna_and_dl_convergence`: Optuna hyperparameter optimization, L2 curve & DL convergence."""
    fig_dir = ctx.fig_dir
    lr_tune = ctx.csv("s3_tune_lr_z3.csv")
    opt_lgb = ctx.csv("s3_optuna_lgbm_z3.csv")
    opt_xgb = ctx.csv("s3_optuna_xgb_z3.csv")
    dl_hist = ctx.json("s3_dl_histories.json")
    print("Generating fig04_optuna_and_dl_convergence...")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Optuna Optimization Trajectory
    ax = axes[0]
    ax.scatter(opt_lgb["trial"] + 1, opt_lgb["cv_log_loss"], color=PALETTE["sky"], alpha=0.6, s=26, label="LightGBM-Z3 单次试验")
    ax.plot(opt_lgb["trial"] + 1, opt_lgb["cv_log_loss"].cummin(), color=PALETTE["blue"], lw=2.2, label="LightGBM-Z3 历史最优")
    ax.scatter(opt_xgb["trial"] + 1, opt_xgb["cv_log_loss"], color="#FDBA74", alpha=0.65, s=26, label="XGBoost-Z3 单次试验")
    ax.plot(opt_xgb["trial"] + 1, opt_xgb["cv_log_loss"].cummin(), color=PALETTE["vermilion"], lw=2.2, label="XGBoost-Z3 历史最优")
    ax.set_xlabel("Optuna TPE 迭代次数 (Trial)")
    ax.set_ylabel("Dev 组交叉验证 Log Loss")
    ax.set_title("(a) Optuna 贝叶斯超参数优化收敛轨迹")
    ax.legend(fontsize=8)

    # Panel B: Logistic Regression Regularization Sensitivity (C)
    ax = axes[1]
    ax.semilogx(lr_tune["C"], lr_tune["cv_log_loss"], marker="o", lw=2.2, color=PALETTE["navy"])
    best_i = int(lr_tune["cv_log_loss"].idxmin())
    ax.scatter([lr_tune.loc[best_i, "C"]], [lr_tune.loc[best_i, "cv_log_loss"]], color="#DC2626", s=90, zorder=5, label=f"最优 C={lr_tune.loc[best_i, 'C']}")
    ax.set_xlabel("正则化强度参数 C (对数坐标)")
    ax.set_ylabel("Dev 组交叉验证 Log Loss")
    ax.set_title("(b) 线性模型正则化超参数敏感性曲线")
    ax.legend()

    # Panel C: PyTorch Deep Models Train/Val Convergence Curves
    ax = axes[2]
    dl_plot_map = [
        ("ResidualMLP_Z3", "Residual-MLP (Z3)", PALETTE["purple"]),
        ("CausalGRU_Z3", "Causal-GRU (Z3)", PALETTE["blue"]),
        ("CausalLSTM_Z3", "Causal-LSTM (Z3)", PALETTE["teal"]),
        ("CausalTransformer_Z3", "Causal-Transformer (Z3)", PALETTE["vermilion"]),
    ]
    for key, lbl, col in dl_plot_map:
        if key in dl_hist:
            hdf = pd.DataFrame(dl_hist[key])
            ax.plot(hdf["epoch"], hdf["val_loss"], lw=2.0, color=col, label=f"{lbl} Val")
            ax.plot(hdf["epoch"], hdf["train_loss"], lw=1.1, ls="--", color=col, alpha=0.45)
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("交叉熵损失 (实线=验证集, 虚线=训练集)")
    ax.set_title("(c) 深度神经网络与序列模型收敛及早停曲线")
    ax.legend(fontsize=8)

    fig.suptitle("图4：模型超参数优化轨迹、正则化敏感性与深度学习收敛分析", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig04_optuna_and_dl_convergence")


def plot_fig05_null_controls_and_ablations(ctx: FigureContext) -> None:
    """Generate `fig05_null_controls_and_ablations`: Null controls, memory window sweep & feature-group ablations."""
    fig_dir = ctx.fig_dir
    null_df = ctx.csv("s4_null_controls.csv")
    win_df = ctx.csv("s4_window_sweep.csv")
    abl_df = ctx.csv("s4_feature_ablations.csv")
    print("Generating fig05_null_controls_and_ablations...")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # Panel A: Synthetic Null Controls vs Real Human
    ax = axes[0]
    short_null = [
        "真实人类\nOnline Freq",
        "真实人类\nLightGBM-Z3",
        "时间打乱对照\nOnline Freq",
        "时间打乱对照\nLightGBM-Z3",
        "均匀随机合成\nOnline Freq",
        "均匀随机合成\nLightGBM-Z3",
    ]
    c_null = [PALETTE["amber"], PALETTE["blue"], "#94A3B8", "#64748B", "#CBD5E1", "#94A3B8"]
    x_n = np.arange(len(null_df))
    bars = ax.bar(x_n, null_df["accuracy"] * 100, color=c_null, width=0.62)
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.1, label="理论随机 (33.3%)")
    for b_obj, val in zip(bars, null_df["accuracy"] * 100):
        ax.text(b_obj.get_x() + b_obj.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_n)
    ax.set_xticklabels(short_null, fontsize=8.0)
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_ylim(0, 84)
    ax.set_title("(a) 合成随机与时间打乱对照 (防泄漏验证)")

    # Panel B: Memory Window Sweep W=1..20 (Pure Lag-Only, rounds >= 21)
    ax = axes[1]
    ax.plot(win_df["window_W"], win_df["accuracy"] * 100, marker="o", lw=2.3, color=PALETTE["blue"], label="准确率 Accuracy (%)")
    ax.fill_between(
        win_df["window_W"],
        win_df["player_acc_ci95_lo"] * 100,
        win_df["player_acc_ci95_hi"] * 100,
        color=PALETTE["sky"],
        alpha=0.22,
    )
    ax.set_xlabel("纯历史记忆窗口长度 W (轮数，固定评估 t≥21)")
    ax.set_ylabel("测试集准确率 (%)", color=PALETTE["blue"])
    ax.set_xticks(win_df["window_W"])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(win_df["window_W"], win_df["log_loss"], marker="s", ls="--", lw=2.0, color=PALETTE["vermilion"], label="Log Loss")
    ax2.set_ylabel("测试集 Log Loss (nats)", color=PALETTE["vermilion"])
    ax.set_title("(b) 人类决策记忆窗口长度敏感性与饱和效应")

    # Panel C: Feature-Group Ablation Ladder
    ax = axes[2]
    inc = abl_df.iloc[:6].copy()
    inc_labels = [
        "G1 仅自身历史",
        "G1+G3 自身+胜负",
        "G2a 仅对手原始",
        "G1+G2a+G3 (无ToM)",
        "+ G2b 因果ToM",
        "全特征 (+G5 滞后RT)",
    ]
    y_a = np.arange(len(inc))
    ax.barh(y_a, inc["accuracy"] * 100, color=[PALETTE["slate"], PALETTE["amber"], PALETTE["sky"], PALETTE["teal"], PALETTE["blue"], PALETTE["navy"]], height=0.6)
    for i, val in enumerate(inc["accuracy"] * 100):
        ax.text(val + 0.8, i, f"{val:.1f}% ({inc['log_loss'].iloc[i]:.3f})", va="center", fontsize=8.3)
    ax.set_yticks(y_a)
    ax.set_yticklabels(inc_labels, fontsize=8.6)
    ax.set_xlabel("测试集准确率 (%) [括号内为 Log Loss]")
    ax.set_xlim(35, 89)
    ax.set_title("(c) 增量特征组消融：预测信号的来源分解")

    fig.suptitle("图5：严格对照实验、记忆窗口饱和分析与特征组消融研究", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig05_null_controls_and_ablations")


def plot_fig06_rational_predictability_paradox(ctx: FigureContext) -> None:
    """Generate `fig06_rational_predictability_paradox`: Rational predictability paradox & Human-vs-Human external validation."""
    fig_dir = ctx.fig_dir
    eda_p = ctx.csv("s1_player_eda_primary.csv")
    bot_oof_df = ctx.csv("s4_all183_by_bot_strategy.csv")
    all183_pm = ctx.csv("s4_all183_player_oof_metrics.csv")
    dyads_val_df = ctx.csv("s4_dyads_external_validation.csv")
    s5_meta = ctx.json("s5_innovations_summary.json")
    print("Generating fig06_rational_predictability_paradox...")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Predictability across 7 Bot Strategies + External Human-vs-Human Dyads
    ax = axes[0]
    d_freq = dyads_val_df[(dyads_val_df["model"] == "Player Online Frequency") & (dyads_val_df["scope"] == "ZeroShot-All53Dyad")].iloc[0]
    d_zs = dyads_val_df[(dyads_val_df["model"] == "LightGBM-Z3 (Zero-Shot from Bot)")].iloc[0]
    d_in = dyads_val_df[(dyads_val_df["model"] == "LightGBM-Z3 (5-Fold Dyad-CV All53)")].iloc[0]

    labels_b = [BOT_SHORT_ZH[b] for b in BOT_STRATEGY_ORDER] + ["人人博弈\n(零样本迁移)", "人人博弈\n(域内5折CV)"]
    freq_accs = list(bot_oof_df["freq_acc"].values * 100) + [d_freq["accuracy"] * 100, d_freq["accuracy"] * 100]
    ml_accs = list(bot_oof_df["lgbm_z3_acc"].values * 100) + [d_zs["accuracy"] * 100, d_in["accuracy"] * 100]
    ml_lo = list(bot_oof_df["lgbm_z3_acc_ci_lo"].values * 100) + [d_zs["player_acc_ci95_lo"] * 100, d_in["player_acc_ci95_lo"] * 100]
    ml_hi = list(bot_oof_df["lgbm_z3_acc_ci_hi"].values * 100) + [d_zs["player_acc_ci95_hi"] * 100, d_in["player_acc_ci95_hi"] * 100]

    xb = np.arange(len(labels_b))
    bw = 0.36
    ax.bar(xb - bw / 2, freq_accs, bw, color=PALETTE["amber"], alpha=0.82, label="个人历史频率基准")
    bar_cols = [PALETTE["blue"]] * 4 + [PALETTE["teal"]] * 2 + [PALETTE["vermilion"]] + [PALETTE["purple"], PALETTE["navy"]]
    ax.bar(xb + bw / 2, ml_accs, bw, color=bar_cols, alpha=0.92, label="机器学习预测 (OOF/Dyad)")
    ax.errorbar(
        xb + bw / 2,
        ml_accs,
        yerr=[np.clip(np.array(ml_accs) - np.array(ml_lo), 0, None), np.clip(np.array(ml_hi) - np.array(ml_accs), 0, None)],
        fmt="none",
        ecolor="#1E293B",
        lw=1.1,
        capsize=2.5,
    )
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.1, label="均匀随机 (33.3%)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, rotation=24, ha="right", fontsize=8.4)
    ax.set_ylabel("样本外预测准确率 (%)")
    ax.set_ylim(20, 96)
    ax.set_title("(a) 跨7种对手复杂度及人类对人类外部验证准确率")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel B: Scatter of Human Win Rate vs ML Predictability across all 183 players
    ax = axes[1]
    par = eda_p.merge(all183_pm[["player_id", "accuracy", "log_loss"]], on="player_id")
    tier_map = {
        "prev_move_positive": "L1 简单自转移",
        "prev_move_negative": "L1 简单自转移",
        "opponent_prev_move_positive": "L2 对手转移",
        "opponent_prev_move_nil": "L2 对手转移",
        "win_nil_lose_positive": "L3 胜负条件",
        "win_positive_lose_negative": "L3 胜负条件",
        "outcome_transition_dual_dependency": "L4 双重依赖",
    }
    tier_cols = {
        "L1 简单自转移": PALETTE["blue"],
        "L2 对手转移": PALETTE["sky"],
        "L3 胜负条件": PALETTE["teal"],
        "L4 双重依赖": PALETTE["vermilion"],
    }
    par["tier"] = par["bot_strategy"].map(tier_map)
    for t_name, t_col in tier_cols.items():
        sub_t = par[par["tier"] == t_name]
        ax.scatter(sub_t["win_rate"] * 100, sub_t["accuracy"] * 100, c=t_col, s=42, alpha=0.82, edgecolors="white", lw=0.4, label=f"{t_name} (n={len(sub_t)})")

    # Linear regression trend line
    z_fit = np.polyfit(par["win_rate"] * 100, par["accuracy"] * 100, 1)
    xs = np.linspace(22, 90, 100)
    ax.plot(xs, np.polyval(z_fit, xs), color="#1E293B", ls="--", lw=1.8)
    r_p = s5_meta["paradox_correlation"]["pearson_r"]
    p_p = s5_meta["paradox_correlation"]["pearson_p"]
    rho_p = s5_meta["paradox_correlation"]["spearman_rho"]
    ax.text(
        25,
        89,
        f"理性可预测性悖论 (N=183)\nPearson r = {r_p:.3f}\nSpearman ρ = {rho_p:.3f}\n(p = {p_p:.1e})",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.axhline(33.33, color="#DC2626", ls=":", lw=1.0)
    ax.axvline(33.33, color="#DC2626", ls=":", lw=1.0)
    ax.set_xlabel("人类玩家对局胜率 Win Rate (%)")
    ax.set_ylabel("机器学习样本外预测准确率 (%)")
    ax.set_xlim(20, 93)
    ax.set_ylim(25, 98)
    ax.set_title("(b) 人类越“聪明”赢越多，自身出拳反而越可预测")
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("图6：核心科学发现 —— “理性可预测性悖论”与跨领域人类博弈外部验证", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig06_rational_predictability_paradox")


def plot_fig07_aha_changepoint_dynamics(ctx: FigureContext) -> None:
    """Generate `fig07_aha_changepoint_dynamics`: Aha! moment insight changepoint aligned trajectories."""
    fig_dir = ctx.fig_dir
    aha_aligned = ctx.csv("s5_aha_aligned_trajectories.csv")
    s5_meta = ctx.json("s5_innovations_summary.json")
    print("Generating fig07_aha_changepoint_dynamics...")
    if len(aha_aligned) > 0:
        aha_grp = aha_aligned.groupby("rel_round").agg(
            win_mean=("win", "mean"),
            win_se=("win", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
            acc_mean=("ml_correct", "mean"),
            acc_se=("ml_correct", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
            rt_mean=("log_rt_centered", "mean"),
            rt_se=("log_rt_centered", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        ).reset_index()

        # Smooth slightly with 3-round rolling mean for clean visual trend while keeping raw points
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True)
        rt_x = aha_grp["rel_round"].values
        n_aha = s5_meta["aha_summary"]["n_aha_players"]

        # Panel 1: Win Rate
        ax = axes[0]
        ax.plot(rt_x, aha_grp["win_mean"] * 100, color=PALETTE["teal"], lw=2.2)
        ax.fill_between(rt_x, (aha_grp["win_mean"] - 1.96 * aha_grp["win_se"]) * 100, (aha_grp["win_mean"] + 1.96 * aha_grp["win_se"]) * 100, color=PALETTE["teal"], alpha=0.2)
        ax.axvline(0, color="#DC2626", ls="--", lw=1.4, label="顿悟变点 τ*")
        ax.axhline(33.33, color="#64748B", ls=":", lw=1.0)
        ax.set_ylabel("人类胜率 (%)")
        ax.set_title(f"(a) 顿悟时刻前后人类胜率阶跃跃升 (检测到 N={n_aha} 名顿悟玩家)")
        ax.legend(loc="upper left")

        # Panel 2: ML Predictability
        ax = axes[1]
        ax.plot(rt_x, aha_grp["acc_mean"] * 100, color=PALETTE["blue"], lw=2.2)
        ax.fill_between(rt_x, (aha_grp["acc_mean"] - 1.96 * aha_grp["acc_se"]) * 100, (aha_grp["acc_mean"] + 1.96 * aha_grp["acc_se"]) * 100, color=PALETTE["blue"], alpha=0.2)
        ax.axvline(0, color="#DC2626", ls="--", lw=1.4)
        ax.set_ylabel("ML 样本外准确率 (%)")
        ax.set_title("(b) 机器学习可预测性与人类顿悟同步突变")

        # Panel 3: Centered Log Reaction Time
        ax = axes[2]
        ax.plot(rt_x, aha_grp["rt_mean"], color=PALETTE["vermilion"], lw=2.2)
        ax.fill_between(rt_x, aha_grp["rt_mean"] - 1.96 * aha_grp["rt_se"], aha_grp["rt_mean"] + 1.96 * aha_grp["rt_se"], color=PALETTE["vermilion"], alpha=0.2)
        ax.axvline(0, color="#DC2626", ls="--", lw=1.4)
        ax.axhline(0.0, color="#64748B", ls=":", lw=1.0)
        ax.set_ylabel("相对反应时 Δlog(RT)")
        ax.set_xlabel("相对顿悟变点的轮次偏移 (t − τ*)")
        p_rt = s5_meta["aha_summary"]["pre_vs_post_tests"].get("log_rt_centered", {}).get("wilcoxon_p", 1.0)
        ax.set_title(f"(c) 反应时动态：变点附近先升后降（前后配对 Wilcoxon p={p_rt:.2e}；基线漂移控制见图13）")

        fig.suptitle("图7：行为策略突变变点 (Regime Shift / 候选 Aha! 时刻) 的检测与多模态对齐轨迹", fontsize=12.8, fontweight="bold", y=0.995)
        plt.tight_layout()
        save_figure(fig, fig_dir, "fig07_aha_changepoint_dynamics")


def plot_fig08_online_adaptation_meta(ctx: FigureContext) -> None:
    """Generate `fig08_online_adaptation_meta`: Fixed-Share online adaptive meta-predictor & expert weight evolution."""
    fig_dir = ctx.fig_dir
    online_traj = ctx.csv("s5_online_adaptation_trajectory.csv")
    print("Generating fig08_online_adaptation_meta...")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    rm = online_traj["round_mid"].values

    ax = axes[0]
    ax.plot(rm, online_traj["Player_Online_Freq_acc"] * 100, ls=":", lw=1.8, color="#64748B", label="个人在线频率")
    ax.plot(rm, online_traj["Online_Indiv_VMM_acc"] * 100, marker="^", ms=4.5, lw=1.8, color=PALETTE["amber"], label="纯个体在线 VMM (冷启动慢)")
    ax.plot(rm, online_traj["Pop_LGBM_Z3_acc"] * 100, marker="s", ms=4.5, lw=1.9, color=PALETTE["teal"], label="群体零样本 LightGBM-Z3")
    ax.plot(rm, online_traj["Pop_GRU_Z3_acc"] * 100, marker="d", ms=4.5, lw=1.9, color=PALETTE["blue"], label="群体零样本 Causal-GRU-Z3")
    ax.plot(rm, online_traj["FixedShare_Meta_acc"] * 100, marker="o", ms=5.5, lw=2.6, color="#DC2626", label="Fixed-Share 自适应元预测器 (Ours)")
    ax.set_xlabel("博弈进程轮次 (每20轮分箱中心)")
    ax.set_ylabel("测试集预测准确率 (%)")
    ax.set_ylim(30, 84)
    ax.set_title("(a) 300轮博弈进程中的冷启动至热启动动态适应")
    ax.legend(fontsize=8.3, loc="lower right")

    ax = axes[1]
    w_cols = [c for c in online_traj.columns if c.startswith("w_")]
    w_labels = {
        "w_Pop_LGBM_Z3": "群体 LightGBM-Z3",
        "w_Pop_GRU_Z3": "群体 Causal-GRU-Z3",
        "w_Pop_Transformer_Z3": "群体 Transformer-Z3",
        "w_Online_Indiv_VMM": "个体在线 VMM",
        "w_Online_FastForget": "个体快速遗忘专家",
    }
    w_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["purple"], PALETTE["amber"], PALETTE["vermilion"]]
    ax.stackplot(
        rm,
        [online_traj[c].values for c in w_cols],
        labels=[w_labels.get(c, c) for c in w_cols],
        colors=w_colors[: len(w_cols)],
        alpha=0.85,
    )
    ax.set_xlabel("博弈进程轮次")
    ax.set_ylabel("在线后验专家权重占比")
    ax.set_ylim(0, 1.0)
    ax.set_title("(b) Fixed-Share 元预测器在线专家权重演化")
    ax.legend(fontsize=8.3, loc="center right")

    fig.suptitle("图8：自主创新二 —— Fixed-Share 在线自适应元预测器的动态泛化与权重演化", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig08_online_adaptation_meta")


def plot_fig09_info_theory_and_calibration(ctx: FigureContext) -> None:
    """Generate `fig09_info_theory_and_calibration`: Information theory entropy bounds, calibration & confusion matrix."""
    preds_dir = ctx.preds_dir
    proc_dir = ctx.proc_dir
    fig_dir = ctx.fig_dir
    it_df = ctx.csv("s5_info_theory_vs_ml_primary.csv")
    print("Generating fig09_info_theory_and_calibration...")
    s2_te = np.load(preds_dir / "s2_test_probs.npz")
    s3_te = np.load(preds_dir / "s3_test_probs.npz")
    fs_te = np.load(preds_dir / "s5_fixed_share_test.npz")
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")
    abs_df = abs_df.merge(splits[["player_id", "split"]], on="player_id", how="left")
    te_mask = (abs_df["round_index"] >= 2) & (abs_df["is_valid_target"]) & (abs_df["split"] == "test")
    y_te = abs_df.loc[te_mask, "human_move"].values.astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Debiased 1st-order Conditional Entropy vs OOF ML Cross-Entropy (bits)
    ax = axes[0]
    ax.scatter(it_df["h_cond_both_debiased_bits"], it_df["oof_ml_ll_bits"], c=PALETTE["blue"], alpha=0.72, s=36, edgecolors="white", lw=0.4)
    lims = [0.25, 1.65]
    ax.plot(lims, lims, "r--", lw=1.4, label="1阶条件熵等值线 (y=x)")
    frac_below = (it_df["oof_ml_ll_bits"] < it_df["h_cond_both_debiased_bits"]).mean() * 100
    ax.text(0.30, 1.44, f"ML 突破1阶条件熵下界:\n{frac_below:.1f}% 玩家位于对角线下方\n(多步长程记忆红利)", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("去偏1阶条件熵 H(X_t|X_{t-1},Y_{t-1}) [bits]")
    ax.set_ylabel("ML 样本外交叉熵 Log Loss [bits]")
    ax.set_title("(a) 信息论条件熵边界 vs. 机器学习交叉熵")
    ax.legend(loc="lower right", fontsize=8.3)

    # Panel B: Reliability Diagram
    ax = axes[1]
    ax.plot([0.3, 1.0], [0.3, 1.0], "k--", lw=1.2, label="完美校准 (Ideal)")
    cal_models = [
        ("Online Individual VMM", s2_te["Online_Individual_VMM"], PALETTE["amber"], "^"),
        ("LightGBM (Z3-Tuned)", s3_te["LightGBM_Z3-Tuned"], PALETTE["teal"], "s"),
        ("Causal-GRU (Z3-Equiv)", s3_te["Causal-GRU_Z3-Equiv"], PALETTE["blue"], "d"),
        ("Fixed-Share Meta (Ours)", fs_te["probs"], "#DC2626", "o"),
    ]
    for lbl, pr, col, mk in cal_models:
        cdf = calibration_curve_data(y_te, pr, n_bins=10)
        cdf = cdf[cdf["count"] >= 20]
        ax.plot(cdf["mean_conf"], cdf["mean_acc"], marker=mk, lw=2.0, color=col, label=lbl)
    ax.set_xlabel("模型预测最大置信度")
    ax.set_ylabel("实际经验准确率")
    ax.set_xlim(0.32, 1.0)
    ax.set_ylim(0.32, 1.0)
    ax.set_title("(b) 概率预测可靠性校准曲线 (Reliability Diagram)")
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel C: Confusion Matrix of Best Model (Fixed-Share Meta)
    ax = axes[2]
    cm = confusion_matrix(y_te, fs_te["probs"].argmax(axis=1), labels=[0, 1, 2], normalize="true") * 100
    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=85,
        xticklabels=["石头 (R)", "布 (P)", "剪刀 (S)"],
        yticklabels=["石头 (R)", "布 (P)", "剪刀 (S)"],
        cbar_kws={"label": "行归一化召回率 (%)"},
        ax=ax,
        linewidths=0.8,
    )
    ax.set_xlabel("预测动作")
    ax.set_ylabel("真实动作")
    ax.set_title("(c) 最优模型测试集归一化混淆矩阵 (%)")

    fig.suptitle("图9：信息论预测边界、概率校准质量与三分类混淆矩阵分析", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig09_info_theory_and_calibration")


def plot_fig10_player_phenotyping_and_survey(ctx: FigureContext) -> None:
    """Generate `fig10_player_phenotyping_and_survey`: Unsupervised K=3 player phenotyping clusters & Survey Q4 validation."""
    fig_dir = ctx.fig_dir
    clust_df = ctx.csv("s5_player_clusters.csv")
    clust_summ = ctx.csv("s5_cluster_summary.csv")
    s5_meta = ctx.json("s5_innovations_summary.json")
    print("Generating fig10_player_phenotyping_and_survey...")
    c_names = {
        0: "群体0：理性策略剥削型",
        1: "群体1：惯性固守/偏置型",
        2: "群体2：类随机探索/启发型",
    }
    c_cols = {0: PALETTE["blue"], 1: PALETTE["amber"], 2: PALETTE["teal"]}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: 2D PCA cluster scatter
    ax = axes[0]
    for cid in [0, 1, 2]:
        sub_c = clust_df[clust_df["cluster_id"] == cid]
        ax.scatter(sub_c["pca_1"], sub_c["pca_2"], c=c_cols[cid], s=48, alpha=0.82, edgecolors="white", lw=0.4, label=f"{c_names[cid]} (n={len(sub_c)})")
    evr = s5_meta["cluster_meta"]["pca_explained_variance_ratio"]
    ax.set_xlabel(f"主成分 PC1 ({evr[0]*100:.1f}% 方差)")
    ax.set_ylabel(f"主成分 PC2 ({evr[1]*100:.1f}% 方差)")
    ax.set_title("(a) 183名玩家行为特征无监督聚类 (PCA投影)")
    ax.legend(fontsize=8.0, loc="best")

    # Panel B: Behavioral profile bar comparison
    ax = axes[1]
    prof_metrics = [
        ("win_rate_mean", "胜率"),
        ("oof_ml_acc_mean", "ML可预测率"),
        ("mi_both_mean", "互信息(bits)"),
        ("lz_complexity_norm_mean", "LZ复杂度"),
        ("win_stay_mean", "赢后保持率"),
        ("loss_stay_mean", "输后保持率"),
    ]
    xp = np.arange(len(prof_metrics))
    bw = 0.25
    for cid in [0, 1, 2]:
        row_c = clust_summ[clust_summ["cluster_id"] == cid].iloc[0]
        vals = [row_c[m] for m, _ in prof_metrics]
        ax.bar(xp + (cid - 1) * bw, vals, bw, color=c_cols[cid], alpha=0.88, label=f"群体 {cid}")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in prof_metrics], fontsize=8.0)
    ax.set_ylabel("均值指标值")
    ax.set_title("(b) 三类行为原型的多维特征画像（双路径可预测性）")
    ax.legend(fontsize=8.3)

    # Panel C: External Post-Hoc Survey Validation (Q4: Perceived Opponent Patterns!)
    ax = axes[2]
    q4_col = "survey_q4" if "survey_q4" in clust_df.columns else None
    if q4_col is not None:
        data_q4 = [clust_df.loc[clust_df["cluster_id"] == cid, q4_col].dropna().values for cid in [0, 1, 2]]
        bp = ax.boxplot(data_q4, patch_artist=True, tick_labels=["群体0\n策略剥削型", "群体1\n惯性固守型", "群体2\n类随机探索型"], widths=0.5)
        for patch, cid in zip(bp["boxes"], [0, 1, 2]):
            patch.set_facecolor(c_cols[cid])
            patch.set_alpha(0.75)
        kw_p = s5_meta["cluster_meta"]["kruskal_wallis_tests"].get("survey_q4", {}).get("p_value", 1.0)
        ax.set_ylabel("后测问卷评分（认为对手存在可预测规律）")
        ax.set_title(f"(c) 后测主观元认知外部验证 (Kruskal-Wallis p={kw_p:.2e})")

    fig.suptitle("图10：无监督玩家行为分型及其与后测主观认知问卷的外部效度验证", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig10_player_phenotyping_and_survey")


def plot_fig11_shap_interpretability(ctx: FigureContext) -> None:
    """Generate `fig11_shap_interpretability`: Exact TreeSHAP global feature/group attribution & local cases."""
    fig_dir = ctx.fig_dir
    shap_imp = ctx.csv("s5_shap_global_importance.csv")
    shap_grp = ctx.csv("s5_shap_group_shares.csv")
    s5_meta = ctx.json("s5_innovations_summary.json")
    print("Generating fig11_shap_interpretability...")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Top-12 Global SHAP Features (stacked by Stay/Up/Down)
    ax = axes[0]
    top12 = shap_imp.head(12).iloc[::-1]
    y_s = np.arange(len(top12))
    ax.barh(y_s, top12["shap_stay_0"], color=PALETTE["slate"], label="保持 (Stay 0)")
    ax.barh(y_s, top12["shap_up_1"], left=top12["shap_stay_0"], color=PALETTE["blue"], label="顺移 (Up +)")
    ax.barh(y_s, top12["shap_down_2"], left=top12["shap_stay_0"] + top12["shap_up_1"], color=PALETTE["amber"], label="逆移 (Down −)")
    ax.set_yticks(y_s)
    ax.set_yticklabels(top12["feature"], fontsize=8.2)
    ax.set_xlabel("平均 |SHAP| 贡献值")
    ax.set_title("(a) LightGBM-Z3 全局 Top-12 TreeSHAP 特征")
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel B: Feature Group SHAP Attribution Share
    ax = axes[1]
    grp_zh = {
        "G2b_Causal_ToM": "G2b 因果ToM对手推理",
        "G1_Own_History": "G1 自身历史与转移",
        "G2a_Opp_History": "G2a 对手原始历史",
        "G3_Outcome_WSLS": "G3 胜负反馈/WSLS",
        "G5_Lagged_RT": "G5 滞后反应时(RT)",
        "G4_Temporal": "G4 回合进程特征",
    }
    sg = shap_grp.sort_values("share_pct", ascending=True)
    yg = np.arange(len(sg))
    ax.barh(yg, sg["share_pct"], color=PALETTE["teal"], alpha=0.88, height=0.58)
    for i, pct in enumerate(sg["share_pct"]):
        ax.text(pct + 0.6, i, f"{pct:.1f}%", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(yg)
    ax.set_yticklabels([grp_zh.get(g, g) for g in sg["group"]], fontsize=8.8)
    ax.set_xlabel("总 TreeSHAP 重要性占比 (%)")
    ax.set_xlim(0, max(sg["share_pct"]) + 10)
    ax.set_title("(b) 六大特征组全局归因占比")

    # Panel C: Local SHAP Case Comparison (Exploiter Case A)
    ax = axes[2]
    cases = s5_meta.get("shap_local_cases", {})
    cls_lbl = {0: "Stay(0)", 1: "Up(+)", 2: "Down(-)"}
    if "case_a_exploiter" in cases:
        ca = cases["case_a_exploiter"]
        contribs = pd.DataFrame(ca["top_contributors"][:8]).iloc[::-1]
        yc = np.arange(len(contribs))
        cols_c = [PALETTE["blue"] if v > 0 else PALETTE["vermilion"] for v in contribs["shap_value"]]
        ax.barh(yc, contribs["shap_value"], color=cols_c, alpha=0.88, height=0.6)
        ax.axvline(0, color="#1E293B", lw=0.9)
        ax.set_yticks(yc)
        ax.set_yticklabels([f"{r['feature']}={r['value']:.2f}" for _, r in contribs.iterrows()], fontsize=7.8)
        ax.set_xlabel(f"对预测类别 {cls_lbl[ca['predicted_z3_class']]} 的 SHAP 推动值")
        ax.set_title(f"(c) 局部案例解释 (Round {ca['round_index']}, P={ca['predicted_prob']:.2f})")

    fig.suptitle("图11：基于精确 TreeSHAP 的全局特征归因与典型回合局部决策解释", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig11_shap_interpretability")


def plot_fig12_loso_and_moderation(ctx: FigureContext) -> None:
    """Generate `fig12_loso_and_moderation`: 7-fold LOSO generalization hierarchy & complexity moderation."""
    fig_dir = ctx.fig_dir
    loso_df = ctx.csv("s9_loso_by_strategy.csv")
    gen_df = ctx.csv("s9_generalization_hierarchy.csv")
    mod_df = ctx.csv("s9_moderation_by_strategy.csv")
    s9 = ctx.json("s9_deepening_summary.json")
    print("Generating fig12_loso_and_moderation...")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    # Panel A: 7-Strategy In-Distribution vs LOSO (LGBM-Z3, Causal-GRU, Online VMM)
    ax = axes[0]
    loso_ord = loso_df.set_index("held_out_strategy").reindex(BOT_STRATEGY_ORDER).reset_index()
    x = np.arange(len(loso_ord))
    w = 0.21
    ax.bar(x - 1.5 * w, loso_ord["indist_oof_acc"] * 100, w, color=PALETTE["navy"], alpha=0.90, label="同策略5折CV (固定参数)")
    ax.bar(x - 0.5 * w, loso_ord["loso_lgbm_acc"] * 100, w, color=PALETTE["blue"], alpha=0.92, label="跨策略LOSO (LightGBM-Z3)")
    ax.bar(x + 0.5 * w, loso_ord["loso_gru_acc"] * 100, w, color=PALETTE["teal"], alpha=0.88, label="跨策略LOSO (Causal-GRU)")
    ax.bar(x + 1.5 * w, loso_ord["ovmm_acc"] * 100, w, color=PALETTE["amber"], alpha=0.85, label="无训练在线个体 VMM")
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.1, label="均匀随机 (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels([BOT_SHORT_ZH[b] for b in BOT_STRATEGY_ORDER], rotation=24, ha="right", fontsize=8.4)
    ax.set_ylabel("样本外预测准确率 (%)")
    ax.set_ylim(25, 92)
    ax.set_title("(a) 7折留一策略 (LOSO) 跨对手泛化对比")
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel B: 4-Level Generalization Hierarchy (Accuracy + 95% CI)
    ax = axes[1]
    tier_labels = [
        "L1 跨玩家\n(固定参数 183人)",
        "L2 跨策略 LOSO\n(未见机器人 7折)",
        "L3 跨数据集零样本\n(人机→人人 53对)",
        "L4 人人博弈域内\n(5折配对CV 53对)",
    ]
    yg = np.arange(len(gen_df))
    g_cols = [PALETTE["navy"], PALETTE["blue"], PALETTE["purple"], PALETTE["teal"]]
    accs = gen_df["accuracy"].values * 100
    lo_err = np.clip(accs - gen_df["acc_ci_lo"].values * 100, 0, None)
    hi_err = np.clip(gen_df["acc_ci_hi"].values * 100 - accs, 0, None)
    ax.barh(yg, accs, color=g_cols, alpha=0.90, height=0.56)
    ax.errorbar(accs, yg, xerr=[lo_err, hi_err], fmt="none", ecolor="#1E293B", elinewidth=1.4, capsize=3.5)
    ax.axvline(33.33, color="#DC2626", ls="--", lw=1.2, label="均匀随机 (33.3%)")
    for i, (ac, ig) in enumerate(zip(accs, gen_df["info_gain_bits"].values)):
        ax.text(gen_df["acc_ci_hi"].values[i] * 100 + 1.0, i, f"{ac:.2f}%\n(+{ig:.2f}b)", va="center", fontsize=8.4, fontweight="bold")
    ax.set_yticks(yg)
    ax.set_yticklabels(tier_labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("准确率 Accuracy (%) [95% 聚类置信区间]")
    ax.set_xlim(25, 86)
    ax.set_title("(b) 四级递进泛化评价体系 (LightGBM-Z3)")
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel C: Opponent Complexity Moderation of WinRate <-> Predictability Correlation
    ax = axes[2]
    mod_ord = mod_df.set_index("bot_strategy").reindex(BOT_STRATEGY_ORDER).reset_index()
    ym = np.arange(len(mod_ord))
    r_vals = mod_ord["pearson_r"].values
    r_lo = np.clip(r_vals - mod_ord["pearson_ci_lo"].values, 0, None)
    r_hi = np.clip(mod_ord["pearson_ci_hi"].values - r_vals, 0, None)
    t_cols = {1: PALETTE["blue"], 2: PALETTE["sky"], 3: PALETTE["teal"], 4: PALETTE["vermilion"]}
    m_cols = [t_cols[int(t)] for t in mod_ord["tier_num"].values]

    ax.axvline(0.0, color="#1E293B", lw=1.0, ls="-")
    ov_r = s9["moderation"]["overall_corr"]["pearson_r"]
    wd_r = s9["moderation"]["within_strategy_demeaned_corr"]["pearson_r"]
    ax.axvline(ov_r, color="#64748B", lw=1.2, ls="--", label=f"全局 r = {ov_r:.3f}")
    ax.axvline(wd_r, color=PALETTE["purple"], lw=1.2, ls=":", label=f"策略内去均值 r = {wd_r:.3f}")

    ax.errorbar(
        r_vals,
        ym,
        xerr=[r_lo, r_hi],
        fmt="o",
        color="#1E293B",
        ecolor="#475569",
        elinewidth=1.4,
        capsize=3.2,
        markersize=0,
        zorder=2,
    )
    ax.scatter(r_vals, ym, c=m_cols, s=78, edgecolors="#0F172A", lw=0.8, zorder=3)
    for i, row in mod_ord.iterrows():
        sig_star = "*" if row["perm_p_holm"] < 0.05 else "n.s."
        x_txt = row["pearson_ci_hi"] + 0.04
        ax.text(x_txt, i, f"r={row['pearson_r']:.2f} ({sig_star})", va="center", ha="left", fontsize=8.1)

    b3 = s9["moderation"]["ols_continuous"]["params"]["win_c:tier_c"]
    p_b3 = s9["moderation"]["ols_continuous"]["pvalues_hc3"]["win_c:tier_c"]
    b_l4 = s9["moderation"]["ols_categorical"]["params"]["win_c:C(tier_cat, Treatment(reference='Simple_L1L2'))[T.Dual_L4]"]
    p_l4 = s9["moderation"]["ols_categorical"]["pvalues_hc3"]["win_c:C(tier_cat, Treatment(reference='Simple_L1L2'))[T.Dual_L4]"]
    ax.text(
        -0.56,
        2.65,
        f"调节交互检验 (HC3 OLS):\n线性 Win×Tier: β={b3:+.3f}\n  (p={p_b3:.2f}, n.s.)\n阈值 Win×L4: β={b_l4:+.3f}\n  (p={p_l4:.3f}*)",
        fontsize=7.9,
        va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.set_yticks(ym)
    ax.set_yticklabels([f"{BOT_SHORT_ZH[b]} (n={int(n)})" for b, n in zip(BOT_STRATEGY_ORDER, mod_ord["n"].values)], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.62, 1.38)
    ax.set_xlabel("胜率与ML预测准确率的相关系数 Pearson r [95% CI]")
    ax.set_title("(c) 对手复杂度对“可预测性悖论”的调节效应")
    ax.legend(fontsize=7.9, loc="upper left")

    fig.suptitle("图12：S9 跨策略泛化体系 (LOSO) 与对手复杂度对可预测性悖论的调节作用", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig12_loso_and_moderation")


def plot_fig13_controls_and_did(ctx: FigureContext) -> None:
    """Generate `fig13_controls_and_did`: Retrained controls, regime signal decomposition & round-matched DiD."""
    fig_dir = ctx.fig_dir
    s3_df = ctx.csv("s3_tuned_ml_and_dl.csv")
    ctrl_df = ctx.csv("s9_strengthened_controls_summary.csv")
    dec_df = ctx.csv("s9_regime_signal_decomposition.csv")
    s9 = ctx.json("s9_deepening_summary.json")
    print("Generating fig13_controls_and_did...")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))

    # Panel A: Strengthened Surrogate & Fresh Re-training Controls
    ax = axes[0]
    real_lgb = s3_df[s3_df["model"] == "LightGBM (Z3-Tuned)"].iloc[0]
    ctrl_map = ctrl_df.set_index("experiment")
    c_labels = [
        "真实人类序列\n(LightGBM-Z3)",
        "仅测试集打乱\n预训练LGBM (R=10)",
        "仅测试集打乱\n在线频率 (R=10)",
        "从零重训\n时间打乱序列 (R=5)",
        "从零重训\n均匀随机IID (R=5)",
    ]
    c_means = [
        real_lgb["test_acc"] * 100,
        ctrl_map.loc["TestOnly_Shuffled_PretrainedLGBM", "acc_mean"] * 100,
        ctrl_map.loc["TestOnly_Shuffled_OnlineFreq", "acc_mean"] * 100,
        ctrl_map.loc["Retrained_On_TimeShuffled", "acc_mean"] * 100,
        ctrl_map.loc["Retrained_On_UniformIID", "acc_mean"] * 100,
    ]
    c_stds = [
        0.0,
        ctrl_map.loc["TestOnly_Shuffled_PretrainedLGBM", "acc_std"] * 100,
        ctrl_map.loc["TestOnly_Shuffled_OnlineFreq", "acc_std"] * 100,
        ctrl_map.loc["Retrained_On_TimeShuffled", "acc_std"] * 100,
        ctrl_map.loc["Retrained_On_UniformIID", "acc_std"] * 100,
    ]
    c_cols = [PALETTE["navy"], PALETTE["amber"], "#94A3B8", PALETTE["teal"], "#64748B"]
    xc = np.arange(len(c_labels))
    ax.bar(xc, c_means, yerr=c_stds, capsize=4, color=c_cols, alpha=0.90, width=0.58)
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.1, label="理论均匀基准 (33.3%)")
    for i, (m, sd) in enumerate(zip(c_means, c_stds)):
        txt = f"{m:.2f}%" if i == 0 else f"{m:.2f}%\n±{sd:.2f}"
        ax.text(i, m + sd + 1.5, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=7.9)
    ax.set_ylabel("独立测试集准确率 (%)")
    ax.set_ylim(20, 86)
    ax.set_title("(a) 强化随机性对照：测试打乱 vs. 从零重训")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel B: 4-Regime Signal Decomposition (Marginal -> Own-Only -> Own+Outcome -> Full)
    ax = axes[1]
    reg_order = ["Simple_L1L2", "Outcome_L3", "Dual_L4", "Human_vs_Human_Dyads"]
    reg_zh = ["简单机器人\n(L1+L2)", "胜负条件\n(L3)", "双重依赖\n(L4)", "人人真实博弈\n(53对外部验证)"]
    dec_ord = dec_df.set_index("regime").reindex(reg_order).reset_index()
    xr = np.arange(len(reg_order))
    bw = 0.20
    ax.bar(xr - 1.5 * bw, dec_ord["freq_acc"] * 100, bw, color="#94A3B8", label="个体边际频率")
    ax.bar(xr - 0.5 * bw, dec_ord["G1_OwnOnly_acc"] * 100, bw, color=PALETTE["amber"], label="仅自身历史 (G1)")
    ax.bar(xr + 0.5 * bw, dec_ord["G1G3_OwnOutcome_acc"] * 100, bw, color=PALETTE["teal"], label="自身+胜负 (G1+G3)")
    ax.bar(xr + 1.5 * bw, dec_ord["Full_Interactive_acc"] * 100, bw, color=PALETTE["blue"], label="完整交互特征 (Full)")
    ax.axhline(33.33, color="#DC2626", ls="--", lw=1.1)
    for i, r in dec_ord.iterrows():
        ax.text(i - 0.5 * bw, r["G1_OwnOnly_acc"] * 100 + 1.0, f"{r['G1_OwnOnly_acc']*100:.1f}", ha="center", fontsize=7.2)
        ax.text(i + 1.5 * bw, r["Full_Interactive_acc"] * 100 + 1.0, f"{r['Full_Interactive_acc']*100:.1f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_zh, fontsize=8.4)
    ax.set_ylabel("5折严格OOF准确率 (%)")
    ax.set_ylim(25, 90)
    ax.set_title("(b) 跨博弈复杂度层级的信息源分解")
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel C: Round-Matched DiD for Behavioral Regime Shifts (RT & ML Predictability)
    ax = axes[2]
    did = s9["behavioral_regime_shift_did"]["did_tests"]
    d_metrics = [
        ("acc_jump", "ML准确率跃升\n(Post − Pre)", 1.0),
        ("rt_pre_post_diff", "反应时前后差\nΔlog(RT) Post−Pre", 1.0),
        ("rt_peak_rise", "变点峰值抬升\nΔlog(RT) Peak−FarPre", 1.0),
        ("rt_peak_drop", "变点后骤降\nΔlog(RT) FarPost−Peak", 1.0),
    ]
    xd = np.arange(len(d_metrics))
    effects = np.array([did[k]["did_shift_minus_ctrl"] for k, _, _ in d_metrics])
    lo = np.array([did[k]["ci95_lo"] for k, _, _ in d_metrics])
    hi = np.array([did[k]["ci95_hi"] for k, _, _ in d_metrics])
    ax.axhline(0, color=PALETTE["slate"], ls="--", lw=1)
    ax.errorbar(xd, effects, yerr=[effects - lo, hi - effects], fmt="o", ms=7,
                color=PALETTE["blue"], capsize=5, lw=1.8)
    for i, value in enumerate(effects):
        ax.text(i, hi[i] + 0.022, f"{value:+.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl, _ in d_metrics], fontsize=7.9)
    ax.set_ylabel("净变化量（准确率比例或 Δlog RT）")
    ax.set_ylim(min(lo) - 0.06, max(hi) + 0.10)
    ax.set_xlim(-0.5, len(xd) - 0.5)
    ax.set_title("(c) 轮次匹配 DiD 与玩家级 95% 置信区间")

    fig.suptitle("图13：S9 强化对照实验、多层级信号分解与行为突变轮次匹配 DiD 验证", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig13_controls_and_did")


FIGURE_SPECS: tuple[FigureSpec, ...] = (
    FigureSpec("fig01", "fig01_behavior_landscape", "core", "Human behavior landscape: marginal illusion, WSLS & entropy", ('results/s1_player_eda_dyads.csv', 'results/s1_player_eda_primary.csv'), plot_fig01_behavior_landscape),
    FigureSpec("fig02", "fig02_model_benchmark", "core", "Master 35-model benchmark (accuracy, log loss & 95% cluster CI)", ('results/s2_baseline_and_default_ml.csv', 'results/s3_tuned_ml_and_dl.csv', 'results/s5_innovations_summary.json'), plot_fig02_model_benchmark),
    FigureSpec("fig03", "fig03_z3_equivariance_innovation", "core", "Z3 cyclic equivariance across architectures & sample efficiency", ('results/s2_baseline_and_default_ml.csv', 'results/s3_tuned_ml_and_dl.csv', 'results/s5_innovations_summary.json', 'results/s5_z3_sample_efficiency.csv'), plot_fig03_z3_equivariance_innovation),
    FigureSpec("fig04", "fig04_optuna_and_dl_convergence", "core", "Optuna hyperparameter optimization, L2 curve & DL convergence", ('results/s3_dl_histories.json', 'results/s3_optuna_lgbm_z3.csv', 'results/s3_optuna_xgb_z3.csv', 'results/s3_tune_lr_z3.csv'), plot_fig04_optuna_and_dl_convergence),
    FigureSpec("fig05", "fig05_null_controls_and_ablations", "core", "Null controls, memory window sweep & feature-group ablations", ('results/s4_feature_ablations.csv', 'results/s4_null_controls.csv', 'results/s4_window_sweep.csv'), plot_fig05_null_controls_and_ablations),
    FigureSpec("fig06", "fig06_rational_predictability_paradox", "core", "Rational predictability paradox & Human-vs-Human external validation", ('results/s1_player_eda_primary.csv', 'results/s4_all183_by_bot_strategy.csv', 'results/s4_all183_player_oof_metrics.csv', 'results/s4_dyads_external_validation.csv', 'results/s5_innovations_summary.json'), plot_fig06_rational_predictability_paradox),
    FigureSpec("fig07", "fig07_aha_changepoint_dynamics", "core", "Aha! moment insight changepoint aligned trajectories", ('results/s5_aha_aligned_trajectories.csv', 'results/s5_innovations_summary.json'), plot_fig07_aha_changepoint_dynamics),
    FigureSpec("fig08", "fig08_online_adaptation_meta", "core", "Fixed-Share online adaptive meta-predictor & expert weight evolution", ('results/s5_online_adaptation_trajectory.csv',), plot_fig08_online_adaptation_meta),
    FigureSpec("fig09", "fig09_info_theory_and_calibration", "core", "Information theory entropy bounds, calibration & confusion matrix", ('primary_features_w10.parquet', 'primary_splits.csv', 'results/s5_info_theory_vs_ml_primary.csv', 's2_test_probs.npz', 's3_test_probs.npz', 's5_fixed_share_test.npz'), plot_fig09_info_theory_and_calibration),
    FigureSpec("fig10", "fig10_player_phenotyping_and_survey", "core", "Unsupervised K=3 player phenotyping clusters & Survey Q4 validation", ('results/s5_cluster_summary.csv', 'results/s5_innovations_summary.json', 'results/s5_player_clusters.csv'), plot_fig10_player_phenotyping_and_survey),
    FigureSpec("fig11", "fig11_shap_interpretability", "core", "Exact TreeSHAP global feature/group attribution & local cases", ('results/s5_innovations_summary.json', 'results/s5_shap_global_importance.csv', 'results/s5_shap_group_shares.csv'), plot_fig11_shap_interpretability),
    FigureSpec("fig12", "fig12_loso_and_moderation", "deepening", "7-fold LOSO generalization hierarchy & complexity moderation", ('results/s9_deepening_summary.json', 'results/s9_generalization_hierarchy.csv', 'results/s9_loso_by_strategy.csv', 'results/s9_moderation_by_strategy.csv'), plot_fig12_loso_and_moderation),
    FigureSpec("fig13", "fig13_controls_and_did", "deepening", "Retrained controls, regime signal decomposition & round-matched DiD", ('results/s3_tuned_ml_and_dl.csv', 'results/s9_deepening_summary.json', 'results/s9_regime_signal_decomposition.csv', 'results/s9_strengthened_controls_summary.csv'), plot_fig13_controls_and_did),
)

FIGURE_BY_ID: dict[str, FigureSpec] = {spec.fig_id: spec for spec in FIGURE_SPECS}


def generate_figures(fig_ids: list[str] | None = None, group: str = "all") -> None:
    """Generate selected figures by explicit IDs (e.g. ['fig04', 'fig10']) or group ('core'|'deepening'|'all')."""
    _ensure_plotting_deps()
    setup_publication_style()
    ctx = FigureContext(ROOT)
    if fig_ids:
        selected = []
        for fid in fig_ids:
            key = fid.lower()
            if key not in FIGURE_BY_ID:
                raise KeyError(f"Unknown figure ID {fid!r}. Use --list to see valid IDs (fig01..fig13).")
            selected.append(FIGURE_BY_ID[key])
    else:
        selected = [s for s in FIGURE_SPECS if group == "all" or s.group == group]

    for spec in selected:
        spec.plot_fn(ctx)
    print(f"\n[Step 7] Successfully generated {len(selected)} publication figure(s) in {ctx.fig_dir}!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate publication figures (fig01-fig13) individually or by group.")
    parser.add_argument("--list", action="store_true", help="List all 13 figures, their groups, and input result files.")
    parser.add_argument("--fig", nargs="+", metavar="FIG_ID", help="Generate specific figures (e.g. --fig fig04 fig10).")
    parser.add_argument(
        "--group",
        choices=["all", "core", "deepening"],
        default="all",
        help="Generate a figure group when --fig is not specified: core (fig01-11), deepening (fig12-13), or all.",
    )
    args = parser.parse_args()

    if args.list:
        print(f"Registered Publication Figures ({len(FIGURE_SPECS)} total):\n")
        for s in FIGURE_SPECS:
            print(f"  {s.fig_id}  [{s.group:<9}]  {s.stem:<40} | {s.title}")
            print(f"         inputs: {', '.join(s.inputs)}")
        return 0

    generate_figures(fig_ids=args.fig, group=args.group)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
