"""Stage S9: Generate Publication-Grade Figures for Deepening Studies (fig12 & fig13)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import BOT_STRATEGY_ORDER
from src.viz_style import BOT_SHORT_ZH, PALETTE, save_figure, setup_publication_style


def main() -> None:
    setup_publication_style()
    res_dir = ROOT / "results"
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    loso_df = pd.read_csv(res_dir / "s9_loso_by_strategy.csv")
    gen_df = pd.read_csv(res_dir / "s9_generalization_hierarchy.csv")
    mod_df = pd.read_csv(res_dir / "s9_moderation_by_strategy.csv")
    ctrl_df = pd.read_csv(res_dir / "s9_strengthened_controls_summary.csv")
    dec_df = pd.read_csv(res_dir / "s9_regime_signal_decomposition.csv")
    s3_df = pd.read_csv(res_dir / "s3_tuned_ml_and_dl.csv")

    with open(res_dir / "s9_deepening_summary.json", "r", encoding="utf-8") as f:
        s9 = json.load(f)

    # =========================================================================
    # FIG 12: LOSO CROSS-STRATEGY GENERALIZATION + COMPLEXITY MODERATION
    # =========================================================================
    print("Generating fig12_loso_and_moderation...")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    # Panel A: 7-Strategy In-Distribution vs LOSO (LGBM-Z3, Causal-GRU, Online VMM)
    ax = axes[0]
    loso_ord = loso_df.set_index("held_out_strategy").reindex(BOT_STRATEGY_ORDER).reset_index()
    x = np.arange(len(loso_ord))
    w = 0.21
    ax.bar(x - 1.5 * w, loso_ord["indist_oof_acc"] * 100, w, color=PALETTE["navy"], alpha=0.90, label="同策略5折CV (LightGBM-Z3)")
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
        "L1 跨玩家\n(同策略 183人)",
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

    # =========================================================================
    # FIG 13: STRENGTHENED CONTROLS, SIGNAL DECOMPOSITION & MATCHED DiD
    # =========================================================================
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
    bw2 = 0.34
    s_vals = [did[k]["shift_mean"] * sc for k, _, sc in d_metrics]
    c_vals = [did[k]["matched_ctrl_mc_mean"] * sc for k, _, sc in d_metrics]
    ax.bar(xd - bw2 / 2, s_vals, bw2, color=PALETTE["blue"], alpha=0.90, label=f"行为突变组 (N={s9['behavioral_regime_shift_did']['n_shift']})")
    ax.bar(xd + bw2 / 2, c_vals, bw2, color="#94A3B8", alpha=0.90, label=f"轮次匹配对照组 (N={s9['behavioral_regime_shift_did']['n_ctrl']})")
    ax.axhline(0.0, color="#1E293B", lw=1.0)
    for i, (k, _, _) in enumerate(d_metrics):
        p_mw = did[k]["mannwhitney_p"]
        p_lbl = f"p={p_mw:.1e}" if p_mw < 0.01 else f"p={p_mw:.2f} (n.s.)"
        y_top = max(s_vals[i], c_vals[i], 0) + 0.035
        y_bot = min(s_vals[i], c_vals[i], 0) - 0.045
        y_pos_t = y_top if abs(s_vals[i]) >= abs(y_bot) or s_vals[i] >= 0 else y_bot
        ax.text(i, y_top, p_lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if p_mw < 0.05 else "normal")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl, _ in d_metrics], fontsize=7.9)
    ax.set_ylabel("窗口均值变化量 (比例 / Δlog RT)")
    ax.set_ylim(-0.36, 0.45)
    ax.set_title("(c) 行为突变变点 (Regime Shift) 轮次匹配 DiD 检验")
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("图13：S9 强化对照实验、多层级信号分解与行为突变轮次匹配 DiD 验证", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, fig_dir, "fig13_controls_and_did")

    print(f"[S9-Viz] Successfully generated fig12 & fig13 in {fig_dir}!")


if __name__ == "__main__":
    main()
