# End-to-End Pipeline, Parameter Console & Core Scientific Innovations

这份文档把整个项目从**原始数据 → 特征工程 → 35 模型训练与调优 → 核心科研精华（Step 4–6）→ 13 张论文图表（Step 7）**拆成一条完全透明、每步可查、参数可调的清晰链条。

* 想查全部 35 个模型的源码位置与独立运行命令（35 模型全索引，32 基础模型支持单跑，3 组合/在线元模型走对应阶段）：见 **[`docs/MODELS.md`](MODELS.md)**
* 想调整切分、窗口、搜索空间、网络结构或聚类/分析参数：编辑 **[`configs/experiment_config.yaml`](../configs/experiment_config.yaml)**（详见第二节的参数映射表）

---

## 一、7 步端到端流水线全景图

```text
0. 固定数据拉取 & SHA-256 校验
   scripts/download_data.py  ──▶  data/external/{hm_rps_public, rps-dyads}
        │
        ▼
1. 数据清洗、按人/按对分组切分、因果 & Z₃ 特征工程、基础 EDA
   experiments/step1_prepare_data.py
   ├── 核心模块：src/data_loader.py, src/splits.py, src/features.py
   └── 产出：data/processed/{primary,dyads}_*.parquet, results/s1_*.{csv,json}
        │
        ▼
2. 19 组基线、马尔可夫链与默认传统 ML 基准
   experiments/step2_benchmark_baselines.py
   ├── 核心模块：src/baselines.py, src/traditional_ml.py, src/dataset_io.py
   └── 产出：results/s2_baseline_and_default_ml.csv, results/preds/s2_*.npz
        │
        ▼
3. 15 组超参调优 ML、PyTorch 深度序列模型与校准融合
   experiments/step3_tune_and_train.py  (--part ml|dl|all, --tuning-mode fixed|search)
   ├── 核心模块：src/tuning.py, src/deep_models.py, src/calibration.py, src/model_registry.py
   └── 产出：results/s3_*.{csv,json}, results/preds/s3_*.npz, models/*.{joblib,pt}
        │
        ▼
4. 严谨性对照、窗口敏感性、因果特征消融、全量 OOF/嵌套 CV、外部真人迁移与 Holm 检验
   experiments/step4_ablations_and_stats.py  (6 个独立具名分析函数)
   └── 产出：results/s4_*.{csv,json}, results/preds/s4_*.npz
        │
        ▼
5. 自主研究创新：Z₃ 样本效率、Fixed-Share(#35)、Aha! 变点、信息论边界、玩家表型聚类、TreeSHAP
   experiments/step5_online_meta_and_xai.py  (6 个独立具名分析函数)
   ├── 核心模块：src/innovation.py, src/tuning.py
   └── 产出：results/s5_*.{csv,json}, results/preds/s5_fixed_share_test.npz
        │
        ▼
6. 深度泛化与因果检验：7 折 LOSO、对手复杂度调节效应、重训阴性对照、轮次匹配 DiD
   experiments/step6_generalization_deepening.py  (4 个独立具名研究函数)
   └── 产出：results/s9_*.{csv,json}
        │
        ▼
7. 全部 13 张论文级图表（支持按单图 `--fig fig10` 或按组 `--group core|deepening|all` 生成）
   experiments/step7_plot_figures.py  (13 个独立具名绘图函数 `plot_fig01_*`..`plot_fig13_*`)
   └── 产出：figures/fig01_*.{png,svg} .. figures/fig13_*.{png,svg}
        │
        ▼
8. 独立结果验证 & 防泄漏/因果扰动完整性审计
   scripts/verify_results.py  (--mode main|full / --check-integrity / --check-ref-only)
```

---

## 二、统一参数控制台（[`configs/experiment_config.yaml`](../configs/experiment_config.yaml)）

以下核心实验参数均已打通至对应运行步骤（修改后从对应步骤重新运行即可生效）：

| 配置区块 | 核心可调参数 | 实际读取生效的代码位置 |
| :--- | :--- | :--- |
| `splits` | `train_ratio` / `val_ratio` / `test_ratio`、`n_cv_folds`、`primary_eval_min_round`、`window_eval_min_round` | `experiments/step1_prepare_data.py`、`src/dataset_io.py`、`scripts/train_model.py`、`experiments/step2–step6` |
| `features` | `default_window`（默认 `10`）、`window_sweep`（`[1,2,3,5,8,12,20]`）、`dirichlet_alpha` | `experiments/step1_prepare_data.py`、`step2_benchmark_baselines.py`、`step4_ablations_and_stats.py`、`step6_generalization_deepening.py`、`scripts/train_model.py` |
| `training` | `n_jobs`、`optuna_trials_*`、`early_stopping_rounds_search/final`、`mlp_epochs/patience/batch_size`、`seq_epochs/patience/batch_size`、`loso_gru_epochs/patience` | `experiments/step3_tune_and_train.py`、`scripts/train_model.py`、`experiments/step6_generalization_deepening.py` |
| `tuning` | `lr_c_grid`、`rf_grid`、`lgbm_search_space`、`xgb_search_space`、`fixed_share.{eta_grid, alpha_grid, init_weights}` | `src/tuning.py`、`experiments/step3_tune_and_train.py`、`experiments/step5_online_meta_and_xai.py`、`scripts/train_model.py` |
| `neural_models` | `resmlp` / `causal_rnn` / `causal_transformer` 的层数、隐藏维度、注意力头数、`dropout`、`lr`、`weight_decay` | `src/model_registry.py:resolve_neural_model_specs`、`experiments/step3_tune_and_train.py`、`step4_ablations_and_stats.py`、`scripts/train_model.py` |
| `analysis` | `clustering_k`（默认 `3`）、`aha_min_pre/post/win_jump`、`shap_sample_size`、`retrain_control_reps`、`test_shuffle_reps` | `experiments/step5_online_meta_and_xai.py`、`experiments/step6_generalization_deepening.py`、`src/innovation.py` |

> **说明**：`configs/fixed_hyperparams.json` 保存经审计的 6 组传统 ML 固定超参，供 `--tuning-mode fixed` 从零重训复现主表结果；使用 `--tuning-mode search` 时则会按 `configs/experiment_config.yaml` 的 `tuning` 搜索空间重新运行 Optuna / 网格搜索。若修改了 `default_window`、`splits` 或 `neural_models`，需从对应的上游步骤（Step 1 或 Step 3）重新运行以保持中间产物一致。

---

## 三、核心科学精华详解（Step 4 · Step 5 · Step 6）

### Step 4：严谨性检验、特征消融与外部真人迁移（[`experiments/step4_ablations_and_stats.py`](../experiments/step4_ablations_and_stats.py)）

脚本拆为 **6 个独立具名函数**，逐层回答“预测力是真的吗？来自哪里？能迁移到真人吗？”：

| 函数名 | 研究问题与方法 | 产出文件与对应图表 |
| :--- | :--- | :--- |
| `run_null_controls` | **阴性对照反证**：构造保持个人边际频率但打乱时序的代理序列（Time-Shuffled）及均匀随机序列（Uniform IID），检验模型是否退化回基线 | `results/s4_null_controls.csv` → `fig05` |
| `run_window_sensitivity` | **人类决策记忆边界**：固定 `round >= 21`，扫描纯滞后窗口 `W ∈ {1,2,3,5,8,12,20}`，定位信息收益饱和点 | `results/s4_window_sweep.csv` → `fig05` |
| `run_feature_group_ablations` | **增量与留一特征组消融**：严格拆解 `G1`（自身历史）、`G2a`（对手原始历史）、`G2b`（因果 ToM 推理）、`G3`（胜负/WSLS）、`G4`（轮次）、`G5`（滞后 RT）各自的真实边际贡献 | `results/s4_feature_ablations.csv` → `fig05` |
| `run_all183_oof_and_nested_cv` | **全量 183 人严格外推**：既生成 7 类机器人分层分析所需的折内早停 5 折 OOF（`71.25%`），又提供零 S3 选参泄漏的严格嵌套 5 折 CV（`nested_oof`，**`71.16%`**） | `results/s4_all183_*.csv`, `results/s4_nested_oof_folds.csv` → `fig06` |
| `run_dyads_external_validation` | **跨人群零样本外部验证**：将仅在人机数据上训练的 LightGBM-Z₃ / XGBoost-Z₃ / LogReg-Z₃ / Causal-GRU-Z₃ **不重训直接迁移**到 53 对真人对局（106 人，31,669 轮），并与真人域内 5 折整对 CV 对照（`49.12%` vs `49.34%`） | `results/s4_dyads_external_validation.csv` → `fig06` |
| `run_paired_significance_tests` | **整群统计显著性**：在 37 名测试玩家上执行 17 组配对 Wilcoxon 符号秩检验 + 10,000 次符号翻转置换检验 + Holm-Bonferroni 多重校正 + Cohen's $d_z$ | `results/s4_paired_significance_tests.csv` |

---

### Step 5：六大自主研究创新与可解释性（[`experiments/step5_online_meta_and_xai.py`](../experiments/step5_online_meta_and_xai.py)）

脚本拆为 **6 个独立具名函数**，核心算法封装在 [`src/innovation.py`](../src/innovation.py)：

1. **创新 1 — $\mathbb{Z}_3$ 循环群等变样本效率曲线**（`run_z3_sample_efficiency`）
   * 沿 `14 → 28 → 56 → 84 → 109` 名训练玩家分层抽样，定量验证 $\mathbb{Z}_3$ 相对编码带来约 **2× 样本效率提升**（28 人 + $\mathbb{Z}_3$ 超越 56 人绝对坐标）→ `fig03`。
2. **创新 2 — Fixed-Share 在线自适应元学习器（第 35 模型）**（`run_fixed_share_online_meta`）
   * 实现 Herbster-Warmuth Fixed-Share（`src/innovation.py:run_fixed_share_meta_predictor`），将 3 个群体先验专家（LGBM-Z₃、GRU-Z₃、Transformer-Z₃）与 2 个个体在线专家（Online VMM、Fast-Forgetting）按逐轮真实对数损失动态重加权；`(eta, share_alpha)` 由 `src/tuning.py:tune_fixed_share` 严格在验证集选出 → `fig08`。
3. **创新 3 — 理性可预测性悖论与「顿悟（Aha!）」变点检测**（`run_aha_changepoint_analysis`）
   * 揭示**胜率越高反而越容易被预测**的强正相关（全量 183 人 Pearson $r = 0.7924$）；基于两段二项对数似然比 MLE（`src/innovation.py:detect_aha_changepoints`）自动检出 66 名发生策略顿悟的玩家，并以顿悟轮次 $\tau^*$ 对齐 $[-30, +30]$ 轮的胜率、ML 准确率与反应时轨迹 → `fig07`。
4. **创新 4 — 有限样本纠偏信息论边界**（`run_info_theory_bounds`）
   * 结合 Miller-Madow 边际熵纠偏与 30 次置换零分布纠偏（`src/innovation.py:compute_bias_corrected_info_theory`），对比理论一阶条件熵与 OOF 机器学习交叉熵 → `fig09`。
5. **创新 5（核心亮点）— 无监督人类决策表型聚类 + 独立后测问卷外部验证**（`run_player_phenotyping_clustering` → `src/innovation.py:cluster_player_phenotypes`）
   * **严格盲聚类设计**：仅使用 9 项纯行为签名（边际熵 `h_marginal`、互信息 `mi_both`、Lempel-Ziv 复杂度 `lz_complexity_norm`、`win_stay`、`loss_stay`、`loss_up`、`stay_rate`、`win_rate`、`median_rt`），**完全排除 `bot_strategy`、ML 预测结果与任何问卷字段**。
   * **模型选择与表型发现**：同时评估 $K \in \{2,3,4,5\}$ 的 K-Means 轮廓系数与全协方差 GMM BIC，最终以 $K=3$（可通过 YAML `analysis.clustering_k` 调整）稳定发现三类认知决策表型（揭开“可预测性的双路径”）：
     * **Cluster 0 — 模式利用者（Pattern Exploiters, $n=73$）**：成功识破对手规律并锁定反制动作，胜率 **74.7%**，但因反制规则确定性极高，ML 可预测率高达 **87.4%**（“因理性而可预测”）。
     * **Cluster 1 — 刻板固守者（Rigid Perseverators, $n=14$）**：高 `stay_rate`、低边际熵，尽管胜率仅 **35.5%**，却因自身习惯极度固着导致 ML 可预测率仍高达 **78.7%**（“因非理性习惯而可预测”）。
     * **Cluster 2 — 探索/近随机玩家（Exploratory Players, $n=96$）**：高复杂度、低互信息、胜率 **41.4%**、ML 可预测率最低（**57.9%**）。
   * **零泄漏外部效度检验**：将纯行为聚类结果与从未参与建模的赛后主观问卷打分（Survey Q4：是否察觉对手规律）做 Kruskal-Wallis 非参数检验，呈现极高外部一致性（$H = 20.85, p = 2.97 \times 10^{-5}$）→ `fig10`。
6. **创新 6 — 精确 TreeSHAP 全局归因与单回合局部案例解释**（`run_treeshap_interpretability`）
   * 对测试集抽样计算精确 TreeSHAP，按 6 个理论特征组汇总贡献占比（自身历史 `37.5%`、胜负/WSLS `31.7%`、因果 ToM `16.4%`、对手原始历史 `10.0%`），并抽取简单机器人利用回合与 L4 复杂机器人回合做局部归因可视化 → `fig11`。

---

### Step 6：深度泛化与因果稳健性检验（[`experiments/step6_generalization_deepening.py`](../experiments/step6_generalization_deepening.py)）

拆为 **4 个独立具名函数**（支持 `--part loso|rest|all`）：

| 函数名 | 研究内容 | 产出与图表 |
| :--- | :--- | :--- |
| `run_loso_and_hierarchy` | 7 折**留一机器人策略（LOSO）**跨策略外推（`70.61%`）+ 4 级泛化阶梯（L1 跨人 → L2 跨策略 LOSO → L3 跨数据集零样本真人 → L4 真人域内 CV） | `results/s9_loso_by_strategy.csv`, `results/s9_generalization_hierarchy.csv` → `fig12` |
| `run_complexity_moderation` | 对手复杂度调节效应检验：分层 7 策略相关、组内去均值固定效应、HC3 稳健 OLS 交互项与 Freedman-Lane 置换检验、剔除刻板固守者（Cluster 1）敏感性分析 | `results/s9_moderation_by_strategy.csv` → `fig12` |
| `run_strengthened_controls_and_decomp` | 10 次重复测试集打乱 + 5 次从零重训阴性对照（Time-Shuffled 重训 `38.54%`，Uniform IID 重训 `33.61%`）+ 4 个博弈层级（L1/L2、L3、L4、真人双人）的信号来源分解 | `results/s9_strengthened_controls_*.csv`, `results/s9_regime_signal_decomposition.csv` → `fig13` |
| `run_matched_did_and_survey` | 严格轮次匹配双重差分（`matched_did`，基于嵌套 OOF 预测、7,722 组精确轮次配对与 2,000 次整人自助法）+ 赛后问卷 Mann-Whitney 检验 | `results/s9_deepening_summary.json` → `fig13` |

---

## 四、按需重画任意单张论文图表（Step 7）

[`experiments/step7_plot_figures.py`](../experiments/step7_plot_figures.py) 将全部 13 张图拆为独立的 `plot_fig01_*` .. `plot_fig13_*` 函数，支持查看输入依赖并按需单独重画：

```bash
# 查看全部 13 张图对应的函数名与输入 CSV/JSON 依赖
python experiments/step7_plot_figures.py --list

# 单独重画聚类图（fig10）和调参收敛图（fig04）
python experiments/step7_plot_figures.py --fig fig04 fig10

# 按组生成（核心 11 张 / 深化 2 张 / 全部 13 张）
python experiments/step7_plot_figures.py --group core
python experiments/step7_plot_figures.py --group deepening
python experiments/step7_plot_figures.py --group all
```
