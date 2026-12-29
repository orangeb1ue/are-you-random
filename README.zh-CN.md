# 你真的随机吗？石头剪刀布中的人类决策可预测性

[English](README.md) · [流水线与核心创新](docs/PIPELINE.md) · [35 模型与调优导航](docs/MODELS.md) · [研究报告](research/REPORT_zh.md) · [完整结果](#完整研究结果按协议严格分列) · [模型索引与单跑](#模型索引与单模型运行35-模型注册表) · [实验复现](#复现研究实验) · [本地竞技场](#运行本地完整-python-竞技场)

## 研究概览

**机器能猜出你下一把出石头、剪刀还是布吗？**
本研究基于 **289 名参与者的 86,552 次有效出拳**，系统考察个人偏好、历史顺序与对手策略如何共同决定人类决策的可预测性。

> **73.45% 人机预测** ｜ **38.54% 乱序重训反证** ｜ **49.12% 真人对局零样本迁移**

![核心发现：7 类对手复杂度、真人对局零样本迁移与“理性可预测性悖论”（r = 0.792）](figures/fig06_rational_predictability_paradox.png)

### 一眼看懂研究主线

| 实验设定 | 准确率 | 回答的核心问题 |
| :--- | ---: | :--- |
| 均匀随机（理论精确值） | **33.33%** | 完全随机是什么水平？ |
| 个人历史频率基线 | **38.14%** | 仅靠个人出拳偏好能预测多少？ |
| 保留频率、打乱顺序后重训（5 次均值） | **38.54%** | 破坏时间顺序后还剩多少可预测信号？ |
| 二阶联合马尔可夫 | **66.09%** | 短期人机互动历史有多重要？ |
| LightGBM-Z₃（Optuna 调优） | **73.23%** | 更丰富的因果相对特征能进一步提升多少？ |
| 跨未知机器人策略（7 折 LOSO） | **70.61%** | 换一种从未见过的对手策略还能预测吗？ |
| 真人对局零样本迁移（53 对） | **49.12%** | 仅在人机中学到的规律能直接迁移到真人之间吗？ |

> **指标说明**　离线准确率衡量在历史记录上猜中下一拳的比例。实时对战胜率还取决于机器人的出拳策略和玩家的临场调整。

---

## 完整研究结果（按协议严格分列）

以下核心指标均与 [`results/reference/`](results/reference/) 中的审核聚合结果文件自动核对一致。全部 **35 个模型的定义文件、调优函数与运行命令** 见 **[`docs/MODELS.md`](docs/MODELS.md)**（对应 [`src/model_registry.py`](src/model_registry.py) 与 [`src/tuning.py`](src/tuning.py)）；完整统计检验与方法学审计见 [`research/REPORT_zh.md`](research/REPORT_zh.md) 和 [`research/AUDIT_AND_REPRODUCIBILITY.md`](research/AUDIT_AND_REPRODUCIBILITY.md)。

| 数据环境与协议 | 模型 / 对照方法 | 样本数 | 准确率 | 对数损失 | 协议与统计说明 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 人机独立测试（37 新玩家） | 均匀随机（理论精确基准） | 11,033 | 33.33% | 1.0986 | 严格理论期望（ln 3） |
| 人机独立测试（37 新玩家） | 个人历史频率基线 | 11,033 | 38.14% | 1.0678 | 仅统计玩家本人过去边际次数 |
| 人机独立测试（37 新玩家） | 顺移 +1 简单规则（事后对照） | 11,033 | 44.59% | — | 命中 `4,920 / 11,033` 轮 |
| 人机独立测试（37 新玩家） | 二阶联合马尔可夫 | 11,033 | 66.09% | 0.7735 | 较一阶（`46.47%`）跃升 `+19.62 pp` |
| 人机独立测试（37 新玩家） | Causal-GRU（绝对 27 维） | 11,033 | 72.07% | 0.6242 | 零手工特征，完整 300 轮因果序列 |
| 人机独立测试（37 新玩家） | LightGBM-Z₃（Optuna 调优） | 11,033 | 73.23% | 0.5996 | `8,079 / 11,033`，243 维模 3 相对特征 |
| 人机独立测试（37 新玩家） | **六模型静态校准融合（主结果）** | 11,033 | **73.45%** | **0.5963** | **`8,104 / 11,033`**，温度校准使 ECE 由 `0.0174` 降至 `0.0059` |
| 人机独立测试（37 新玩家） | 在线 Fixed-Share（扩展） | 11,033 | 73.70% | 0.5977 | `8,131 / 11,033`；与静态融合配对检验 `p = 0.707` 不显著 |
| 乱序重训反证（5 次均值） | LightGBM-Z₃（保留次数打乱顺序） | 11,033 | 38.54% | 1.0633 | **仅同模型从零重训**；均匀随机重训均值 `33.61%` |
| 跨玩家五折（183 人） | LightGBM-Z₃（折内选参与早停） | 54,600 | 71.16% | 0.6360 | 玩家级 95% CI 为 68.78%–73.52%。历史固定参数结果为 71.25% |
| 留一策略 7 折 LOSO | LightGBM-Z₃（整类机器人留出） | 54,600 | 70.61% | 0.6448 | 比折内选参的跨玩家五折低 0.55 个百分点 |
| 53 对真人零样本迁移 | 个人历史频率 / 纯在线 VMM | 31,669 | 35.99% / 47.30% | 1.1007 / 1.0338 | 外部数据集 `rps-dyads`（106 名真实人类） |
| 53 对真人零样本迁移 | **LightGBM-Z₃（不重训直迁）** | 31,669 | **49.12%** | **1.0068** | 仅用人机数据训练（较个人频率 `+13.13 pp`） |
| 53 对真人域内五折 CV | LightGBM-Z₃（按整对分组） | 31,669 | 49.34% | 1.0078 | 独立域内五折协议，数值接近但不宣称统计等效 |

---

## 实验与竞技场的区别

| 对比维度 | 离线研究 (`experiments/`) | 本地 AI 竞技场 (`arena/`) |
| :--- | :--- | :--- |
| **运行环境** | 模块化 `step1`–`step7` Python 实验流水线（`src/`、`experiments/`、`scripts/`） | 本地 Flask 服务（`arena/server.py`），支持中英文切换、按键 `1/2/3` 或可选摄像头 |
| **模型构成** | 35 个统一注册模型（[`docs/MODELS.md`](docs/MODELS.md)）：马尔可夫、243/252 维树模型、ResMLP、Causal-GRU/LSTM/Transformer、六模型校准融合与 Fixed-Share | 5 大全量预训练模型（LightGBM-Z₃、XGBoost-Z₃、ResMLP-Z₃、双路 Causal-GRU）+ 现场个人 LightGBM 微调 + 6 专家 Fixed-Share |
| **数据划分与计分** | 按整人分层 `109 / 37 / 37`（人机 54,600 轮）与按整对 53 对真人（31,669 轮）；第 2 轮起计分 | 合并 289 人按人/按对 `82/18` 划分训练；5 种互动模式，第 1 局起计分 |
| **验证边界** | 在已记录的对局上逐轮预测下一拳 | 课堂演示、直接挑战、学我 N 局再战、六模型车轮战、随机性极限体检与可选本地 WASM 手势 |

---

## 环境安装

建议使用 Python `>= 3.10`（依赖已移除平台专属 NVIDIA 包，补充 `pyarrow` Parquet 引擎，支持 Windows / Linux / macOS）：

```bash
# 完整科研复现依赖（GPU 用户可先按 PyTorch 官网安装对应 CUDA 版本）
pip install -r requirements.txt

# 若仅运行本地完整 Python 竞技场，可安装轻量依赖：
pip install -r requirements-arena.txt
```

---

## 模型索引与单模型运行（35 模型注册表）

无需跑完整个复现脚本即可查阅或测试单个模型与调优流程。**全部 35 个模型统一索引**在 [`src/model_registry.py`](src/model_registry.py)，全部超参调优代码集中在 [`src/tuning.py`](src/tuning.py)。通过 [`scripts/train_model.py`](scripts/train_model.py)，**35 个模型均可查询**（`--list` / `--info`），其中 **32 个基础模型支持独立运行**，**3 个组合/在线元模型**（2 组融合与 Fixed-Share）通过对应实验阶段（`step3` / `step5`）运行：

```bash
# 查看全部 35 个模型的 ID、家族与调优代码位置（可按家族筛选）
python scripts/train_model.py --list
python scripts/train_model.py --list --family Tuned-ML

# 查看单个模型的源码定义位置、审计超参与公开基准指标
python scripts/train_model.py --info lgbm_z3_tuned

# 在真实处理后数据上独立运行基础模型（支持固定超参或重新 Optuna 搜参）
python scripts/train_model.py --model lgbm_z3_tuned --mode fixed
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 10

# 无需下载外部数据，使用合成数据快速试跑单模型（基线与树模型数秒完成，CPU 序列模型稍慢）
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 3 --synthetic
python scripts/train_model.py --model causal_gru_z3 --synthetic --epochs 5
```

---

## 复现研究实验

为遵守上游许可与保护受试者隐私，本仓库**不再分发原始逐轮日志或个人问卷文本**。通过 `scripts/download_data.py` 获取固定上游提交并核对 SHA-256（详见 [`data/README.md`](data/README.md)）：

```bash
# 1. 快速功能验证（无需外部数据或预训练权重，约 10 秒）
python scripts/reproduce.py --mode smoke

# 2. 获取固定版本上游数据并校验 SHA-256
python scripts/download_data.py

# 3. 基线实验复现（Step 1 清洗切分 + Step 2 全部 19 组基准）
python scripts/reproduce.py --mode baseline

# 4. 核心成果复现（Steps 1–3：使用审计后的固定超参从零重训全部树模型与 PyTorch 深度模型，
#    在验证集重新拟合融合权重与校准温度，在测试集独立评估）
python scripts/reproduce.py --mode main
python scripts/verify_results.py --mode main

# 5. 全量研究复现（Steps 1–7：重新 Optuna 搜参、消融、SHAP、LOSO、乱序重训、DiD 与全部图表）
python scripts/reproduce.py --mode full --resume
python scripts/verify_results.py --mode full
```

`--resume` 会校验各阶段的代码、参数、运行环境和产物哈希。由 `main` 转入 `full` 时，兼容的 Step 1、Step 2 可复用，Step 3 重新搜参，后续阶段随之重跑。表中数值来自固定参考结果，重新搜参时可能略有变化。

安装科研及竞技场依赖后，可运行以下测试，无需外部数据或权重：

```bash
python -m pip install pytest
python -m pytest -q
```

---

## 运行本地完整 Python 竞技场

![are-you-random 本地完整 Python AI 竞技场实测画面（中文界面）](figures/arena_preview_zh.png)

竞技场按赢 +1、平 0、负 −1 计算净分。例如，预测玩家出石头、布、剪刀的概率分别为 24%、37%、39% 时，AI 出剪刀的期望净分为 +0.13，高于出石头的 +0.02。

模型权重目录 `models/arena/` 不随 Git 分发，可从固定公开数据一键本地训练全部 5 大模型与群体先验：

```bash
# 1. 获取固定上游公开数据
python scripts/download_data.py

# 2. 本地训练 5 大竞技场模型与群体先验 bank
python arena/train_arena_models.py

# 3. 运行竞技场逻辑与接口自动化测试
python tests/test_arena_v6.py

# 4. 启动本地服务（纯按键 1/2/3 或鼠标即可游玩，无需摄像头）
python arena/server.py --host 127.0.0.1 --port 8765
# Windows PowerShell 也可执行：.\start_arena.ps1 -Port 8765
# 浏览器打开 http://127.0.0.1:8765/?mode=classroom&lang=zh （或 / 进入全部模式）
```

如需启用可选的浏览器端 WASM 摄像头手势识别（MediaPipe Apache-2.0），可按需运行 `python scripts/fetch_vision_assets.py`。 需要服务端识别时，另装 `python -m pip install ".[vision]"`。键盘和鼠标模式无需安装视觉依赖。

开启教学透视后，即使在出拳前关闭透视或切换模型，该局也会保留已揭示标记。胜负记录包含全部对局，模型排名和盲测统计只计未揭示的局。

---

## 仓库目录结构

```text
.
├── README.md                     # 英文项目首页
├── README.zh-CN.md               # 中文项目首页
├── docs/
│   ├── PIPELINE.md               # 7 步全链路、YAML 参数控制台与 Step 4–6 核心科研创新详解
│   └── MODELS.md                 # 35 模型完整地图与超参调优代码导航
├── LICENSE                       # MIT License (Copyright (c) 2026 orangeblue)
├── CITATION.cff                  # 引用元数据
├── THIRD_PARTY_NOTICES.md        # 上游数据与第三方组件归属说明
├── pyproject.toml                # 项目打包与可选依赖配置
├── configs/                      # 统一实验配置、固定数据校验清单与审计超参
├── src/                          # 核心算法库：
│   ├── data_loader.py            #   数据清洗与石头剪刀布胜负规则
│   ├── splits.py                 #   按人/按对严格分组切分
│   ├── features.py               #   252 维绝对因果特征与 243 维 Z3 等变特征
│   ├── baselines.py              #   9 个理论/马尔可夫/在线个体基线
│   ├── traditional_ml.py         #   传统 ML 默认工厂、训练与分组交叉验证
│   ├── deep_models.py            #   Residual-MLP、Causal-GRU/LSTM、Causal-Transformer
│   ├── innovation.py             #   Fixed-Share 在线元学习、顿悟变点、信息论与聚类
│   ├── tuning.py                 #   全部超参调优入口（网格搜索 + Optuna TPE + Fixed-Share）
│   ├── calibration.py            #   温度校准与单纯形融合（离线科研与 Arena 共用）
│   ├── model_registry.py         #   35 模型统一注册表与 Step 3 声明式配置
│   ├── dataset_io.py             #   公共数据加载、划分掩码与指标行格式化
│   └── metrics.py / viz_style.py #   整群 Bootstrap 置信区间、Holm 检验与绘图样式
├── experiments/                  # 清晰 7 步可复现实验流水线：
│   ├── step1_prepare_data.py             # 数据清洗、分组切分、因果/Z3 特征与 EDA
│   ├── step2_benchmark_baselines.py      # 19 组基线、马尔可夫与默认传统 ML
│   ├── step3_tune_and_train.py           # 6 组调优 ML + 7 组深度模型 + 2 组融合（15 模型）
│   ├── step4_ablations_and_stats.py      # 对照实验、消融、嵌套 OOF、真人迁移与显著性检验
│   ├── step5_online_meta_and_xai.py      # Fixed-Share（第 35 模型）、样本效率、变点、聚类与 SHAP
│   ├── step6_generalization_deepening.py # 7 折 LOSO、复杂度调节效应、重训对照与轮次匹配 DiD
│   └── step7_plot_figures.py             # 统一生成全部 13 张论文图表（--group core|deepening|all）
├── scripts/                      # train_model.py、download_data.py、reproduce.py、verify_results.py
├── tests/                        # 科研流水线、注册表/调优、回归与 Arena V6 验收测试
├── data/README.md                # 固定提交号、SHA-256 校验与取数说明
├── results/reference/            # 脱敏聚合参考结果（零个人 UUID）
├── figures/                      # 可重建科研图表（PNG & SVG）与中英文竞技场实测画面
├── research/                     # 完整中文研究报告与审计复现说明
├── arena/                        # 本地完整 Flask Python AI 竞技场（支持中英双语）与训练流水线
└── .github/workflows/ci.yml      # 自动化测试与冒烟检查 CI
```

---

## 研究局限、开源许可与数据致谢

- **生态效度与样本量**：两套上游数据来自高校在线受试者且采用 `+3 / 0 / −1` 非对称积分（不改变纳什均衡，但可能放大探索倾向）；37 名独立测试玩家限制了对极微小模型差距（如 Fixed-Share 对比静态融合 `p = 0.707`）的统计功效。
- **开源许可**：本项目代码采用 [MIT License](LICENSE) 开源（`Copyright (c) 2026 orangeblue`）。
- **数据来源**：人机数据源自 Brockbank & Vul (2024, *Cognitive Psychology*) 与 Cross et al. (2025, *CCN*, `erik-brockbank/hm_rps_public`)；真人对局数据源自 Brockbank & Vul (2021, *Games*, `erik-brockbank/rps-dyads`)。第三方归属详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，引用格式见 [`CITATION.cff`](CITATION.cff)。
