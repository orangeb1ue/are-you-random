# are-you-random（《你真的随机吗？》）

**石头、布、剪刀各出 100 次，下一拳依然可能很好猜——但好猜的人能否获胜，取决于对手如何回应。**  
*基于严格防泄漏时序机器学习与模 3（Z₃）循环相对编码的人类石头剪刀布决策可预测性研究，配套完整本地 Python AI 竞技场。*

[English README](README.md) · [核心研究结果](#核心研究结果按协议严格分列) · [复现研究实验](#复现研究实验) · [运行本地完整竞技场](#运行本地完整-python-竞技场) · [MIT 协议](LICENSE)

[下载玩家 A 互动演示](https://github.com/orangeb1ue/are-you-random/releases/download/v1.0.1/player-a.html)，用浏览器打开 `player-a.html`，猜猜第 21 轮会出什么。这个单文件案例可离线体验，完整 AI 对战需运行下方的本地竞技场。

![are-you-random 本地完整 Python AI 竞技场实测画面（中文界面）](figures/arena_preview_zh.png)

---

## 核心问题与项目的两大组成部分

即使人类出拳的边际分布几乎均匀（人机对局平均边际熵 `1.525 / 1.585 bits`，真人对局 `1.565 bits`），顺序里仍隐藏着显著的转移惯性与策略适应结构。我们在两套公开真实人类行为数据（共 **289 人、86,552 次有效出拳**）上系统研究了这一现象，并开源完整的离线研究代码与本地全量模型 AI 竞技场：

| 对比维度 | A. 论文式离线研究 (`experiments/`) | B. Python 本地完整 AI 竞技场 (`arena/`) |
| :--- | :--- | :--- |
| **运行环境** | 可从头复现的 Python S1–S9 实验脚本（`src/`、`experiments/`、`scripts/`） | 本地 Flask 服务（`arena/server.py`），支持中英文切换、按键 `1/2/3` 或可选摄像头 |
| **模型构成** | 35 组系统对照：马尔可夫、243/252 维树模型、ResMLP、Causal-GRU/LSTM/Transformer、六模型校准融合与 Fixed-Share | 5 大全量预训练模型（LightGBM-Z₃、XGBoost-Z₃、ResMLP-Z₃、双路 Causal-GRU）+ 现场个人 LightGBM 微调 + 6 专家 Fixed-Share |
| **数据划分与计分** | 按整人分层 `109 / 37 / 37`（人机 54,600 轮）与按整对 53 对真人（31,669 轮）；第 2 轮起计分 | 合并 289 人按人/按对 `82/18` 划分训练；5 种互动模式，第 1 局起计分 |
| **验证边界** | 在已记录的对局上逐轮预测下一拳 | 课堂演示、直接挑战、学我 N 局再战、六模型车轮战、随机性极限体检与可选本地 WASM 手势 |

> **口径提示**：离线预测准确率（`73.45%` / `49.12%`）不等于实时对战胜率。真人实时对抗时会主动反套路引起分布漂移；且期望净分最优策略（赢 `+1` / 平 `0` / 负 `−1`）在概率接近时可能「猜中却平局」（如预测概率石 `24%` / 布 `37%` / 剪 `39%` 时，出剪刀期望净分 `+0.13` 高于出石头 `+0.02`）。

---

## 核心研究结果（按协议严格分列）

以下核心指标均与 [`results/reference/`](results/reference/) 中的审核聚合结果文件自动核对一致。完整 35 组排行榜、统计检验与讨论见 [`research/REPORT_zh.md`](research/REPORT_zh.md) 和 [`research/AUDIT_AND_REPRODUCIBILITY.md`](research/AUDIT_AND_REPRODUCIBILITY.md)。

| 数据环境与协议 | 模型 / 对照方法 | 样本数 | 准确率 | 对数损失 | 协议与统计说明 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 人机独立测试（37 新玩家） | 均匀随机（理论精确基准） | 11,033 | 33.33% | 1.0986 | 严格理论期望（ln 3） |
| 人机独立测试（37 新玩家） | 个人历史频率基线 | 11,033 | 38.14% | 1.0678 | 仅统计玩家本人过去边际次数 |
| 人机独立测试（37 新玩家） | 顺移 +1 简单规则（课堂参照） | 11,033 | 44.59% | — | 事后教学参照 `4,920/11,033`（验证组个案 A 为 `295/299`） |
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

## 环境安装

建议使用 Python `>= 3.10`（依赖已移除平台专属 NVIDIA 包，补充 `pyarrow` Parquet 引擎，支持 Windows / Linux / macOS）：

```bash
# 完整科研复现依赖（GPU 用户可先按 PyTorch 官网安装对应 CUDA 版本）
pip install -r requirements.txt

# 若仅运行本地完整 Python 竞技场，可安装轻量依赖：
pip install -r requirements-arena.txt
```

---

## 复现研究实验

为遵守上游许可与保护受试者隐私，本仓库**不再分发原始逐轮日志或个人问卷文本**。通过 `scripts/download_data.py` 获取固定上游提交并核对 SHA-256（详见 [`data/README.md`](data/README.md)）：

```bash
# 1. 快速功能验证（无需外部数据或预训练权重，约 10 秒）
python scripts/reproduce.py --mode smoke

# 2. 获取固定版本上游数据并校验 SHA-256
python scripts/download_data.py

# 3. 基线实验复现（S1 清洗切分 + S2 全部 19 组基准）
python scripts/reproduce.py --mode baseline

# 4. 核心成果复现（S1–S3：使用审计后的固定超参从零重训全部树模型与 PyTorch 深度模型，
#    在验证集重新拟合融合权重与校准温度，在测试集独立评估）
python scripts/reproduce.py --mode main
python scripts/verify_results.py --mode main

# 5. 全量研究复现（S1–S9：重新 Optuna 搜参、消融、SHAP、LOSO、乱序重训、DiD 与全部图表）
python scripts/reproduce.py --mode full --resume
python scripts/verify_results.py --mode full
```

`--resume` 会校验各阶段的代码、参数、运行环境和产物哈希。由 `main` 转入 `full` 时，兼容的 S1、S2 可复用，S3 重新搜参，后续阶段随之重跑。表中数值来自固定参考结果，重新搜参时可能略有变化。

安装科研及竞技场依赖后，可运行以下测试，无需外部数据或权重。

```bash
python -m pip install pytest
python -m pytest -q
```

---

## 运行本地完整 Python 竞技场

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
├── LICENSE                       # MIT License (Copyright (c) 2026 orangeblue)
├── CITATION.cff                  # 引用元数据
├── THIRD_PARTY_NOTICES.md        # 上游数据与第三方组件归属说明
├── pyproject.toml                # 项目打包与可选依赖配置
├── configs/                      # 统一实验配置、固定数据校验清单与固定超参
├── src/                          # 数据清洗、按人切分、因果/Z3 特征、基线与深度学习模型
├── experiments/                  # S1–S6、S9 科研实验脚本与完整性校验
├── scripts/                      # download_data.py、reproduce.py、verify_results.py、fetch_vision_assets.py
├── tests/                        # 科研流水线单元测试与 Arena V6 验收测试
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
