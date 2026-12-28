"""Real-time Multi-Model RPS Arena Engine.

Faithfully serves the flagship models from Are-You-Really-Random:
  - Fixed-Share Online Adaptive Meta-Predictor (Herbster-Warmuth Hedge)
  - Calibrated Multi-Family Ensemble (Z3 + Temperature Scaling)
  - LightGBM (Z3-Tuned)
  - XGBoost (Z3-Tuned)
  - Residual-MLP (Z3-Equiv)
  - Causal-GRU (Full-Trajectory PyTorch Sequence RNN, Abs & Z3)
  - Online Individual VMM + Fast-Forgetting Exponential Expert (Zero Pretraining)
  - Personalized Fine-Tuned LightGBM-Z3 (trained live after N calibration rounds!)

Guarantees strict anti-cheat commitment: every round's AI prediction & bot move
are computed strictly from rounds 1..t-1 BEFORE the human submits round t.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import INT_TO_MOVE, compute_rps_outcome
from src.deep_models import CausalRNNModel, TabularResMLP
from src.features import (
    _compute_player_causal_features,
    build_z3_equivariant_features,
    z3_probs_to_absolute_probs,
)
from src.metrics import normalize_probs

MOVE_ZH = {0: "石头", 1: "布", 2: "剪刀"}
OUTCOME_ZH = {0: "你输了", 1: "平局", 2: "你赢了"}

MODEL_CATALOG = [
    {
        "id": "fixed_share_meta",
        "name": "Fixed-Share 在线元学习",
        "short": "Fixed-Share 元学习",
        "family": "Online Meta",
        "paper_acc": 0.7370,
        "arena_note": "竞技场版：初始 6 专家（η=0.55, α=0.035），按本场对数损失动态调权；微调后自动纳入专属模型。",
        "desc": "融合预训练多家族模型 + 在线 VMM + 快速遗忘专家，每局按真实对数损失动态重分配专家权重。",
        "color": "#E05A47",
    },
    {
        "id": "ensemble_z3",
        "name": "多家族校准融合 (Z3+TempCal)",
        "short": "多家族融合",
        "family": "Ensemble",
        "paper_acc": 0.7345,
        "arena_note": "竞技场版含 5 分量（LightGBM/XGBoost/ResMLP + 绝对与相对两路 GRU），在合并数据验证集拟合权重与温度。",
        "desc": "梯度提升树、残差网络与因果 GRU 的验证集加权融合，经标量温度缩放校准概率。",
        "color": "#2563EB",
    },
    {
        "id": "lgbm_z3",
        "name": "LightGBM (Z3 相对编码)",
        "short": "LightGBM-Z3",
        "family": "GBDT",
        "paper_acc": 0.7323,
        "arena_note": "基于 243 维严格因果与模 3 相对编码特征训练。",
        "desc": "基于 243 维严格因果特征与模 3 循环相对表示的梯度提升决策树。",
        "color": "#0D9488",
    },
    {
        "id": "xgb_z3",
        "name": "XGBoost (Z3 相对编码)",
        "short": "XGBoost-Z3",
        "family": "GBDT",
        "paper_acc": 0.7315,
        "arena_note": "基于 243 维严格因果特征与 Optuna 调优正则配置训练。",
        "desc": "直方图梯度提升树，结合强正则化约束捕捉多步条件转移交互。",
        "color": "#7C3AED",
    },
    {
        "id": "causal_gru",
        "name": "Causal-GRU (因果序列网络)",
        "short": "Causal-GRU",
        "family": "Deep-Seq",
        "paper_acc": 0.7207,
        "arena_note": "竞技场版融合 60% 绝对编码 GRU（27 维/步）与 40% 相对编码 GRU（23 维/步）。",
        "desc": "双层因果 GRU 循环神经网络，逐轮读取对局序列并动态更新隐状态记忆。",
        "color": "#D97706",
    },
    {
        "id": "online_vmm",
        "name": "纯在线读心 (VMM + 快速遗忘)",
        "short": "纯在线 VMM",
        "family": "Online-Only",
        "paper_acc": 0.7024,
        "arena_note": "零预训练，完全从本场已发生对局实时估计条件转移概率。",
        "desc": "零预训练纯现场学习，结合变阶马尔可夫与指数遗忘机制追踪近期套路。",
        "color": "#0284C7",
    },
]

GAUNTLET_ORDER = [
    "online_vmm",
    "causal_gru",
    "xgb_z3",
    "lgbm_z3",
    "ensemble_z3",
    "fixed_share_meta",
]


def _apply_temperature(p: np.ndarray, temp: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0)
    p = p / p.sum()
    logits = np.log(p) / max(0.05, float(temp))
    logits -= logits.max()
    e = np.exp(logits)
    return e / e.sum()


def _entropy3(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def sample_rule_move(target_move: int, rng: np.random.Generator, p_rule: float = 0.90) -> int:
    """Brockbank & Vul §2.3 exact rule sampling: p_rule for target, (1-p_rule)/2 for each of the other 2 moves."""
    u = float(rng.random())
    if u < p_rule:
        return int(target_move)
    rem = (1.0 - p_rule) * 0.5
    if u < p_rule + rem:
        return (int(target_move) + 1) % 3
    return (int(target_move) + 2) % 3


def compute_expected_payoffs(pred_human_probs: np.ndarray) -> List[float]:
    """Raw full-precision expected net score E[payoff(b)] = P(win) - P(loss) for AI move b in {0:R, 1:P, 2:S}."""
    p = np.clip(np.asarray(pred_human_probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return [float(p[(b - 1) % 3] - p[(b + 1) % 3]) for b in range(3)]


def explain_ai_decision(
    pred_human_probs: np.ndarray,
    bot_move: int,
    policy: str,
    effective_model: str,
    human_move: Optional[int] = None,
    prev_human_move: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a strategy-faithful, plain-Chinese explanation of why AI predicted and played this move.

    All expected values are computed from raw probabilities; rounding happens only when formatting display fields.
    """
    p = np.clip(np.asarray(pred_human_probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    ev = compute_expected_payoffs(p)
    top_pred = int(np.argmax(p))
    best_ev_move = int(np.argmax(ev))

    actions_table = []
    for b in range(3):
        win_p = float(p[(b - 1) % 3])
        lose_p = float(p[(b + 1) % 3])
        tie_p = float(p[b])
        actions_table.append(
            {
                "move": b,
                "name": MOVE_ZH[b],
                "win_prob": win_p,
                "lose_prob": lose_p,
                "tie_prob": tie_p,
                "ev": ev[b],
                "chosen": b == int(bot_move),
            }
        )

    outcome_note = ""
    if human_move is not None and human_move in (0, 1, 2):
        oc = compute_rps_outcome(human_move, int(bot_move))
        pred_hit = top_pred == int(human_move)
        oc_str = {2: "你赢了", 1: "平局", 0: "AI 赢了"}[oc]
        outcome_note = f"你实际出了「{MOVE_ZH[human_move]}」：{'预测命中' if pred_hit else '未猜中'}，本局结果{oc_str}。"

    if effective_model == "uniform_random":
        strategy_label = "纯均匀随机（基准）"
        summary = f"本局对手固定按 1/3 等概率随机出拳，实际出了「{MOVE_ZH[bot_move]}」（不利用预测结果）。"
    elif effective_model in ("l2_mimic", "warmup_l2_mimic"):
        strategy_label = "L2 模仿上一拳（玩家 A 的对手规则）"
        if prev_human_move is None or prev_human_move < 0:
            summary = f"第 1 局尚无上一拳历史，L2 机器人等概率随机出了「{MOVE_ZH[bot_move]}」。"
        elif int(bot_move) == int(prev_human_move):
            summary = f"你上一拳出了「{MOVE_ZH[prev_human_move]}」，L2 机器人有 90% 概率模仿你的上一拳（另两种各 5%），本局模仿出了「{MOVE_ZH[bot_move]}」。"
        else:
            summary = f"你上一拳出了「{MOVE_ZH[prev_human_move]}」，本局落入了 10% 非模仿分支（另两种各 5%），L2 机器人出了「{MOVE_ZH[bot_move]}」。"
    elif effective_model == "warmup_uniform":
        strategy_label = "热身 · 纯均匀随机"
        summary = f"热身采样阶段对手完全等概率随机出拳（本局出「{MOVE_ZH[bot_move]}」），用于客观收集你的行为习惯。"
    elif effective_model == "warmup_l1_self_plus":
        strategy_label = "热身 · L1 自身顺移规则（90% / 5% / 5%）"
        summary = f"热身 L1 机器人有 90% 概率顺移自己上一拳（另两种各 5%），本局出了「{MOVE_ZH[bot_move]}」。"
    elif effective_model == "warmup_l3_wsls_bot":
        strategy_label = "热身 · L3 胜负条件规则（90% / 5% / 5%）"
        summary = f"热身 L3 机器人按 90% 概率根据上轮胜负切换手势（另两种各 5%），本局出了「{MOVE_ZH[bot_move]}」。"
    elif policy == "pure_counter":
        strategy_label = "纯克制最大概率手势"
        counter_m = (top_pred + 1) % 3
        summary = (
            f"模型最可能猜你出「{MOVE_ZH[top_pred]}」（{p[top_pred]*100:.0f}%）。"
            f"当前采用「纯克制最大概率」策略，直接选择克制它的「{MOVE_ZH[counter_m]}」（期望净分 {ev[counter_m]:+.2f}）。"
        )
    elif policy == "soft_exploit":
        strategy_label = "柔和探索（按期望净分 Softmax 抽样）"
        summary = (
            f"模型最可能猜你出「{MOVE_ZH[top_pred]}」（{p[top_pred]*100:.0f}%）。"
            f"当前采用「柔和探索」策略，按各动作期望净分加权随机抽样以防被反套路，本局抽中「{MOVE_ZH[bot_move]}」（期望净分 {ev[bot_move]:+.2f}）。"
        )
    else:
        strategy_label = "期望净分最优（赢 +1 / 负 −1 / 平 0）"
        pure_c = (top_pred + 1) % 3
        if int(bot_move) == pure_c:
            summary = (
                f"模型猜你最可能出「{MOVE_ZH[top_pred]}」（{p[top_pred]*100:.0f}%），"
                f"选择克制它的「{MOVE_ZH[bot_move]}」期望净分最高（{ev[bot_move]:+.2f} = 赢 {p[(bot_move-1)%3]*100:.0f}% − 输 {p[(bot_move+1)%3]*100:.0f}%）。"
            )
        else:
            summary = (
                f"模型猜你最可能出「{MOVE_ZH[top_pred]}」（{p[top_pred]*100:.0f}%），"
                f"但直接出「{MOVE_ZH[pure_c]}」输的风险偏高（期望净分 {ev[pure_c]:+.2f}）；"
                f"改出「{MOVE_ZH[bot_move]}」输的风险更低，平均期望净分更高（{ev[bot_move]:+.2f} = 赢 {p[(bot_move-1)%3]*100:.0f}% − 输 {p[(bot_move+1)%3]*100:.0f}%）。"
            )

    return {
        "strategy_label": strategy_label,
        "policy": policy,
        "effective_model": effective_model,
        "top_pred_move": top_pred,
        "top_pred_name": MOVE_ZH[top_pred],
        "best_ev_move": best_ev_move,
        "bot_move": int(bot_move),
        "bot_move_name": MOVE_ZH[int(bot_move)],
        "probs_raw": [float(x) for x in p],
        "ev_raw": [float(x) for x in ev],
        "actions": actions_table,
        "summary": summary,
        "outcome_note": outcome_note,
    }


def choose_counter_move(
    pred_human_probs: np.ndarray,
    policy: str = "bayes_optimal",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, List[float]]:
    """Choose the AI's move given predicted human move probabilities P(R, P, S).

    Expected payoff of AI playing action b in {0:R, 1:P, 2:S}:
      E[payoff(b)] = P(human plays (b-1)%3) - P(human plays (b+1)%3)
    """
    p = np.clip(np.asarray(pred_human_probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    ev = compute_expected_payoffs(p)
    rng = rng or np.random.default_rng()

    # If distribution is effectively uniform, break ties uniformly at random
    if float(np.max(p) - np.min(p)) < 1e-4:
        return int(rng.integers(0, 3)), ev

    if policy == "pure_counter":
        best_h = int(np.argmax(p))
        return (best_h + 1) % 3, ev
    elif policy == "soft_exploit":
        ev_arr = np.array(ev, dtype=np.float64)
        logits = (ev_arr - ev_arr.max()) * 6.0
        probs = np.exp(logits)
        probs /= probs.sum()
        return int(rng.choice(3, p=probs)), ev
    else:
        ev_arr = np.array(ev, dtype=np.float64)
        best_val = ev_arr.max()
        ties = np.where(np.abs(ev_arr - best_val) < 1e-6)[0]
        return int(rng.choice(ties)), ev


class ArenaModelHub:
    """Loads all pretrained flagship models once into memory for <10ms live inference."""

    def __init__(self, models_dir: Path | None = None):
        self.models_dir = models_dir or (ROOT / "models" / "arena")
        meta_path = self.models_dir / "arena_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Arena models not found at {meta_path}.\n"
                "Pretrained model weights are not distributed in this repository.\n"
                "To build them locally from the pinned public datasets, run:\n"
                "  1. python scripts/download_data.py\n"
                "  2. python arena/train_arena_models.py"
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.z3_feature_names: List[str] = self.meta["z3_feature_names"]
        self.window: int = int(self.meta["window"])
        self.alpha: float = float(self.meta["alpha"])
        self.round1_prior = np.array(self.meta["round1_prior"], dtype=np.float64)
        self.ens_weights: Dict[str, float] = self.meta["ensemble_weights"]
        self.ens_temp: float = float(self.meta["ensemble_temperature"])

        # Load tree models
        self.lgbm_z3 = joblib.load(self.models_dir / "lgbm_z3.joblib")
        self.xgb_z3 = joblib.load(self.models_dir / "xgb_z3.joblib")

        # Load PyTorch models on CPU for ultra-low-latency single-sample inference
        mlp_ckpt = torch.load(self.models_dir / "resmlp_z3.pt", map_location="cpu", weights_only=False)
        self.resmlp_z3 = TabularResMLP(
            in_dim=mlp_ckpt["in_dim"],
            hidden_dim=mlp_ckpt["hidden_dim"],
            n_blocks=mlp_ckpt["n_blocks"],
            dropout=mlp_ckpt["dropout"],
        )
        self.resmlp_z3.load_state_dict(mlp_ckpt["state_dict"])
        self.resmlp_z3.eval()
        self.mlp_mean = np.asarray(mlp_ckpt["scaler_mean"], dtype=np.float32)
        self.mlp_scale = np.where(
            np.asarray(mlp_ckpt["scaler_scale"], dtype=np.float32) == 0,
            1.0,
            np.asarray(mlp_ckpt["scaler_scale"], dtype=np.float32),
        )

        gru_z3_ckpt = torch.load(self.models_dir / "causal_gru_z3.pt", map_location="cpu", weights_only=False)
        self.gru_z3 = CausalRNNModel(
            in_dim=gru_z3_ckpt["in_dim"],
            hidden_dim=gru_z3_ckpt["hidden_dim"],
            num_layers=gru_z3_ckpt["num_layers"],
            dropout=gru_z3_ckpt["dropout"],
            rnn_type=gru_z3_ckpt["rnn_type"],
        )
        self.gru_z3.load_state_dict(gru_z3_ckpt["state_dict"])
        self.gru_z3.eval()

        gru_abs_ckpt = torch.load(self.models_dir / "causal_gru_abs.pt", map_location="cpu", weights_only=False)
        self.gru_abs = CausalRNNModel(
            in_dim=gru_abs_ckpt["in_dim"],
            hidden_dim=gru_abs_ckpt["hidden_dim"],
            num_layers=gru_abs_ckpt["num_layers"],
            dropout=gru_abs_ckpt["dropout"],
            rnn_type=gru_abs_ckpt["rnn_type"],
        )
        self.gru_abs.load_state_dict(gru_abs_ckpt["state_dict"])
        self.gru_abs.eval()

        # Compact stratified cohort prior for instant N-round personalized fine-tuning
        prior_npz = np.load(self.models_dir / "cohort_prior_z3.npz")
        self.prior_X = prior_npz["X"].astype(np.float32)
        self.prior_y = prior_npz["y"].astype(np.int64)

        # Load audited LightGBM hyperparameters for personalized fine-tuning
        hp_candidates = [
            ROOT / "configs" / "fixed_hyperparams.json",
            ROOT / "results" / "s3_tuning_and_ensemble_meta.json",
            ROOT / "results" / "reference" / "s3_tuning_and_ensemble_meta.json",
        ]
        hp_file = next((p for p in hp_candidates if p.exists()), None)
        if hp_file is not None:
            with open(hp_file, "r", encoding="utf-8") as f:
                self.lgb_base_params = dict(json.load(f)["best_hyperparams"]["LightGBM_Z3"])
        else:
            self.lgb_base_params = {
                "objective": "multiclass",
                "num_class": 3,
                "learning_rate": 0.04,
                "num_leaves": 31,
                "max_depth": 5,
            }

    def build_history_features(self, history: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Build strict causal features for history + 1 dummy future row (next round to predict)."""
        rows = []
        for h in history:
            rows.append(
                {
                    "game_id": "live_arena",
                    "player_id": "live_human",
                    "round_index": int(h["round"]),
                    "bot_strategy": "live_arena",
                    "human_move": int(h["human_move"]),
                    "opp_move": int(h["bot_move"]),
                    "outcome": int(h["outcome"]),
                    "player_rt": float(h.get("rt_ms", 700.0)),
                    "outcome_viewtime": float(h.get("viewtime_ms", 1200.0)),
                    "player_points": float(1.0 if h["outcome"] == 2 else (-1.0 if h["outcome"] == 0 else 0.0)),
                    "is_valid_target": True,
                }
            )
        next_round = len(history) + 1
        rows.append(
            {
                "game_id": "live_arena",
                "player_id": "live_human",
                "round_index": next_round,
                "bot_strategy": "live_arena",
                "human_move": -1,
                "opp_move": -1,
                "outcome": -1,
                "player_rt": np.nan,
                "outcome_viewtime": np.nan,
                "player_points": 0.0,
                "is_valid_target": False,
            }
        )
        df = pd.DataFrame(rows)
        feat_df = _compute_player_causal_features(df, window=self.window, alpha=self.alpha)
        abs_full = pd.concat(
            [
                df[
                    [
                        "game_id",
                        "player_id",
                        "round_index",
                        "bot_strategy",
                        "human_move",
                        "opp_move",
                        "outcome",
                        "is_valid_target",
                    ]
                ].reset_index(drop=True),
                feat_df.reset_index(drop=True),
            ],
            axis=1,
        )
        z3_full, _ = build_z3_equivariant_features(abs_full, window=self.window)
        return abs_full, z3_full

    def _build_live_seq_tensor(self, history: List[Dict[str, Any]], z3_mode: bool) -> Tuple[torch.Tensor, int]:
        """Build exact causal trajectory tensor of shape (1, T+1, D) matching src/deep_models.py."""
        T = len(history) + 1
        d_in = 23 if z3_mode else 27
        X = np.zeros((1, T, d_in), dtype=np.float32)

        last_valid_hm = -1
        last_valid_om = -1
        prev_self_tr = -1
        prev_opp_tr = -1
        prev_cross_tr = -1

        for t in range(T):
            ridx = t + 1
            if t >= 1:
                prev = history[t - 1]
                p_hm = int(prev["human_move"])
                p_om = int(prev["bot_move"])
                p_oc = int(prev["outcome"])
                rt_val = np.log1p(np.clip(float(prev.get("rt_ms", 700.0)), 0.0, 30000.0))
                vt_val = np.log1p(np.clip(float(prev.get("viewtime_ms", 1200.0)), 0.0, 30000.0))
                rt_s = (rt_val - 6.5) / 1.0
                vt_s = (vt_val - 7.3) / 1.0

                offset = 0
                if not z3_mode:
                    X[0, t, offset + (p_hm if p_hm >= 0 else 3)] = 1.0
                    offset += 4
                    X[0, t, offset + (p_om if p_om >= 0 else 3)] = 1.0
                    offset += 4
                else:
                    rel_opp = (p_om - last_valid_hm) % 3 if (p_om >= 0 and last_valid_hm >= 0) else 3
                    X[0, t, offset + rel_opp] = 1.0
                    offset += 4

                X[0, t, offset + (p_oc if p_oc >= 0 else 3)] = 1.0
                offset += 4
                X[0, t, offset + (prev_self_tr if prev_self_tr >= 0 else 3)] = 1.0
                offset += 4
                X[0, t, offset + (prev_opp_tr if prev_opp_tr >= 0 else 3)] = 1.0
                offset += 4
                X[0, t, offset + (prev_cross_tr if prev_cross_tr >= 0 else 3)] = 1.0
                offset += 4
                X[0, t, offset] = float(rt_s)
                X[0, t, offset + 1] = float(vt_s)
                X[0, t, offset + 2] = float(min(ridx, 300)) / 300.0
            else:
                X[0, t, -1] = float(min(ridx, 300)) / 300.0

            if t < len(history):
                cur = history[t]
                hm_t = int(cur["human_move"])
                om_t = int(cur["bot_move"])
                prev_self_tr = (hm_t - last_valid_hm) % 3 if (hm_t >= 0 and last_valid_hm >= 0) else -1
                prev_opp_tr = (om_t - last_valid_om) % 3 if (om_t >= 0 and last_valid_om >= 0) else -1
                prev_cross_tr = (hm_t - last_valid_om) % 3 if (hm_t >= 0 and last_valid_om >= 0) else -1
                if hm_t >= 0:
                    last_valid_hm = hm_t
                if om_t >= 0:
                    last_valid_om = om_t

        return torch.from_numpy(X), last_valid_hm

    def predict_pretrained(self, history: List[Dict[str, Any]]) -> Tuple[Dict[str, np.ndarray], np.ndarray, int]:
        """Predict next human move probabilities with all pretrained flagship models."""
        if len(history) == 0:
            # Round 1: Z3 models have no reference move yet; use empirical human Round-1 opening prior
            # for absolute sequence model & slight blend, while keeping fair distributions
            p_r1 = self.round1_prior.copy()
            p_unif = np.full(3, 1.0 / 3.0, dtype=np.float64)
            return (
                {
                    "lgbm_z3": p_r1.copy(),
                    "xgb_z3": p_r1.copy(),
                    "resmlp_z3": p_r1.copy(),
                    "causal_gru_z3": p_unif.copy(),
                    "causal_gru_abs": p_r1.copy(),
                    "causal_gru": p_r1.copy(),
                    "ensemble_z3": p_r1.copy(),
                },
                np.zeros((1, len(self.z3_feature_names)), dtype=np.float32),
                -1,
            )

        _, z3_full = self.build_history_features(history)
        x_row = z3_full.iloc[[-1]][self.z3_feature_names].values.astype(np.float32)
        ref_move = int(z3_full["ref_move"].iloc[-1])

        # Tree models (Z3 -> Absolute)
        p_lgb_rel = self.lgbm_z3.predict_proba(x_row)
        p_lgb = z3_probs_to_absolute_probs(p_lgb_rel, np.array([ref_move]))[0]

        p_xgb_rel = self.xgb_z3.predict_proba(x_row)
        p_xgb = z3_probs_to_absolute_probs(p_xgb_rel, np.array([ref_move]))[0]

        # Residual-MLP (Z3 -> Absolute)
        x_mlp_s = (x_row - self.mlp_mean) / self.mlp_scale
        with torch.no_grad():
            p_mlp_rel = F.softmax(self.resmlp_z3(torch.from_numpy(x_mlp_s)), dim=-1).numpy()
        p_mlp = z3_probs_to_absolute_probs(p_mlp_rel, np.array([ref_move]))[0]

        # Causal-GRU (Z3 & Absolute)
        seq_z3, seq_ref = self._build_live_seq_tensor(history, z3_mode=True)
        seq_abs, _ = self._build_live_seq_tensor(history, z3_mode=False)
        with torch.no_grad():
            p_gz_rel = F.softmax(self.gru_z3(seq_z3)[0, -1], dim=-1).numpy()[None, :]
            p_ga = F.softmax(self.gru_abs(seq_abs)[0, -1], dim=-1).numpy()
        p_gz = z3_probs_to_absolute_probs(p_gz_rel, np.array([seq_ref]))[0]

        # Combined Causal-GRU display head (60% Abs + 40% Z3, honoring S3 finding that Abs GRU led slightly)
        p_gru = 0.60 * p_ga + 0.40 * p_gz
        p_gru = p_gru / p_gru.sum()

        # Calibrated Multi-Family Ensemble
        comp = {
            "lgbm_z3": p_lgb,
            "xgb_z3": p_xgb,
            "resmlp_z3": p_mlp,
            "causal_gru_z3": p_gz,
            "causal_gru_abs": p_ga,
        }
        p_ens_raw = sum(float(self.ens_weights.get(k, 0.0)) * comp[k] for k in comp)
        p_ens = _apply_temperature(p_ens_raw, self.ens_temp)

        return (
            {
                "lgbm_z3": normalize_probs(p_lgb[None, :])[0],
                "xgb_z3": normalize_probs(p_xgb[None, :])[0],
                "resmlp_z3": normalize_probs(p_mlp[None, :])[0],
                "causal_gru_z3": normalize_probs(p_gz[None, :])[0],
                "causal_gru_abs": normalize_probs(p_ga[None, :])[0],
                "causal_gru": normalize_probs(p_gru[None, :])[0],
                "ensemble_z3": normalize_probs(p_ens[None, :])[0],
            },
            x_row,
            ref_move,
        )


class LiveOnlineExperts:
    """Streaming implementations of OnlineIndividualVMM + FastForgettingOnlineExpert + NGram matcher."""

    def __init__(self, vmm_alpha: float = 1.2, ff_decay: float = 0.86, ff_alpha: float = 0.45):
        self.vmm_alpha = vmm_alpha
        self.ff_decay = ff_decay
        self.ff_alpha = ff_alpha
        self.reset()

    def reset(self) -> None:
        # Online Individual VMM state
        self.c_marg = np.zeros(3, dtype=float)
        self.c_tr = np.zeros(3, dtype=float)
        self.c_oc_tr = np.zeros((3, 3), dtype=float)
        self.c_pair_tr: Dict[Tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
        self.c_opp_ref: Dict[Tuple[int], np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
        # Short sequence n-gram context matcher (lengths 1..4 on (hm, om) pairs)
        self.ngram_counts: Dict[Tuple, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
        self.pair_seq: List[Tuple[int, int]] = []

        # Fast-Forgetting Exponential Expert state
        self.w_self_tr = np.zeros(3, dtype=float)
        self.w_oc_tr = np.zeros((3, 3), dtype=float)
        self.w_opp_ref = np.zeros((3, 3), dtype=float)

        self.last_hm = -1
        self.last_om = -1
        self.last_oc = -1
        self.last_tr = -1
        self.last_otr = -1

    def predict(self) -> Dict[str, np.ndarray]:
        a = self.vmm_alpha
        p_m = (self.c_marg + a) / (self.c_marg.sum() + 3.0 * a)

        # 1. Online Individual VMM
        if self.last_hm >= 0:
            p_tr = (self.c_tr + a) / (self.c_tr.sum() + 3.0 * a)
            if self.last_oc >= 0:
                p_tr = (self.c_oc_tr[self.last_oc] + a * p_tr) / (self.c_oc_tr[self.last_oc].sum() + a)
            if self.last_oc >= 0 and self.last_tr >= 0:
                c3 = self.c_pair_tr[(self.last_oc, self.last_tr)]
                p_tr = (c3 + a * p_tr) / (c3.sum() + a)
            p_abs_self = np.empty(3, dtype=np.float64)
            for d in range(3):
                p_abs_self[(self.last_hm + d) % 3] = p_tr[d]

            if self.last_om >= 0 and self.last_otr >= 0:
                co = self.c_opp_ref[(self.last_otr,)]
                p_opp_d = (co + a * (1.0 / 3.0)) / (co.sum() + a)
                p_abs_opp = np.empty(3, dtype=np.float64)
                for d in range(3):
                    p_abs_opp[(self.last_om + d) % 3] = p_opp_d[d]
                p_vmm = 0.45 * p_abs_self + 0.40 * p_abs_opp + 0.15 * p_m
            else:
                p_vmm = 0.80 * p_abs_self + 0.20 * p_m

            # Blend slight n-gram history matching if exact suffix appeared >= 2 times
            for k in (4, 3, 2):
                if len(self.pair_seq) >= k:
                    key = tuple(self.pair_seq[-k:])
                    cnt = self.ngram_counts.get(key)
                    if cnt is not None and cnt.sum() >= 2.0:
                        p_ng = (cnt + 0.5) / (cnt.sum() + 1.5)
                        w_ng = min(0.45, float(cnt.sum()) / (float(cnt.sum()) + 3.0))
                        p_vmm = (1.0 - w_ng) * p_vmm + w_ng * p_ng
                        break
        else:
            p_vmm = p_m.copy()
        p_vmm = p_vmm / p_vmm.sum()

        # 2. Fast-Forgetting Exponential Expert
        fa = self.ff_alpha
        if self.last_hm >= 0:
            p_self = (self.w_self_tr + fa) / (self.w_self_tr.sum() + 3.0 * fa)
            if self.last_oc >= 0:
                p_self = (self.w_oc_tr[self.last_oc] + fa * p_self) / (self.w_oc_tr[self.last_oc].sum() + fa)
            p_abs_self = np.empty(3, dtype=np.float64)
            for d in range(3):
                p_abs_self[(self.last_hm + d) % 3] = p_self[d]

            if self.last_om >= 0 and self.last_otr >= 0:
                p_or = (self.w_opp_ref[self.last_otr] + fa) / (self.w_opp_ref[self.last_otr].sum() + 3.0 * fa)
                p_abs_opp = np.empty(3, dtype=np.float64)
                for d in range(3):
                    p_abs_opp[(self.last_om + d) % 3] = p_or[d]
                p_ff = 0.55 * p_abs_self + 0.45 * p_abs_opp
            else:
                p_ff = p_abs_self
        else:
            p_ff = np.full(3, 1.0 / 3.0, dtype=np.float64)
        p_ff = p_ff / p_ff.sum()

        # Combined Online-Only head
        p_online = 0.55 * p_vmm + 0.45 * p_ff
        p_online = p_online / p_online.sum()

        return {
            "online_indiv_vmm": normalize_probs(p_vmm[None, :])[0],
            "online_fast_forget": normalize_probs(p_ff[None, :])[0],
            "online_vmm": normalize_probs(p_online[None, :])[0],
        }

    def update(self, human_move: int, bot_move: int, outcome: int) -> None:
        # Update n-gram suffix table BEFORE appending current pair
        for k in (1, 2, 3, 4):
            if len(self.pair_seq) >= k:
                key = tuple(self.pair_seq[-k:])
                self.ngram_counts[key][human_move] += 1.0
        self.pair_seq.append((human_move, bot_move))

        cur_tr = (human_move - self.last_hm) % 3 if self.last_hm >= 0 else -1
        cur_otr = (bot_move - self.last_om) % 3 if self.last_om >= 0 else -1
        cur_opp_ref = (human_move - self.last_om) % 3 if self.last_om >= 0 else -1

        # Decay fast-forgetting weights
        self.w_self_tr *= self.ff_decay
        self.w_oc_tr *= self.ff_decay
        self.w_opp_ref *= self.ff_decay

        self.c_marg[human_move] += 1.0
        if cur_tr >= 0:
            self.c_tr[cur_tr] += 1.0
            self.w_self_tr[cur_tr] += 1.0
            if self.last_oc >= 0:
                self.c_oc_tr[self.last_oc, cur_tr] += 1.0
                self.w_oc_tr[self.last_oc, cur_tr] += 1.0
                if self.last_tr >= 0:
                    self.c_pair_tr[(self.last_oc, self.last_tr)][cur_tr] += 1.0
        if cur_opp_ref >= 0 and self.last_otr >= 0:
            self.c_opp_ref[(self.last_otr,)][cur_opp_ref] += 1.0
            self.w_opp_ref[self.last_otr, cur_opp_ref] += 1.0

        self.last_hm = human_move
        self.last_om = bot_move
        self.last_oc = outcome
        self.last_tr = cur_tr
        self.last_otr = cur_otr


class ArenaSession:
    """Manages a single live human-vs-AI match across all 4 modes with full analytics."""

    META_EXPERTS_BASE = [
        "lgbm_z3",
        "xgb_z3",
        "resmlp_z3",
        "causal_gru",
        "online_indiv_vmm",
        "online_fast_forget",
    ]

    def __init__(
        self,
        hub: ArenaModelHub,
        mode: str = "direct",
        active_model: str = "fixed_share_meta",
        policy: str = "bayes_optimal",
        warmup_rounds: int = 20,
        warmup_bot: str = "uniform",
        target_rounds: int = 0,
        gauntlet_stage_len: int = 10,
        eta: float = 0.55,
        share_alpha: float = 0.035,
    ):
        self.session_id = uuid.uuid4().hex[:12]
        self.hub = hub
        self.mode = mode  # classroom | direct | learn_then_fight | gauntlet | randomness_test
        self.active_model = active_model
        self.policy = policy  # bayes_optimal | pure_counter | soft_exploit
        self.warmup_rounds = max(5, min(100, int(warmup_rounds)))
        self.warmup_bot = warmup_bot  # uniform | l2_mimic | l1_self_plus | l3_wsls_bot
        self.target_rounds = max(0, int(target_rounds))
        self.gauntlet_stage_len = max(5, min(20, int(gauntlet_stage_len)))
        self.eta = eta
        self.share_alpha = share_alpha
        self.rng = np.random.default_rng()
        self.peek_enabled = False
        self.peeked_round = None
        self.is_preset_demo = False
        self.preset_label: Optional[str] = None

        self.phase = "learning" if mode == "learn_then_fight" else "playing"
        self.history: List[Dict[str, Any]] = []
        self.online = LiveOnlineExperts()

        # Fixed-Share Meta state
        self.meta_experts = list(self.META_EXPERTS_BASE)
        self.meta_weights = np.array([0.24, 0.20, 0.12, 0.14, 0.16, 0.14], dtype=np.float64)
        self.meta_weights /= self.meta_weights.sum()
        self.weight_history: List[Dict[str, Any]] = []

        # Personalized fine-tuned models (unlocked after N rounds in learn_then_fight or manual trigger)
        self.personal_lgbm: Optional[lgb.LGBMClassifier] = None
        self.personal_lr: Optional[Pipeline] = None
        self.personal_trained_rounds: int = 0
        self.learning_report: Optional[Dict[str, Any]] = None

        # Shadow evaluation stats across all tracked models
        self.shadow_stats: Dict[str, Dict[str, Any]] = {}
        for m in MODEL_CATALOG:
            self._init_shadow_bucket(m["id"])

        # Pre-commit round 1 prediction before user clicks!
        self.pending: Dict[str, Any] = {}
        self._prepare_next_round()

    def _init_shadow_bucket(self, mid: str) -> None:
        self.shadow_stats[mid] = {
            "n": 0,
            "correct": 0,
            "ll_sum": 0.0,
            "sim_bot_wins": 0,
            "sim_bot_losses": 0,
            "sim_ties": 0,
            "showdown_n": 0,
            "showdown_correct": 0,
            "showdown_bot_wins": 0,
            "showdown_bot_losses": 0,
            "recent_hits": [],
        }

    def _current_gauntlet_model(self) -> Tuple[str, int]:
        stage_idx = (len(self.history) // self.gauntlet_stage_len) % len(GAUNTLET_ORDER)
        return GAUNTLET_ORDER[stage_idx], stage_idx

    def _choose_rule_bot_move(self, bot_kind: str) -> int:
        if bot_kind == "uniform" or len(self.history) == 0:
            return int(self.rng.integers(0, 3))
        last = self.history[-1]
        last_bot = int(last["bot_move"])
        last_hum = int(last["human_move"])
        bot_oc = 2 - int(last["outcome"])
        if bot_kind == "l2_mimic":
            # Brockbank & Vul L2 opponent_prev_move_nil (Player A's bot): 90% copy human's last valid move, 5% each other
            return sample_rule_move(last_hum, self.rng, p_rule=0.90)
        elif bot_kind == "l1_self_plus":
            # Brockbank & Vul L1 prev_move_positive: exact 90% / 5% / 5%
            return sample_rule_move((last_bot + 1) % 3, self.rng, p_rule=0.90)
        elif bot_kind == "l3_wsls_bot":
            # Brockbank & Vul L3 win_nil_lose_positive: exact 90% / 5% / 5%
            if bot_oc == 2:
                target = last_bot
            elif bot_oc == 0:
                target = (last_bot + 1) % 3
            else:
                target = (last_bot + 2) % 3
            return sample_rule_move(target, self.rng, p_rule=0.90)
        return int(self.rng.integers(0, 3))

    def _predict_personal(self, x_row: np.ndarray, ref_move: int) -> Optional[np.ndarray]:
        if self.personal_lgbm is None or ref_move < 0:
            return None
        p_lgb_rel = self.personal_lgbm.predict_proba(x_row)
        p_lgb = z3_probs_to_absolute_probs(p_lgb_rel, np.array([ref_move]))[0]
        if self.personal_lr is not None:
            p_lr_rel = self.personal_lr.predict_proba(x_row)
            p_lr = z3_probs_to_absolute_probs(p_lr_rel, np.array([ref_move]))[0]
            p = 0.70 * p_lgb + 0.30 * p_lr
        else:
            p = p_lgb
        return normalize_probs(p[None, :])[0]

    def set_peek(self, enabled: bool) -> None:
        """Hiding a revealed prediction cannot restore blind eligibility."""
        self.peek_enabled = enabled
        if enabled and self.pending.get("commit_hash"):
            self.peeked_round = self.pending["round"]

    def _prepare_next_round(self) -> None:
        """Compute all model predictions & commit AI's move strictly BEFORE human chooses."""
        pre_preds, x_row, ref_move = self.hub.predict_pretrained(self.history)
        onl_preds = self.online.predict()

        all_preds: Dict[str, np.ndarray] = {**pre_preds, **onl_preds}

        p_pers = self._predict_personal(x_row, ref_move)
        if p_pers is not None:
            all_preds["personal_tuned"] = p_pers

        # Fixed-Share Meta mixture across active meta experts
        p_meta = np.zeros(3, dtype=np.float64)
        for w, ename in zip(self.meta_weights, self.meta_experts):
            p_meta += float(w) * all_preds.get(ename, np.full(3, 1.0 / 3.0))
        p_meta = normalize_probs(p_meta[None, :])[0]
        all_preds["fixed_share_meta"] = p_meta

        # Determine which model controls the AI's actual move this round
        effective_model = self.active_model
        gauntlet_stage = None
        if self.mode == "gauntlet":
            effective_model, gauntlet_stage = self._current_gauntlet_model()
        elif self.mode == "randomness_test":
            effective_model = "uniform_random"
        elif self.mode == "learn_then_fight" and self.phase == "learning":
            effective_model = f"warmup_{self.warmup_bot}"

        if effective_model == "uniform_random":
            bot_move = int(self.rng.integers(0, 3))
            bot_ev = [0.0, 0.0, 0.0]
            active_probs = all_preds["fixed_share_meta"]
        elif effective_model == "l2_mimic":
            bot_move = self._choose_rule_bot_move("l2_mimic")
            bot_ev = [0.0, 0.0, 0.0]
            active_probs = all_preds["fixed_share_meta"]
        elif effective_model.startswith("warmup_"):
            bot_move = self._choose_rule_bot_move(self.warmup_bot)
            bot_ev = [0.0, 0.0, 0.0]
            active_probs = all_preds["fixed_share_meta"]
        else:
            active_probs = all_preds.get(effective_model, p_meta)
            bot_move, bot_ev = choose_counter_move(active_probs, policy=self.policy, rng=self.rng)

        # Cryptographic anti-cheat commitment hash of AI's pre-committed move
        nonce = secrets.token_hex(6)
        commit_plain = f"round={len(self.history)+1}|bot_move={INT_TO_MOVE[bot_move]}|nonce={nonce}"
        commit_hash = hashlib.sha256(commit_plain.encode("utf-8")).hexdigest()[:16]

        if self.peek_enabled:
            self.peeked_round = len(self.history) + 1
        self.pending = {
            "round": len(self.history) + 1,
            "all_preds": all_preds,
            "active_probs": active_probs,
            "effective_model": effective_model,
            "gauntlet_stage": gauntlet_stage,
            "bot_move": bot_move,
            "bot_ev": bot_ev,
            "nonce": nonce,
            "commit_plain": commit_plain,
            "commit_hash": commit_hash,
            "meta_weights_snapshot": {
                e: float(w) for e, w in zip(self.meta_experts, self.meta_weights)
            },
        }

    def fit_personal_model(self) -> Dict[str, Any]:
        """Train a genuinely personalized LightGBM-Z3 + Logistic-Z3 on the user's rounds + cohort prior."""
        t0 = time.perf_counter()
        if len(self.history) < 4:
            return {"ok": False, "reason": "至少需要 4 局历史数据才能进行专属微调。"}

        _, z3_full = self.hub.build_history_features(self.history)
        hist_df = z3_full.iloc[:-1]  # exclude dummy row
        valid = (hist_df["round_index"] >= 2) & (hist_df["target_z3"] >= 0)
        sub = hist_df.loc[valid]

        if len(sub) < 3:
            return {"ok": False, "reason": "有效连续回合不足，请多玩几局。"}

        X_user = sub[self.hub.z3_feature_names].values.astype(np.float32)
        y_user = sub["target_z3"].values.astype(np.int64)
        n_u = len(y_user)

        # Combine compact human cohort prior (weight 1.0) with heavily upweighted personal rounds
        # Target: user's rounds account for ~48% of total gradient mass so tree splits adapt sharply to YOU!
        X_prior = self.hub.prior_X
        y_prior = self.hub.prior_y
        w_prior = np.ones(len(y_prior), dtype=np.float32)
        user_weight_each = float(len(y_prior)) * 0.92 / float(n_u)
        w_user = np.full(n_u, user_weight_each, dtype=np.float32)

        X_comb = np.vstack([X_prior, X_user])
        y_comb = np.concatenate([y_prior, y_user])
        w_comb = np.concatenate([w_prior, w_user])

        params = dict(self.hub.lgb_base_params)
        params.update(
            {
                "n_estimators": 140,
                "learning_rate": 0.045,
                "num_leaves": 23,
                "max_depth": 5,
                "min_child_samples": 15,
                "subsample": 0.85,
                "colsample_bytree": 0.65,
                "reg_alpha": 0.5,
                "reg_lambda": 1.0,
                "n_jobs": 4,
                "verbose": -1,
                "random_state": 42 + n_u,
            }
        )
        p_lgb = lgb.LGBMClassifier(**params)
        p_lgb.fit(X_comb, y_comb, sample_weight=w_comb)
        self.personal_lgbm = p_lgb

        # Also fit a regularized linear Z3 adapter if all 3 relative transitions appeared
        if len(np.unique(y_user)) == 3 and n_u >= 8:
            p_lr = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.05, max_iter=300, random_state=42)),
                ]
            )
            p_lr.fit(X_user, y_user)
            self.personal_lr = p_lr
        else:
            self.personal_lr = None

        self.personal_trained_rounds = len(self.history)

        # Register personal_tuned into Fixed-Share Meta & Shadow Leaderboard
        if "personal_tuned" not in self.shadow_stats:
            self._init_shadow_bucket("personal_tuned")
        if "personal_tuned" not in self.meta_experts:
            self.meta_experts.append("personal_tuned")
            # Give personal model a strong 30% initial stake in Fixed-Share Meta!
            scaled = self.meta_weights * 0.70
            self.meta_weights = np.append(scaled, 0.30)
            self.meta_weights /= self.meta_weights.sum()
        else:
            idx = self.meta_experts.index("personal_tuned")
            self.meta_weights *= 0.72
            self.meta_weights[idx] += 0.28
            self.meta_weights /= self.meta_weights.sum()

        fit_ms = (time.perf_counter() - t0) * 1000.0
        report = self._build_learning_report(fit_ms)
        self.learning_report = report

        # Re-prepare the next round only if match is still actively playing
        if self.phase not in ("finished", "ready_for_showdown"):
            self._prepare_next_round()
        return {"ok": True, "fit_ms": round(fit_ms, 1), "report": report}

    def _build_learning_report(self, fit_ms: float) -> Dict[str, Any]:
        analytics = self.compute_analytics()
        lb = self.get_leaderboard()
        best_shadow = lb[0] if lb else None
        findings = analytics["insights"]
        return {
            "rounds_learned": len(self.history),
            "fit_ms": round(fit_ms, 1),
            "h_marginal": analytics["h_marginal"],
            "h_cond": analytics["h_cond"],
            "randomness_score": analytics["randomness_score"],
            "win_stay": analytics["win_stay"],
            "loss_shift": analytics["loss_shift"],
            "fav_move": analytics["fav_move"],
            "phenotype": analytics["phenotype"],
            "best_observer": best_shadow,
            "findings": findings,
        }

    def start_showdown(self, challenger_model: Optional[str] = None) -> None:
        if challenger_model:
            self.active_model = challenger_model
        self.phase = "showdown"
        self._prepare_next_round()

    def play_round(
        self,
        human_move: int,
        rt_ms: float = 700.0,
        viewtime_ms: float = 1200.0,
        teaching_peek: bool = False,
    ) -> Dict[str, Any]:
        """Record human's move against pre-committed AI move, update all models & return full state."""
        if human_move not in (0, 1, 2):
            raise ValueError("human_move must be 0 (rock), 1 (paper), or 2 (scissors).")
        if self.phase == "finished" or not self.pending or self.pending.get("finished"):
            return {
                "ok": False,
                "error": "本场对局已结束，请回看关键一局或点击重开。",
                "finished": True,
                "state": self.get_state(),
            }
        if self.phase == "ready_for_showdown":
            return {
                "ok": False,
                "error": "热身学习已完成，请先点击「开始正式决战」。",
                "finished": False,
                "state": self.get_state(),
            }

        pend = self.pending
        bot_move = int(pend["bot_move"])
        outcome = compute_rps_outcome(human_move, bot_move)  # 2=human win, 1=tie, 0=human loss
        all_preds: Dict[str, np.ndarray] = pend["all_preds"]
        r_num = int(pend["round"])
        teaching_peek = teaching_peek or self.peeked_round == r_num
        is_showdown = (self.phase == "showdown") or (self.mode != "learn_then_fight")

        # 1. Score all shadow models on this round (strictly out-of-sample!)
        tracked_ids = [m["id"] for m in MODEL_CATALOG]
        if "personal_tuned" in all_preds:
            tracked_ids.append("personal_tuned")

        round_model_eval = {}
        for mid in tracked_ids:
            if mid not in all_preds:
                continue
            p = all_preds[mid]
            pred_h = int(np.argmax(p))
            hit = int(pred_h == human_move)
            ll = float(-np.log(np.clip(p[human_move], 1e-6, 1.0)))
            round_model_eval[mid] = {
                "probs": [round(float(x), 4) for x in p],
                "pred_human": pred_h,
                "hit": bool(hit),
                "ll": round(ll, 4),
            }

            # Keep history and online adaptation for every move, but score only blind rounds.
            if teaching_peek:
                continue
            sim_bot_m, _ = choose_counter_move(p, policy=self.policy, rng=self.rng)
            sim_oc = compute_rps_outcome(human_move, sim_bot_m)  # human perspective

            st = self.shadow_stats[mid]
            st["n"] += 1
            st["correct"] += hit
            st["ll_sum"] += ll
            if sim_oc == 0:
                st["sim_bot_wins"] += 1
            elif sim_oc == 2:
                st["sim_bot_losses"] += 1
            else:
                st["sim_ties"] += 1
            if is_showdown:
                st["showdown_n"] += 1
                st["showdown_correct"] += hit
                if sim_oc == 0:
                    st["showdown_bot_wins"] += 1
                elif sim_oc == 2:
                    st["showdown_bot_losses"] += 1
            st["recent_hits"].append(hit)
            if len(st["recent_hits"]) > 15:
                st["recent_hits"] = st["recent_hits"][-15:]

        # 2. Herbster-Warmuth Fixed-Share online weight update AFTER observing true human_move
        expert_p_true = np.array(
            [np.clip(all_preds[e][human_move], 1e-6, 1.0) for e in self.meta_experts],
            dtype=np.float64,
        )
        losses = -np.log(expert_p_true)
        log_v = np.log(np.clip(self.meta_weights, 1e-12, 1.0)) - self.eta * losses
        log_v -= log_v.max()
        v = np.exp(log_v)
        v /= v.sum()
        E = len(self.meta_experts)
        self.meta_weights = (1.0 - self.share_alpha) * v + (self.share_alpha / E)
        self.meta_weights /= self.meta_weights.sum()

        self.weight_history.append(
            {
                "round": r_num,
                "weights": {e: round(float(w), 4) for e, w in zip(self.meta_experts, self.meta_weights)},
            }
        )

        # 3. Update Online Individual VMM & Fast-Forgetting Expert
        self.online.update(human_move, bot_move, outcome)

        # 4. Append round record (preserving raw precision + decision explanation!)
        active_p = pend["active_probs"]
        active_pred = int(np.argmax(active_p))
        prev_hm = int(self.history[-1]["human_move"]) if self.history else None
        decision_exp = explain_ai_decision(
            pred_human_probs=active_p,
            bot_move=bot_move,
            policy=self.policy,
            effective_model=pend["effective_model"],
            human_move=human_move,
            prev_human_move=prev_hm,
        )
        rec = {
            "round": r_num,
            "phase": self.phase,
            "effective_model": pend["effective_model"],
            "policy": self.policy,
            "gauntlet_stage": pend["gauntlet_stage"],
            "human_move": human_move,
            "bot_move": bot_move,
            "outcome": outcome,  # 2=human win, 1=tie, 0=bot win
            "rt_ms": round(float(np.clip(rt_ms, 80.0, 20000.0)), 1),
            "viewtime_ms": round(float(np.clip(viewtime_ms, 100.0, 20000.0)), 1),
            "active_probs": [round(float(x), 4) for x in active_p],
            "active_probs_raw": [float(x) for x in active_p],
            "bot_ev_raw": [float(x) for x in pend.get("bot_ev", [0.0, 0.0, 0.0])],
            "active_pred_human": active_pred,
            "ai_predicted_correctly": bool(active_pred == human_move),
            "teaching_peek": bool(teaching_peek),
            "decision_explanation": decision_exp,
            "commit_hash": pend["commit_hash"],
            "commit_plain": pend["commit_plain"],
            "meta_pred_hit": bool(int(np.argmax(all_preds["fixed_share_meta"])) == human_move),
            "model_eval": round_model_eval,
        }
        self.history.append(rec)

        # 5. Check phase transitions (e.g., end of N-round learning phase!)
        just_finished_learning = False
        if self.mode == "learn_then_fight" and self.phase == "learning" and len(self.history) >= self.warmup_rounds:
            self.phase = "ready_for_showdown"
            self.fit_personal_model()
            self.pending = {
                "finished": False,
                "round": len(self.history) + 1,
                "effective_model": self.active_model,
                "commit_hash": None,
                "active_probs": active_p,
                "bot_move": bot_move,
                "bot_ev": pend.get("bot_ev", [0.0, 0.0, 0.0]),
            }
            just_finished_learning = True

        # Check completion for fixed-length matches
        finished = False
        if self.mode == "randomness_test" and self.target_rounds > 0 and len(self.history) >= self.target_rounds:
            finished = True
            self.phase = "finished"
        elif self.mode == "gauntlet" and len(self.history) >= len(GAUNTLET_ORDER) * self.gauntlet_stage_len:
            finished = True
            self.phase = "finished"
        elif self.mode in ("direct", "classroom") and self.target_rounds > 0 and len(self.history) >= self.target_rounds:
            finished = True
            self.phase = "finished"
        elif self.mode == "learn_then_fight" and self.phase == "showdown" and self.target_rounds > 0:
            showdown_done = sum(1 for h in self.history if h["phase"] == "showdown")
            if showdown_done >= self.target_rounds:
                finished = True
                self.phase = "finished"

        if finished:
            # Stop preparing next round so round N+1 is NEVER locked or displayed!
            self.pending = {
                "finished": True,
                "round": len(self.history),
                "effective_model": pend["effective_model"],
                "commit_hash": None,
                "active_probs": active_p,
                "bot_move": bot_move,
                "bot_ev": pend.get("bot_ev", [0.0, 0.0, 0.0]),
            }
        elif not just_finished_learning:
            self._prepare_next_round()

        return {
            "ok": True,
            "last_round": rec,
            "just_finished_learning": just_finished_learning,
            "finished": finished,
            "state": self.get_state(),
        }

    def get_leaderboard(self) -> List[Dict[str, Any]]:
        catalog_map = {m["id"]: m for m in MODEL_CATALOG}
        catalog_map["personal_tuned"] = {
            "id": "personal_tuned",
            "name": f"专属微调模型 (学你 {self.personal_trained_rounds} 局)",
            "short": "专属微调 LGBM",
            "family": "Personal-FT",
            "paper_acc": None,
            "desc": "融合真实人类先验与你的专属对局样本微调出的个性化 LightGBM-Z3 模型。",
            "color": "#EC4899",
        }
        rows = []
        for mid, st in self.shadow_stats.items():
            info = catalog_map.get(mid)
            if not info:
                continue
            n = st["n"]
            acc = st["correct"] / n if n > 0 else 1.0 / 3.0
            ll = st["ll_sum"] / n if n > 0 else float(np.log(3.0))
            info_gain = float((np.log(3.0) - ll) / np.log(2.0)) if n > 0 else 0.0
            rec15 = float(np.mean(st["recent_hits"])) if st["recent_hits"] else (1.0 / 3.0)
            sim_net = st["sim_bot_wins"] - st["sim_bot_losses"]
            rows.append(
                {
                    "id": mid,
                    "name": info["name"],
                    "short": info["short"],
                    "family": info["family"],
                    "color": info["color"],
                    "paper_acc": info["paper_acc"],
                    "n": n,
                    "correct": st["correct"],
                    "acc": round(acc, 4),
                    "recent15_acc": round(rec15, 4),
                    "log_loss": round(ll, 4),
                    "info_gain_bits": round(info_gain, 4),
                    "sim_bot_wins": st["sim_bot_wins"],
                    "sim_bot_losses": st["sim_bot_losses"],
                    "sim_ties": st["sim_ties"],
                    "sim_net": sim_net,
                    "is_active": mid == self.pending.get("effective_model"),
                }
            )
        rows.sort(key=lambda r: (-r["acc"], r["log_loss"]))
        return rows

    def compute_analytics(self) -> Dict[str, Any]:
        n = len(self.history)
        if n == 0:
            return {
                "n_rounds": 0,
                "move_counts": [0, 0, 0],
                "move_probs": [0.333, 0.333, 0.333],
                "transition_counts": [0, 0, 0],
                "n_transitions": 0,
                "observable_summary": "等待采样：请先出拳，这里会先报告实际出拳次数与相邻转移次数。",
                "fav_move": "暂无",
                "h_marginal": None,
                "h_cond": None,
                "chi2_p": 1.0,
                "wsls_matrix": [[0.333] * 3 for _ in range(3)],
                "wsls_counts": [[0] * 3 for _ in range(3)],
                "win_stay": 0.333,
                "loss_shift": 0.667,
                "stay_rate": 0.333,
                "lz_norm": 1.0,
                "median_rt": 0.0,
                "randomness_score": None,
                "phenotype": {
                    "label": "等待采样",
                    "en": "Sampling",
                    "is_heuristic_only": True,
                    "desc": "出拳后先展示可观察的频次与转移次数；满 12 局以上再给出启发式风格参考（与原论文 9 维 300 轮聚类不同）。",
                    "scores": [0, 0, 0],
                },
                "insights": ["等待采样：请先出拳，AI 将实时记录你的手势分布、相邻换拳方向与可预测性。"],
            }

        hm = np.array([h["human_move"] for h in self.history], dtype=int)
        om = np.array([h["bot_move"] for h in self.history], dtype=int)
        oc = np.array([h["outcome"] for h in self.history], dtype=int)
        rts = np.array([h["rt_ms"] for h in self.history], dtype=float)

        counts = np.bincount(hm, minlength=3).astype(float)
        probs = counts / counts.sum()
        h_marg = _entropy3(probs)
        chi2_p = float(stats.chisquare(counts, f_exp=[n / 3.0] * 3).pvalue) if n >= 6 else 1.0

        # WSLS x Z3 transition matrix: rows=[win(2), tie(1), loss(0)] -> ordered nicely [Win, Tie, Loss]
        # cols=[stay(0), up(+1), down(-1)]
        wsls_counts = np.zeros((3, 3), dtype=int)
        oc_row_map = {2: 0, 1: 1, 0: 2}
        transitions = []
        for i in range(1, n):
            tr = (hm[i] - hm[i - 1]) % 3
            transitions.append(tr)
            r_idx = oc_row_map[int(oc[i - 1])]
            wsls_counts[r_idx, tr] += 1

        wsls_matrix = []
        for r in range(3):
            s = wsls_counts[r].sum()
            if s > 0:
                wsls_matrix.append([round(float(wsls_counts[r, c] / s), 4) for c in range(3)])
            else:
                wsls_matrix.append([0.3333, 0.3333, 0.3333])

        win_stay = wsls_matrix[0][0] if wsls_counts[0].sum() > 0 else 0.333
        loss_stay = wsls_matrix[2][0] if wsls_counts[2].sum() > 0 else 0.333
        loss_shift = round(1.0 - loss_stay, 4)
        stay_rate = float(np.mean([t == 0 for t in transitions])) if transitions else 0.333

        # Empirical conditional entropy H(X_t | X_{t-1}, O_{t-1}) with mild Dirichlet smoothing
        h_cond = h_marg
        if n >= 6:
            ctx_counts: Dict[Tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
            for i in range(1, n):
                ctx_counts[(int(hm[i - 1]), int(oc[i - 1]))][int(hm[i])] += 1.0
            tot_c = n - 1
            hc = 0.0
            for _, cnt in ctx_counts.items():
                p_ctx = cnt.sum() / tot_c
                p_sm = (cnt + 0.35) / (cnt.sum() + 1.05)
                hc += p_ctx * _entropy3(p_sm)
            h_cond = float(min(h_marg, hc))

        # Lempel-Ziv complexity
        if n >= 8:
            seq_str = "".join(str(x) for x in hm)
            i_lz, c_lz, l_lz = 0, 1, 1
            while i_lz + l_lz <= len(seq_str):
                if seq_str[i_lz : i_lz + l_lz] in seq_str[: i_lz + l_lz - 1]:
                    l_lz += 1
                else:
                    c_lz += 1
                    i_lz += l_lz
                    l_lz = 1
            lz_norm = float(np.clip(c_lz * np.log(n) / (n * np.log(3.0)), 0.1, 1.3))
        else:
            lz_norm = 0.9

        # Observable transition counts: [stay(0), shift_up(+1), shift_down(-1)]
        tr_counts = [0, 0, 0]
        for t_val in transitions:
            tr_counts[int(t_val)] += 1
        n_tr = len(transitions)
        if n_tr > 0:
            dom_tr = int(np.argmax(tr_counts))
            tr_labels = {0: "保持原拳 (0)", 1: "顺移 (+1)", 2: "逆移 (−1)"}
            observable_summary = (
                f"石头 {int(counts[0])} 次 · 布 {int(counts[1])} 次 · 剪刀 {int(counts[2])} 次；"
                f"过去 {n_tr} 次相邻转移中：保持 {tr_counts[0]} 次、顺移 {tr_counts[1]} 次、逆移 {tr_counts[2]} 次"
                f"（最多为{tr_labels[dom_tr]} {tr_counts[dom_tr]}/{n_tr} 次）。"
            )
        else:
            observable_summary = f"已采样 1 局（出了「{MOVE_ZH[int(hm[0])]}」），第 2 局起记录相邻换拳方向。"

        # Best AI model prediction accuracy so far (for heuristic entertainment score)
        best_ai_acc = max(
            (st["correct"] / st["n"] for st in self.shadow_stats.values() if st["n"] >= 3),
            default=1.0 / 3.0,
        )
        # Transition determinism penalty: high marginal entropy with deterministic cyclic shifts is NOT random!
        dom_tr_ratio = (max(tr_counts) / n_tr) if n_tr >= 3 else (1.0 / 3.0)
        s_tr = float(np.clip(1.0 - max(0.0, dom_tr_ratio - 0.35) / 0.55, 0.0, 1.0))
        s_marg = min(1.0, h_marg / np.log2(3.0))
        s_cond = min(1.0, h_cond / np.log2(3.0))
        s_ai = float(np.clip(1.0 - max(0.0, best_ai_acc - 0.3333) / 0.45, 0.0, 1.0))
        rand_score = round(100.0 * (0.15 * s_marg + 0.25 * s_cond + 0.25 * s_tr + 0.35 * s_ai), 1)

        # Heuristic style tag (explicitly separated from the paper's 9-feature 300-round K-Means!)
        win_rate = float((oc == 2).mean())
        vec = np.array([h_marg / 1.585, stay_rate, win_stay, min(1.0, lz_norm), win_rate, best_ai_acc])
        c0 = np.array([0.99, 0.08, 0.02, 0.45, 0.75, 0.87])
        c1 = np.array([0.68, 0.68, 0.65, 0.52, 0.36, 0.79])
        c2 = np.array([0.98, 0.22, 0.22, 0.86, 0.41, 0.58])
        dists = np.array([np.linalg.norm(vec - c0), np.linalg.norm(vec - c1), np.linalg.norm(vec - c2)])
        sims = np.exp(-2.6 * dists)
        sims = sims / sims.sum()
        dom = int(np.argmax(sims))
        if n < 6:
            phenotype = {
                "cluster_id": -1,
                "label": f"样本积累中（已 {n} 局）",
                "en": "Short Sample",
                "is_heuristic_only": True,
                "desc": "局数较少，当前优先查看上方的实际出拳频次与相邻转移次数，不做风格贴标签。",
                "scores": [round(float(x * 100.0), 1) for x in sims],
            }
        elif n_tr >= 5 and dom_tr_ratio >= 0.72:
            tr_tag = {0: "高频重复保持", 1: "强顺移循环 (+1)", 2: "强逆移循环 (−1)"}[int(np.argmax(tr_counts))]
            phenotype = {
                "cluster_id": 0,
                "label": f"强规则序列（{tr_tag}）",
                "en": "Deterministic Pattern",
                "is_heuristic_only": True,
                "desc": f"过去 {n_tr} 次转移中有 {max(tr_counts)} 次遵循同一方向。即使表面三拳次数接近均匀，顺序也高度可预测。",
                "scores": [round(float(x * 100.0), 1) for x in sims],
            }
        else:
            pheno_defs = [
                (
                    "高规律 / 策略利用倾向（网站启发式参考）",
                    "Pattern-Oriented",
                    "低重复、条件转移较集中；网站短局启发式对照（原论文聚类使用 9 维特征与 300 轮记录）。",
                ),
                (
                    "高重复 / 惯性倾向（网站启发式参考）",
                    "Perseverative",
                    "偏爱重复出拳或单一手势（高保持率 / 边际熵偏低），易于被序列模型捕捉。",
                ),
                (
                    "较分散 / 探索倾向（网站启发式参考）",
                    "Exploratory",
                    "本场出拳较分散、转移规律尚不集中；短局下随机波动大，不代表“不可预测”。",
                ),
            ]
            # Never call a highly predictable session (>62% AI acc) exploratory!
            if dom == 2 and best_ai_acc >= 0.62:
                dom = 0
            phenotype = {
                "cluster_id": dom,
                "label": pheno_defs[dom][0],
                "en": pheno_defs[dom][1],
                "is_heuristic_only": True,
                "desc": pheno_defs[dom][2],
                "scores": [round(float(x * 100.0), 1) for x in sims],
            }

        # Dynamic Chinese behavioral insights (observable facts first!)
        insights: List[str] = [observable_summary]
        fav_idx = int(np.argmax(counts))
        if n_tr >= 4 and dom_tr_ratio >= 0.70:
            tr_name_map = {0: "保持原拳", 1: "顺移 (+1：石→布→剪)", 2: "逆移 (−1：石→剪→布)"}
            dom_tr = int(np.argmax(tr_counts))
            insights.append(
                f"强顺序规律：过去 {n_tr} 次换拳中有 {tr_counts[dom_tr]} 次是「{tr_name_map[dom_tr]}」。即使表面三拳频次均匀，模型也能迅速捕捉方向！"
            )
        elif n >= 6 and probs[fav_idx] >= 0.44:
            insights.append(
                f"边缘偏好明显：你出「{MOVE_ZH[fav_idx]}」的比例达 {probs[fav_idx]*100:.0f}%（{int(counts[fav_idx])}/{n} 局）。"
            )
        elif n >= 8 and h_marg >= 1.54:
            insights.append(
                f"表面频次接近均匀（边际熵 {h_marg:.2f} / 1.585 bits），关键要看相邻转移是否暴露顺序习惯。"
            )
        if wsls_counts[0].sum() >= 3 and win_stay >= 0.50:
            insights.append(f"「赢留」倾向：赢拳后有 {win_stay*100:.0f}%（{wsls_counts[0,0]}/{wsls_counts[0].sum()}）继续出同一手势。")
        elif wsls_counts[0].sum() >= 3 and win_stay <= 0.15:
            insights.append(f"「赢变」倾向：赢拳后几乎不连出同拳（仅 {wsls_counts[0,0]}/{wsls_counts[0].sum()} 保持）。")
        if wsls_counts[2].sum() >= 3 and loss_shift >= 0.78:
            best_loss_tr = int(np.argmax(wsls_counts[2]))
            tr_name = {0: "保持不变", 1: "顺移 (+1)", 2: "逆移 (−1)"}[best_loss_tr]
            insights.append(
                f"「输变」倾向：输拳后 {loss_shift*100:.0f}% 会换拳，最常选择「{tr_name}」。"
            )

        # Top expert currently winning Fixed-Share Meta
        if self.weight_history:
            top_e = max(self.weight_history[-1]["weights"].items(), key=lambda kv: kv[1])
            ename_map = {
                "lgbm_z3": "LightGBM-Z3",
                "xgb_z3": "XGBoost-Z3",
                "resmlp_z3": "Residual-MLP",
                "causal_gru": "Causal-GRU",
                "online_indiv_vmm": "在线 VMM",
                "online_fast_forget": "快速遗忘专家",
                "personal_tuned": "你的专属微调模型",
            }
            insights.append(
                f"元学习当前主权重：Fixed-Share 最信任「{ename_map.get(top_e[0], top_e[0])}」（{top_e[1]*100:.1f}%）。"
            )

        return {
            "n_rounds": n,
            "move_counts": [int(x) for x in counts],
            "move_probs": [round(float(x), 4) for x in probs],
            "transition_counts": tr_counts,
            "n_transitions": n_tr,
            "observable_summary": observable_summary,
            "fav_move": MOVE_ZH[fav_idx],
            "h_marginal": round(h_marg, 3),
            "h_cond": round(h_cond, 3),
            "chi2_p": round(chi2_p, 4),
            "wsls_matrix": wsls_matrix,
            "wsls_counts": wsls_counts.tolist(),
            "win_stay": round(win_stay, 4),
            "loss_shift": round(loss_shift, 4),
            "stay_rate": round(stay_rate, 4),
            "lz_norm": round(lz_norm, 3),
            "median_rt": round(float(np.median(rts)), 0),
            "randomness_score": rand_score,
            "phenotype": phenotype,
            "insights": insights[:4],
        }

    def get_state(self) -> Dict[str, Any]:
        # Separate overall & showdown scoreboards
        def tally(items: List[Dict[str, Any]]) -> Dict[str, Any]:
            hw = sum(1 for h in items if h["outcome"] == 2)
            bw = sum(1 for h in items if h["outcome"] == 0)
            ti = sum(1 for h in items if h["outcome"] == 1)
            tot = len(items)
            ai_hit = sum(1 for h in items if h["ai_predicted_correctly"])
            return {
                "rounds": tot,
                "human_wins": hw,
                "bot_wins": bw,
                "ties": ti,
                "net_human": hw - bw,
                "net_bot": bw - hw,
                "human_win_rate": round(hw / tot, 4) if tot else 0.0,
                "bot_win_rate": round(bw / tot, 4) if tot else 0.0,
                "ai_hits": ai_hit,
                "ai_acc": round(ai_hit / tot, 4) if tot else 0.0,
            }

        overall_score = tally(self.history)
        blind_items = [h for h in self.history if not h.get("teaching_peek")]
        peek_items = [h for h in self.history if h.get("teaching_peek")]
        showdown_items = [h for h in self.history if h["phase"] == "showdown"]
        warmup_items = [h for h in self.history if h["phase"] == "learning"]

        # Rolling trajectory for charts
        cum_net_bot = 0
        trajectory = []
        meta_hits_buf = []
        active_hits_buf = []
        for h in self.history:
            if h["outcome"] == 0:
                cum_net_bot += 1
            elif h["outcome"] == 2:
                cum_net_bot -= 1
            if not h["teaching_peek"]:
                meta_hits_buf.append(int(h["meta_pred_hit"]))
                active_hits_buf.append(int(h["ai_predicted_correctly"]))
            trajectory.append(
                {
                    "round": h["round"],
                    "phase": h["phase"],
                    "cum_net_bot": cum_net_bot,
                    "rolling10_meta_acc": round(float(np.mean(meta_hits_buf[-10:])), 4) if meta_hits_buf else None,
                    "rolling10_active_acc": round(float(np.mean(active_hits_buf[-10:])), 4) if active_hits_buf else None,
                    "rt_ms": h["rt_ms"],
                }
            )

        # Gauntlet stage breakdown
        gauntlet_stages = []
        if self.mode == "gauntlet":
            cat_map = {m["id"]: m for m in MODEL_CATALOG}
            for s_idx, mid in enumerate(GAUNTLET_ORDER):
                s_items = [h for h in self.history if h["gauntlet_stage"] == s_idx]
                gauntlet_stages.append(
                    {
                        "stage": s_idx + 1,
                        "model_id": mid,
                        "name": cat_map[mid]["short"],
                        "color": cat_map[mid]["color"],
                        "target": self.gauntlet_stage_len,
                        **tally(s_items),
                    }
                )

        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "phase": self.phase,
            "active_model": self.active_model,
            "effective_model": self.pending.get("effective_model"),
            "policy": self.policy,
            "warmup_rounds": self.warmup_rounds,
            "warmup_bot": self.warmup_bot,
            "target_rounds": self.target_rounds,
            "gauntlet_stage_len": self.gauntlet_stage_len,
            "personal_ready": self.personal_lgbm is not None,
            "personal_trained_rounds": self.personal_trained_rounds,
            "learning_report": self.learning_report,
            "score": overall_score,
            "blind_score": tally(blind_items),
            "blind_showdown_score": tally([h for h in showdown_items if not h["teaching_peek"]]),
            "peek_enabled": self.peek_enabled,
            "peek_rounds": len(peek_items),
            "is_preset_demo": self.is_preset_demo,
            "preset_label": self.preset_label,
            "warmup_score": tally(warmup_items),
            "showdown_score": tally(showdown_items),
            "next_round": {
                "finished": self.phase == "finished" or bool(self.pending.get("finished")),
                "round": self.pending.get("round", 1),
                "commit_hash": self.pending.get("commit_hash"),
                "effective_model": self.pending.get("effective_model"),
                "revealed": bool(self.pending.get("commit_hash") and self.peeked_round == self.pending["round"]),
                **({
                    "peek_probs": [round(float(x), 4) for x in self.pending["active_probs"]],
                    "peek_bot_move": int(self.pending["bot_move"]),
                    "peek_ev": [round(float(x), 4) for x in self.pending["bot_ev"]],
                } if self.peek_enabled and self.pending.get("commit_hash") else {}),
            },
            "leaderboard": self.get_leaderboard(),
            "meta_experts": self.meta_experts,
            "meta_weights": [round(float(w), 4) for w in self.meta_weights],
            "weight_history": self.weight_history[-60:],
            "trajectory": trajectory,
            "gauntlet_stages": gauntlet_stages,
            "analytics": self.compute_analytics(),
            "recent_history": self.history[-24:],
            "catalog": MODEL_CATALOG,
            "paper_benchmarks": self.hub.meta["paper_benchmarks"],
            "training_cohort": self.hub.meta["training_cohort"],
        }
