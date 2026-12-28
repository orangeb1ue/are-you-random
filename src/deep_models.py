"""PyTorch Deep Learning & Sequence Models for Human RPS Decision Prediction.

Implements four distinct neural architectures optimized for CPU training:
  1. Residual Tabular MLP (LayerNorm + SiLU + Skip connections + Dropout + CosineAnnealing)
  2. Full-Trajectory Causal GRU (in-context sequence learner over all 300 rounds)
  3. Full-Trajectory Causal LSTM (in-context sequence learner over all 300 rounds)
  4. Lightweight Causal Transformer (2-layer Pre-LN Transformer with strict causal attention mask)

Supports both Absolute-Frame prediction (R/P/S) and Z3-Equivariant Relative-Frame
prediction (Stay / Upgrade / Downgrade) mapped back to absolute move probabilities.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.features import z3_probs_to_absolute_probs


def set_torch_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def get_torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. TABULAR RESIDUAL MLP
# =============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, n_blocks: int = 2, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def train_tabular_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    hidden_dim: int = 128,
    n_blocks: int = 2,
    dropout: float = 0.30,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 256,
    epochs: int = 35,
    patience: int = 6,
    seed: int = 42,
    is_z3: bool = False,
    ref_va: np.ndarray | None = None,
    ref_te: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], float, float]:
    """Train Residual Tabular MLP with early stopping on validation log loss."""
    set_torch_seed(seed)
    device = get_torch_device()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    tr_ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.int64)))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va_s).to(device)
    y_va_t = torch.from_numpy(y_va.astype(np.int64)).to(device)
    X_te_t = torch.from_numpy(X_te_s).to(device)

    model = TabularResMLP(X_tr_s.shape[1], hidden_dim=hidden_dim, n_blocks=n_blocks, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    history: List[Dict] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_n = 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_n += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_loss = float(F.cross_entropy(va_logits, y_va_t).item())
            va_acc = float((va_logits.argmax(dim=1) == y_va_t).float().mean().item())

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss_sum / tr_n,
                "train_acc": tr_correct / tr_n,
                "val_loss": va_loss,
                "val_acc": va_acc,
            }
        )
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    fit_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    t1 = time.perf_counter()
    with torch.no_grad():
        p_va = F.softmax(model(X_va_t), dim=-1).cpu().numpy()
        p_te = F.softmax(model(X_te_t), dim=-1).cpu().numpy()
    inf_s = time.perf_counter() - t1

    if is_z3:
        assert ref_va is not None and ref_te is not None
        p_va = z3_probs_to_absolute_probs(p_va, ref_va)
        p_te = z3_probs_to_absolute_probs(p_te, ref_te)

    return p_va, p_te, history, fit_s, inf_s


# =============================================================================
# 2. FULL-TRAJECTORY CAUSAL SEQUENCE DATASETS & MODELS (GRU / LSTM / TRANSFORMER)
# =============================================================================
def build_trajectory_tensors(
    trials_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    split_name: str,
    z3_mode: bool = False,
    min_eval_round: int = 2,
    seq_len: int = 300,
) -> Dict[str, np.ndarray]:
    """Build strictly causal player trajectory tensors (N_players, T=300, D_step).

    At timestep t (0-indexed, round_index = t+1), input vector x[p, t] contains ONLY
    observations from round t (i.e. 0-indexed step t-1) plus round_norm=(t+1)/300.
    For t=0 (round 1), all prior-event slots are zero.
    """
    pids = sorted(splits_df.loc[splits_df["split"] == split_name, "player_id"].unique())
    sub = trials_df.loc[trials_df["player_id"].isin(pids)].sort_values(["player_id", "round_index"])

    n_p = len(pids)
    # Step features:
    # Absolute mode (27 dims):
    #   prev_hm one-hot (4: R,P,S,none) + prev_om one-hot (4) + prev_oc one-hot (4)
    #   + prev_self_tr (4) + prev_opp_tr (4) + prev_cross_tr (4)
    #   + prev_log_rt_scaled (1) + prev_log_vt_scaled (1) + round_norm (1)
    # Z3-Equivariant mode (23 dims):
    #   (om_{t-1} - ref_{t}) mod 3 one-hot (4) + prev_oc one-hot (4)
    #   + prev_self_tr (4) + prev_opp_tr (4) + prev_cross_tr (4)
    #   + prev_log_rt_scaled (1) + prev_log_vt_scaled (1) + round_norm (1)
    d_in = 23 if z3_mode else 27

    X = np.zeros((n_p, seq_len, d_in), dtype=np.float32)
    y_target = np.full((n_p, seq_len), -100, dtype=np.int64)
    y_abs = np.full((n_p, seq_len), -1, dtype=np.int64)
    ref_arr = np.full((n_p, seq_len), -1, dtype=np.int64)
    eval_mask = np.zeros((n_p, seq_len), dtype=bool)
    player_id_grid = np.empty((n_p, seq_len), dtype=object)

    for p_idx, pid in enumerate(pids):
        g = sub.loc[sub["player_id"] == pid].sort_values("round_index").reset_index(drop=True)
        assert len(g) == seq_len
        hm = g["human_move"].values.astype(int)
        om = g["opp_move"].values.astype(int)
        oc = g["outcome"].values.astype(int)
        rt = np.log1p(np.clip(g["player_rt"].fillna(700.0).values.astype(float), 0.0, 30000.0))
        vt = np.log1p(np.clip(g["outcome_viewtime"].fillna(1500.0).values.astype(float), 0.0, 30000.0))
        # Normalize RT/VT with fixed population constants (zero leakage!)
        rt_s = (rt - 6.5) / 1.0
        vt_s = (vt - 7.3) / 1.0
        ridx = g["round_index"].values.astype(int)
        valid_t = g["is_valid_target"].values.astype(bool)

        last_valid_hm = -1
        last_valid_om = -1
        prev_self_tr = -1
        prev_opp_tr = -1
        prev_cross_tr = -1

        for t in range(seq_len):
            player_id_grid[p_idx, t] = pid
            ref_arr[p_idx, t] = last_valid_hm
            y_abs[p_idx, t] = hm[t]

            # Build strictly causal step feature from t-1 (ONLY!)
            if t >= 1:
                p_hm = hm[t - 1]
                p_om = om[t - 1]
                p_oc = oc[t - 1]
                offset = 0
                if not z3_mode:
                    X[p_idx, t, offset + (p_hm if p_hm >= 0 else 3)] = 1.0
                    offset += 4
                    X[p_idx, t, offset + (p_om if p_om >= 0 else 3)] = 1.0
                    offset += 4
                else:
                    # Relative diff (opp_{t-1} - ref_t) mod 3 is strictly Z3-invariant!
                    rel_opp = (p_om - last_valid_hm) % 3 if (p_om >= 0 and last_valid_hm >= 0) else 3
                    X[p_idx, t, offset + rel_opp] = 1.0
                    offset += 4

                X[p_idx, t, offset + (p_oc if p_oc >= 0 else 3)] = 1.0
                offset += 4
                X[p_idx, t, offset + (prev_self_tr if prev_self_tr >= 0 else 3)] = 1.0
                offset += 4
                X[p_idx, t, offset + (prev_opp_tr if prev_opp_tr >= 0 else 3)] = 1.0
                offset += 4
                X[p_idx, t, offset + (prev_cross_tr if prev_cross_tr >= 0 else 3)] = 1.0
                offset += 4
                X[p_idx, t, offset] = float(rt_s[t - 1])
                X[p_idx, t, offset + 1] = float(vt_s[t - 1])
                X[p_idx, t, offset + 2] = float(ridx[t]) / float(seq_len)
            else:
                X[p_idx, t, -1] = float(ridx[t]) / float(seq_len)

            # Set supervised target at round t
            if ridx[t] >= min_eval_round and valid_t[t]:
                eval_mask[p_idx, t] = True
                if z3_mode:
                    if last_valid_hm >= 0:
                        y_target[p_idx, t] = (hm[t] - last_valid_hm) % 3
                else:
                    y_target[p_idx, t] = hm[t]

            # Update causal state AFTER step t
            prev_self_tr = (hm[t] - last_valid_hm) % 3 if (hm[t] >= 0 and last_valid_hm >= 0) else -1
            prev_opp_tr = (om[t] - last_valid_om) % 3 if (om[t] >= 0 and last_valid_om >= 0) else -1
            prev_cross_tr = (hm[t] - last_valid_om) % 3 if (hm[t] >= 0 and last_valid_om >= 0) else -1
            if hm[t] >= 0:
                last_valid_hm = hm[t]
            if om[t] >= 0:
                last_valid_om = om[t]

    return {
        "X": X,
        "y_target": y_target,
        "y_abs": y_abs,
        "ref_move": ref_arr,
        "eval_mask": eval_mask,
        "player_ids": player_id_grid,
    }


class CausalRNNModel(nn.Module):
    """Full-trajectory causal GRU or LSTM sequence predictor."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.25,
        rnn_type: str = "gru",
    ):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        rnn_cls = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        out, _ = self.rnn(h)
        return self.head(out)


class CausalTransformerModel(nn.Module):
    """Lightweight Pre-LN Causal Transformer Encoder for full 300-round RPS trajectories."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.20,
        max_len: int = 320,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.in_proj(x) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        out = self.encoder(h, mask=causal_mask)
        return self.head(out)


def train_sequence_model(
    model: nn.Module,
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    te_data: Dict[str, np.ndarray],
    z3_mode: bool = False,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 16,
    epochs: int = 60,
    patience: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], float, float, nn.Module]:
    """Train a full-trajectory causal sequence model and return flat eval probabilities matching eval_mask."""
    set_torch_seed(seed)
    device = get_torch_device()
    model = model.to(device)
    X_tr = torch.from_numpy(tr_data["X"])
    y_tr = torch.from_numpy(tr_data["y_target"])
    X_va = torch.from_numpy(va_data["X"]).to(device)
    y_va = torch.from_numpy(va_data["y_target"]).to(device)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    history: List[Dict] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_valid_n = 0
        tr_correct = 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)  # (B, T, 3)
            loss = F.cross_entropy(logits.reshape(-1, 3), by.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            valid = by != -100
            nv = int(valid.sum().item())
            tr_loss_sum += float(loss.item()) * nv
            tr_correct += int((logits.argmax(dim=-1)[valid] == by[valid]).sum().item())
            tr_valid_n += nv
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va)
            va_loss = float(F.cross_entropy(va_logits.reshape(-1, 3), y_va.reshape(-1), ignore_index=-100).item())
            v_valid = y_va != -100
            va_acc = float((va_logits.argmax(dim=-1)[v_valid] == y_va[v_valid]).float().mean().item())

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss_sum / max(1, tr_valid_n),
                "train_acc": tr_correct / max(1, tr_valid_n),
                "val_loss": va_loss,
                "val_acc": va_acc,
            }
        )
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    fit_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    def predict_flat(data_dict: Dict[str, np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            logits = model(torch.from_numpy(data_dict["X"]).to(device))
            probs = F.softmax(logits, dim=-1).cpu().numpy()  # (N_p, T, 3)
        mask = data_dict["eval_mask"]
        flat_p = probs[mask]
        if z3_mode:
            flat_ref = data_dict["ref_move"][mask]
            flat_p = z3_probs_to_absolute_probs(flat_p, flat_ref)
        return flat_p

    t1 = time.perf_counter()
    p_va = predict_flat(va_data)
    p_te = predict_flat(te_data)
    inf_s = time.perf_counter() - t1

    return p_va, p_te, history, fit_s, inf_s, model.cpu()


def verify_sequence_model_causality(model: nn.Module, in_dim: int, seq_len: int = 30) -> bool:
    """Verify mathematically that perturbing x[:, t0:] NEVER changes logits[:, :t0]."""
    model.eval()
    torch.manual_seed(0)
    x1 = torch.randn(2, seq_len, in_dim)
    x2 = x1.clone()
    t0 = 15
    x2[:, t0:, :] += 10.0
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    max_diff_before = float((y1[:, :t0, :] - y2[:, :t0, :]).abs().max().item())
    assert max_diff_before < 1e-5, f"Sequence model causality violation! max_diff={max_diff_before}"
    return True
