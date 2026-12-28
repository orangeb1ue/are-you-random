"""Data loading, cleaning, verification, and canonical formatting for RPS datasets.

Primary dataset: Brockbank & Vul (2024) / Cross et al. (2025) `hm_rps_public`
  - 183 complete human players x 300 rounds against 7 algorithmic bot opponents.
  - Explicitly detects and masks 120 timeout ('none') trials (0.22%) without
    breaking sequential alignment.

External validation dataset: Brockbank & Vul (2021) `rps-dyads`
  - 53 complete human-vs-human dyads (106 human players) x 300 rounds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

MOVE_TO_INT: Dict[str, int] = {"rock": 0, "paper": 1, "scissors": 2}
INT_TO_MOVE: Dict[int, str] = {0: "rock", 1: "paper", 2: "scissors"}
OUTCOME_TO_INT: Dict[str, int] = {"loss": 0, "tie": 1, "win": 2}
INT_TO_OUTCOME: Dict[int, str] = {0: "loss", 1: "tie", 2: "win"}

BOT_STRATEGY_ORDER = [
    "prev_move_positive",
    "prev_move_negative",
    "opponent_prev_move_positive",
    "opponent_prev_move_nil",
    "win_nil_lose_positive",
    "win_positive_lose_negative",
    "outcome_transition_dual_dependency",
]

BOT_STRATEGY_COMPLEXITY = {
    "prev_move_positive": ("L1_Self", "Self-Transition (+)"),
    "prev_move_negative": ("L1_Self", "Self-Transition (-)"),
    "opponent_prev_move_positive": ("L2_Opp", "Opponent-Transition (+)"),
    "opponent_prev_move_nil": ("L2_Opp", "Opponent-Transition (0)"),
    "win_nil_lose_positive": ("L3_Outcome", "Outcome (W0L+T-)"),
    "win_positive_lose_negative": ("L3_Outcome", "Outcome (W+L-T0)"),
    "outcome_transition_dual_dependency": ("L4_Dual", "Outcome x Transition"),
}


def compute_rps_outcome(move_a: int, move_b: int) -> int:
    """Return outcome for player A against B: 0=loss, 1=tie, 2=win."""
    diff = (move_a - move_b) % 3
    if diff == 0:
        return 1  # tie
    if diff == 1:
        return 2  # A beats B (Paper beats Rock, Scissors beats Paper, Rock beats Scissors)
    return 0  # loss


def load_and_clean_primary(
    raw_csv: str | Path,
    summary_csv: str | Path,
    slider_csv: str | Path | None = None,
    freeresp_csv: str | Path | None = None,
    game_rounds: int = 300,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Load and clean the primary Brockbank & Vul (2024) human-vs-bot dataset.

    Reproduces the exact 183-player canonical cohort from `rps_human_data_processing.R`,
    joins the explicit bot moves from `is_bot == 1` rows, verifies 100% RPS rule
    consistency on all valid moves, and flags timeout ('none') trials cleanly.
    """
    raw = pd.read_csv(raw_csv)
    summary_ref = pd.read_csv(summary_csv)

    audit = {
        "raw_total_rows": int(len(raw)),
        "raw_unique_games": int(raw["game_id"].nunique()),
        "raw_unique_humans": int(raw.loc[raw["is_bot"] == 0, "player_id"].nunique()),
    }

    # Step 1: Remove incomplete games (< 300 max round)
    max_rounds = raw.groupby(["game_id", "player_id"])["round_index"].max().reset_index()
    incomplete_gids = set(max_rounds.loc[max_rounds["round_index"] < game_rounds, "game_id"])
    df = raw.loc[~raw["game_id"].isin(incomplete_gids)].copy()
    audit["after_complete_games"] = int(df["game_id"].nunique())

    # Step 2: Remove duplicate sona_survey_code complete games (keep earliest)
    human_df = df.loc[df["is_bot"] == 0]
    code_counts = human_df.groupby("sona_survey_code").size()
    repeat_codes = set(code_counts[code_counts > game_rounds].index)
    dup_r300 = df.loc[
        df["sona_survey_code"].isin(repeat_codes)
        & (df["is_bot"] == 0)
        & (df["round_index"] == game_rounds)
    ]
    max_ts = dup_r300.groupby("sona_survey_code")["round_begin_ts"].transform("max")
    dup_gids = set(dup_r300.loc[dup_r300["round_begin_ts"] == max_ts, "game_id"])
    df = df.loc[~df["game_id"].isin(dup_gids)].copy()
    audit["after_dedup_games"] = int(df["game_id"].nunique())

    # Step 3: Keep games where human has 300 logged outcomes (matches canonical 183 cohort)
    h_counts = (
        df.loc[df["is_bot"] == 0]
        .groupby(["game_id", "player_id"])["player_outcome"]
        .apply(lambda s: s.isin(["win", "loss", "tie"]).sum())
        .reset_index(name="valid_outcomes")
    )
    clean_gids = set(h_counts.loc[h_counts["valid_outcomes"] == game_rounds, "game_id"])
    ref_gids = set(summary_ref["game_id"])
    if clean_gids != ref_gids:
        raise ValueError(
            f"Cleaned game_id set ({len(clean_gids)}) does not match reference summary ({len(ref_gids)})."
        )
    audit["clean_games"] = int(len(clean_gids))
    audit["matches_r_reference_183"] = True

    df_clean = df.loc[df["game_id"].isin(clean_gids)].copy()
    humans = (
        df_clean.loc[df_clean["is_bot"] == 0]
        .sort_values(["game_id", "round_index"])
        .reset_index(drop=True)
    )
    bots = (
        df_clean.loc[df_clean["is_bot"] == 1]
        .sort_values(["game_id", "round_index"])
        .reset_index(drop=True)
    )

    assert len(humans) == len(bots) == len(clean_gids) * game_rounds
    assert (humans["game_id"].values == bots["game_id"].values).all()
    assert (humans["round_index"].values == bots["round_index"].values).all()

    # Build canonical trial dataframe (one row per human trial)
    trials = pd.DataFrame(
        {
            "game_id": humans["game_id"].values,
            "player_id": humans["player_id"].values,
            "round_index": humans["round_index"].astype(int).values,
            "bot_strategy": humans["bot_strategy"].values,
            "human_move_str": humans["player_move"].values,
            "opp_move_str": bots["player_move"].values,
            "outcome_str": humans["player_outcome"].values,
            "player_rt": pd.to_numeric(humans["player_rt"], errors="coerce").values,
            "outcome_viewtime": pd.to_numeric(humans["player_outcome_viewtime"], errors="coerce").values,
            "player_points": pd.to_numeric(humans["player_points"], errors="coerce").values,
            "player_total": pd.to_numeric(humans["player_total"], errors="coerce").values,
            "round_begin_ts": pd.to_numeric(humans["round_begin_ts"], errors="coerce").values,
        }
    )

    # Encode moves (-1 for timeout 'none'), outcomes, validity flags
    trials["human_move"] = trials["human_move_str"].map(MOVE_TO_INT).fillna(-1).astype(int)
    trials["opp_move"] = trials["opp_move_str"].map(MOVE_TO_INT).fillna(-1).astype(int)
    trials["outcome"] = trials["outcome_str"].map(OUTCOME_TO_INT).fillna(-1).astype(int)
    trials["is_valid_target"] = trials["human_move"].isin([0, 1, 2])
    trials["is_valid_opp"] = trials["opp_move"].isin([0, 1, 2])
    trials["is_timeout"] = ~trials["is_valid_target"]

    # Verify 100% RPS rule consistency on all valid human & bot moves
    valid_mask = trials["is_valid_target"] & trials["is_valid_opp"]
    expected_outcomes = [
        compute_rps_outcome(hm, om)
        for hm, om in zip(trials.loc[valid_mask, "human_move"], trials.loc[valid_mask, "opp_move"])
    ]
    mismatches = int((trials.loc[valid_mask, "outcome"].values != np.array(expected_outcomes)).sum())
    if mismatches != 0:
        raise ValueError(f"Found {mismatches} RPS rule mismatches in valid primary trials!")

    # Compute relative transitions (strictly within each player_id)
    trials["prev_human_move"] = trials.groupby("player_id")["human_move"].shift(1).fillna(-1).astype(int)
    trials["prev_opp_move"] = trials.groupby("player_id")["opp_move"].shift(1).fillna(-1).astype(int)

    self_trans = np.full(len(trials), -1, dtype=int)
    valid_self = (trials["human_move"] >= 0) & (trials["prev_human_move"] >= 0)
    self_trans[valid_self] = (
        trials.loc[valid_self, "human_move"].values - trials.loc[valid_self, "prev_human_move"].values
    ) % 3
    trials["self_transition"] = self_trans  # 0=stay, 1=upgrade(+), 2=downgrade(-)

    opp_ref_trans = np.full(len(trials), -1, dtype=int)
    valid_opp_ref = (trials["human_move"] >= 0) & (trials["prev_opp_move"] >= 0)
    opp_ref_trans[valid_opp_ref] = (
        trials.loc[valid_opp_ref, "human_move"].values - trials.loc[valid_opp_ref, "prev_opp_move"].values
    ) % 3
    trials["opp_ref_transition"] = opp_ref_trans  # 0=copy opp, 1=beat opp prev, 2=lose to opp prev

    # Bot self-transition (for post-hoc bot verification & causal history features)
    bot_self_trans = np.full(len(trials), -1, dtype=int)
    valid_bot_self = (trials["opp_move"] >= 0) & (trials["prev_opp_move"] >= 0)
    bot_self_trans[valid_bot_self] = (
        trials.loc[valid_bot_self, "opp_move"].values - trials.loc[valid_bot_self, "prev_opp_move"].values
    ) % 3
    trials["opp_self_transition"] = bot_self_trans

    # Drop temporary prev columns so nobody confuses raw shift with feature builder
    trials = trials.drop(columns=["prev_human_move", "prev_opp_move"])

    # Player-level summary (including post-experiment survey metadata strictly separate from features)
    player_meta = (
        trials.groupby(["game_id", "player_id", "bot_strategy"], as_index=False)
        .agg(
            n_rounds=("round_index", "size"),
            n_valid_moves=("is_valid_target", "sum"),
            n_timeouts=("is_timeout", "sum"),
            win_rate=("outcome", lambda s: float((s == 2).mean())),
            loss_rate=("outcome", lambda s: float((s == 0).mean())),
            tie_rate=("outcome", lambda s: float((s == 1).mean())),
            total_points=("player_points", "sum"),
            median_rt=("player_rt", "median"),
            mean_rt=("player_rt", "mean"),
        )
    )
    player_meta["complexity_tier"] = player_meta["bot_strategy"].map(
        lambda s: BOT_STRATEGY_COMPLEXITY[s][0]
    )
    player_meta["strategy_label"] = player_meta["bot_strategy"].map(
        lambda s: BOT_STRATEGY_COMPLEXITY[s][1]
    )

    # Optionally attach post-experiment slider averages (strictly for post-hoc analysis!)
    if slider_csv is not None and Path(slider_csv).exists():
        slider = pd.read_csv(slider_csv)
        if "index" in slider.columns and "resp" in slider.columns:
            piv = slider.pivot_table(
                index="player_id", columns="index", values="resp", aggfunc="mean"
            )
            piv.columns = [f"survey_q{int(c)}" for c in piv.columns]
            player_meta = player_meta.merge(piv.reset_index(), on="player_id", how="left")

    if freeresp_csv is not None and Path(freeresp_csv).exists():
        fr = pd.read_csv(freeresp_csv)[["player_id", "free_resp_answer"]].drop_duplicates("player_id")
        player_meta = player_meta.merge(fr, on="player_id", how="left")

    audit.update(
        {
            "total_human_trials": int(len(trials)),
            "valid_rps_trials": int(trials["is_valid_target"].sum()),
            "timeout_trials": int(trials["is_timeout"].sum()),
            "players_with_timeouts": int(trials.loc[trials["is_timeout"], "player_id"].nunique()),
            "rps_rule_mismatches": mismatches,
            "valid_trials_round_ge_2": int(
                trials.loc[(trials["round_index"] >= 2) & trials["is_valid_target"]].shape[0]
            ),
            "players_per_bot": player_meta["bot_strategy"].value_counts().to_dict(),
        }
    )

    return trials, player_meta, audit


def load_and_clean_dyads(
    dyads_raw_csv: str | Path, game_rounds: int = 300
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Load and clean the external Brockbank & Vul (2021) Human-vs-Human dyads dataset.

    Keeps all complete 300-round 2-player dyads (53 dyads = 106 human players) where
    both players have logged outcomes for all 300 rounds, pairing each player with their
    human opponent's move on the exact same (game_id, round_index).
    """
    raw = pd.read_csv(dyads_raw_csv)
    gstats = raw.groupby("game_id").agg(
        n_rows=("round_index", "size"),
        n_players=("player_id", "nunique"),
        n_valid_outcomes=("player_outcome", lambda s: s.isin(["win", "loss", "tie"]).sum()),
        max_round=("round_index", "max"),
    )
    clean_gids = set(
        gstats.loc[
            (gstats["n_rows"] == 2 * game_rounds)
            & (gstats["n_players"] == 2)
            & (gstats["n_valid_outcomes"] == 2 * game_rounds)
            & (gstats["max_round"] == game_rounds)
        ].index
    )
    df = raw.loc[raw["game_id"].isin(clean_gids)].copy()

    # Self-join on (game_id, round_index) to attach each human's opponent move
    opp = df[["game_id", "round_index", "player_id", "player_move"]].rename(
        columns={"player_id": "opp_player_id", "player_move": "opp_move_str"}
    )
    merged = df.merge(opp, on=["game_id", "round_index"], how="inner")
    merged = merged.loc[merged["player_id"] != merged["opp_player_id"]].copy()
    merged = merged.sort_values(["game_id", "player_id", "round_index"]).reset_index(drop=True)

    assert len(merged) == len(clean_gids) * 2 * game_rounds

    trials = pd.DataFrame(
        {
            "game_id": merged["game_id"].values,
            "player_id": merged["player_id"].values,
            "opp_player_id": merged["opp_player_id"].values,
            "round_index": merged["round_index"].astype(int).values,
            "bot_strategy": "human_dyad",
            "human_move_str": merged["player_move"].values,
            "opp_move_str": merged["opp_move_str"].values,
            "outcome_str": merged["player_outcome"].values,
            "player_rt": pd.to_numeric(merged["player_rt"], errors="coerce").values,
            "outcome_viewtime": pd.to_numeric(merged["player_outcome_viewtime"], errors="coerce").values,
            "player_points": pd.to_numeric(merged["player_points"], errors="coerce").values,
            "player_total": pd.to_numeric(merged["player_total"], errors="coerce").values,
            "round_begin_ts": pd.to_numeric(merged["round_begin_ts"], errors="coerce").values,
        }
    )

    trials["human_move"] = trials["human_move_str"].map(MOVE_TO_INT).fillna(-1).astype(int)
    trials["opp_move"] = trials["opp_move_str"].map(MOVE_TO_INT).fillna(-1).astype(int)
    trials["outcome"] = trials["outcome_str"].map(OUTCOME_TO_INT).fillna(-1).astype(int)
    trials["is_valid_target"] = trials["human_move"].isin([0, 1, 2])
    trials["is_valid_opp"] = trials["opp_move"].isin([0, 1, 2])
    trials["is_timeout"] = ~trials["is_valid_target"]

    # Verify RPS rule consistency on valid rounds
    valid_mask = trials["is_valid_target"] & trials["is_valid_opp"]
    expected = [
        compute_rps_outcome(hm, om)
        for hm, om in zip(trials.loc[valid_mask, "human_move"], trials.loc[valid_mask, "opp_move"])
    ]
    mismatches = int((trials.loc[valid_mask, "outcome"].values != np.array(expected)).sum())
    if mismatches != 0:
        raise ValueError(f"Found {mismatches} RPS rule mismatches in dyads dataset!")

    prev_hm = trials.groupby("player_id")["human_move"].shift(1).fillna(-1).astype(int)
    prev_om = trials.groupby("player_id")["opp_move"].shift(1).fillna(-1).astype(int)

    self_trans = np.full(len(trials), -1, dtype=int)
    vs = (trials["human_move"] >= 0) & (prev_hm >= 0)
    self_trans[vs] = (trials.loc[vs, "human_move"].values - prev_hm.loc[vs].values) % 3
    trials["self_transition"] = self_trans

    opp_ref = np.full(len(trials), -1, dtype=int)
    vo = (trials["human_move"] >= 0) & (prev_om >= 0)
    opp_ref[vo] = (trials.loc[vo, "human_move"].values - prev_om.loc[vo].values) % 3
    trials["opp_ref_transition"] = opp_ref

    opp_self = np.full(len(trials), -1, dtype=int)
    vos = (trials["opp_move"] >= 0) & (prev_om >= 0)
    opp_self[vos] = (trials.loc[vos, "opp_move"].values - prev_om.loc[vos].values) % 3
    trials["opp_self_transition"] = opp_self

    player_meta = (
        trials.groupby(["game_id", "player_id", "bot_strategy"], as_index=False)
        .agg(
            n_rounds=("round_index", "size"),
            n_valid_moves=("is_valid_target", "sum"),
            n_timeouts=("is_timeout", "sum"),
            win_rate=("outcome", lambda s: float((s == 2).mean())),
            loss_rate=("outcome", lambda s: float((s == 0).mean())),
            tie_rate=("outcome", lambda s: float((s == 1).mean())),
            total_points=("player_points", "sum"),
            median_rt=("player_rt", "median"),
        )
    )

    audit = {
        "raw_total_rows": int(len(raw)),
        "clean_dyads": int(len(clean_gids)),
        "clean_players": int(len(clean_gids) * 2),
        "total_human_trials": int(len(trials)),
        "valid_rps_trials": int(trials["is_valid_target"].sum()),
        "timeout_trials": int(trials["is_timeout"].sum()),
        "rps_rule_mismatches": mismatches,
    }
    return trials, player_meta, audit


def save_json(obj: Dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
