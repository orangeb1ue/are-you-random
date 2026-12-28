"""Leakage-proof player-grouped and dyad-grouped data splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def create_primary_splits(
    player_meta: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    n_cv_folds: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Stratified player-level split (stratified by bot_strategy) + 5-fold CV on Train+Val.

    Guarantees ZERO player_id overlap across train, val, and test sets, and balanced
    representation of all 7 bot complexity conditions in every split and CV fold.
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0)
    df = player_meta[["game_id", "player_id", "bot_strategy"]].drop_duplicates().sort_values("player_id").reset_index(drop=True)

    # 1. Hold out independent Test players (20%)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_seed)
    dev_idx, test_idx = next(sss_test.split(df, df["bot_strategy"]))

    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"

    # 2. Split remaining Dev players into Train (60% of total) and Val (20% of total)
    dev_df = df.iloc[dev_idx].copy()
    val_frac_of_dev = val_ratio / (train_ratio + val_ratio)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_of_dev, random_state=random_seed + 1)
    tr_rel, va_rel = next(sss_val.split(dev_df, dev_df["bot_strategy"]))
    val_idx = dev_df.index[va_rel]
    df.loc[val_idx, "split"] = "val"

    # 3. Assign 5-fold Stratified Group CV folds on Dev (Train + Val) players only
    df["cv_fold"] = -1
    skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=random_seed + 2)
    for fold_id, (_, fold_val_rel) in enumerate(skf.split(dev_df, dev_df["bot_strategy"])):
        fold_idx = dev_df.index[fold_val_rel]
        df.loc[fold_idx, "cv_fold"] = fold_id

    # Strict disjointness assertions
    tr_p = set(df.loc[df["split"] == "train", "player_id"])
    va_p = set(df.loc[df["split"] == "val", "player_id"])
    te_p = set(df.loc[df["split"] == "test", "player_id"])
    assert len(tr_p & va_p) == 0 and len(tr_p & te_p) == 0 and len(va_p & te_p) == 0
    assert (df.loc[df["split"] == "test", "cv_fold"] == -1).all()
    assert (df.loc[df["split"] != "test", "cv_fold"] >= 0).all()

    return df


def create_dyads_splits(
    dyad_meta: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Group-level split by game_id (dyad) so paired human opponents NEVER cross splits."""
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0)
    gids = np.sort(dyad_meta["game_id"].unique())
    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(gids)
    n = len(perm)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    test_gids = set(perm[:n_test])
    val_gids = set(perm[n_test : n_test + n_val])
    train_gids = set(perm[n_test + n_val :])

    df = dyad_meta[["game_id", "player_id"]].drop_duplicates().sort_values(["game_id", "player_id"]).reset_index(drop=True)
    df["split"] = df["game_id"].map(
        lambda g: "test" if g in test_gids else ("val" if g in val_gids else "train")
    )
    assert len(train_gids & val_gids) == 0 and len(train_gids & test_gids) == 0 and len(val_gids & test_gids) == 0
    return df


def verify_split_integrity(trials: pd.DataFrame, splits: pd.DataFrame, group_col: str = "player_id") -> Dict:
    """Audit split integrity and return summary counts."""
    merged = trials.merge(splits[[group_col, "split"]].drop_duplicates(), on=group_col, how="left")
    assert merged["split"].notna().all(), "Some trials missing split assignment!"
    groups_by_split = {
        s: set(merged.loc[merged["split"] == s, group_col].unique())
        for s in ["train", "val", "test"]
    }
    assert len(groups_by_split["train"] & groups_by_split["val"]) == 0
    assert len(groups_by_split["train"] & groups_by_split["test"]) == 0
    assert len(groups_by_split["val"] & groups_by_split["test"]) == 0
    return {
        s: {
            "n_groups": len(groups_by_split[s]),
            "n_trials": int((merged["split"] == s).sum()),
            "n_valid_targets": int(((merged["split"] == s) & merged["is_valid_target"]).sum()),
        }
        for s in ["train", "val", "test"]
    }
