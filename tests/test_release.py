"""Regression checks for clean installs, interrupted runs and corrupt results."""
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import download_data, reproduce, verify_results


def test_crlf_checkout_preserves_pinned_bytes(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=mirror, text=True).strip()

    mirror = tmp_path / "mirror" / "fixture"
    mirror.mkdir(parents=True)
    git("init", "-q")
    raw = b"move,round\nrock,1\n"
    (mirror / "moves.csv").write_bytes(raw)
    git("-c", "core.autocrlf=false", "add", "moves.csv")
    git("-c", "user.email=test@example.invalid", "-c", "user.name=Test", "commit", "-qm", "fixture")
    config = {"commit": git("rev-parse", "HEAD"), "target_dir": "data/fixture", "repo_url": str(mirror),
              "files": {"moves.csv": {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}}}
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    assert download_data.fetch_dataset("fixture", config, tmp_path, mirror.parent)
    assert (tmp_path / "data/fixture/moves.csv").read_bytes() == raw


def test_resume_checks_protocol_and_all_dependencies(monkeypatch, tmp_path):
    root = reproduce.ROOT
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    for folder in ("configs", "experiments", "results"):
        (tmp_path / folder).mkdir()
    for script in (root / "experiments").glob("step*.py"):
        (tmp_path / "experiments" / script.name).write_text(script.name)
    cfg = tmp_path / "configs/test.yaml"
    cfg.write_text("v1")
    args = SimpleNamespace(mode="main", resume=True, skip_figures=True)
    calls = []

    def simulate(name, cmd, cwd):
        if not name.startswith("verify"):
            calls.append(name)
            for f in reproduce.stage_outputs(name, "fixed" if args.mode == "main" else "search"):
                path = cwd / f
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("product")
        return {"step": name}

    def run():
        calls.clear()
        reproduce.run_pipeline(args, {"environment": {}, "steps": []})
        return calls.copy()

    monkeypatch.setattr(reproduce, "run_step", simulate)
    assert run() == ["S1", "S2", "S3a", "S3b"]
    args.mode = "full"
    downstream = ["S3a", "S3b", "S4", "S5", "S9_loso", "S9_rest"]
    assert run() == downstream
    assert run() == []
    (tmp_path / "results/s3_optuna_lgbm_z3.csv").unlink()
    assert run() == downstream
    (tmp_path / "results/preds/s3_test_probs.npz").write_text("changed")
    assert run() == downstream[1:]
    cfg.write_text("v2")
    assert run() == ["S1", "S2", *downstream]
    args.mode = "main"
    assert run() == ["S3a", "S3b"]


@pytest.mark.parametrize("p", [np.zeros((2, 3)), np.ones((2, 2)), np.full((2, 3), np.nan),
                               np.array([[1, 0, 0], [1.1, -0.1, 0]])])
def test_reject_malformed_predictions(p):
    with pytest.raises(ValueError):
        verify_results.probabilities({"model": p}, "model", 2)


def test_missing_predictions_and_invalid_full_files_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(verify_results, "ROOT", tmp_path)
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(verify_results, "RUN_DIR", out)
    for name in ["s1_data_audit_and_features.json", "s2_baseline_and_default_ml.csv", "s3_tuned_ml_and_dl.csv"]:
        (out / name).write_bytes((verify_results.REF_DIR / name).read_bytes())
    # Reach the prediction check even without the upstream datasets.
    y = np.repeat([0, 1, 2], [3351, 3759, 3923])
    rows = pd.DataFrame({"split": ["val"] * 11046 + ["test"] * len(y),
                         "human_move": np.r_[np.zeros(11046, dtype=int), y]})
    monkeypatch.setattr(verify_results, "evaluation_rows", lambda: rows)
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["verify_results.py", "--mode", "main", "--report-out", str(report)])
    assert verify_results.main() == 1
    result = json.loads(report.read_text())
    assert result["failed"] == 1 and "s2_val_probs.npz" in result["checks"][-1]["detail"]
    (out / "preds").mkdir()
    np.savez(out / "preds/s2_val_probs.npz", junk=np.zeros((11046, 3)))
    assert verify_results.main() == 1
    assert json.loads(report.read_text())["checks"][-1]["name"] == "artifact_validation"
    (out / "s4_null_controls.csv").write_text("x")
    with pytest.raises(ValueError):
        list(verify_results.full_checks())
