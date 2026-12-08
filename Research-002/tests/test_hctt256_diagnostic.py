"""Read-only unit & integrity tests for HCTT-256 first-run diagnostic artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from world_model_vnext.diagnostic_analysis import _confusion_matrix_5x5, _group_regression_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "diagnostics"


def test_diagnostic_helpers() -> None:
    cm = _confusion_matrix_5x5([0, 1, 2, 1], [0, 2, 2, 1])
    assert cm[0][0] == 1
    assert cm[1][1] == 1
    assert cm[1][2] == 1
    assert cm[2][2] == 1

    stats = _group_regression_stats([0.2, 0.4, 0.6], [0.2, 0.4, 0.6])
    assert stats["n"] == 3
    assert stats["r2"] == 1.0
    assert stats["bias"] == 0.0


def test_diagnostic_and_checkpoint_manifests_valid_and_val_only() -> None:
    diag = json.loads((DIAG_DIR / "hctt256_first_run_diagnostic.json").read_text(encoding="utf-8"))
    ckpt_manifest = json.loads((DIAG_DIR / "hctt256_checkpoint_manifest.json").read_text(encoding="utf-8"))

    assert diag["status"] == "HCTT256_FIRST_RUN_DIAGNOSTIC_COMPLETE"
    assert diag["governance"]["evaluation_split"] == "val_only"
    assert diag["governance"]["calib_accessed"] is False
    assert diag["governance"]["test_accessed"] is False
    assert diag["governance"]["final_holdout_accessed"] is False
    assert diag["governance"]["training_or_grad_updates_executed"] is False
    assert diag["governance"]["simulator_rollouts_executed"] is False

    assert diag["ood_and_uncertainty_audit"]["conformal_status"]["trust_calibrated"] is False
    assert diag["objective_and_utilization_audit"]["by_task"]["peg_in_hole"]["raw_means"]["l_distill"] == 0.0

    best_meta = ckpt_manifest["checkpoints"]["best"]
    last_meta = ckpt_manifest["checkpoints"]["last"]
    assert best_meta["epoch"] == 39
    assert last_meta["epoch"] == 40
    assert len(best_meta["sha256"]) == 64
    assert len(last_meta["sha256"]) == 64
    assert best_meta["git_tracked"] is False
    assert last_meta["git_tracked"] is False
