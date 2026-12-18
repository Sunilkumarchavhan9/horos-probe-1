"""Offline CPU unit tests for Modal world-model training integration (`modal_train_app.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import modal_train_app  # noqa: E402


def test_modal_train_app_defaults_to_dry_run_with_zero_spend(capsys) -> None:
    rc = modal_train_app.main([])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "DRY_RUN_ONLY"
    assert payload["gpu_provisioned"] is False
    assert payload["cloud_spend_usd"] == 0.0
    assert payload["spec"]["volume_name"] == "horos-probe1-sim-outputs"
    assert payload["spec"]["volume_mount"] == "/vol/sim_outputs"
    assert payload["spec"]["pinned_runtime"]["python"] == "3.11.11"
    assert payload["spec"]["pinned_runtime"]["torch"] == "2.7.0"


def test_modal_train_app_execute_blocks_without_validated_dataset(capsys) -> None:
    rc = modal_train_app.main(
        [
            "--execute",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Test Reviewer",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "BLOCKED_NO_VALIDATED_SIMULATOR_DATASET"
    assert payload["gpu_provisioned"] is False
    assert payload["cloud_spend_usd"] == 0.0
