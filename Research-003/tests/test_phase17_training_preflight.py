"""Phase 1.7 training-preflight and authorization-lock tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from probe1_world_model.training_preflight import (
    check_research002_auth_locks,
    validate_training_config,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_training_config_and_auth_locks_valid() -> None:
    root = _repo_root()
    cfg_path = root / "Research-003" / "configs" / "probe1_p17_franka_hctt256_training_config.json"
    rep = validate_training_config(cfg_path, repo_root=root)
    assert rep["config_valid"] is True, rep["errors"]
    assert rep["manifest_hash_verified"] is True
    assert rep["auth_locks"]["ok"] is True
    assert rep["auth_locks"]["TRAINING_PERMITTED"] == 0
    assert rep["auth_locks"]["EXECUTION_AUTHORIZED"] == 0
    assert rep["real_pilot_collected"] is False


def test_tampered_manifest_hash_rejected(tmp_path: Path) -> None:
    root = _repo_root()
    cfg_path = root / "Research-003" / "configs" / "probe1_p17_franka_hctt256_training_config.json"
    bad_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bad_cfg["dataset"]["pilot_plan_manifest_sha256"] = "0" * 64
    bad_path = tmp_path / "bad_cfg.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    rep = validate_training_config(bad_path, repo_root=root)
    assert rep["config_valid"] is False
    assert any("mismatch" in e for e in rep["errors"])


def test_runner_auth_lock_function_directly() -> None:
    root = _repo_root()
    auth = check_research002_auth_locks(root / "Research-002" / "src" / "world_model_vnext" / "runner.py")
    assert auth == {"ok": True, "TRAINING_PERMITTED": 0, "EXECUTION_AUTHORIZED": 0}


def test_pytorch_cuda_forward_backward_qualification() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch==2.7.0+cu128 not installed in offline CPU .venv; awaiting owner-approved install.")
