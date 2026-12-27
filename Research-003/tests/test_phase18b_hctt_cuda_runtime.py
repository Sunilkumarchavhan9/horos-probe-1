"""Phase 1.8B tests: real HCTT-256 CUDA qualification & tightened preflight readiness gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from probe1_world_model.hctt_cuda_qualification import (
    check_cuda_runtime,
    run_hctt_cuda_qualification,
)
from probe1_world_model.training_preflight import validate_training_config


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_check_cuda_runtime_reports_blocked_when_torch_missing() -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed; CPU-blocked branch not applicable.")
    res = check_cuda_runtime()
    assert res["status"] == "PYTORCH_RUNTIME_BLOCKED"


def test_hctt256_cuda_qualification_honestly_skips_without_cuda(tmp_path: Path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PYTORCH_RUNTIME_BLOCKED: torch not installed in offline CPU .venv.")
    import torch  # type: ignore

    if not torch.cuda.is_available():
        pytest.skip("PYTORCH_RUNTIME_BLOCKED: CUDA unavailable.")
    res = run_hctt_cuda_qualification(tmp_path)
    assert res["cuda_verdict"] == "CUDA_RUNTIME_READY"
    assert res["hctt_fwdbwd_verdict"] == "HCTT_FORWARD_BACKWARD_READY"
    assert res["checkpoint_verdict"] == "CHECKPOINT_ROUNDTRIP_READY"
    assert res["all_grads_finite"] is True
    assert res["nonzero_grad_params"] > 0


def test_preflight_requires_qualification_evidence_not_just_torch() -> None:
    root = _repo_root()
    cfg_path = root / "Research-003" / "configs" / "probe1_p17_franka_hctt256_training_config.json"
    rep = validate_training_config(cfg_path, repo_root=root)
    assert rep["config_valid"] is True
    # Even if torch were importable, real_pilot_collected=False and missing evidence block readiness.
    assert rep["status"] != "TRAINING_PREFLIGHT_READY"
    assert rep["qualification_evidence"]["cuda_qualified"] is False
    assert rep["qualification_evidence"]["hctt_fwdbwd_qualified"] is False
    assert rep["qualification_evidence"]["checkpoint_qualified"] is False
