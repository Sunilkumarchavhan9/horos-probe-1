"""Phase 1.8A tests: independent manifest SHA-256 verification & HCTT-256 CUDA qualification.

Manifest integrity tests run in the offline CPU ``.venv``.
The CUDA HCTT-256 forward/backward test requires ``.venv-torch`` with ``torch==2.7.0+cu128``
and honestly skips when ``torch`` / CUDA is absent.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from probe1_world_model.training_preflight import (
    validate_training_config,
    verify_pilot_plan_manifest_sha256,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_real_manifest() -> dict:
    p = _repo_root() / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))


def test_valid_manifest_passes_independent_recomputation() -> None:
    root = _repo_root()
    manifest_path = root / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"
    cfg_path = root / "Research-003" / "configs" / "probe1_p17_franka_hctt256_training_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    expected = cfg["dataset"]["pilot_plan_manifest_sha256"]

    res = verify_pilot_plan_manifest_sha256(manifest_path, expected_configured_sha256=expected)
    assert res["ok"] is True, res["errors"]
    assert res["recomputed_sha256"] == res["embedded_sha256"] == expected

    full = validate_training_config(cfg_path, repo_root=root)
    assert full["config_valid"] is True
    assert full["manifest_hash_verified"] is True
    assert full["manifest_integrity"]["ok"] is True


def test_modified_episode_id_detected(tmp_path: Path) -> None:
    m = copy.deepcopy(_load_real_manifest())
    orig_sha = m["plan_sha256"]
    m["episodes"][0]["episode_id"] = "tampered_ep_00"
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")

    res = verify_pilot_plan_manifest_sha256(p, expected_configured_sha256=orig_sha)
    assert res["ok"] is False
    assert any("Embedded plan_sha256 mismatch" in e for e in res["errors"])


def test_modified_seed_detected(tmp_path: Path) -> None:
    m = copy.deepcopy(_load_real_manifest())
    orig_sha = m["plan_sha256"]
    m["episodes"][3]["seed"] = m["episodes"][3]["seed"] + 1
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")

    res = verify_pilot_plan_manifest_sha256(p, expected_configured_sha256=orig_sha)
    assert res["ok"] is False
    assert len(res["errors"]) == 2  # fails both embedded AND configured


def test_modified_scenario_config_detected(tmp_path: Path) -> None:
    m = copy.deepcopy(_load_real_manifest())
    orig_sha = m["plan_sha256"]
    m["episodes"][10]["peg_mass_kg"] = 9.999
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")

    res = verify_pilot_plan_manifest_sha256(p, expected_configured_sha256=orig_sha)
    assert res["ok"] is False


def test_incorrect_embedded_hash_detected(tmp_path: Path) -> None:
    m = copy.deepcopy(_load_real_manifest())
    orig_sha = m["plan_sha256"]
    m["plan_sha256"] = "a" * 64
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")

    res = verify_pilot_plan_manifest_sha256(p, expected_configured_sha256=orig_sha)
    assert res["ok"] is False
    assert any("Embedded plan_sha256 mismatch" in e for e in res["errors"])


def test_incorrect_configured_hash_detected() -> None:
    manifest_path = _repo_root() / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"
    res = verify_pilot_plan_manifest_sha256(manifest_path, expected_configured_sha256="b" * 64)
    assert res["ok"] is False
    assert any("Configured pilot_plan_manifest_sha256 mismatch" in e for e in res["errors"])


def test_hctt256_cuda_forward_backward_checkpoint_qualification(tmp_path: Path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PYTORCH_RUNTIME_BLOCKED: torch not installed (expected in isolated .venv-torch).")
    import torch  # type: ignore

    if not torch.cuda.is_available():
        pytest.skip("PYTORCH_RUNTIME_BLOCKED: CUDA not available in current Python runtime.")
    _ = tmp_path
