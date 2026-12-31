"""Phase 2.3AC.14 — Offline runtime preflight tests (no Modal/GPU/Isaac Sim execution)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from probe1_world_model.phase23ac14_runtime_preflight import (
    DEFAULT_AC13_CONFIG_PATH,
    run_ac14_runtime_preflight,
)


def _status_map(report: Dict[str, Any]) -> Dict[str, str]:
    return {c["check_id"]: c["status"] for c in report["checks"]}


def test_default_offline_preflight_is_ready_and_marks_live_caps_not_verified() -> None:
    report = run_ac14_runtime_preflight()
    assert report["decision"] == "READY_FOR_OWNER_AUTHORIZATION"
    assert report["live_execution_occurred"] is False
    assert report["training_permitted"] == 0
    assert report["execution_authorized"] == 0
    assert report["persistence_enabled"] == 0
    assert report["blockers"] == []

    sm = _status_map(report)
    assert sm["execution_boundaries_disabled"] == "PASS"
    assert sm["ac13_config_schema_and_limits"] == "PASS"
    assert sm["controller_sha256"] == "PASS"
    assert sm["arm_b_manifest_sha256"] == "PASS"
    assert sm["isaacsim_version_pin"] == "PASS"
    assert sm["modal_gpu_config"] == "PASS"
    assert sm["dockerfile_pins_and_vulkan_deps"] == "PASS"
    assert sm["modal_entrypoint_diagnostic_guard"] == "PASS"
    assert sm["owner_approval_boundaries_intact"] == "PASS"
    assert sm["live_cuda_available"] == "NOT_VERIFIED"
    assert sm["live_vulkan_available"] == "NOT_VERIFIED"
    assert sm["live_isaacsim_import"] == "NOT_VERIFIED"
    assert sm["live_modal_secret_present"] == "NOT_VERIFIED"


def test_wrong_isaacsim_version_blocks_preflight() -> None:
    report = run_ac14_runtime_preflight(expected_isaacsim_version="4.5.0")
    assert report["decision"] == "BLOCKED"
    assert _status_map(report)["isaacsim_version_pin"] == "FAIL"


def test_wrong_gpu_type_blocks_preflight() -> None:
    report = run_ac14_runtime_preflight(expected_gpu_type="A100")
    assert report["decision"] == "BLOCKED"
    assert _status_map(report)["modal_gpu_config"] == "FAIL"


def test_enabled_execution_persistence_or_training_flags_block_preflight() -> None:
    for kwargs in (
        {"training_permitted": 1},
        {"execution_authorized": 1},
        {"persistence_enabled": 1},
    ):
        report = run_ac14_runtime_preflight(**kwargs)
        assert report["decision"] == "BLOCKED"
        assert _status_map(report)["execution_boundaries_disabled"] == "FAIL"


def test_invalid_controller_or_manifest_hash_blocks_preflight(tmp_path: Path) -> None:
    base_cfg = json.loads(DEFAULT_AC13_CONFIG_PATH.read_text(encoding="utf-8"))

    bad_ctrl_cfg = dict(base_cfg, controller_implementation_sha256="0" * 64)
    p1 = tmp_path / "bad_ctrl.json"
    p1.write_text(json.dumps(bad_ctrl_cfg), encoding="utf-8")
    r1 = run_ac14_runtime_preflight(config_path=p1)
    assert r1["decision"] == "BLOCKED"
    assert _status_map(r1)["controller_sha256"] == "FAIL"

    bad_manifest_cfg = dict(base_cfg, expected_arm_b_manifest_sha256="f" * 64)
    p2 = tmp_path / "bad_manifest.json"
    p2.write_text(json.dumps(bad_manifest_cfg), encoding="utf-8")
    r2 = run_ac14_runtime_preflight(config_path=p2)
    assert r2["decision"] == "BLOCKED"
    assert _status_map(r2)["arm_b_manifest_sha256"] == "FAIL"


def test_missing_artifacts_block_preflight(tmp_path: Path) -> None:
    report = run_ac14_runtime_preflight(
        config_path=tmp_path / "missing.json",
        dockerfile_path=tmp_path / "Dockerfile.missing",
        modal_app_path=tmp_path / "modal_missing.py",
    )
    assert report["decision"] == "BLOCKED"
    sm = _status_map(report)
    assert sm["ac13_config_exists"] == "FAIL"
    assert sm["dockerfile_pins_and_vulkan_deps"] == "FAIL"
    assert sm["modal_entrypoint_diagnostic_guard"] == "FAIL"


def test_missing_runtime_dependency_from_probe_blocks_preflight() -> None:
    report = run_ac14_runtime_preflight(
        runtime_probe=lambda: {
            "live_cuda_available": True,
            "live_vulkan_available": False,
        }
    )
    assert report["decision"] == "BLOCKED"
    sm = _status_map(report)
    assert sm["live_cuda_available"] == "PASS"
    assert sm["live_vulkan_available"] == "FAIL"
    assert sm["live_isaacsim_import"] == "NOT_VERIFIED"
