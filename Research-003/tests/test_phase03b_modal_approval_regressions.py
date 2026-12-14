"""Regression tests for Phase 0.3B Modal dispatch gates and honest smoke-test status."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    plan_or_validate_modal_job,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("field", "action"),
    [
        ("approve_remote_image_build", "image_build"),
        ("approve_gpu_provisioning", "gpu_provision"),
        ("approve_paid_job_execution", "paid_execute"),
        ("approve_remote_artifact_write", "remote_write"),
    ],
)
def test_each_remote_action_requires_its_own_approval(field: str, action: str) -> None:
    values = {
        "nvidia_eula_accepted": True,
        "approve_remote_image_build": True,
        "approve_gpu_provisioning": True,
        "approve_paid_job_execution": True,
        "approve_remote_artifact_write": True,
        "approver_identity": "human-operator",
    }
    values[field] = False
    gate = HumanApprovalGate(**values)
    job = ModalJobConfig(
        job_id="approval-regression",
        job_kind="smoke_test",
        dry_run=False,
        approval=gate,
    )
    infra = ModalSimInfraConfig(dry_run=False)
    with pytest.raises(PermissionError):
        plan_or_validate_modal_job(job, infra)


def test_all_explicit_approvals_allow_dispatch_plan_only() -> None:
    gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="human-operator",
    )
    job = ModalJobConfig(
        job_id="approval-complete",
        job_kind="smoke_test",
        dry_run=False,
        approval=gate,
    )
    plan = plan_or_validate_modal_job(job, ModalSimInfraConfig(dry_run=False))
    assert plan["status"] == "AUTHORIZED_FOR_MODAL_DISPATCH"
    assert plan["dry_run"] is False


def _load_smoke_module():
    path = REPO_ROOT / "Research-003/scripts/run_phase03b_smoke_test.py"
    spec = importlib.util.spec_from_file_location("phase03b_smoke_regression", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_test_does_not_report_static_peg_hole_as_live_physics() -> None:
    source = (REPO_ROOT / "Research-003/scripts/run_phase03b_smoke_test.py").read_text(
        encoding="utf-8"
    )
    scene_source = (REPO_ROOT / "Research-003/src/probe1_3d/isaac_live_scene.py").read_text(
        encoding="utf-8"
    )
    assert '"D_peg_hole_rigid_body_scene"' in source
    assert '"E_contact_physics_interaction"' in source
    assert 'checks["E_physics_material"] = static_results["scene_check"]' not in source
    assert "peg_initialized" in source
    assert "table_initialized" in source
    assert "walls_initialized" in source
    assert "build_isaac_lab_interactive_scene_cfg" in source
    assert "validate_contact_and_wrench_outputs" in source
    assert scene_source.count('"status": "NOT_IMPLEMENTED"') >= 2
    assert "np.zeros((6,))" not in source
    assert "np.zeros((64, 3))" not in source


def test_camera_validation_rejects_zero_or_nonpositive_depth() -> None:
    module = _load_smoke_module()
    camera = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.ones((180, 320, 3), dtype=np.float32),
                "distance_to_image_plane": np.zeros((180, 320), dtype=np.float32),
            }
        )
    )
    result = module._validate_camera_frame(camera, 180, 320)
    assert result["passed"] is False
    assert result["depth_positive"] is False


def test_vram_attestation_queries_total_memory_not_current_usage() -> None:
    source = (REPO_ROOT / "Research-003/scripts/run_phase03b_smoke_test.py").read_text(
        encoding="utf-8"
    )
    assert "--query-gpu=memory.total" in source
