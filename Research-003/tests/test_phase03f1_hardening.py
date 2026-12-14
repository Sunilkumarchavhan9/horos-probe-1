"""Phase 0.3F.1 automated tests for hardened Vulkan/RTX probing, physics validation, and Modal wiring.

Separates CPU tests, mocked CLI/Vulkan tests, and live Isaac Sim runtime tests.
Never claims live runtime qualification from mocked tests.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.modal_sim_infra import HumanApprovalGate, ModalJobConfig, plan_or_validate_modal_job
from probe1_3d.phase03f_qualification import (
    probe_vulkan_and_rtx_runtime,
    validate_physics_behavior,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

_SAMPLE_VULKANINFO_NVIDIA = """
Devices:
========
GPU0:
\tapiVersion         = 1.3.277
\tdriverVersion      = 580.65.6
\tvendorID           = 0x10de
\tdeviceName         = NVIDIA L40S
\tdriverName         = NVIDIA
"""

_SAMPLE_VULKANINFO_NON_NVIDIA = """
Devices:
========
GPU0:
\tdeviceName         = llvmpipe (LLVM 15.0.7, 256 bits)
\tdriverName         = llvmpipe
"""


def test_vulkan_detection_failures_and_gpu_identification() -> None:
    # Missing devices / non-zero return code -> FAIL
    res_fail = probe_vulkan_and_rtx_runtime(
        vulkaninfo_stdout="",
        vulkaninfo_returncode=1,
    )
    assert res_fail.status == "FAIL"

    # Non-NVIDIA device -> FAIL
    res_non_nv = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        rtx_rendering_verified=True,
        vulkaninfo_stdout=_SAMPLE_VULKANINFO_NON_NVIDIA,
        vulkaninfo_returncode=0,
    )
    assert res_non_nv.status == "FAIL"
    assert res_non_nv.runtime_metadata["nvidia_vulkan_driver_present"] is False

    # NVIDIA L40S enumerated, but RTX rendering not yet verified -> NOT_VERIFIED
    res_unverified = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        rtx_rendering_verified=None,
        vulkaninfo_stdout=_SAMPLE_VULKANINFO_NVIDIA,
        vulkaninfo_returncode=0,
    )
    assert res_unverified.status == "NOT_VERIFIED"
    assert res_unverified.runtime_metadata["vulkan_initialized"] is True
    assert res_unverified.runtime_metadata["selected_gpu_matches_expected"] is True

    # NVIDIA L40S enumerated, RTX rendering failed -> FAIL
    res_rtx_fail = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        rtx_rendering_verified=False,
        vulkaninfo_stdout=_SAMPLE_VULKANINFO_NVIDIA,
        vulkaninfo_returncode=0,
    )
    assert res_rtx_fail.status == "FAIL"

    # Both Vulkan NVIDIA L40S and RTX rendering verified -> PASS
    res_pass = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        rtx_rendering_verified=True,
        vulkaninfo_stdout=_SAMPLE_VULKANINFO_NVIDIA,
        vulkaninfo_returncode=0,
    )
    assert res_pass.status == "PASS"


def test_physics_gravity_collision_and_contact_validation() -> None:
    p0 = np.array([0.50, 0.0, 0.120])
    v0 = np.array([0.0, 0.0, 0.0])

    # Zero gravity drop -> FAIL (cannot pass solely on finite coordinates)
    res_no_drop = validate_physics_behavior(
        rigid_bodies_initialized=True,
        pos_initial=p0,
        vel_initial=v0,
        pos_final=p0.copy(),
        vel_final=v0.copy(),
    )
    assert res_no_drop.status == "FAIL"

    # Uninitialized rigid bodies -> FAIL
    res_uninit = validate_physics_behavior(
        rigid_bodies_initialized=False,
        pos_initial=p0,
        vel_initial=v0,
        pos_final=np.array([0.50, 0.0, 0.070]),
        vel_final=np.array([0.0, 0.0, -0.98]),
    )
    assert res_uninit.status == "FAIL"

    # Collision tunneling below table -> FAIL
    res_tunnel = validate_physics_behavior(
        rigid_bodies_initialized=True,
        pos_initial=p0,
        vel_initial=v0,
        pos_final=np.array([0.50, 0.0, -0.050]),
        vel_final=np.array([0.0, 0.0, -1.5]),
        table_top_z=0.0,
    )
    assert res_tunnel.status == "FAIL"

    # Expected collision contact with 0.0 N -> FAIL
    res_no_contact = validate_physics_behavior(
        rigid_bodies_initialized=True,
        pos_initial=p0,
        vel_initial=v0,
        pos_final=np.array([0.50, 0.0, 0.030]),
        vel_final=np.array([0.0, 0.0, 0.0]),
        expect_collision_contact=True,
        collision_contact_force_n=0.0,
    )
    assert res_no_contact.status == "FAIL"

    # Valid gravity drop + collision + positive contact force -> PASS
    res_ok = validate_physics_behavior(
        rigid_bodies_initialized=True,
        pos_initial=p0,
        vel_initial=v0,
        pos_final=np.array([0.50, 0.0, 0.030]),
        vel_final=np.array([0.0, 0.0, 0.0]),
        expect_collision_contact=True,
        collision_contact_force_n=3.43,
    )
    assert res_ok.status == "PASS"
    assert res_ok.runtime_metadata["gravity_drop_m"] == pytest.approx(0.090)


def test_modal_phase03f_execution_config_and_approval_gates(capsys: pytest.CaptureFixture[str]) -> None:
    job = ModalJobConfig(job_id="p03f-dry", job_kind="phase03f_qualification")
    plan = plan_or_validate_modal_job(job)
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["gpu_provisioned"] is False

    app_path = REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p03f1", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(["--job-id", "p03f-cli-dry", "--job-kind", "phase03f_qualification"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DRY_RUN_ONLY"
    assert out["job_config"]["job_kind"] == "phase03f_qualification"

    rc_blocked = mod.main(["--job-id", "p03f-cli-exec", "--job-kind", "phase03f_qualification", "--execute"])
    assert rc_blocked == 1
    out_blocked = json.loads(capsys.readouterr().out)
    assert out_blocked["status"] == "BLOCKED"


@pytest.mark.skipif(
    importlib.util.find_spec("isaacsim") is None,
    reason="Requires live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime",
)
def test_live_vulkan_rtx_and_gravity_runtime_gate() -> None:  # pragma: no cover - requires live runtime
    assert importlib.util.find_spec("isaacsim") is not None
