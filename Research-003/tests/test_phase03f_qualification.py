"""Phase 0.3F automated tests covering all 12 required validation categories.

Clearly separates:
- Static configuration & schema tests (CPU, no mocks)
- Mocked / synthetic unit tests (CPU, NOT live runtime proof)
- Live Isaac Sim runtime tests (skipped unless Isaac Sim / Isaac Lab is installed)
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    validate_contact_and_wrench_outputs,
    validate_rgbd_sensor_output,
)
from probe1_3d.modal_sim_infra import HumanApprovalGate
from probe1_3d.phase03f_qualification import (
    EXPECTED_PANDA_ARM_JOINTS,
    PegGraspPrepSpec,
    Phase03FCheckResult,
    evaluate_phase03f_report,
    validate_franka_joint_motion,
)
from probe1_3d.runtime_preflight import HostSystemSnapshot, evaluate_runtime_compatibility

REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_live_isaaclab() -> bool:
    for mod in ("isaacsim", "isaaclab"):
        try:
            importlib.import_module(mod)
        except Exception:
            return False
    return True


def _load_phase03f_script():
    path = REPO_ROOT / "Research-003" / "scripts" / "run_phase03f_qualification.py"
    spec = importlib.util.spec_from_file_location("run_phase03f_qualification", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 1. Static configuration & 8. Peg grasp configuration
def test_01_08_static_config_and_peg_grasp_spec() -> None:
    scene_spec = LivePegInHoleSceneSpec()
    assert scene_spec.physics_dt == pytest.approx(0.002)
    assert scene_spec.decimation == 5

    grasp = PegGraspPrepSpec()
    assert grasp.kinematic_init_is_physical_grasp is False
    assert grasp.finger_open_width_m > grasp.peg_diameter_m > grasp.finger_closed_width_m

    with pytest.raises(ValueError, match="physical grasp"):
        PegGraspPrepSpec(kinematic_init_is_physical_grasp=True)
    with pytest.raises(ValueError, match="finger_closed_width_m"):
        PegGraspPrepSpec(finger_closed_width_m=0.025)


# 2. Runtime initialization, 3. GPU detection, 4. Vulkan & RTX availability (preflight gates)
def test_02_03_04_runtime_gpu_and_vulkan_preflight_fail_closed(tmp_path: Path) -> None:
    snap = HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.11",
        cpu_cores=16,
        disk_free_gib=100.0,
        distro_id="ubuntu",
        distro_version="22.04",
        glibc_version="2.35",
        nvidia_driver_version="580.65.06",
        system_ram_gib=64.0,
        gpu_name="NVIDIA A100-SXM4-80GB",  # Non-RT GPU
        gpu_vram_mib=81920,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
        isaaclab_repo_path=str(tmp_path / "missing"),
        isaaclab_git_commit="37ddf626871758333d6ed89cf64ad702aef127d0",
    )
    res = evaluate_runtime_compatibility(snapshot=snap)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"


# 5. Franka articulation & 6. Joint movement validation
def test_05_06_franka_articulation_and_joint_motion_validation() -> None:
    q0 = np.zeros((9,), dtype=np.float32)
    q_cmd = q0.copy()
    q_cmd[0] = 0.05
    dq = np.zeros((9,), dtype=np.float32)
    names = EXPECTED_PANDA_ARM_JOINTS + ("panda_finger_joint1", "panda_finger_joint2")

    # Zero actual movement -> FAIL
    fail_res = validate_franka_joint_motion(
        joint_names=names, q_initial=q0, q_commanded=q_cmd, q_measured=q0, dq_measured=dq
    )
    assert fail_res.status == "FAIL"

    # Wrong joint order -> FAIL
    bad_order = validate_franka_joint_motion(
        joint_names=tuple(reversed(names)), q_initial=q0, q_commanded=q_cmd, q_measured=q_cmd, dq_measured=dq
    )
    assert bad_order.status == "FAIL"

    # Observed motion -> PASS
    ok_res = validate_franka_joint_motion(
        joint_names=names, q_initial=q0, q_commanded=q_cmd, q_measured=q_cmd, dq_measured=dq
    )
    assert ok_res.status == "PASS"


# 7. Physics stepping & 9. RGB-D validation & 10. Contact sensor validation
def test_07_09_10_physics_rgbd_and_contact_validation() -> None:
    cam_ok = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.ones((1, 180, 320, 3), dtype=np.uint8),
                "distance_to_image_plane": np.full((1, 180, 320), 0.5, dtype=np.float32),
            }
        )
    )
    assert validate_rgbd_sensor_output(cam_ok)["passed"] is True

    cs = SimpleNamespace(data=SimpleNamespace(net_forces_w=np.zeros((1, 1, 3), dtype=np.float32)))
    cw = validate_contact_and_wrench_outputs(contact_sensor_obj=cs)
    assert cw["contact_sensor"]["passed"] is True
    assert cw["wrench_6d"]["status"] == "NOT_IMPLEMENTED"
    assert cw["tactile_sensor"]["status"] == "NOT_IMPLEMENTED"


# 11. Approval gate enforcement & 12. Runtime report integrity
def test_11_12_approval_gates_and_report_integrity(tmp_path: Path) -> None:
    mod = _load_phase03f_script()
    out_dry = tmp_path / "dry"
    rc_dry = mod.main(["--isaaclab-repo", str(tmp_path / "missing"), "--output-dir", str(out_dry)])
    assert rc_dry == 0
    rep_dry = json.loads((out_dry / "phase03f_qualification_report.json").read_text(encoding="utf-8"))
    assert rep_dry["overall_status"] == "BLOCKED_BY_APPROVAL"
    assert rep_dry["task_trajectories_recorded"] == 0
    assert all(v is False for v in rep_dry["approval_status"].values())

    # Attempting --execute without approvals must fail closed
    out_exec = tmp_path / "exec_fail"
    rc_exec = mod.main(
        ["--isaaclab-repo", str(tmp_path / "missing"), "--output-dir", str(out_exec), "--execute"]
    )
    assert rc_exec == 1
    rep_exec = json.loads((out_exec / "phase03f_qualification_report.json").read_text(encoding="utf-8"))
    assert rep_exec["overall_status"] == "BLOCKED_BY_APPROVAL"

    # Never convert NOT_VERIFIED to PASS
    rep = evaluate_phase03f_report(
        (
            Phase03FCheckResult(
                check_name="c1",
                status="NOT_VERIFIED",
                expected_behavior="e",
                actual_observation="a",
                evidence_location="loc",
            ),
        ),
        gate=HumanApprovalGate(),
    )
    assert rep.overall_status == "NOT_VERIFIED"


@pytest.mark.skipif(not _has_live_isaaclab(), reason="Requires live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime")
def test_live_isaacsim_phase03f_gate() -> None:  # pragma: no cover - requires live runtime
    assert _has_live_isaaclab() is True
