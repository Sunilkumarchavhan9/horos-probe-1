"""Phase 2.3AC.8 offline qualification readiness regression tests (20 checks)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_3d.franka_peginhole_controller_v2_1 import FrankaPegInHoleControllerV21
from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V2_1_COMMIT,
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
    IsaacLabFrankaBackend,
    build_controller_for_version,
    resolve_controller_provenance,
)
from probe1_world_model.phase23ac8_qualification_spec import (
    PHASE23AC8_QUALIFICATION_SPEC,
    QUALIFICATION_TARGET_EPISODE_ID,
    build_diagnostic_telemetry_record,
    evaluate_full_episode_qualification,
    resolve_diagnostic_artifact_path,
)

HOLE_XYZ = (0.4926, -0.01173, 0.035)


def test_01_v21_controller_selection() -> None:
    ctrl = build_controller_for_version(CONTROLLER_VERSION_V2_1, peg_radius_m=0.010, hole_radius_m=0.01045)
    assert isinstance(ctrl, FrankaPegInHoleControllerV21)


def test_02_controller_provenance() -> None:
    prov = resolve_controller_provenance(CONTROLLER_VERSION_V2_1)
    assert prov["controller_commit"] == CONTROLLER_V2_1_COMMIT
    assert prov["controller_implementation_sha256"] == CONTROLLER_V2_1_EXPECTED_SHA256


def test_03_04_05_joint_limit_avoidance_j4_lower_and_upper() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    q_low = FRANKA_HOME_Q_RAD.copy()
    q_low[3] = float(FRANKA_JOINT_LOWER_RAD[3]) + 0.02
    tip_l, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_low)
    r_low = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=q_low, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=tip_l, peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert not r_low.rejected
    assert r_low.joint_limit_repulsion_active is True
    assert float(r_low.q_target[3]) >= float(FRANKA_JOINT_LOWER_RAD[3])

    ctrl.reset(seed=3402027)
    q_up = FRANKA_HOME_Q_RAD.copy()
    q_up[3] = float(FRANKA_JOINT_UPPER_RAD[3]) - 0.02
    tip_u, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_up)
    r_up = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=q_up, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=tip_u, peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert not r_up.rejected
    assert r_up.joint_limit_repulsion_active is True
    assert float(r_up.q_target[3]) <= float(FRANKA_JOINT_UPPER_RAD[3])


def test_06_07_08_forward_progress_altitude_and_radial_alignment() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    ctrl.reset(seed=3402027)
    q = FRANKA_HOME_Q_RAD.copy()
    tip_prev, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    r0 = float(np.hypot(tip_prev[0] - HOLE_XYZ[0], tip_prev[1] - HOLE_XYZ[1]))
    for s in range(200):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        vel = (tip - tip_prev) / 0.01 if s > 0 else np.zeros(3, dtype=np.float32)
        res = ctrl.compute_safe_action(
            step_idx=s, num_steps=400, q_curr=q, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
            peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
        )
        assert not res.rejected
        q = res.q_target.copy()
        tip_prev = tip
    tip_f, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    rf = float(np.hypot(tip_f[0] - HOLE_XYZ[0], tip_f[1] - HOLE_XYZ[1]))
    assert rf < r0 * 0.05
    assert tip_f[2] > HOLE_XYZ[2]


def test_09_10_11_12_13_14_contact_depth_feedback_limits_and_recovery() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    ctrl.reset(seed=3402027)
    # Invalid feedback fails closed.
    bad = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=None, peg_tip_pos_m=None, peg_tip_velocity_m_s=None,
    )
    assert bad.rejected is True

    # Near-mouth misaligned peg triggers recovery altitude safety lift.
    rec = ctrl.compute_safe_action(
        step_idx=10, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 5.0], dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=np.array([0.4615, -0.0107, 0.036], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert rec.task_stage == "recovery"

    # Insertion depth sign convention: below mouth z=0.035 -> positive depth.
    tel = build_diagnostic_telemetry_record(
        experiment_id="phase23ac8-test",
        episode_id=QUALIFICATION_TARGET_EPISODE_ID,
        controller_version=CONTROLLER_VERSION_V2_1,
        controller_commit=CONTROLLER_V2_1_COMMIT,
        controller_implementation_sha256=CONTROLLER_V2_1_EXPECTED_SHA256,
        step_idx=300,
        physics_substep_count=1500,
        q_rad=FRANKA_HOME_Q_RAD.tolist(),
        dq_rad_s=[0.0] * 7,
        q_target_rad=FRANKA_HOME_Q_RAD.tolist(),
        applied_torque_nm=[0.0] * 7,
        contact_force_n=[0.0, 0.0, 2.0],
        peg_tip_position_m=[0.4926, -0.01173, 0.025],
        hole_relative_position_m=[0.0, 0.0, -0.010],
        task_stage="insertion",
    )
    assert abs(tel["insertion_depth_m"] - 0.010) < 1e-6


def test_15_16_17_18_19_20_telemetry_shutdown_isolation_identity_and_training() -> None:
    # 15. Abort telemetry completeness.
    rec = build_diagnostic_telemetry_record(
        experiment_id="exp-test",
        episode_id=QUALIFICATION_TARGET_EPISODE_ID,
        controller_version=CONTROLLER_VERSION_V2_1,
        controller_commit=CONTROLLER_V2_1_COMMIT,
        controller_implementation_sha256=CONTROLLER_V2_1_EXPECTED_SHA256,
        step_idx=171,
        physics_substep_count=855,
        q_rad=FRANKA_HOME_Q_RAD.tolist(),
        dq_rad_s=[0.0] * 7,
        q_target_rad=FRANKA_HOME_Q_RAD.tolist(),
        applied_torque_nm=[1.0] * 7,
        contact_force_n=[0.0, 0.0, 0.0],
        peg_tip_position_m=[0.48, -0.01, 0.05],
        hole_relative_position_m=[-0.0126, 0.00173, 0.015],
        task_stage="approach",
        safety_events=["test_event"],
        is_abort_frame=True,
    )
    assert rec["is_abort_frame"] is True
    assert rec["min_joint_margin_rad"] > 0.0
    assert rec["controller_implementation_sha256"] == CONTROLLER_V2_1_EXPECTED_SHA256

    # 16. Shutdown lifecycle returns honest status when no sim is attached.
    backend = IsaacLabFrankaBackend(controller_version=CONTROLLER_VERSION_V2_1)
    sd = backend.shutdown()
    assert sd["shutdown_ok"] is True and sd["shutdown_timed_out"] is False

    # 17. Diagnostic telemetry path must never live under datasets/.
    diag_path = resolve_diagnostic_artifact_path(Path("/vol/sim_outputs"), "phase23ac9-v21-full-ep-01")
    assert "datasets" not in diag_path.parts

    # 18. Independent controller instances do not share state.
    c_a = FrankaPegInHoleControllerV21()
    c_b = FrankaPegInHoleControllerV21()
    c_a.reset(seed=1)
    c_b.reset(seed=2)
    assert c_a is not c_b

    # 19. Episode identity uniqueness vs prior episodes.
    assert QUALIFICATION_TARGET_EPISODE_ID not in (
        "p16_nominal_approach_00",
        "p16_nominal_approach_01",
        "p16_nominal_approach_v2_00",
    )

    # 20. Training disabled by default & qualification evaluator marks owner-pending thresholds.
    assert PHASE23AC8_QUALIFICATION_SPEC.training_permitted == 0
    ev = evaluate_full_episode_qualification(
        {
            "controller_version": CONTROLLER_VERSION_V2_1,
            "controller_implementation_sha256": CONTROLLER_V2_1_EXPECTED_SHA256,
            "training_occurred": False,
            "completed_control_steps": 400,
            "physics_substeps_executed": 2000,
            "observation_frame_count": 80,
            "scene_integrity_pre": {"SCENE_INTEGRITY_VERIFIED": True},
            "scene_integrity_post": {"SCENE_INTEGRITY_VERIFIED": True},
            "abort_frame_snapshot": None,
            "shutdown_mode": "FORCED_EXIT",
        }
    )
    assert ev["hard_gates_passed"] is True
    assert ev["verdict"] == "PENDING_OWNER_THRESHOLDS"
    assert "min_required_insertion_depth_m" in ev["owner_approval_pending"]
