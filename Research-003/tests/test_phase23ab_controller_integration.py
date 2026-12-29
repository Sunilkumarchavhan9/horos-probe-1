"""Phase 2.3AB integration regression tests and synthetic baseline-vs-v2 comparison."""

from __future__ import annotations

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
)
from probe1_3d.franka_peginhole_controller_v2 import FrankaPegInHoleControllerV2
from probe1_world_model.phase21_episode_collector import (
    ALLOWED_CONTROLLER_VERSIONS,
    CONTROLLER_VERSION_V1,
    CONTROLLER_VERSION_V2,
    IsaacLabFrankaBackend,
    build_controller_for_version,
)
from probe1_world_model.phase23p_single_episode_collector import run_single_diagnostic_episode

HOLE_XYZ = (0.4926, -0.01173, 0.035)


def test_explicit_controller_selection_and_fail_closed_unknown_version() -> None:
    c1 = build_controller_for_version(CONTROLLER_VERSION_V1, peg_radius_m=0.010, hole_radius_m=0.01045)
    c2 = build_controller_for_version(CONTROLLER_VERSION_V2, peg_radius_m=0.010, hole_radius_m=0.01045)
    assert isinstance(c1, FrankaPegInHoleController)
    assert isinstance(c2, FrankaPegInHoleControllerV2)
    assert ALLOWED_CONTROLLER_VERSIONS == (
        "probe1_controller_v1",
        "probe1_controller_v2",
        "probe1_controller_v2_1",
    )

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        build_controller_for_version("probe1_controller_v99", peg_radius_m=0.010, hole_radius_m=0.01045)

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        IsaacLabFrankaBackend(controller_version="unknown_controller")

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        run_single_diagnostic_episode(controller_version="unknown_controller")


def test_identical_api_contract_and_state_isolation() -> None:
    c1 = build_controller_for_version(CONTROLLER_VERSION_V1, peg_radius_m=0.010, hole_radius_m=0.01045)
    c2 = build_controller_for_version(CONTROLLER_VERSION_V2, peg_radius_m=0.010, hole_radius_m=0.01045)
    c1.reset(seed=3402027)
    c2.reset(seed=3402027)

    # Elevated home start must succeed cleanly on BOTH versions (no false droop abort on v2).
    q_tgt_1, stg_1, mode_1 = c1.compute_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), action_scale=0.015, dt_s=0.01,
        peg_tip_pos_m=np.array([0.3394, 0.0, 0.1994], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), contact_sensor_valid=True,
    )
    q_tgt_2, stg_2, mode_2 = c2.compute_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), action_scale=0.015, dt_s=0.01,
        peg_tip_pos_m=np.array([0.3394, 0.0, 0.1994], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), contact_sensor_valid=True,
    )
    for q_t, stg, mode in ((q_tgt_1, stg_1, mode_1), (q_tgt_2, stg_2, mode_2)):
        assert q_t.shape == (7,)
        assert bool(np.all(np.isfinite(q_t)))
        assert np.all(q_t >= FRANKA_JOINT_LOWER_RAD - 1e-6)
        assert np.all(q_t <= FRANKA_JOINT_UPPER_RAD + 1e-6)
        assert stg == "approach"
        assert mode == 0

    # Mutating v2 recovery state must never affect v1.
    for s in range(2):
        c2.compute_safe_action(
            step_idx=s + 1, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.array([0.0, 0.0, 60.0], dtype=np.float32),
            peg_tip_pos_m=np.array([0.4615, -0.0107, 0.075], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        )
    assert c2._recovery_cycles_used == 1
    assert c1._recovery_steps_remaining == 0


def test_deterministic_synthetic_sequence_comparison() -> None:
    c1 = build_controller_for_version(CONTROLLER_VERSION_V1, peg_radius_m=0.010, hole_radius_m=0.01045)
    c2 = build_controller_for_version(CONTROLLER_VERSION_V2, peg_radius_m=0.010, hole_radius_m=0.01045)
    c1.reset(seed=3402027)
    c2.reset(seed=3402027)

    # Synthetic sequence: (tip_xyz, vel_xyz, contact_force_xyz)
    seq = [
        ([0.3394, 0.0, 0.1994], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),          # elevated home start
        ([0.4615, -0.0107, 0.060], [0.05, 0.0, -0.05], [0.0, 0.0, 0.0]),    # drooping approach
        ([0.4921, -0.01173, 0.043], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),      # 0.5 mm misaligned
        ([0.49245, -0.01173, 0.043], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),     # 0.15 mm aligned & settled
    ]
    res1 = [
        c1.compute_safe_action(
            step_idx=i, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.array(cf, dtype=np.float32), action_scale=0.015, dt_s=0.01,
            peg_tip_pos_m=np.array(tip, dtype=np.float32), peg_tip_velocity_m_s=np.array(vel, dtype=np.float32),
        )
        for i, (tip, vel, cf) in enumerate(seq)
    ]
    res2 = [
        c2.compute_safe_action(
            step_idx=i, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.array(cf, dtype=np.float32), action_scale=0.015, dt_s=0.01,
            peg_tip_pos_m=np.array(tip, dtype=np.float32), peg_tip_velocity_m_s=np.array(vel, dtype=np.float32),
        )
        for i, (tip, vel, cf) in enumerate(seq)
    ]
    assert not any(r.rejected for r in res1)
    assert not any(r.rejected for r in res2)
    # On drooping approach (step 1), v1 commands dz=0 while v2 commands positive lift.
    assert res1[1].commanded_cartesian_delta_m[2] == 0.0
    assert res2[1].commanded_cartesian_delta_m[2] > 0.0
    # Both block insertion at 0.5 mm and allow insertion at 0.15 mm.
    assert res1[2].insertion_allowed is False and res2[2].insertion_allowed is False
    assert res1[3].insertion_allowed is True and res2[3].insertion_allowed is True
