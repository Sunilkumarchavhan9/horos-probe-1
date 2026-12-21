from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np

from probe1_3d.coupled_franka_plant import (
    CoupledFrankaPlant,
    CoupledFrankaPlantConfig,
)
from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)
from probe1_3d.live_actuator_telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    capture_articulation_step_telemetry,
    extract_actuator_config_snapshot,
    write_actuator_telemetry_sidecar,
)


def test_mass_matrix_symmetric_positive_definite() -> None:
    cfg = CoupledFrankaPlantConfig(
        coupling_j0_j2=0.45,
        coupling_j0_j6=-0.30,
        coupling_j2_j6=0.25,
    )
    plant = CoupledFrankaPlant(cfg)
    for delta in (0.0, 0.3, -0.5):
        q = FRANKA_HOME_Q_RAD.astype(np.float64) + delta
        M = plant.mass_matrix(q)
        assert M.shape == (7, 7)
        assert np.allclose(M, M.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(M)
        assert np.all(eigvals > 0.0)


def test_coupling_transfers_motion_between_j0_and_j6() -> None:
    # Drive only J0; J6 target == J6 current. With coupling/Coriolis, J6 must move.
    cfg = CoupledFrankaPlantConfig(
        coupling_j0_j6=0.35,
        coriolis_j0_on_j6=1.5,
        static_bias=(0.0,) * 7,
        coulomb_friction=(0.0,) * 7,
        peg_gravity_gain=0.0,
    )
    plant = CoupledFrankaPlant(cfg)
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    qt = np.repeat(q0[None, :], 25, axis=0)
    qt[:, 0] += 0.05
    ro = plant.rollout_open_loop(qt, q0)
    assert abs(ro["q_rad"][-1, 6] - q0[6]) > 1e-4


def test_deterministic_integration_and_limits() -> None:
    cfg = CoupledFrankaPlantConfig(
        effort_limits=(1.0,) * 7,
        velocity_limits=(0.15,) * 7,
        static_bias=(0.0,) * 7,
    )
    plant = CoupledFrankaPlant(cfg)
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    qt = np.repeat((q0 + 0.5)[None, :], 30, axis=0)
    r1 = plant.rollout_open_loop(qt, q0)
    r2 = plant.rollout_open_loop(qt, q0)
    assert np.array_equal(r1["q_rad"], r2["q_rad"])
    assert np.all(r1["saturated"])
    assert np.all(np.abs(r1["tau_act"]) <= 1.0 + 1e-9)
    assert np.all(np.abs(r1["dq_rad_s"]) <= 0.15 + 1e-9)
    assert np.all(r1["q_rad"] >= FRANKA_JOINT_LOWER_RAD - 1e-9)
    assert np.all(r1["q_rad"] <= FRANKA_JOINT_UPPER_RAD + 1e-9)
    assert np.all(np.isfinite(r1["q_rad"]))


def test_read_only_telemetry_snapshot_and_missing_signals(tmp_path: Path) -> None:
    q_pos = np.array([[0.1, -0.5, 0.0, -2.5, 0.0, 2.2, 0.7, 0.04, 0.04]], dtype=np.float32)
    q_pos_before = q_pos.copy()
    fake_act = SimpleNamespace(
        cfg=SimpleNamespace(drive_mode="force"),
        stiffness=np.array([80.0, 80.0]),
        damping=np.array([4.0, 4.0]),
        armature=None,
        effort_limit=None,
        velocity_limit=np.array([2.175, 2.175]),
    )
    fake_franka = SimpleNamespace(
        actuators={"panda_shoulder": fake_act},
        cfg=SimpleNamespace(
            spawn=SimpleNamespace(
                articulation_props=SimpleNamespace(
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=0,
                    enabled_self_collisions=False,
                ),
                rigid_props=SimpleNamespace(disable_gravity=True),
            )
        ),
        data=SimpleNamespace(
            joint_pos=q_pos,
            joint_vel=None,  # deliberately missing -> must be None, NOT zeros
            joint_acc=None,
            applied_torque=None,
            computed_torque=None,
            joint_pos_target=q_pos.copy(),
        ),
    )
    snap = extract_actuator_config_snapshot(fake_franka, physics_dt_s=0.002, decimation=5)
    assert snap["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert snap["read_only"] is True
    assert snap["availability"]["actuators"] == "AVAILABLE"
    assert snap["actuators"]["panda_shoulder"]["armature"] is None
    assert snap["articulation_and_solver"]["disable_gravity"] is True

    step = capture_articulation_step_telemetry(
        step_idx=0,
        timestamp_s=0.01,
        franka=fake_franka,
        q_target_rad=q_pos[0, :7],
        peg_tip_pos_m=[0.5, 0.0, 0.16],
        cartesian_vel_m_s=[0.0, 0.0, 0.0],
        contact_force_n=[0.0, 0.0, 0.0],
        collision_state=False,
    )
    # Missing signals must be None + UNAVAILABLE, never fabricated zeros
    assert step["raw_joint_velocities_rad_s"] is None
    assert step["applied_joint_efforts_nm"] is None
    assert step["availability"]["raw_joint_velocities_rad_s"] == "UNAVAILABLE"
    assert step["availability"]["applied_joint_efforts_nm"] == "UNAVAILABLE"
    assert np.array_equal(q_pos, q_pos_before)

    sidecar = write_actuator_telemetry_sidecar(
        tmp_path / "actuator_telemetry.json",
        episode_id="ep_test",
        config_snapshot=snap,
        frames=[step],
    )
    loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    assert loaded["num_frames"] == 1
    assert loaded["read_only"] is True
