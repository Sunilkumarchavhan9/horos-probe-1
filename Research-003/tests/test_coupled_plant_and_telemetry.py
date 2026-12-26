"""Offline unit tests for coupled 7-DoF Franka plant, live actuator telemetry,
and calibration data readers/validators.

NOTE: All trajectory fixtures in this test file are **SYNTHETIC** software-verification
fixtures. They are NOT Smoke-22, Smoke-24, or Smoke-26 experimental evidence.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.coupled_franka_plant import (
    FRANKA_JOINT_NAMES,
    CoupledFrankaPlant,
    CoupledFrankaPlantConfig,
)
from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_3d.live_actuator_telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    capture_articulation_step_telemetry,
    compute_telemetry_sha256,
    extract_actuator_config_snapshot,
    serialize_telemetry_json,
    validate_telemetry_sidecar,
    write_actuator_telemetry_sidecar,
)


def _load_calibration_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_coupled_franka_plant.py"
    spec = importlib.util.spec_from_file_location("calibrate_coupled_franka_plant", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_smoke_payload(num_steps: int = 12) -> dict:
    """Create a SYNTHETIC telemetry payload strictly for schema/reader tests."""
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64)
    frames = []
    for k in range(num_steps):
        qc = q0 + 0.001 * k
        qt = qc + 0.005
        frames.append(
            {
                "step_idx": k,
                "q_current": qc.tolist(),
                "q_target": qt.tolist(),
                "xy_position_error_m": [0.01 - 0.0005 * k, 0.002],
                "radial_alignment_error_m": float(np.hypot(0.01 - 0.0005 * k, 0.002)),
            }
        )
    return {"synthetic_fixture": True, "frames": frames}


# ---------------------------------------------------------------------------
# Coupled 7-DoF Franka plant tests
# ---------------------------------------------------------------------------


def test_mass_matrix_symmetric_positive_definite() -> None:
    cfg = CoupledFrankaPlantConfig(
        coupling_j0_j2=0.45,
        coupling_j0_j6=-0.30,
        coupling_j2_j6=0.25,
    )
    plant = CoupledFrankaPlant(cfg)
    assert plant.is_physical_urdf_model is False
    for delta in (0.0, 0.3, -0.5):
        q = FRANKA_HOME_Q_RAD.astype(np.float64) + delta
        M = plant.mass_matrix(q)
        assert M.shape == (7, 7)
        assert np.allclose(M, M.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(M)
        assert np.all(eigvals > 0.0)


def test_coupling_transfers_motion_between_j0_j2_and_j6() -> None:
    # SYNTHETIC fixture: drive only J0; with coupling/Coriolis, J2 and J6 must respond.
    cfg = CoupledFrankaPlantConfig(
        coupling_j0_j2=0.40,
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
    assert abs(ro["q_rad"][-1, 2] - q0[2]) > 1e-4
    assert abs(ro["q_rad"][-1, 6] - q0[6]) > 1e-4


def test_conservative_energy_constant_without_forcing_or_dissipation() -> None:
    # Constant M (zero coupling so q-dependence vanishes), zero PD/damping/friction/bias/gravity.
    cfg = CoupledFrankaPlantConfig(
        inertia_diag=(1.2, 1.1, 1.0, 0.9, 0.7, 0.6, 0.5),
        armature=(0.1,) * 7,
        coupling_j0_j2=0.0,
        coupling_j0_j6=0.0,
        coupling_j2_j6=0.0,
        coriolis_j0_on_j6=0.0,
        coriolis_j2_on_j6=0.0,
        coriolis_j6_on_j0=0.0,
        stiffness=(0.0,) * 7,
        damping=(0.0,) * 7,
        static_bias=(0.0,) * 7,
        coulomb_friction=(0.0,) * 7,
        viscous_friction=(0.0,) * 7,
        peg_gravity_gain=0.0,
    )
    plant = CoupledFrankaPlant(cfg)
    q = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    dq = np.array([0.1, -0.05, 0.08, -0.04, 0.03, -0.02, 0.06], dtype=np.float64)
    ke0 = plant.kinetic_energy(q, dq)
    assert ke0 > 0.0
    for _ in range(50):
        q, dq, _, _ = plant.step_substep(q, dq, q, dt_s=0.002)
    ke1 = plant.kinetic_energy(q, dq)
    assert np.isclose(ke0, ke1, rtol=1e-12, atol=1e-12)


def test_friction_torque_odd_symmetry_and_viscous_growth() -> None:
    cfg = CoupledFrankaPlantConfig(
        coulomb_friction=(0.5,) * 7,
        viscous_friction=(0.2,) * 7,
        friction_tanh_eps=0.002,
    )
    plant = CoupledFrankaPlant(cfg)
    dq_pos = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 0.001, 0.02], dtype=np.float64)
    f_pos = plant.friction_torque(dq_pos)
    f_neg = plant.friction_torque(-dq_pos)
    assert np.allclose(f_pos, -f_neg, atol=1e-12)
    assert np.all(f_pos > 0.0)
    assert np.allclose(plant.friction_torque(np.zeros(7)), 0.0, atol=1e-12)
    # Higher velocity strictly increases torque when viscous > 0
    assert float(plant.friction_torque(np.full(7, 1.0))[0]) > float(plant.friction_torque(np.full(7, 0.1))[0])


def test_deterministic_integration_limits_and_per_joint_saturation() -> None:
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
    assert np.array_equal(r1["dq_rad_s"], r2["dq_rad_s"])
    assert np.array_equal(r1["qdd_rad_s2"], r2["qdd_rad_s2"])
    assert np.array_equal(r1["saturated_per_joint"], r2["saturated_per_joint"])
    assert r1["timestamp_s"].shape == (30,)
    assert np.all(np.diff(r1["timestamp_s"]) > 0.0)
    assert np.all(r1["saturated"])
    assert np.all(r1["saturated_per_joint"])
    assert np.all(np.abs(r1["tau_act"]) <= 1.0 + 1e-9)
    assert np.all(np.abs(r1["dq_rad_s"]) <= 0.15 + 1e-9)
    assert np.all(r1["q_rad"] >= FRANKA_JOINT_LOWER_RAD - 1e-9)
    assert np.all(r1["q_rad"] <= FRANKA_JOINT_UPPER_RAD + 1e-9)
    assert np.all(np.isfinite(r1["q_rad"]))


def test_non_finite_state_and_bad_target_shape_rejected() -> None:
    plant = CoupledFrankaPlant(CoupledFrankaPlantConfig())
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    q_nan = q0.copy()
    q_nan[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        plant.mass_matrix(q_nan)
    with pytest.raises(ValueError, match="shape"):
        plant.rollout_open_loop(np.zeros((10, 5)), q0)
    with pytest.raises(ValueError, match="finite"):
        plant.rollout_open_loop(np.full((5, 7), np.inf), q0)


def test_fk_consistency_along_rollout() -> None:
    # SYNTHETIC fixture verifying finite peg-tip FK coordinates and Jacobian shape.
    plant = CoupledFrankaPlant(CoupledFrankaPlantConfig(static_bias=(0.0,) * 7))
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    qt = np.repeat((q0 + 0.02)[None, :], 10, axis=0)
    ro = plant.rollout_open_loop(qt, q0)
    tip0, jac0 = compute_franka_7dof_peg_tip_fk_and_jacobian(ro["q_rad"][0].astype(np.float32))
    tip1, jac1 = compute_franka_7dof_peg_tip_fk_and_jacobian(ro["q_rad"][-1].astype(np.float32))
    assert tip0.shape == (3,) and jac0.shape == (3, 7)
    assert np.all(np.isfinite(tip1)) and np.all(np.isfinite(jac1))
    assert np.linalg.norm(tip1 - tip0) > 1e-4


# ---------------------------------------------------------------------------
# Read-only live actuator telemetry tests
# ---------------------------------------------------------------------------


def test_read_only_telemetry_snapshot_and_missing_signals(tmp_path: Path) -> None:
    q_pos = np.array([[0.1, -0.5, 0.0, -2.5, 0.0, 2.2, 0.7, 0.04, 0.04]], dtype=np.float32)
    q_pos_before = q_pos.copy()
    q_vel_nan = np.array([[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    fake_act = SimpleNamespace(
        cfg=SimpleNamespace(drive_mode="force"),
        stiffness=np.array([80.0, 80.0]),
        damping=np.array([4.0, 4.0]),
        armature=None,
        effort_limit=None,
        velocity_limit=np.array([2.175, 2.175]),
    )
    fake_franka = SimpleNamespace(
        joint_names=list(FRANKA_JOINT_NAMES),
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
            joint_vel=q_vel_nan,  # contains NaN -> entry must be None, NOT zero
            joint_acc=None,
            applied_torque=None,
            computed_torque=None,
            joint_pos_target=q_pos.copy(),
            joint_vel_target=None,
        ),
    )
    snap = extract_actuator_config_snapshot(fake_franka, physics_dt_s=0.002, decimation=5)
    assert snap["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert snap["read_only"] is True
    assert snap["joint_names"] == list(FRANKA_JOINT_NAMES)
    assert snap["units"]["applied_joint_efforts_nm"] == "N*m"
    assert snap["availability"]["actuators"] == "AVAILABLE"
    assert snap["availability"]["joint_names"] == "AVAILABLE"
    assert snap["availability"]["solver_iterations"] == "AVAILABLE"
    assert snap["availability"]["physics_timing"] == "AVAILABLE"
    assert snap["actuators"]["panda_shoulder"]["armature"] is None
    assert snap["articulation_and_solver"]["disable_gravity"] is True

    step0 = capture_articulation_step_telemetry(
        step_idx=0,
        timestamp_s=0.01,
        franka=fake_franka,
        q_target_rad=q_pos[0, :7],
        q_vel_target_rad_s=None,
        peg_tip_pos_m=[0.5, 0.0, 0.16],
        cartesian_vel_m_s=[0.0, 0.0, 0.0],
        contact_force_n=[0.0, 0.0, 0.0],
        collision_state=False,
    )
    step1 = capture_articulation_step_telemetry(
        step_idx=1,
        timestamp_s=0.02,
        franka=fake_franka,
        q_target_rad=q_pos[0, :7],
        q_vel_target_rad_s=np.zeros(7, dtype=np.float32),
        peg_tip_pos_m=[0.5, 0.0, 0.159],
        cartesian_vel_m_s=[0.0, 0.0, -0.1],
        contact_force_n=[0.0, 0.0, 0.0],
        collision_state=False,
    )
    # Missing/NaN signals must be None + UNAVAILABLE/flagged, never fabricated zeros
    assert step0["raw_joint_velocities_rad_s"][1] is None
    assert step0["availability"]["raw_joint_velocities_rad_s"] == "PARTIAL_NON_FINITE"
    assert step0["finite_check"]["all_present_values_finite"] is False
    assert step0["finite_check"]["non_finite_count"] == 1
    assert "raw_joint_velocities_rad_s" in step0["finite_check"]["non_finite_fields"]
    assert step0["applied_joint_efforts_nm"] is None
    assert step0["velocity_targets_rad_s"] is None
    assert step0["availability"]["applied_joint_efforts_nm"] == "UNAVAILABLE"
    assert step0["availability"]["velocity_targets_rad_s"] == "UNAVAILABLE"
    assert step1["availability"]["velocity_targets_rad_s"] == "AVAILABLE"
    assert np.array_equal(q_pos, q_pos_before)

    sidecar = write_actuator_telemetry_sidecar(
        tmp_path / "actuator_telemetry.json",
        episode_id="ep_synthetic_test",
        config_snapshot=snap,
        frames=[step0, step1],
    )
    loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    assert loaded["num_frames"] == 2
    assert loaded["read_only"] is True

    # Deterministic serialization and hash stability
    assert serialize_telemetry_json(loaded) == serialize_telemetry_json(loaded)
    assert compute_telemetry_sha256(loaded) == compute_telemetry_sha256(json.loads(sidecar.read_text(encoding="utf-8")))

    val = validate_telemetry_sidecar(loaded)
    assert val["passed"] is True, val["errors"]


def test_telemetry_validator_rejects_fabricated_unavailable_and_bad_timestamps() -> None:
    bad_payload = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "read_only": True,
        "num_frames": 2,
        "frames": [
            {
                "step_idx": True,  # bool must be rejected as integer step_idx
                "timestamp_s": 0.02,
                "applied_joint_efforts_nm": [0.0] * 7,
                "availability": {"applied_joint_efforts_nm": "UNAVAILABLE"},
            },
            {
                "step_idx": 1,  # duplicate / invalid step_idx
                "timestamp_s": 0.01,  # non-increasing timestamp
                "applied_joint_efforts_nm": None,
                "availability": {"applied_joint_efforts_nm": "UNAVAILABLE"},
            },
        ],
    }
    res = validate_telemetry_sidecar(bad_payload)
    assert res["passed"] is False
    assert len(res["errors"]) >= 3


# ---------------------------------------------------------------------------
# Calibration data reader, schema validation, and CLI BLOCKED-state tests
# ---------------------------------------------------------------------------


def test_calibration_reader_reports_blocked_when_artifacts_missing(tmp_path: Path, capsys) -> None:
    mod = _load_calibration_script_module()
    status = mod.check_required_artifacts(tmp_path)
    assert status["status"] == "BLOCKED"
    assert status["missing_count"] == 7  # 3x(json+h5) + calibrated_plant_params.json

    exit_code = mod.main(["--experiments-dir", str(tmp_path), "--check-only"])
    assert exit_code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED"


def test_calibration_schema_validation_with_synthetic_payload() -> None:
    mod = _load_calibration_script_module()
    valid = _synthetic_smoke_payload(12)
    assert mod.validate_smoke_telemetry_payload(valid, name="synthetic") == []

    bad = _synthetic_smoke_payload(5)
    bad["frames"][2]["q_current"][0] = float("nan")
    bad["frames"][3]["step_idx"] = 1
    errs = mod.validate_smoke_telemetry_payload(bad, name="synthetic_bad")
    assert len(errs) >= 2

    valid_diag = {
        "kp_eff_s2": [20.0] * 7,
        "kd_eff_s1": [2.0] * 7,
        "bias_eff_rad_s2": [0.0] * 7,
        "coulomb_eff_rad_s2": [0.0] * 7,
    }
    assert mod.validate_diagonal_params_payload(valid_diag) == []
    bad_diag = dict(valid_diag, kp_eff_s2=[20.0] * 6)
    assert len(mod.validate_diagonal_params_payload(bad_diag)) == 1
