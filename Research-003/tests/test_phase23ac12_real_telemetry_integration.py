"""Phase 2.3AC.12 — CPU end-to-end tests for real V2.1 telemetry & qualification integration."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_3d.isaac_live_scene import compute_peg_endpoints_w
from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
    IsaacLabFrankaBackend,
)
from probe1_world_model.phase23ac8_qualification_spec import (
    ACTUAL_V21_TASK_STAGES,
    DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M,
    FullEpisodeQualificationSpec,
    evaluate_full_episode_qualification,
    validate_timestamp_sequence,
)
from probe1_world_model.phase23p_single_episode_collector import (
    DEFAULT_ARM_B_MANIFEST_PATH,
    ARM_B_MANIFEST_SHA256,
    run_single_diagnostic_episode,
)


def _quat_down_wxyz() -> np.ndarray:
    # 180-deg rotation around X maps local +Z to world -Z (pointing straight down).
    return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def _quat_tilted_wxyz(angle_rad: float) -> np.ndarray:
    # Rotate around Y after pointing down so axis tilts away from world -Z by angle_rad.
    q_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    c = math.cos(0.5 * angle_rad)
    s = math.sin(0.5 * angle_rad)
    q_y = np.array([c, 0.0, s, 0.0], dtype=np.float64)
    w1, x1, y1, z1 = q_y
    w2, x2, y2, z2 = q_down
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def _make_mock_runtime(
    *,
    peg_pos: List[float] | None = None,
    peg_quat: List[float] | None = None,
    substep_force_matrices: List[np.ndarray | None] | None = None,
    include_force_matrix: bool = True,
):
    pos = np.array(peg_pos if peg_pos is not None else [0.4926, -0.01173, 0.120], dtype=np.float32)
    quat = np.array(peg_quat if peg_quat is not None else _quat_down_wxyz().tolist(), dtype=np.float32)
    joint_names = [f"panda_joint{i + 1}" for i in range(7)] + ["panda_finger_joint1", "panda_finger_joint2"]
    q_full = np.concatenate([FRANKA_HOME_Q_RAD, np.array([0.04, 0.04], dtype=np.float32)]).reshape(1, 9)
    dq_full = np.zeros((1, 9), dtype=np.float32)

    franka_data = SimpleNamespace(
        joint_pos=q_full.copy(),
        joint_vel=dq_full.copy(),
        applied_torque=np.zeros((1, 9), dtype=np.float32),
        computed_torque=np.zeros((1, 9), dtype=np.float32),
    )
    franka = SimpleNamespace(
        joint_names=joint_names,
        data=franka_data,
        set_joint_position_target=lambda *_a, **_k: None,
    )
    peg_data = SimpleNamespace(
        root_pos_w=pos.reshape(1, 3),
        root_quat_w=quat.reshape(1, 4),
        root_lin_vel_w=np.zeros((1, 3), dtype=np.float32),
        root_ang_vel_w=np.zeros((1, 3), dtype=np.float32),
    )
    peg = SimpleNamespace(data=peg_data)

    call_counter = {"i": 0}
    default_fm = np.zeros((1, 1, 4, 3), dtype=np.float32)
    default_fm[0, 0, 0] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    class MockCSData:
        @property
        def force_matrix_w(self):
            if not include_force_matrix:
                return None
            if substep_force_matrices is None:
                return default_fm
            idx = min(call_counter["i"], len(substep_force_matrices) - 1)
            return substep_force_matrices[idx]

    contact_sensor = SimpleNamespace(data=MockCSData())

    def _step(render: bool = False) -> None:
        _ = render
        call_counter["i"] += 1

    sim_ctx = SimpleNamespace(step=_step, reset=lambda: None)
    sim_app = SimpleNamespace(close=lambda: None, is_running=lambda: True)
    scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda _dt: None)

    def create_runtime(_spec: Any) -> Dict[str, Any]:
        return {
            "sim_app": sim_app,
            "sim_ctx": sim_ctx,
            "scene": scene,
            "franka": franka,
            "peg": peg,
            "contact_sensor": contact_sensor,
            "peg_hand_joint_prim_path": "/World/envs/env_0/PegHandFixedJoint",
        }

    return {"create_runtime": create_runtime, "peg_data": peg_data, "franka_data": franka_data}


def _approved_spec(**overrides: Any) -> FullEpisodeQualificationSpec:
    defaults: Dict[str, Any] = {
        "min_required_insertion_depth_m": 0.0175,
        "approved_min_stable_insertion_frames": 2,
        "max_allowed_contact_force_n": 25.0,
        "approved_sustained_force_min_duration_s": 0.02,
        "max_allowed_peak_contact_force_n": 50.0,
        "max_allowed_force_impulse_ns": 10.0,
        "max_allowed_altitude_error_m": 0.050,
    }
    defaults.update(overrides)
    return FullEpisodeQualificationSpec(**defaults)


def test_v21_backend_emits_altitude_orientation_timestamps_and_5_substeps() -> None:
    sub_fms: List[np.ndarray] = []
    for k in range(6):
        fm = np.zeros((1, 1, 4, 3), dtype=np.float32)
        fm[0, 0, k % 4] = np.array([0.0, 0.0, float(k + 1)], dtype=np.float32)
        sub_fms.append(fm)

    rt = _make_mock_runtime(substep_force_matrices=sub_fms)
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    backend.start()
    backend.reset_episode({"episode_id": "p16_nominal_approach_v2_01", "seed": 1, "horizon_steps": 400})
    f0 = backend.step_control(0, 5)
    f1 = backend.step_control(1, 5)
    backend.shutdown()

    # Altitude target & post-step error propagated from V2.1 compute_safe_action().
    assert f0["target_altitude_m"] is not None
    assert f0["post_step_altitude_error_m"] == abs(f0["peg_tip_position_m"][2] - f0["target_altitude_m"])
    assert f0["altitude_target_timestamp_ns"] == 0
    assert f0["altitude_measurement_timestamp_ns"] == f0["timestamp_ns"]

    # Continuous peg orientation populated accurately.
    assert f0["peg_pointing_down_in_world"] is True
    assert f0["peg_axis_error_rad"] is not None and f0["peg_axis_error_rad"] < 1e-5
    assert len(f0["peg_root_quat_wxyz"]) == 4
    assert len(f0["peg_axis_z_world"]) == 3

    # Timestamps monotonic & exact dt_s from simulation clock.
    assert f0["timestamp_ns"] == 10_000_000
    assert f0["dt_s"] == 0.01
    assert f1["timestamp_ns"] == 20_000_000
    assert f1["dt_s"] == 0.01
    assert validate_timestamp_sequence([f0, f1])["valid"] is True

    # Five distinct 500 Hz substep force samples captured with per-wall vectors/norms.
    assert len(f0["substep_contact_forces"]) == 5
    for idx, sub in enumerate(f0["substep_contact_forces"]):
        assert sub["substep_idx"] == idx
        assert sub["dt_s"] == 0.002
        assert sub["source"] == "force_matrix_w"
        assert sub["coordinate_frame"] == "world"
        assert sub["units"] == "N"
        assert len(sub["per_filter_vectors_n"]) == 4
        assert len(sub["per_filter_norms_n"]) == 4
    # Controller input force kept distinct from post-substep samples.
    assert "controller_input_contact_force_n" in f0
    assert f0["controller_input_contact_force_norm_n"] is not None


def test_orientation_tilted_and_invalid_quat_fail_closed() -> None:
    q_tilt = _quat_tilted_wxyz(0.35)
    ep = compute_peg_endpoints_w(np.array([0.5, 0.0, 0.1]), q_tilt)
    assert abs(ep["peg_axis_error_rad"] - 0.35) < 1e-4

    # Invalid zero-norm quaternion leaves orientation None and blocks qualification.
    rt = _make_mock_runtime(peg_quat=[0.0, 0.0, 0.0, 0.0])
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    backend.start()
    backend.reset_episode({"episode_id": "p16_nominal_approach_v2_01", "seed": 1, "horizon_steps": 400})
    frame = backend.step_control(0, 5)
    backend.shutdown()
    assert frame["peg_pointing_down_in_world"] is None
    assert frame["peg_axis_error_rad"] is None

    rep = {
        "controller_version": CONTROLLER_VERSION_V2_1,
        "controller_implementation_sha256": CONTROLLER_V2_1_EXPECTED_SHA256,
        "training_occurred": False,
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "scene_integrity_pre": {"SCENE_INTEGRITY_VERIFIED": True},
        "scene_integrity_post": {"SCENE_INTEGRITY_VERIFIED": True},
        "abort_frame_snapshot": None,
        "shutdown_mode": "GRACEFUL",
        "telemetry_frames": [frame],
    }
    ev = evaluate_full_episode_qualification(rep, _approved_spec())
    assert ev["verdict"] == "BLOCKED_MISSING_TELEMETRY"


def test_missing_force_sensor_stays_unavailable_never_zero() -> None:
    rt = _make_mock_runtime(include_force_matrix=False)
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    backend.start()
    backend.reset_episode({"episode_id": "p16_nominal_approach_v2_01", "seed": 1, "horizon_steps": 400})
    frame = backend.step_control(0, 5)
    backend.shutdown()
    assert frame["contact_force_n"] is None
    assert frame["availability"]["contact_force_n"] == "UNAVAILABLE"
    assert all(s["contact_force_n"] is None and s["status"] == "UNAVAILABLE" for s in frame["substep_contact_forces"])


def test_vector_cancellation_cannot_hide_peak_wall_transient() -> None:
    # Opposing walls +60 N and -60 N cancel to 0 N net vector, but per_filter_norms catches 60 N!
    fm_cancel = np.zeros((1, 1, 4, 3), dtype=np.float32)
    fm_cancel[0, 0, 0] = np.array([60.0, 0.0, 0.0], dtype=np.float32)
    fm_cancel[0, 0, 1] = np.array([-60.0, 0.0, 0.0], dtype=np.float32)
    frame = {
        "timestamp_ns": 10_000_000,
        "dt_s": 0.01,
        "peg_tip_position_m": [0.4926, -0.01173, 0.015],
        "hole_relative_position_m": [0.0, 0.0, -0.020],
        "peg_pointing_down_in_world": True,
        "task_stage": "insertion",
        "target_altitude_m": 0.015,
        "substep_contact_forces": [
            {
                "dt_s": 0.002,
                "contact_force_n": [0.0, 0.0, 0.0],
                "per_filter_norms_n": [60.0, 60.0, 0.0, 0.0],
            }
        ],
    }
    rep = {
        "controller_version": CONTROLLER_VERSION_V2_1,
        "controller_implementation_sha256": CONTROLLER_V2_1_EXPECTED_SHA256,
        "training_occurred": False,
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "scene_integrity_pre": {"SCENE_INTEGRITY_VERIFIED": True},
        "scene_integrity_post": {"SCENE_INTEGRITY_VERIFIED": True},
        "abort_frame_snapshot": None,
        "shutdown_mode": "GRACEFUL",
        "telemetry_frames": [frame, {**frame, "timestamp_ns": 20_000_000}],
    }
    ev = evaluate_full_episode_qualification(rep, _approved_spec(max_allowed_peak_contact_force_n=50.0))
    assert ev["verdict"] == "FAIL"
    pk_gate = next(g for g in ev["gates"] if g["gate_name"] == "contact_force_peak_gate")
    assert pk_gate["measured_value"] == 60.0
    assert pk_gate["status"] == "FAIL"


def test_timestamp_validator_catches_duplicates_non_increasing_and_bad_dt() -> None:
    assert not validate_timestamp_sequence([])["valid"]
    assert not validate_timestamp_sequence([{"timestamp_ns": 10, "dt_s": 0.01}, {"timestamp_ns": 10, "dt_s": 0.01}])["valid"]
    assert not validate_timestamp_sequence([{"timestamp_ns": 20, "dt_s": 0.01}, {"timestamp_ns": 10, "dt_s": 0.01}])["valid"]
    assert not validate_timestamp_sequence([{"timestamp_ns": 10_000_000, "dt_s": 0.01}, {"timestamp_ns": 25_000_000, "dt_s": 0.01}])["valid"]
    assert not validate_timestamp_sequence([{"timestamp_ns": 10_000_000}])["valid"]


def test_actual_stage_vocabulary_has_no_unemitted_stages() -> None:
    assert set(DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M.keys()) == set(ACTUAL_V21_TASK_STAGES)
    assert "hover" not in DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M
    assert "descent" not in DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M


def test_production_collector_invokes_qualification_and_blocks_diagnostic_dataset() -> None:
    rt = _make_mock_runtime()
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    res = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=2,
        backend=backend,
    )
    assert res["schema_version"] == "probe1_p23p_single_episode_v1.1"
    qe = res["qualification_evaluation"]
    assert qe["verdict"] != "QUALIFIED"
    assert qe["data_integrity"]["diagnostic_only"] is True
    assert qe["data_integrity"]["status"] == "FAIL"
    assert qe["safety_gate_assessment"]["status"] in ("FAIL", "PENDING_OWNER_THRESHOLDS", "BLOCKED_MISSING_TELEMETRY")
    assert qe["task_outcome"]["status"] == "INCOMPLETE"
    assert res["persisted"] is False
    assert res["training_occurred"] is False
