"""Pure unit and synthetic qualification tests for P64.2.1 (non-executing)."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.active_probe_controllers import (
    ControllerObservation,
    P0PassiveHoldController,
    P1SafeActiveProbeConfig,
    P1SafeActiveProbeController,
    ProbeSafetyValidator,
    build_controller_event_record,
    compute_action_trace_sha256,
    compute_finger_shear_magnitudes,
    observation_from_env_dict,
    verify_controller_decision_trace,
)
from world_model_vnext.active_probe_simulator import (
    ActiveProbeEventLog,
    ContractViolationError,
    FrictionProfileSpec,
    HeldOutChallengeRecorder,
    PhysicalConditionConfig,
    SafeProbeSession,
)


def _make_obs_dict(
    *,
    fn_val: float = 8.0,
    ft: np.ndarray | None = None,
    slip_vel: float = 0.0,
) -> dict:
    return {
        "finger_pos": np.array(
            [
                [34.5, 0.0, 40.0],
                [-34.5, 0.0, 40.0],
                [0.0, 34.5, 40.0],
                [0.0, -34.5, 40.0],
            ],
            dtype=np.float32,
        ),
        "finger_fn": np.full(4, fn_val, dtype=np.float32),
        "finger_ft": np.zeros((4, 2), dtype=np.float32) if ft is None else ft,
        "obj_pos": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "obj_vel": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "a_z": 0.0,
        "delta_dot_t": np.full(4, slip_vel, dtype=np.float32),
        "dt_ms": 10.0,
        "gamma": 1,
    }


def _make_physics() -> PhysicalConditionConfig:
    return PhysicalConditionConfig(
        friction_profile=FrictionProfileSpec(profile_type="constant", initial_mu=0.40),
        object_mass_kg=0.55,
    )


# ---------------------------------------------------------------------------
# 1. Unified Observation Dictionary Conversion
# ---------------------------------------------------------------------------


def test_observation_from_env_dict_extraction_and_validation() -> None:
    ft = np.array([[3.0, 4.0], [0.0, 2.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    obs_dict = _make_obs_dict(fn_val=7.5, ft=ft, slip_vel=1.0e-6)
    obs = observation_from_env_dict(obs_dict, timestamp=4)

    assert isinstance(obs, ControllerObservation)
    assert obs.timestamp == 4
    assert obs.state.shape == (23,)
    assert obs.finger_ft.shape == (4, 2)
    np.testing.assert_allclose(obs.state[12:16], np.full(4, 7.5, dtype=np.float32))
    np.testing.assert_allclose(obs.state[16:20], np.full(4, 1.0e-6, dtype=np.float32))
    np.testing.assert_allclose(obs.finger_ft, ft)
    assert obs.metadata is not None and obs.metadata["source"] == "CompliantPreLiftContactEnv"

    # Missing finger_ft must fail-closed (never zero-filled)
    bad_dict = _make_obs_dict()
    del bad_dict["finger_ft"]
    with pytest.raises(ContractViolationError):
        observation_from_env_dict(bad_dict, timestamp=0)

    # Wrong shape or non-finite values must fail-closed
    bad_shape = _make_obs_dict(ft=np.zeros((4,), dtype=np.float32))
    with pytest.raises(ContractViolationError):
        observation_from_env_dict(bad_shape, timestamp=0)

    bad_nan = _make_obs_dict(ft=np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ContractViolationError):
        observation_from_env_dict(bad_nan, timestamp=0)


# ---------------------------------------------------------------------------
# 2. Fail-Closed Shear-Force Safety & Stop-on-Violation
# ---------------------------------------------------------------------------


def test_fail_closed_shear_force_magnitude_and_limits() -> None:
    ft_3_4 = np.array([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0], [0.0, 0.0]], dtype=np.float32)
    mags = compute_finger_shear_magnitudes(ft_3_4)
    np.testing.assert_allclose(mags, [5.0, 0.0, 10.0, 0.0])

    validator = ProbeSafetyValidator()
    # Exactly at 15.0 N (9^2 + 12^2 = 15^2) -> allowed
    ft_exact_15 = np.array([[9.0, 12.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    obs_exact = observation_from_env_dict(_make_obs_dict(fn_val=8.0, ft=ft_exact_15), timestamp=0)
    res_exact = validator.check_state_safety(obs_exact.state, obs_exact.finger_ft)
    assert res_exact.safe is True
    assert res_exact.max_shear_force_n == pytest.approx(15.0)

    # Above 15.0 N -> violation
    ft_above_15 = np.array([[9.01, 12.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    obs_above = observation_from_env_dict(_make_obs_dict(fn_val=8.0, ft=ft_above_15), timestamp=0)
    res_above = validator.check_state_safety(obs_above.state, obs_above.finger_ft)
    assert res_above.safe is False
    assert "Shear force" in str(res_above.violation_reason)

    # Missing shear measurement stops controller immediately
    p0 = P0PassiveHoldController()
    with pytest.raises(ContractViolationError):
        p0.select_action(np.zeros((1, 23), dtype=np.float32), [0], decision_timestamp=3, finger_ft=None)
    assert p0.stopped is True

    # Invalid shear shape stops P1 controller immediately
    p1 = P1SafeActiveProbeController()
    with pytest.raises(ContractViolationError):
        p1.select_action(
            np.zeros((1, 23), dtype=np.float32),
            [0],
            decision_timestamp=3,
            finger_ft=np.zeros((2, 2), dtype=np.float32),
        )
    assert p1.stopped is True

    # Shear > 15 N stops controller and blocks future calls
    p1_shear = P1SafeActiveProbeController()
    with pytest.raises(ContractViolationError):
        p1_shear.select_action(obs_above, decision_timestamp=3)
    assert p1_shear.stopped is True
    with pytest.raises(ContractViolationError):
        p1_shear.select_action(
            [obs_above, observation_from_env_dict(_make_obs_dict(fn_val=8.0), timestamp=1)],
            decision_timestamp=3,
        )


def test_timestamp_mismatch_rejected_and_stops_controller() -> None:
    p1 = P1SafeActiveProbeController()
    obs0 = observation_from_env_dict(_make_obs_dict(), timestamp=0)
    obs1 = observation_from_env_dict(_make_obs_dict(), timestamp=1)
    obs_future = observation_from_env_dict(_make_obs_dict(), timestamp=5)

    p1.select_action([obs0], decision_timestamp=3)
    with pytest.raises(ContractViolationError):
        p1.select_action([obs0, obs1, obs_future], decision_timestamp=3)
    assert p1.stopped is True


# ---------------------------------------------------------------------------
# 3. Bounded, Reversible P1 Trajectory & P0 Passive Behavior
# ---------------------------------------------------------------------------


def test_p1_multicycle_vertical_command_bounded_and_reversible() -> None:
    cfg = P1SafeActiveProbeConfig(
        squeeze_amplitude_mm=0.25,
        vertical_micro_lift_mm=0.12,
        probe_period_steps=8,
    )
    p1 = P1SafeActiveProbeController(cfg)
    p0 = P0PassiveHoldController()

    obs_seq = []
    dz_cmds = []
    cum_dz = []
    for t in range(24):  # 3 full cycles of 8 steps
        obs = observation_from_env_dict(_make_obs_dict(fn_val=8.0), timestamp=t)
        obs_seq.append(obs)
        act_p1 = p1.select_action(obs_seq, decision_timestamp=23)
        act_p0 = p0.select_action(obs_seq, decision_timestamp=23)
        np.testing.assert_allclose(act_p0, np.zeros(5, dtype=np.float32))
        dz_cmds.append(float(act_p1[4]))
        cum_dz.append(float(np.sum(dz_cmds)))

    # Never exceeds configured probe amplitude and returns to 0.0 at every cycle boundary
    assert max(cum_dz) <= cfg.vertical_micro_lift_mm + 1e-6
    assert min(cum_dz) >= -1e-6
    for cycle_end in (7, 15, 23):
        assert cum_dz[cycle_end] == pytest.approx(0.0, abs=1e-6)
    assert p1.cumulative_vertical_command_mm == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Action Trace & Provenance Integrity
# ---------------------------------------------------------------------------


def test_action_trace_integrity_enforced_at_event_construction() -> None:
    physics = _make_physics()
    p1 = P1SafeActiveProbeController()
    session = SafeProbeSession(
        episode_id="ep_p6421_001",
        scenario_id="sc_const_01",
        physical_config=physics,
        arm_id="P1",
        probe_start_timestamp=0,
    )
    session.start_probe()

    obs_seq = []
    for t in range(8):
        obs = observation_from_env_dict(_make_obs_dict(fn_val=8.0), timestamp=t)
        obs_seq.append(obs)
        act = p1.select_action(obs_seq, decision_timestamp=7)
        nst_obs = observation_from_env_dict(_make_obs_dict(fn_val=8.1), timestamp=t)
        session.record_probe_step(obs.state, act, nst_obs.state, step_timestamp=t)

    decision = session.commit_decision(
        decision_timestamp=7,
        challenge_start_timestamp=8,
        prediction_probability=0.75,
        predicted_friction=0.40,
        predicted_mass_kg=0.55,
        uncertainty=0.08,
        threshold_used=0.50,
        model_hash="model_sha_p6421",
        config_hash=p1.config_sha256,
    )
    outcome = HeldOutChallengeRecorder.record_outcome(
        decision_record=decision,
        challenge_outcome=0,
        first_observable_slip_timestamp=None,
    )

    verify_controller_decision_trace(controller=p1, decision_record=decision)
    trace_hash_1 = compute_action_trace_sha256(p1.action_history)
    assert len(trace_hash_1) == 64

    event = build_controller_event_record(
        decision_record=decision,
        challenge_outcome_record=outcome,
        controller=p1,
        canonical_episode_id="canon_p6421_001",
        generator_cluster_id="cluster_const_a",
        seed=7,
        simulator_version="compliant_prelift_v1",
        split="val",
    )
    log = ActiveProbeEventLog()
    log.append(event, decision_record=decision)
    assert event.verify_integrity(decision)

    # Mismatched controller action trace (e.g. different action values) must be rejected
    p1_tampered = P1SafeActiveProbeController(
        P1SafeActiveProbeConfig(squeeze_amplitude_mm=0.35)
    )
    obs_seq_2 = []
    for t in range(8):
        obs = observation_from_env_dict(_make_obs_dict(fn_val=8.0), timestamp=t)
        obs_seq_2.append(obs)
        p1_tampered.select_action(obs_seq_2, decision_timestamp=7)

    with pytest.raises(ContractViolationError):
        build_controller_event_record(
            decision_record=decision,
            challenge_outcome_record=outcome,
            controller=p1_tampered,
            canonical_episode_id="canon_p6421_001",
            generator_cluster_id="cluster_const_a",
            seed=7,
            simulator_version="compliant_prelift_v1",
            split="val",
        )
