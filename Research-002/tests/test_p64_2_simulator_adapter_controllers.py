"""Pure unit and synthetic qualification tests for P64.2 (non-executing)."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.active_probe_controllers import (
    FrictionProfileAdapter,
    P0PassiveHoldConfig,
    P0PassiveHoldController,
    P1SafeActiveProbeConfig,
    P1SafeActiveProbeController,
    ProbeSafetyValidator,
    build_controller_event_record,
    evaluate_friction_at_step,
)
from world_model_vnext.active_probe_simulator import (
    ActiveProbeEventLog,
    COMPLIANT_PRELIFT_ACTION_DIM,
    COMPLIANT_PRELIFT_STATE_DIM,
    ContractViolationError,
    FrictionProfileSpec,
    HeldOutChallengeRecorder,
    PhysicalConditionConfig,
    SafeProbeSession,
)


def _make_safe_state(
    normal_force_n: float = 8.0,
    slip_vel_mps: float = 0.0,
) -> np.ndarray:
    state = np.zeros(COMPLIANT_PRELIFT_STATE_DIM, dtype=np.float32)
    state[12:16] = normal_force_n
    state[16:20] = slip_vel_mps
    return state


def _make_ramp_physics() -> PhysicalConditionConfig:
    return PhysicalConditionConfig(
        friction_profile=FrictionProfileSpec(
            profile_type="ramp",
            initial_mu=0.50,
            target_mu=0.18,
            ramp_start_step=10,
            ramp_end_step=30,
        ),
        object_mass_kg=0.55,
    )


# ---------------------------------------------------------------------------
# 1. Friction Ramp Adapter Tests
# ---------------------------------------------------------------------------


def test_friction_adapter_constant_step_and_ramp_math() -> None:
    const_adapter = FrictionProfileAdapter(
        FrictionProfileSpec(profile_type="constant", initial_mu=0.40)
    )
    assert not const_adapter.requires_env_extension
    assert const_adapter.evaluate_mu(0, record=True) == pytest.approx(0.40)
    assert const_adapter.evaluate_mu(25, record=True) == pytest.approx(0.40)

    step_adapter = FrictionProfileAdapter(
        FrictionProfileSpec(profile_type="step", initial_mu=0.50, target_mu=0.18, transition_step=12)
    )
    assert not step_adapter.requires_env_extension
    assert step_adapter.evaluate_mu(11) == pytest.approx(0.50)
    assert step_adapter.evaluate_mu(12) == pytest.approx(0.18)

    ramp_spec = FrictionProfileSpec(
        profile_type="ramp",
        initial_mu=0.50,
        target_mu=0.18,
        ramp_start_step=10,
        ramp_end_step=30,
    )
    ramp_adapter = FrictionProfileAdapter(ramp_spec)
    assert ramp_adapter.requires_env_extension is True
    assert ramp_adapter.describe_native_support()["requires_env_extension"] is True
    assert ramp_adapter.evaluate_mu(0, record=True) == pytest.approx(0.50)
    assert ramp_adapter.evaluate_mu(10, record=True) == pytest.approx(0.50)
    assert ramp_adapter.evaluate_mu(20, record=True) == pytest.approx(0.34)
    assert ramp_adapter.evaluate_mu(30, record=True) == pytest.approx(0.18)
    assert ramp_adapter.evaluate_mu(50, record=True) == pytest.approx(0.18)
    assert len(ramp_adapter.effective_mu_by_step) == 5

    # Reproducibility of provenance digests
    ramp_adapter_2 = FrictionProfileAdapter(ramp_spec)
    for t in (0, 10, 20, 30, 50):
        ramp_adapter_2.evaluate_mu(t, record=True)
    assert ramp_adapter.profile_sha256 == ramp_adapter_2.profile_sha256
    assert ramp_adapter.trajectory_sha256 == ramp_adapter_2.trajectory_sha256


def test_friction_adapter_rejects_invalid_profile_and_timestamps() -> None:
    with pytest.raises(ContractViolationError):
        FrictionProfileSpec(
            profile_type="ramp",
            initial_mu=0.50,
            target_mu=0.18,
            ramp_start_step=20,
            ramp_end_step=20,
        )

    adapter = FrictionProfileAdapter(FrictionProfileSpec(profile_type="constant", initial_mu=0.40))
    with pytest.raises(ContractViolationError):
        evaluate_friction_at_step(adapter.profile, -1)
    with pytest.raises(ContractViolationError):
        evaluate_friction_at_step(adapter.profile, True)  # type: ignore[arg-type]

    adapter.evaluate_mu(5, record=True)
    with pytest.raises(ContractViolationError):
        adapter.evaluate_mu(5, record=True)
    with pytest.raises(ContractViolationError):
        adapter.evaluate_mu(3, record=True)


# ---------------------------------------------------------------------------
# 2. Safety Validation & Action Contract Tests
# ---------------------------------------------------------------------------


def test_safety_validator_action_and_force_checks() -> None:
    validator = ProbeSafetyValidator()
    valid = validator.validate_action(np.array([0.2, -0.2, 0.0, 0.5, 1.0], dtype=np.float32))
    assert valid.shape == (COMPLIANT_PRELIFT_ACTION_DIM,)

    with pytest.raises(ContractViolationError):
        validator.validate_action(np.zeros(4, dtype=np.float32))
    with pytest.raises(ContractViolationError):
        validator.validate_action(np.array([0.0, np.nan, 0.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ContractViolationError):
        validator.validate_action(np.array([2.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ContractViolationError):
        validator.validate_action(np.array([0.0, 0.0, 0.0, 0.0, 5.5], dtype=np.float32))

    safe_ft = np.zeros((4, 2), dtype=np.float32)
    res_fn = validator.check_state_safety(_make_safe_state(normal_force_n=20.5), safe_ft)
    assert not res_fn.safe and "Normal force" in str(res_fn.violation_reason)

    high_ft = np.array([[15.5, 0.0], [2.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    res_ft = validator.check_state_safety(_make_safe_state(normal_force_n=10.0), high_ft)
    assert not res_ft.safe and "Shear force" in str(res_ft.violation_reason)

    res_slip = validator.check_state_safety(_make_safe_state(normal_force_n=10.0, slip_vel_mps=1.5e-4), safe_ft)
    assert not res_slip.safe and res_slip.probe_contaminated


# ---------------------------------------------------------------------------
# 3. P0 & P1 Controller Contract, Temporal Isolation, & Stop-on-Violation
# ---------------------------------------------------------------------------


def test_p0_and_p1_shared_contract_and_determinism() -> None:
    p0 = P0PassiveHoldController(P0PassiveHoldConfig())
    p1_a = P1SafeActiveProbeController(P1SafeActiveProbeConfig())
    p1_b = P1SafeActiveProbeController(P1SafeActiveProbeConfig())

    assert p0.arm_id == "P0"
    assert p1_a.arm_id == "P1"
    assert p1_a.config_sha256 == p1_b.config_sha256
    assert p0.config_sha256 != p1_a.config_sha256

    safe_ft = np.zeros((4, 2), dtype=np.float32)
    obs_list = [_make_safe_state(normal_force_n=9.0)]
    ts_list = [0]
    for t in range(1, 6):
        obs_list.append(_make_safe_state(normal_force_n=9.0))
        ts_list.append(t)
        obs_arr = np.stack(obs_list, axis=0)
        act_p0 = p0.select_action(obs_arr, ts_list, decision_timestamp=5, finger_ft=safe_ft)
        act_p1_a = p1_a.select_action(obs_arr, ts_list, decision_timestamp=5, finger_ft=safe_ft)
        act_p1_b = p1_b.select_action(obs_arr, ts_list, decision_timestamp=5, finger_ft=safe_ft)

        np.testing.assert_allclose(act_p0, np.zeros(5, dtype=np.float32))
        np.testing.assert_allclose(act_p1_a, act_p1_b)

    assert len(p0.action_history) == 5
    assert len(p1_a.action_history) == 5
    assert any(np.any(np.abs(np.asarray(rec.action)) > 0.0) for rec in p1_a.action_history)


def test_controller_stops_on_force_or_slip_and_rejects_future_leakage() -> None:
    safe_ft = np.zeros((4, 2), dtype=np.float32)
    p1_fn = P1SafeActiveProbeController()
    with pytest.raises(ContractViolationError):
        p1_fn.select_action(
            np.stack([_make_safe_state(normal_force_n=21.0)], axis=0),
            [0],
            decision_timestamp=5,
            finger_ft=safe_ft,
        )
    assert p1_fn.stopped is True
    with pytest.raises(ContractViolationError):
        p1_fn.select_action(
            np.stack([_make_safe_state(normal_force_n=8.0)], axis=0),
            [1],
            decision_timestamp=5,
            finger_ft=safe_ft,
        )

    p1_slip = P1SafeActiveProbeController()
    with pytest.raises(ContractViolationError):
        p1_slip.select_action(
            np.stack([_make_safe_state(normal_force_n=8.0, slip_vel_mps=2.0e-4)], axis=0),
            [2],
            decision_timestamp=5,
            finger_ft=safe_ft,
        )
    assert p1_slip.stopped is True
    assert p1_slip.probe_contaminated is True
    assert p1_slip.first_slip_timestamp == 2

    p0_leak = P0PassiveHoldController()
    with pytest.raises(ContractViolationError):
        p0_leak.select_action(
            np.stack([_make_safe_state(), _make_safe_state()], axis=0),
            [0, 6],
            decision_timestamp=5,
            finger_ft=safe_ft,
        )


# ---------------------------------------------------------------------------
# 4. Provenance Integration with P64.1.1 ActiveProbeEventRecord & Log
# ---------------------------------------------------------------------------


def test_provenance_integration_with_controller_metadata() -> None:
    physics = _make_ramp_physics()
    p1 = P1SafeActiveProbeController()
    session = SafeProbeSession(
        episode_id="ep_p642_001",
        scenario_id="sc_ramp_01",
        physical_config=physics,
        arm_id="P1",
        probe_start_timestamp=0,
    )
    session.start_probe()

    safe_ft = np.zeros((4, 2), dtype=np.float32)
    obs_list = []
    ts_list = []
    for t in range(4):
        st = _make_safe_state(normal_force_n=8.0)
        obs_list.append(st)
        ts_list.append(t)
        act = p1.select_action(np.stack(obs_list, axis=0), ts_list, decision_timestamp=3, finger_ft=safe_ft)
        nst = _make_safe_state(normal_force_n=8.2)
        session.record_probe_step(st, act, nst, step_timestamp=t)

    decision = session.commit_decision(
        decision_timestamp=3,
        challenge_start_timestamp=4,
        prediction_probability=0.82,
        predicted_friction=0.22,
        predicted_mass_kg=0.55,
        uncertainty=0.09,
        threshold_used=0.50,
        model_hash="model_sha_test",
        config_hash=p1.config_sha256,
    )
    outcome = HeldOutChallengeRecorder.record_outcome(
        decision_record=decision,
        challenge_outcome=1,
        first_observable_slip_timestamp=7,
    )
    event = build_controller_event_record(
        decision_record=decision,
        challenge_outcome_record=outcome,
        controller=p1,
        canonical_episode_id="canon_p642_001",
        generator_cluster_id="cluster_ramp_a",
        seed=42,
        simulator_version="compliant_prelift_v1",
        split="val",
    )

    assert event.controller_arm == "P1"
    assert event.controller_version == p1.controller_version
    assert event.controller_config_sha256 == p1.config_sha256
    assert event.verify_integrity(decision)

    log = ActiveProbeEventLog()
    log.append(event, decision_record=decision)
    assert len(log.events) == 1

    # Tampering with controller_arm must fail verification
    p0 = P0PassiveHoldController()
    with pytest.raises(ContractViolationError):
        build_controller_event_record(
            decision_record=decision,
            challenge_outcome_record=outcome,
            controller=p0,
            canonical_episode_id="canon_p642_001",
            generator_cluster_id="cluster_ramp_a",
            seed=42,
            simulator_version="compliant_prelift_v1",
            split="val",
        )
