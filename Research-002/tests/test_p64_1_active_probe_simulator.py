"""Pure unit and synthetic tests for P64.1 active probe simulator foundation (no rollouts)."""

from __future__ import annotations

import dataclasses
import numpy as np
import pytest

from world_model_vnext.active_probe_simulator import (
    ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
    ActiveProbeEventLog,
    ActiveProbeEventRecord,
    COMPLIANT_PRELIFT_ACTION_DIM,
    COMPLIANT_PRELIFT_STATE_DIM,
    FrictionProfileSpec,
    FrozenDecisionRecord,
    HeldOutChallengeRecorder,
    MAX_PROBE_NORMAL_FORCE_N,
    MAX_PROBE_SHEAR_FORCE_N,
    OBSERVABLE_SLIP_THRESHOLD_MPS,
    PhysicalConditionConfig,
    ProbePhase,
    REGISTERED_HYPOTHESIS_THRESHOLDS,
    SafeProbeSession,
    compute_active_probe_provenance_hash,
    compute_first_observable_slip_timestamp,
    is_forecast_strictly_pre_slip,
)
from world_model_vnext.contracts import ContractViolationError
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED


def _safe_state(slip_val: float = 0.0, fn_val: float = 10.0) -> np.ndarray:
    s = np.zeros((COMPLIANT_PRELIFT_STATE_DIM,), dtype=np.float64)
    s[12:16] = fn_val
    s[16:20] = slip_val
    return s


def _safe_action() -> np.ndarray:
    return np.zeros((COMPLIANT_PRELIFT_ACTION_DIM,), dtype=np.float32)


def test_valid_probe_configurations_constant_step_and_ramp() -> None:
    c_const = PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.350)
    assert c_const.friction_profile.env_native_supported is True
    assert len(c_const.physics_config_sha256) == 64

    c_step = PhysicalConditionConfig(
        FrictionProfileSpec("step", 0.60, target_mu=0.24, transition_step=15), 0.550
    )
    assert c_step.friction_profile.env_native_supported is True

    c_ramp = PhysicalConditionConfig(
        FrictionProfileSpec("ramp", 0.60, target_mu=0.18, ramp_start_step=5, ramp_end_step=20), 0.700
    )
    assert c_ramp.friction_profile.env_native_supported is False


def test_invalid_friction_and_mass_configurations_rejected() -> None:
    with pytest.raises(ContractViolationError):
        FrictionProfileSpec("constant", 0.60, target_mu=0.24)
    with pytest.raises(ContractViolationError):
        FrictionProfileSpec("step", 0.60, target_mu=0.24)  # missing transition_step
    with pytest.raises(ContractViolationError):
        FrictionProfileSpec("ramp", 0.60, target_mu=0.24, ramp_start_step=10, ramp_end_step=5)
    with pytest.raises(ContractViolationError):
        PhysicalConditionConfig(FrictionProfileSpec("constant", 0.99), 0.350)  # unverified mu
    with pytest.raises(ContractViolationError):
        PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.420)  # unverified mass
    with pytest.raises(ContractViolationError):
        PhysicalConditionConfig(FrictionProfileSpec("constant", -0.1), 0.350, enforce_verified_ranges=False)


def test_force_limits_and_invalid_phase_transitions() -> None:
    cfg = PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.350)
    sess = SafeProbeSession("ep_1", "scen_1", cfg, arm_id="P1")

    # Invalid phase: record before start_probe
    with pytest.raises(ContractViolationError):
        sess.record_probe_step(_safe_state(), _safe_action(), _safe_state())

    sess.start_probe()
    # Invalid phase: commit before any step
    with pytest.raises(ContractViolationError):
        sess.commit_decision(0, 5, 0.2, 0.55, 0.35, 0.05, 0.5, "mhash", "chash")

    # Normal force > 20 N rejected
    with pytest.raises(ContractViolationError, match="normal force"):
        sess.record_probe_step(
            _safe_state(), _safe_action(), _safe_state(fn_val=MAX_PROBE_NORMAL_FORCE_N + 0.1)
        )

    # Shear force > 15 N rejected
    with pytest.raises(ContractViolationError, match="shear force"):
        sess.record_probe_step(
            _safe_state(),
            _safe_action(),
            _safe_state(),
            finger_shear_forces_n=(MAX_PROBE_SHEAR_FORCE_N + 0.1, 0.0, 0.0, 0.0),
        )


def test_first_observable_slip_and_pre_slip_forecast_invariant() -> None:
    traj = np.zeros((5, COMPLIANT_PRELIFT_STATE_DIM), dtype=np.float64)
    assert compute_first_observable_slip_timestamp(traj) is None

    traj[3, 18] = -OBSERVABLE_SLIP_THRESHOLD_MPS  # exact threshold at t=3
    assert compute_first_observable_slip_timestamp(traj) == 3
    assert is_forecast_strictly_pre_slip(2, 3) is True
    assert is_forecast_strictly_pre_slip(3, 3) is False
    assert is_forecast_strictly_pre_slip(4, 3) is False


def test_contamination_and_rejection_of_post_slip_decision() -> None:
    cfg = PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.350)
    sess = SafeProbeSession("ep_contam", "scen_1", cfg, arm_id="P1", probe_start_timestamp=0)
    sess.start_probe()
    sess.record_probe_step(_safe_state(0.0), _safe_action(), _safe_state(0.0))
    sess.record_probe_step(_safe_state(0.0), _safe_action(), _safe_state(OBSERVABLE_SLIP_THRESHOLD_MPS))
    assert sess.probe_contaminated is True
    assert sess.probe_slip_timestamp == 1

    # Decision at t_dec=1 (>= t_slip=1) must be rejected
    with pytest.raises(ContractViolationError, match="detection, not pre-slip forecasting"):
        sess.commit_decision(1, 5, 0.8, 0.24, 0.35, 0.05, 0.5, "mhash", "chash")


def test_decision_immutability_timestamp_ordering_and_challenge_isolation() -> None:
    cfg = PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.350)
    sess = SafeProbeSession("ep_ok", "scen_1", cfg, arm_id="P1", probe_start_timestamp=0)
    sess.start_probe()
    sess.record_probe_step(_safe_state(0.0), _safe_action(), _safe_state(0.0))
    sess.record_probe_step(_safe_state(0.0), _safe_action(), _safe_state(0.0))
    sess.record_probe_step(_safe_state(0.0), _safe_action(), _safe_state(0.0))

    # Invalid timestamp ordering: decision >= challenge_start
    with pytest.raises(ContractViolationError, match="Decision boundary"):
        sess.commit_decision(2, 2, 0.3, 0.58, 0.35, 0.04, 0.5, "mhash", "chash")

    frozen = sess.commit_decision(2, 3, 0.3, 0.58, 0.35, 0.04, 0.5, "mhash", "chash")
    assert sess.phase == ProbePhase.DECISION_COMMITTED
    assert isinstance(frozen, FrozenDecisionRecord)
    assert frozen.verify_integrity() is True
    assert not hasattr(frozen, "challenge_outcome")

    # Frozen dataclass & numpy buffer immutability
    with pytest.raises(dataclasses.FrozenInstanceError):
        frozen.prediction_probability = 0.99  # type: ignore[misc]
    with pytest.raises(ValueError):
        frozen.observation_history[0, 0] = 999.0

    # Challenge recorder accepts intact frozen record and rejects post-slip decision
    outcome = HeldOutChallengeRecorder.record_outcome(frozen, challenge_outcome=1, first_observable_slip_timestamp=6)
    assert outcome.decision_record_sha256 == frozen.record_sha256
    assert outcome.forecast_preceded_slip is True

    with pytest.raises(ContractViolationError, match="detection"):
        HeldOutChallengeRecorder.record_outcome(frozen, challenge_outcome=1, first_observable_slip_timestamp=2)


def _make_valid_event(**overrides: object) -> ActiveProbeEventRecord:
    base: dict[str, object] = {
        "schema_version": ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
        "episode_id": "ep_1",
        "canonical_episode_id": "canon_1",
        "scenario_id": "scen_1",
        "generator_cluster_id": "gen_1",
        "seed": 100,
        "simulator_version": "sim_v1",
        "physics_config_sha256": "a" * 64,
        "probe_start_timestamp": 0,
        "decision_timestamp": 2,
        "challenge_start_timestamp": 3,
        "first_observable_slip_timestamp": 6,
        "probe_contaminated": False,
        "challenge_outcome": 1,
        "split": "train",
        "decision_record_sha256": "d" * 64,
    }
    base.update(overrides)
    prov_hash = compute_active_probe_provenance_hash(**base)  # type: ignore[arg-type]
    return ActiveProbeEventRecord(provenance_hash=prov_hash, **base)  # type: ignore[arg-type]


def test_append_only_event_log_provenance_and_contamination_rate() -> None:
    log = ActiveProbeEventLog()
    e1 = _make_valid_event()
    e2 = _make_valid_event(
        episode_id="ep_2",
        canonical_episode_id="canon_2",
        scenario_id="scen_2",
        generator_cluster_id="gen_2",
        seed=101,
        physics_config_sha256="b" * 64,
        first_observable_slip_timestamp=None,
        probe_contaminated=True,
        challenge_outcome=0,
        split="val",
        decision_record_sha256="e" * 64,
    )
    log.append(e1)
    log.append(e2)
    assert len(log.events) == 2
    assert log.contamination_rate() == pytest.approx(0.5)

    # Duplicate episode_id, canonical_episode_id, and reused provenance_hash rejected
    with pytest.raises(ContractViolationError, match="Duplicate episode_id"):
        log.append(_make_valid_event(canonical_episode_id="canon_x"))
    with pytest.raises(ContractViolationError, match="Duplicate canonical_episode_id"):
        log.append(_make_valid_event(episode_id="ep_x"))
    with pytest.raises(ContractViolationError, match="Provenance hash mismatch"):
        ActiveProbeEventRecord(
            schema_version=ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
            episode_id="ep_x",
            canonical_episode_id="canon_x",
            scenario_id="scen_1",
            generator_cluster_id="gen_1",
            seed=100,
            simulator_version="sim_v1",
            physics_config_sha256="a" * 64,
            probe_start_timestamp=0,
            decision_timestamp=2,
            challenge_start_timestamp=3,
            first_observable_slip_timestamp=6,
            probe_contaminated=False,
            challenge_outcome=1,
            split="train",
            provenance_hash=e1.provenance_hash,
            decision_record_sha256="d" * 64,
        )

    # Missing provenance / invalid split rejected
    with pytest.raises(ContractViolationError):
        _make_valid_event(split="final_holdout")
    with pytest.raises(ContractViolationError):
        _make_valid_event(generator_cluster_id="  ")


def test_governance_and_registered_hypotheses_preserved() -> None:
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert REGISTERED_HYPOTHESIS_THRESHOLDS["H1_auroc_gain_min"] == 0.10
    assert REGISTERED_HYPOTHESIS_THRESHOLDS["H3_friction_r2_min"] == 0.60
    assert REGISTERED_HYPOTHESIS_THRESHOLDS["H4_mass_r2_min"] == 0.60
    assert REGISTERED_HYPOTHESIS_THRESHOLDS["H7_probe_contamination_max"] == 0.10
    assert REGISTERED_HYPOTHESIS_THRESHOLDS["bootstrap_replicates"] == 10_000
