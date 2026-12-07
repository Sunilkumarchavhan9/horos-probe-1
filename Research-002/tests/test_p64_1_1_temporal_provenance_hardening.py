"""P64.1.1 regression tests for temporal boundary, provenance hashing, and challenge consistency."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.active_probe_simulator import (
    ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
    ActiveProbeEventLog,
    ActiveProbeEventRecord,
    COMPLIANT_PRELIFT_ACTION_DIM,
    COMPLIANT_PRELIFT_STATE_DIM,
    ChallengeOutcomeRecord,
    FrictionProfileSpec,
    FrozenDecisionRecord,
    HeldOutChallengeRecorder,
    OBSERVABLE_SLIP_THRESHOLD_MPS,
    PhysicalConditionConfig,
    SafeProbeSession,
    compute_active_probe_provenance_hash,
)
from world_model_vnext.contracts import COMPROMISED_HOLDOUT_ID, ContractViolationError


def _s(slip: float = 0.0) -> np.ndarray:
    arr = np.zeros((COMPLIANT_PRELIFT_STATE_DIM,), dtype=np.float64)
    arr[12:16] = 10.0
    arr[16:20] = slip
    return arr


def _a() -> np.ndarray:
    return np.zeros((COMPLIANT_PRELIFT_ACTION_DIM,), dtype=np.float32)


def _session(ep_id: str = "ep_h") -> SafeProbeSession:
    cfg = PhysicalConditionConfig(FrictionProfileSpec("constant", 0.60), 0.350)
    s = SafeProbeSession(ep_id, "scen_h", cfg, arm_id="P1", probe_start_timestamp=0)
    s.start_probe()
    return s


def test_temporal_decision_earlier_and_beyond_history_rejected() -> None:
    """Rejects decision_timestamp earlier than recorded obs (future leak) or beyond history."""
    s = _session()
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=0)
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=1)
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=2)

    # Decision earlier than included observation at t=2 -> future probe leak
    with pytest.raises(ContractViolationError, match="Future observation/action leakage"):
        s.commit_decision(1, 3, 0.2, 0.55, 0.35, 0.03, 0.5, "m", "c")

    # Decision later than all available observations
    with pytest.raises(ContractViolationError, match="beyond available observation history"):
        s.commit_decision(4, 5, 0.2, 0.55, 0.35, 0.03, 0.5, "m", "c")

    # Valid decision at final available observation t=2
    frozen = s.commit_decision(2, 3, 0.2, 0.55, 0.35, 0.03, 0.5, "m", "c")
    assert frozen.observation_timestamps == (0, 1, 2)
    assert frozen.action_timestamps == (0, 1, 2)
    assert max(frozen.observation_timestamps) <= frozen.decision_timestamp


def test_duplicate_and_out_of_order_step_timestamps_rejected() -> None:
    s = _session()
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=0)
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=2)

    with pytest.raises(ContractViolationError, match="Duplicate probe step_timestamp"):
        s.record_probe_step(_s(), _a(), _s(), step_timestamp=2)
    with pytest.raises(ContractViolationError, match="Out-of-order"):
        s.record_probe_step(_s(), _a(), _s(), step_timestamp=1)


def test_frozen_decision_record_rejects_post_decision_obs_and_actions() -> None:
    """Direct FrozenDecisionRecord construction rejects post-decision obs/action timestamps."""
    with pytest.raises(ContractViolationError, match="Future data leakage"):
        FrozenDecisionRecord(
            episode_id="ep",
            scenario_id="sc",
            physics_config_sha256="a" * 64,
            arm_id="P1",
            probe_start_timestamp=0,
            decision_timestamp=1,
            challenge_start_timestamp=3,
            observation_timestamps=(0, 1, 2),
            action_timestamps=(0, 1, 2),
            observation_history=np.zeros((3, COMPLIANT_PRELIFT_STATE_DIM), dtype=np.float32),
            action_history=np.zeros((3, COMPLIANT_PRELIFT_ACTION_DIM), dtype=np.float32),
            prediction_probability=0.5,
            predicted_friction=0.4,
            predicted_mass_kg=0.35,
            uncertainty=0.05,
            threshold_used=0.5,
            predicted_failure_label=1,
            probe_contaminated=False,
            model_hash="m",
            config_hash="c",
        )


def test_provenance_hash_verification_and_tamper_detection() -> None:
    s = _session("ep_prov")
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=0)
    frozen = s.commit_decision(0, 2, 0.4, 0.5, 0.35, 0.04, 0.5, "m", "c")

    fields = dict(
        schema_version=ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
        episode_id="ep_prov",
        canonical_episode_id="canon_prov",
        scenario_id="scen_h",
        generator_cluster_id="gen_1",
        seed=10,
        simulator_version="sim_v1",
        physics_config_sha256=s.physical_config.physics_config_sha256,
        probe_start_timestamp=0,
        decision_timestamp=0,
        challenge_start_timestamp=2,
        first_observable_slip_timestamp=5,
        probe_contaminated=False,
        challenge_outcome=1,
        split="train",
        decision_record_sha256=frozen.record_sha256,
    )
    valid_hash = compute_active_probe_provenance_hash(**fields)  # type: ignore[arg-type]

    # Incorrect provenance digest rejected at construction
    with pytest.raises(ContractViolationError, match="Provenance hash mismatch"):
        ActiveProbeEventRecord(provenance_hash="0" * 64, **fields)  # type: ignore[arg-type]

    ev = ActiveProbeEventRecord(provenance_hash=valid_hash, **fields)  # type: ignore[arg-type]
    assert ev.verify_integrity(frozen) is True

    # Mutated event field after construction detected
    object.__setattr__(ev, "seed", 999)
    assert ev.verify_integrity() is False
    log = ActiveProbeEventLog()
    with pytest.raises(ContractViolationError, match="integrity"):
        log.append(ev, decision_record=frozen)

    # Mismatched episode_id or wrong decision_record_sha256 rejected on append
    ev_clean = ActiveProbeEventRecord(provenance_hash=valid_hash, **fields)  # type: ignore[arg-type]
    other_s = _session("ep_other")
    other_s.record_probe_step(_s(), _a(), _s(), step_timestamp=0)
    other_frozen = other_s.commit_decision(0, 2, 0.4, 0.5, 0.35, 0.04, 0.5, "m", "c")
    with pytest.raises(ContractViolationError, match="integrity"):
        log.append(ev_clean, decision_record=other_frozen)


def test_challenge_outcome_consistency_enforced() -> None:
    s = _session("ep_chal")
    s.record_probe_step(_s(), _a(), _s(), step_timestamp=0)
    frozen = s.commit_decision(0, 3, 0.4, 0.5, 0.35, 0.04, 0.5, "m", "c")

    # Positive outcome without slip timestamp rejected
    with pytest.raises(ContractViolationError, match="requires a valid first_observable_slip_timestamp"):
        HeldOutChallengeRecorder.record_outcome(frozen, challenge_outcome=1, first_observable_slip_timestamp=None)

    # No-slip outcome with slip timestamp rejected
    with pytest.raises(ContractViolationError, match="No-slip challenge_outcome=0"):
        HeldOutChallengeRecorder.record_outcome(frozen, challenge_outcome=0, first_observable_slip_timestamp=5)

    # Slip timestamp before challenge_start rejected
    with pytest.raises(ContractViolationError, match="cannot precede challenge_start_timestamp"):
        HeldOutChallengeRecorder.record_outcome(frozen, challenge_outcome=1, first_observable_slip_timestamp=2)

    # ChallengeOutcomeRecord cannot claim forecast_preceded_slip=False
    with pytest.raises(ContractViolationError, match="forecast_preceded_slip=False"):
        ChallengeOutcomeRecord("ep_chal", frozen.record_sha256, 3, 1, 5, False)


def test_quarantined_holdout_identifier_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "world_model_vnext.active_probe_simulator.is_compromised_holdout_sample_id",
        lambda sid: str(sid) == "quarantined_syn_ep_0",
    )
    with pytest.raises(ContractViolationError, match="Quarantined holdout"):
        fields = dict(
            schema_version=ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
            episode_id="quarantined_syn_ep_0",
            canonical_episode_id="canon_h",
            scenario_id="scen_h",
            generator_cluster_id="gen_1",
            seed=10,
            simulator_version="sim_v1",
            physics_config_sha256="a" * 64,
            probe_start_timestamp=0,
            decision_timestamp=0,
            challenge_start_timestamp=2,
            first_observable_slip_timestamp=None,
            probe_contaminated=False,
            challenge_outcome=0,
            split="train",
            decision_record_sha256="d" * 64,
        )
        ActiveProbeEventRecord(
            provenance_hash=compute_active_probe_provenance_hash(**fields),  # type: ignore[arg-type]
            **fields,  # type: ignore[arg-type]
        )
