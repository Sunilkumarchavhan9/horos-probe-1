"""HOROS PROBE-1 — P64.1 Active Probe Simulator Foundation & Provenance Contracts.

Implements the two-phase active physical probing software foundation for
CompliantPreLiftContactEnv (23D state, 5D action, 100 Hz):
    SAFE PROBE -> DECISION TIMESTAMP -> HELD-OUT CHALLENGE

This module provides configuration, validation, slip-detection, decision-boundary
freezing, challenge-outcome separation, and append-only provenance event logging.
It does NOT execute simulator rollouts, generate datasets, or authorize training.
"""

from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import (
    ContractViolationError,
    is_compromised_holdout_sample_id,
)

# Registered P64.0.1 / CompliantPreLiftContactEnv constants (do not silently alter)
COMPLIANT_PRELIFT_STATE_DIM: int = 23
COMPLIANT_PRELIFT_ACTION_DIM: int = 5
COMPLIANT_PRELIFT_DT_S: float = 0.01

SLIP_STATE_SLICE: slice = slice(16, 20)
NORMAL_FORCE_STATE_SLICE: slice = slice(12, 16)
OBSERVABLE_SLIP_THRESHOLD_MPS: float = 1.0e-4

MAX_PROBE_NORMAL_FORCE_N: float = 20.0
MAX_PROBE_SHEAR_FORCE_N: float = 15.0
MAX_PROBE_CONTAMINATION_RATE: float = 0.10

# Verified parameter values directly observed in CompliantPreLiftContactEnv
VERIFIED_COMPLIANT_PRELIFT_FRICTION_VALUES: Tuple[float, ...] = (
    0.12,
    0.18,
    0.22,
    0.24,
    0.40,
    0.50,
    0.60,
)
VERIFIED_COMPLIANT_PRELIFT_MASS_KG_VALUES: Tuple[float, ...] = (
    0.350,
    0.475,
    0.550,
    0.600,
    0.700,
)

ACTIVE_PROBE_DATASET_SCHEMA_VERSION: str = "horos_active_probe_dataset_v1.0"
VALID_EXPERIMENT_SPLITS: Tuple[str, ...] = ("train", "val", "calib", "test")
VALID_PROBE_ARMS: Tuple[str, ...] = ("P0", "P1")

# Registered P64.0.1 hypotheses (preserved read-only reference)
REGISTERED_HYPOTHESIS_THRESHOLDS: Dict[str, Any] = {
    "H1_auroc_gain_min": 0.10,
    "H1_p0_passive_auroc_max": 0.60,
    "H3_friction_r2_min": 0.60,
    "H4_mass_r2_min": 0.60,
    "H5_ece_max": 0.10,
    "H7_probe_contamination_max": MAX_PROBE_CONTAMINATION_RATE,
    "H8_false_alarm_rate_max": 0.50,
    "bootstrap_replicates": 10_000,
    "bootstrap_lcb95_percentile": 5.0,
}


class ProbePhase(str, enum.Enum):
    """Strict state machine for two-phase active-probe episodes."""

    INITIALIZED = "INITIALIZED"
    PROBING = "PROBING"
    DECISION_COMMITTED = "DECISION_COMMITTED"
    CHALLENGE_RECORDED = "CHALLENGE_RECORDED"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractViolationError(f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_int(value: Any, field_name: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractViolationError(f"{field_name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if minimum is not None and ival < minimum:
        raise ContractViolationError(f"{field_name} must be >= {minimum}, got {ival}")
    return ival


def _require_finite_float(value: Any, field_name: str, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ContractViolationError(f"{field_name} must be numeric, got {type(value).__name__}")
    fval = float(value)
    if not np.isfinite(fval):
        raise ContractViolationError(f"{field_name} must be finite, got {fval}")
    if minimum is not None and fval < minimum:
        raise ContractViolationError(f"{field_name} must be >= {minimum}, got {fval}")
    return fval


def compute_first_observable_slip_timestamp(
    next_states: Any,
    threshold_mps: float = OBSERVABLE_SLIP_THRESHOLD_MPS,
) -> Optional[int]:
    """Returns the smallest index t where max(abs(next_states[t, 16:20])) >= 1e-4 m/s, else None."""
    arr = np.asarray(next_states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != COMPLIANT_PRELIFT_STATE_DIM:
        raise ContractViolationError(
            f"next_states must have shape (T, {COMPLIANT_PRELIFT_STATE_DIM}) with T >= 1, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ContractViolationError("next_states contains non-finite values")
    thresh = _require_finite_float(threshold_mps, "threshold_mps", minimum=0.0)
    if thresh <= 0.0:
        raise ContractViolationError(f"threshold_mps must be > 0, got {thresh}")

    slip_mags = np.max(np.abs(arr[:, SLIP_STATE_SLICE]), axis=-1)
    exceeded = np.flatnonzero(slip_mags >= thresh)
    if len(exceeded) == 0:
        return None
    return int(exceeded[0])


def is_forecast_strictly_pre_slip(
    decision_timestamp: int,
    first_observable_slip_timestamp: Optional[int],
) -> bool:
    """Returns True iff decision_timestamp strictly precedes first_observable_slip_timestamp."""
    t_dec = _require_int(decision_timestamp, "decision_timestamp", minimum=0)
    if first_observable_slip_timestamp is None:
        return True
    t_slip = _require_int(first_observable_slip_timestamp, "first_observable_slip_timestamp", minimum=0)
    return t_dec < t_slip


@dataclass(frozen=True)
class FrictionProfileSpec:
    """Validated friction profile specification for CompliantPreLiftContactEnv."""

    profile_type: str  # "constant" | "step" | "ramp"
    initial_mu: float
    target_mu: Optional[float] = None
    transition_step: Optional[int] = None
    ramp_start_step: Optional[int] = None
    ramp_end_step: Optional[int] = None

    def __post_init__(self) -> None:
        ptype = _require_non_empty_str(self.profile_type, "profile_type").lower()
        if ptype not in ("constant", "step", "ramp"):
            raise ContractViolationError(
                f"profile_type must be 'constant', 'step', or 'ramp', got {self.profile_type!r}"
            )
        object.__setattr__(self, "profile_type", ptype)

        init_mu = _require_finite_float(self.initial_mu, "initial_mu")
        if init_mu <= 0.0 or init_mu > 2.0:
            raise ContractViolationError(f"initial_mu must be in (0, 2.0], got {init_mu}")
        object.__setattr__(self, "initial_mu", init_mu)

        if ptype == "constant":
            if any(
                v is not None
                for v in (self.target_mu, self.transition_step, self.ramp_start_step, self.ramp_end_step)
            ):
                raise ContractViolationError(
                    "Constant friction profile must not specify target_mu, transition_step, or ramp steps"
                )
        elif ptype == "step":
            if self.target_mu is None or self.transition_step is None:
                raise ContractViolationError("Step friction profile requires target_mu and transition_step")
            if self.ramp_start_step is not None or self.ramp_end_step is not None:
                raise ContractViolationError("Step friction profile must not specify ramp_start_step/ramp_end_step")
            t_mu = _require_finite_float(self.target_mu, "target_mu")
            if t_mu <= 0.0 or t_mu > 2.0:
                raise ContractViolationError(f"target_mu must be in (0, 2.0], got {t_mu}")
            t_step = _require_int(self.transition_step, "transition_step", minimum=1)
            object.__setattr__(self, "target_mu", t_mu)
            object.__setattr__(self, "transition_step", t_step)
        else:  # ramp
            if self.target_mu is None or self.ramp_start_step is None or self.ramp_end_step is None:
                raise ContractViolationError(
                    "Ramp friction profile requires target_mu, ramp_start_step, and ramp_end_step"
                )
            if self.transition_step is not None:
                raise ContractViolationError("Ramp friction profile must not specify transition_step")
            t_mu = _require_finite_float(self.target_mu, "target_mu")
            if t_mu <= 0.0 or t_mu > 2.0:
                raise ContractViolationError(f"target_mu must be in (0, 2.0], got {t_mu}")
            r_start = _require_int(self.ramp_start_step, "ramp_start_step", minimum=0)
            r_end = _require_int(self.ramp_end_step, "ramp_end_step", minimum=1)
            if r_end <= r_start:
                raise ContractViolationError(
                    f"ramp_end_step ({r_end}) must be > ramp_start_step ({r_start})"
                )
            object.__setattr__(self, "target_mu", t_mu)
            object.__setattr__(self, "ramp_start_step", r_start)
            object.__setattr__(self, "ramp_end_step", r_end)

    @property
    def env_native_supported(self) -> bool:
        """CompliantPreLiftContactEnv natively implements constant & step; ramp requires extension."""
        return self.profile_type in ("constant", "step")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_type": self.profile_type,
            "initial_mu": self.initial_mu,
            "target_mu": self.target_mu,
            "transition_step": self.transition_step,
            "ramp_start_step": self.ramp_start_step,
            "ramp_end_step": self.ramp_end_step,
            "env_native_supported": self.env_native_supported,
        }


@dataclass(frozen=True)
class PhysicalConditionConfig:
    """Validated independent (friction_profile, object_mass_kg) physical configuration."""

    friction_profile: FrictionProfileSpec
    object_mass_kg: float
    dt_s: float = COMPLIANT_PRELIFT_DT_S
    enforce_verified_ranges: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.friction_profile, FrictionProfileSpec):
            raise ContractViolationError("friction_profile must be a FrictionProfileSpec")
        mass = _require_finite_float(self.object_mass_kg, "object_mass_kg")
        if mass <= 0.0 or mass > 10.0:
            raise ContractViolationError(f"object_mass_kg must be in (0, 10.0], got {mass}")
        dt = _require_finite_float(self.dt_s, "dt_s")
        if dt <= 0.0:
            raise ContractViolationError(f"dt_s must be > 0, got {dt}")

        if self.enforce_verified_ranges:
            if not any(abs(self.friction_profile.initial_mu - v) < 1e-9 for v in VERIFIED_COMPLIANT_PRELIFT_FRICTION_VALUES):
                raise ContractViolationError(
                    f"initial_mu {self.friction_profile.initial_mu} not in verified simulator values "
                    f"{VERIFIED_COMPLIANT_PRELIFT_FRICTION_VALUES}"
                )
            if self.friction_profile.target_mu is not None and not any(
                abs(self.friction_profile.target_mu - v) < 1e-9 for v in VERIFIED_COMPLIANT_PRELIFT_FRICTION_VALUES
            ):
                raise ContractViolationError(
                    f"target_mu {self.friction_profile.target_mu} not in verified simulator values "
                    f"{VERIFIED_COMPLIANT_PRELIFT_FRICTION_VALUES}"
                )
            if not any(abs(mass - v) < 1e-9 for v in VERIFIED_COMPLIANT_PRELIFT_MASS_KG_VALUES):
                raise ContractViolationError(
                    f"object_mass_kg {mass} not in verified simulator values "
                    f"{VERIFIED_COMPLIANT_PRELIFT_MASS_KG_VALUES}"
                )
        object.__setattr__(self, "object_mass_kg", mass)
        object.__setattr__(self, "dt_s", dt)

    @property
    def physics_config_sha256(self) -> str:
        payload = json.dumps(
            {
                "friction_profile": self.friction_profile.to_dict(),
                "object_mass_kg": self.object_mass_kg,
                "dt_s": self.dt_s,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class FrozenDecisionRecord:
    """Immutable prediction record committed at decision_timestamp prior to challenge phase."""

    episode_id: str
    scenario_id: str
    physics_config_sha256: str
    arm_id: str
    probe_start_timestamp: int
    decision_timestamp: int
    challenge_start_timestamp: int
    observation_timestamps: Tuple[int, ...]
    action_timestamps: Tuple[int, ...]
    observation_history: np.ndarray
    action_history: np.ndarray
    prediction_probability: float
    predicted_friction: float
    predicted_mass_kg: float
    uncertainty: float
    threshold_used: float
    predicted_failure_label: int
    probe_contaminated: bool
    model_hash: str
    config_hash: str
    record_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.episode_id, "episode_id")
        _require_non_empty_str(self.scenario_id, "scenario_id")
        _require_non_empty_str(self.physics_config_sha256, "physics_config_sha256")
        _require_non_empty_str(self.arm_id, "arm_id")
        _require_non_empty_str(self.model_hash, "model_hash")
        _require_non_empty_str(self.config_hash, "config_hash")

        t_start = _require_int(self.probe_start_timestamp, "probe_start_timestamp", minimum=0)
        t_dec = _require_int(self.decision_timestamp, "decision_timestamp", minimum=0)
        t_chal = _require_int(self.challenge_start_timestamp, "challenge_start_timestamp", minimum=1)
        if not (t_start <= t_dec < t_chal):
            raise ContractViolationError(
                f"Decision boundary invariant violated: require probe_start ({t_start}) <= "
                f"decision ({t_dec}) < challenge_start ({t_chal})"
            )

        prob = _require_finite_float(self.prediction_probability, "prediction_probability", minimum=0.0)
        if prob > 1.0:
            raise ContractViolationError(f"prediction_probability must be in [0, 1], got {prob}")
        _require_finite_float(self.predicted_friction, "predicted_friction", minimum=0.0)
        _require_finite_float(self.predicted_mass_kg, "predicted_mass_kg", minimum=0.0)
        _require_finite_float(self.uncertainty, "uncertainty", minimum=0.0)
        thresh = _require_finite_float(self.threshold_used, "threshold_used", minimum=0.0)
        if thresh > 1.0:
            raise ContractViolationError(f"threshold_used must be in [0, 1], got {thresh}")
        if self.predicted_failure_label not in (0, 1):
            raise ContractViolationError(
                f"predicted_failure_label must be 0 or 1, got {self.predicted_failure_label}"
            )

        obs_copy = np.array(self.observation_history, dtype=np.float32, copy=True)
        act_copy = np.array(self.action_history, dtype=np.float32, copy=True)
        if obs_copy.ndim != 2 or obs_copy.shape[1] != COMPLIANT_PRELIFT_STATE_DIM:
            raise ContractViolationError(
                f"observation_history must have shape (L, {COMPLIANT_PRELIFT_STATE_DIM}), got {obs_copy.shape}"
            )
        if act_copy.ndim != 2 or act_copy.shape[1] != COMPLIANT_PRELIFT_ACTION_DIM:
            raise ContractViolationError(
                f"action_history must have shape (L, {COMPLIANT_PRELIFT_ACTION_DIM}), got {act_copy.shape}"
            )
        if obs_copy.shape[0] != act_copy.shape[0] or obs_copy.shape[0] < 1:
            raise ContractViolationError("observation_history and action_history must share non-zero length")
        obs_copy.setflags(write=False)
        act_copy.setflags(write=False)
        object.__setattr__(self, "observation_history", obs_copy)
        object.__setattr__(self, "action_history", act_copy)

        obs_ts = tuple(_require_int(ts, "observation_timestamp", minimum=t_start) for ts in self.observation_timestamps)
        act_ts = tuple(_require_int(ts, "action_timestamp", minimum=t_start) for ts in self.action_timestamps)
        if len(obs_ts) != obs_copy.shape[0] or len(act_ts) != act_copy.shape[0]:
            raise ContractViolationError(
                "observation_timestamps and action_timestamps must match observation_history/action_history lengths"
            )
        for seq_name, ts_seq in (("observation_timestamps", obs_ts), ("action_timestamps", act_ts)):
            for idx in range(1, len(ts_seq)):
                if ts_seq[idx] <= ts_seq[idx - 1]:
                    raise ContractViolationError(
                        f"{seq_name} must be strictly increasing without duplicates, got {ts_seq}"
                    )
            if ts_seq[-1] > t_dec:
                raise ContractViolationError(
                    f"Future data leakage: max({seq_name})={ts_seq[-1]} > decision_timestamp={t_dec}"
                )
        if obs_ts[-1] != t_dec or act_ts[-1] != t_dec:
            raise ContractViolationError(
                f"decision_timestamp ({t_dec}) must equal final available observation/action timestamp "
                f"(obs_last={obs_ts[-1]}, act_last={act_ts[-1]})"
            )
        object.__setattr__(self, "observation_timestamps", obs_ts)
        object.__setattr__(self, "action_timestamps", act_ts)

        digest = self._compute_digest()
        object.__setattr__(self, "record_sha256", digest)

    def _compute_digest(self) -> str:
        payload = {
            "episode_id": self.episode_id,
            "scenario_id": self.scenario_id,
            "physics_config_sha256": self.physics_config_sha256,
            "arm_id": self.arm_id,
            "probe_start_timestamp": self.probe_start_timestamp,
            "decision_timestamp": self.decision_timestamp,
            "challenge_start_timestamp": self.challenge_start_timestamp,
            "observation_timestamps": list(self.observation_timestamps),
            "action_timestamps": list(self.action_timestamps),
            "observation_history_sha256": hashlib.sha256(self.observation_history.tobytes()).hexdigest(),
            "action_history_sha256": hashlib.sha256(self.action_history.tobytes()).hexdigest(),
            "prediction_probability": self.prediction_probability,
            "predicted_friction": self.predicted_friction,
            "predicted_mass_kg": self.predicted_mass_kg,
            "uncertainty": self.uncertainty,
            "threshold_used": self.threshold_used,
            "predicted_failure_label": self.predicted_failure_label,
            "probe_contaminated": self.probe_contaminated,
            "model_hash": self.model_hash,
            "config_hash": self.config_hash,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def verify_integrity(self) -> bool:
        """Returns True iff no field or array buffer has been mutated since commitment."""
        return self._compute_digest() == self.record_sha256


@dataclass(frozen=True)
class ChallengeOutcomeRecord:
    """Held-out challenge outcome recorded strictly after FrozenDecisionRecord commitment."""

    episode_id: str
    decision_record_sha256: str
    challenge_start_timestamp: int
    challenge_outcome: int  # 0 = no slip, 1 = observable slip
    first_observable_slip_timestamp: Optional[int]
    forecast_preceded_slip: bool

    def __post_init__(self) -> None:
        _require_non_empty_str(self.episode_id, "episode_id")
        _require_non_empty_str(self.decision_record_sha256, "decision_record_sha256")
        t_chal = _require_int(self.challenge_start_timestamp, "challenge_start_timestamp", minimum=1)
        if self.challenge_outcome not in (0, 1):
            raise ContractViolationError(f"challenge_outcome must be 0 or 1, got {self.challenge_outcome}")
        if self.challenge_outcome == 1:
            if self.first_observable_slip_timestamp is None:
                raise ContractViolationError(
                    "Positive challenge_outcome=1 requires a valid first_observable_slip_timestamp"
                )
            t_slip = _require_int(
                self.first_observable_slip_timestamp, "first_observable_slip_timestamp", minimum=0
            )
            if t_slip < t_chal:
                raise ContractViolationError(
                    f"Challenge slip timestamp ({t_slip}) cannot precede challenge_start_timestamp ({t_chal})"
                )
            if not self.forecast_preceded_slip:
                raise ContractViolationError(
                    "ChallengeOutcomeRecord cannot mark forecast_preceded_slip=False on a pre-slip forecast"
                )
        else:
            if self.first_observable_slip_timestamp is not None:
                raise ContractViolationError(
                    f"No-slip challenge_outcome=0 must have first_observable_slip_timestamp=None, "
                    f"got {self.first_observable_slip_timestamp}"
                )


class SafeProbeSession:
    """Manages Phase 1 (Safe Probe) and enforces the decision boundary before Phase 2."""

    def __init__(
        self,
        episode_id: str,
        scenario_id: str,
        physical_config: PhysicalConditionConfig,
        arm_id: str,
        probe_start_timestamp: int = 0,
        max_normal_force_n: float = MAX_PROBE_NORMAL_FORCE_N,
        max_shear_force_n: float = MAX_PROBE_SHEAR_FORCE_N,
    ) -> None:
        self.episode_id = _require_non_empty_str(episode_id, "episode_id")
        self.scenario_id = _require_non_empty_str(scenario_id, "scenario_id")
        if not isinstance(physical_config, PhysicalConditionConfig):
            raise ContractViolationError("physical_config must be a PhysicalConditionConfig")
        self.physical_config = physical_config
        self.arm_id = _require_non_empty_str(arm_id, "arm_id")
        self.probe_start_timestamp = _require_int(probe_start_timestamp, "probe_start_timestamp", minimum=0)
        self.max_normal_force_n = _require_finite_float(max_normal_force_n, "max_normal_force_n", minimum=0.0)
        self.max_shear_force_n = _require_finite_float(max_shear_force_n, "max_shear_force_n", minimum=0.0)

        self.phase: ProbePhase = ProbePhase.INITIALIZED
        self._states: List[np.ndarray] = []
        self._actions: List[np.ndarray] = []
        self._next_states: List[np.ndarray] = []
        self._step_timestamps: List[int] = []
        self.probe_contaminated: bool = False
        self.probe_slip_timestamp: Optional[int] = None
        self.frozen_decision: Optional[FrozenDecisionRecord] = None

    @staticmethod
    def validate_probe_action(action: Any) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (COMPLIANT_PRELIFT_ACTION_DIM,):
            raise ContractViolationError(
                f"Probe action must have shape ({COMPLIANT_PRELIFT_ACTION_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ContractViolationError("Probe action contains non-finite values")
        return arr

    def validate_force_limits(
        self,
        finger_normal_forces_n: Any,
        finger_shear_forces_n: Any,
    ) -> None:
        fn = np.asarray(finger_normal_forces_n, dtype=np.float64)
        ft = np.asarray(finger_shear_forces_n, dtype=np.float64)
        if fn.size == 0 or ft.size == 0:
            raise ContractViolationError("Force arrays must be non-empty")
        if not (np.all(np.isfinite(fn)) and np.all(np.isfinite(ft))):
            raise ContractViolationError("Force measurements contain non-finite values")
        if float(np.max(np.abs(fn))) > self.max_normal_force_n:
            raise ContractViolationError(
                f"Probe normal force {float(np.max(np.abs(fn))):.3f} N exceeds limit {self.max_normal_force_n} N"
            )
        if float(np.max(np.abs(ft))) > self.max_shear_force_n:
            raise ContractViolationError(
                f"Probe shear force {float(np.max(np.abs(ft))):.3f} N exceeds limit {self.max_shear_force_n} N"
            )

    def start_probe(self) -> None:
        if self.phase != ProbePhase.INITIALIZED:
            raise ContractViolationError(f"Cannot start probe from phase {self.phase.value}")
        self.phase = ProbePhase.PROBING

    def record_probe_step(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        finger_normal_forces_n: Optional[Any] = None,
        finger_shear_forces_n: Any = (0.0, 0.0, 0.0, 0.0),
        step_timestamp: Optional[int] = None,
    ) -> None:
        if self.phase != ProbePhase.PROBING:
            raise ContractViolationError(f"Cannot record probe step in phase {self.phase.value}")

        st = np.asarray(state, dtype=np.float32)
        nst_f64 = np.asarray(next_state, dtype=np.float64)
        if st.shape != (COMPLIANT_PRELIFT_STATE_DIM,) or nst_f64.shape != (COMPLIANT_PRELIFT_STATE_DIM,):
            raise ContractViolationError(
                f"state and next_state must have shape ({COMPLIANT_PRELIFT_STATE_DIM},)"
            )
        if not (np.all(np.isfinite(st)) and np.all(np.isfinite(nst_f64))):
            raise ContractViolationError("state/next_state contains non-finite values")
        act = self.validate_probe_action(action)

        step_idx = (
            self.probe_start_timestamp + len(self._next_states)
            if step_timestamp is None
            else _require_int(step_timestamp, "step_timestamp", minimum=self.probe_start_timestamp)
        )
        if self._step_timestamps:
            prev_ts = self._step_timestamps[-1]
            if step_idx == prev_ts:
                raise ContractViolationError(f"Duplicate probe step_timestamp {step_idx}")
            if step_idx < prev_ts:
                raise ContractViolationError(
                    f"Out-of-order probe step_timestamp {step_idx} < previous {prev_ts}"
                )

        fn_check = nst_f64[NORMAL_FORCE_STATE_SLICE] if finger_normal_forces_n is None else finger_normal_forces_n
        self.validate_force_limits(fn_check, finger_shear_forces_n)

        if float(np.max(np.abs(nst_f64[SLIP_STATE_SLICE]))) >= OBSERVABLE_SLIP_THRESHOLD_MPS:
            self.probe_contaminated = True
            if self.probe_slip_timestamp is None:
                self.probe_slip_timestamp = step_idx

        self._states.append(st.copy())
        self._actions.append(act.copy())
        self._next_states.append(nst_f64.astype(np.float32))
        self._step_timestamps.append(step_idx)

    def commit_decision(
        self,
        decision_timestamp: int,
        challenge_start_timestamp: int,
        prediction_probability: float,
        predicted_friction: float,
        predicted_mass_kg: float,
        uncertainty: float,
        threshold_used: float,
        model_hash: str,
        config_hash: str,
    ) -> FrozenDecisionRecord:
        if self.phase != ProbePhase.PROBING:
            raise ContractViolationError(f"Cannot commit decision in phase {self.phase.value}")
        if not self._states:
            raise ContractViolationError("Cannot commit decision before recording at least one probe step")

        t_dec = _require_int(decision_timestamp, "decision_timestamp", minimum=0)
        last_obs_t = self._step_timestamps[-1]
        if t_dec < last_obs_t:
            raise ContractViolationError(
                f"Future observation/action leakage: recorded probe timestamp {last_obs_t} > decision_timestamp {t_dec}"
            )
        if t_dec > last_obs_t:
            raise ContractViolationError(
                f"decision_timestamp {t_dec} is beyond available observation history (last={last_obs_t})"
            )
        if not is_forecast_strictly_pre_slip(t_dec, self.probe_slip_timestamp):
            raise ContractViolationError(
                f"Decision timestamp {t_dec} is at/after probe observable slip {self.probe_slip_timestamp}; "
                "this is detection, not pre-slip forecasting"
            )

        pred_label = 1 if float(prediction_probability) >= float(threshold_used) else 0
        obs_ts = tuple(self._step_timestamps)
        record = FrozenDecisionRecord(
            episode_id=self.episode_id,
            scenario_id=self.scenario_id,
            physics_config_sha256=self.physical_config.physics_config_sha256,
            arm_id=self.arm_id,
            probe_start_timestamp=self.probe_start_timestamp,
            decision_timestamp=t_dec,
            challenge_start_timestamp=challenge_start_timestamp,
            observation_timestamps=obs_ts,
            action_timestamps=obs_ts,
            observation_history=np.stack(self._states, axis=0),
            action_history=np.stack(self._actions, axis=0),
            prediction_probability=prediction_probability,
            predicted_friction=predicted_friction,
            predicted_mass_kg=predicted_mass_kg,
            uncertainty=uncertainty,
            threshold_used=threshold_used,
            predicted_failure_label=pred_label,
            probe_contaminated=self.probe_contaminated,
            model_hash=model_hash,
            config_hash=config_hash,
        )
        self.frozen_decision = record
        self.phase = ProbePhase.DECISION_COMMITTED
        return record


class HeldOutChallengeRecorder:
    """Phase 2 interface accepting a FrozenDecisionRecord and recording challenge outcomes."""

    @staticmethod
    def record_outcome(
        decision_record: FrozenDecisionRecord,
        challenge_outcome: int,
        first_observable_slip_timestamp: Optional[int],
    ) -> ChallengeOutcomeRecord:
        if not isinstance(decision_record, FrozenDecisionRecord):
            raise ContractViolationError("decision_record must be a FrozenDecisionRecord")
        if not decision_record.verify_integrity():
            raise ContractViolationError("FrozenDecisionRecord integrity verification failed (mutation detected)")

        t_dec = decision_record.decision_timestamp
        if first_observable_slip_timestamp is not None:
            t_slip = _require_int(first_observable_slip_timestamp, "first_observable_slip_timestamp", minimum=0)
            preceded = t_dec < t_slip
            if not preceded:
                raise ContractViolationError(
                    f"Decision timestamp {t_dec} >= first_observable_slip_timestamp {t_slip}: "
                    "categorized as detection, not pre-slip forecasting"
                )
        else:
            preceded = True

        return ChallengeOutcomeRecord(
            episode_id=decision_record.episode_id,
            decision_record_sha256=decision_record.record_sha256,
            challenge_start_timestamp=decision_record.challenge_start_timestamp,
            challenge_outcome=challenge_outcome,
            first_observable_slip_timestamp=first_observable_slip_timestamp,
            forecast_preceded_slip=preceded,
        )


def compute_active_probe_provenance_hash(
    *,
    schema_version: str,
    episode_id: str,
    canonical_episode_id: str,
    scenario_id: str,
    generator_cluster_id: str,
    seed: int,
    simulator_version: str,
    physics_config_sha256: str,
    probe_start_timestamp: int,
    decision_timestamp: int,
    challenge_start_timestamp: int,
    first_observable_slip_timestamp: Optional[int],
    probe_contaminated: bool,
    challenge_outcome: int,
    split: str,
    decision_record_sha256: str,
    controller_arm: Optional[str] = None,
    controller_version: Optional[str] = None,
    controller_config_sha256: Optional[str] = None,
) -> str:
    """Computes canonical SHA-256 provenance digest over all deterministic event fields."""
    payload: Dict[str, Any] = {
        "schema_version": str(schema_version),
        "episode_id": str(episode_id).strip(),
        "canonical_episode_id": str(canonical_episode_id).strip(),
        "scenario_id": str(scenario_id).strip(),
        "generator_cluster_id": str(generator_cluster_id).strip(),
        "seed": int(seed),
        "simulator_version": str(simulator_version).strip(),
        "physics_config_sha256": str(physics_config_sha256).strip(),
        "probe_start_timestamp": int(probe_start_timestamp),
        "decision_timestamp": int(decision_timestamp),
        "challenge_start_timestamp": int(challenge_start_timestamp),
        "first_observable_slip_timestamp": (
            None if first_observable_slip_timestamp is None else int(first_observable_slip_timestamp)
        ),
        "probe_contaminated": bool(probe_contaminated),
        "challenge_outcome": int(challenge_outcome),
        "split": str(split).strip(),
        "decision_record_sha256": str(decision_record_sha256).strip(),
    }
    if controller_arm is not None:
        payload["controller_arm"] = str(controller_arm).strip()
    if controller_version is not None:
        payload["controller_version"] = str(controller_version).strip()
    if controller_config_sha256 is not None:
        payload["controller_config_sha256"] = str(controller_config_sha256).strip()
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class ActiveProbeEventRecord:
    """Append-only structured provenance record conforming to horos_active_probe_dataset_v1.0."""

    schema_version: str
    episode_id: str
    canonical_episode_id: str
    scenario_id: str
    generator_cluster_id: str
    seed: int
    simulator_version: str
    physics_config_sha256: str
    probe_start_timestamp: int
    decision_timestamp: int
    challenge_start_timestamp: int
    first_observable_slip_timestamp: Optional[int]
    probe_contaminated: bool
    challenge_outcome: int
    split: str
    provenance_hash: str
    decision_record_sha256: str
    controller_arm: Optional[str] = None
    controller_version: Optional[str] = None
    controller_config_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if self.schema_version != ACTIVE_PROBE_DATASET_SCHEMA_VERSION:
            raise ContractViolationError(
                f"schema_version must be '{ACTIVE_PROBE_DATASET_SCHEMA_VERSION}', got {self.schema_version!r}"
            )
        ep_id = _require_non_empty_str(self.episode_id, "episode_id")
        canon_id = _require_non_empty_str(self.canonical_episode_id, "canonical_episode_id")
        if is_compromised_holdout_sample_id(ep_id) or is_compromised_holdout_sample_id(canon_id):
            raise ContractViolationError("Quarantined holdout identifier prohibited in active-probe log")
        _require_non_empty_str(self.scenario_id, "scenario_id")
        _require_non_empty_str(self.generator_cluster_id, "generator_cluster_id")
        _require_int(self.seed, "seed", minimum=0)
        _require_non_empty_str(self.simulator_version, "simulator_version")
        _require_non_empty_str(self.physics_config_sha256, "physics_config_sha256")
        _require_non_empty_str(self.provenance_hash, "provenance_hash")
        _require_non_empty_str(self.decision_record_sha256, "decision_record_sha256")

        t_start = _require_int(self.probe_start_timestamp, "probe_start_timestamp", minimum=0)
        t_dec = _require_int(self.decision_timestamp, "decision_timestamp", minimum=0)
        t_chal = _require_int(self.challenge_start_timestamp, "challenge_start_timestamp", minimum=1)
        if not (t_start <= t_dec < t_chal):
            raise ContractViolationError(
                f"Invalid timestamp ordering: probe_start={t_start}, decision={t_dec}, challenge_start={t_chal}"
            )
        if self.first_observable_slip_timestamp is not None:
            t_slip = _require_int(
                self.first_observable_slip_timestamp, "first_observable_slip_timestamp", minimum=0
            )
            if t_dec >= t_slip:
                raise ContractViolationError(
                    f"decision_timestamp ({t_dec}) >= first_observable_slip_timestamp ({t_slip})"
                )
        if self.challenge_outcome not in (0, 1):
            raise ContractViolationError(f"challenge_outcome must be 0 or 1, got {self.challenge_outcome}")
        if self.challenge_outcome == 1:
            if self.first_observable_slip_timestamp is None:
                raise ContractViolationError(
                    "Positive challenge_outcome=1 requires a valid first_observable_slip_timestamp"
                )
            if int(self.first_observable_slip_timestamp) < t_chal:
                raise ContractViolationError(
                    f"Challenge slip timestamp ({self.first_observable_slip_timestamp}) precedes challenge_start ({t_chal})"
                )
        else:
            if self.first_observable_slip_timestamp is not None:
                raise ContractViolationError(
                    "No-slip challenge_outcome=0 must have first_observable_slip_timestamp=None"
                )
        if self.split not in VALID_EXPERIMENT_SPLITS:
            raise ContractViolationError(
                f"split must be one of {VALID_EXPERIMENT_SPLITS}, got {self.split!r}"
            )
        ctrl_fields = (self.controller_arm, self.controller_version, self.controller_config_sha256)
        if any(f is not None for f in ctrl_fields):
            if not all(f is not None for f in ctrl_fields):
                raise ContractViolationError(
                    "controller_arm, controller_version, and controller_config_sha256 must all be provided together"
                )
            arm = _require_non_empty_str(self.controller_arm, "controller_arm")
            if arm not in VALID_PROBE_ARMS:
                raise ContractViolationError(f"controller_arm must be one of {VALID_PROBE_ARMS}, got {arm!r}")
            _require_non_empty_str(self.controller_version, "controller_version")
            _require_non_empty_str(self.controller_config_sha256, "controller_config_sha256")
        expected_hash = self.compute_provenance_hash()
        if self.provenance_hash != expected_hash:
            raise ContractViolationError(
                f"Provenance hash mismatch: supplied '{self.provenance_hash}' != expected '{expected_hash}'"
            )

    def compute_provenance_hash(self) -> str:
        return compute_active_probe_provenance_hash(
            schema_version=self.schema_version,
            episode_id=self.episode_id,
            canonical_episode_id=self.canonical_episode_id,
            scenario_id=self.scenario_id,
            generator_cluster_id=self.generator_cluster_id,
            seed=self.seed,
            simulator_version=self.simulator_version,
            physics_config_sha256=self.physics_config_sha256,
            probe_start_timestamp=self.probe_start_timestamp,
            decision_timestamp=self.decision_timestamp,
            challenge_start_timestamp=self.challenge_start_timestamp,
            first_observable_slip_timestamp=self.first_observable_slip_timestamp,
            probe_contaminated=self.probe_contaminated,
            challenge_outcome=self.challenge_outcome,
            split=self.split,
            decision_record_sha256=self.decision_record_sha256,
            controller_arm=self.controller_arm,
            controller_version=self.controller_version,
            controller_config_sha256=self.controller_config_sha256,
        )

    def verify_integrity(self, decision_record: Optional[FrozenDecisionRecord] = None) -> bool:
        if self.provenance_hash != self.compute_provenance_hash():
            return False
        if decision_record is not None:
            if not isinstance(decision_record, FrozenDecisionRecord):
                return False
            if not decision_record.verify_integrity():
                return False
            if decision_record.episode_id != self.episode_id:
                return False
            if decision_record.record_sha256 != self.decision_record_sha256:
                return False
            if self.controller_arm is not None and decision_record.arm_id != self.controller_arm:
                return False
            if (
                self.controller_config_sha256 is not None
                and decision_record.config_hash != self.controller_config_sha256
            ):
                return False
        return True


class ActiveProbeEventLog:
    """Append-only event log rejecting duplicate IDs, conflicting hashes, and overwrites."""

    def __init__(self) -> None:
        self._events: List[ActiveProbeEventRecord] = []
        self._seen_episode_ids: set[str] = set()
        self._seen_canonical_ids: set[str] = set()
        self._seen_provenance_hashes: set[str] = set()

    def append(
        self,
        event: ActiveProbeEventRecord,
        decision_record: Optional[FrozenDecisionRecord] = None,
    ) -> None:
        if not isinstance(event, ActiveProbeEventRecord):
            raise ContractViolationError("event must be an ActiveProbeEventRecord")
        if not event.verify_integrity(decision_record):
            raise ContractViolationError(
                f"Event integrity or decision_record verification failed for episode_id '{event.episode_id}'"
            )
        if event.episode_id in self._seen_episode_ids:
            raise ContractViolationError(f"Duplicate episode_id '{event.episode_id}' in append-only log")
        if event.canonical_episode_id in self._seen_canonical_ids:
            raise ContractViolationError(
                f"Duplicate canonical_episode_id '{event.canonical_episode_id}' in append-only log"
            )
        if event.provenance_hash in self._seen_provenance_hashes:
            raise ContractViolationError(
                f"Duplicate provenance_hash '{event.provenance_hash}' in append-only log"
            )
        self._seen_episode_ids.add(event.episode_id)
        self._seen_canonical_ids.add(event.canonical_episode_id)
        self._seen_provenance_hashes.add(event.provenance_hash)
        self._events.append(event)

    @property
    def events(self) -> Tuple[ActiveProbeEventRecord, ...]:
        return tuple(self._events)

    def contamination_rate(self) -> float:
        if not self._events:
            raise ContractViolationError("Cannot compute contamination_rate on empty event log")
        n_contam = sum(1 for e in self._events if e.probe_contaminated)
        return float(n_contam) / float(len(self._events))
