"""P64.2 / P64.2.1 Simulator Adapter & Probe Controller Implementation for HOROS PROBE-1.

Provides:
1. Native friction-ramp adapter (`FrictionProfileAdapter`) evaluating
   `constant`, `step`, and `ramp` friction profiles deterministically at each
   step `t`, logging effective friction per timestamp with reproducible
   provenance, and explicitly reporting that `CompliantPreLiftContactEnv`
   does not natively implement continuous friction ramps.
2. Unified typed observation interface (`ControllerObservation`,
   `observation_from_env_dict`) mapping `CompliantPreLiftContactEnv._get_obs()`
   dictionaries into validated `(23,)` state + `(4, 2)` `finger_ft` + timestamp
   without inferring or zero-filling missing force measurements.
3. Fail-closed safety validation layer (`ProbeSafetyValidator`,
   `compute_finger_shear_magnitudes`) requiring mandatory `(4, 2)` tangential
   force measurements, computing per-finger resultant shear magnitude
   `sqrt(ft_x^2 + ft_z^2)`, enforcing `Fn <= 20.0 N`, `Ft <= 15.0 N`,
   observable slip `< 1e-4 m/s`, verified 5D action bounds, and immediate
   controller stop on any missing, invalid, or unsafe measurement.
4. Matched `P0PassiveHoldController` (`arm="P0"`) and bounded, reversible
   `P1SafeActiveProbeController` (`arm="P1"`) with paired loading/unloading
   vertical perturbations that return to baseline without cumulative drift.
5. Action-to-decision trace integrity verification in
   `build_controller_event_record` preserving all P64.1.1 SHA-256 rules.

This module is strictly non-executing: it performs no simulator `step()`
rollouts, no dataset generation, and no model training.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np

from world_model_vnext.active_probe_simulator import (
    ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
    COMPLIANT_PRELIFT_ACTION_DIM,
    COMPLIANT_PRELIFT_STATE_DIM,
    MAX_PROBE_NORMAL_FORCE_N,
    MAX_PROBE_SHEAR_FORCE_N,
    NORMAL_FORCE_STATE_SLICE,
    OBSERVABLE_SLIP_THRESHOLD_MPS,
    SLIP_STATE_SLICE,
    ActiveProbeEventRecord,
    ChallengeOutcomeRecord,
    ContractViolationError,
    FrictionProfileSpec,
    FrozenDecisionRecord,
    compute_active_probe_provenance_hash,
)

# Verified CompliantPreLiftContactEnv 5D action bounds (lines 415-416 of compliant_prelift_env.py)
ACTION_SQUEEZE_MIN_MM = -2.0
ACTION_SQUEEZE_MAX_MM = 2.0
ACTION_ARM_DZ_MIN_MM = -2.0
ACTION_ARM_DZ_MAX_MM = 5.0
FINGER_FT_SHAPE = (4, 2)


def _require_non_bool_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractViolationError(f"{name} must be an int, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ContractViolationError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ContractViolationError(f"{name} must be numeric, got {type(value).__name__}")
    fval = float(value)
    if not np.isfinite(fval):
        raise ContractViolationError(f"{name} must be finite, got {value!r}")
    return fval


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


# ---------------------------------------------------------------------------
# 1. Native Friction-Ramp Adapter
# ---------------------------------------------------------------------------


def evaluate_friction_at_step(profile: FrictionProfileSpec, step_timestamp: int) -> float:
    """Evaluates deterministic effective friction mu(t) for constant, step, or ramp profiles."""
    if not isinstance(profile, FrictionProfileSpec):
        raise ContractViolationError("profile must be a FrictionProfileSpec")
    t = _require_non_bool_int(step_timestamp, "step_timestamp", minimum=0)

    if profile.profile_type == "constant":
        return float(profile.initial_mu)
    if profile.profile_type == "step":
        transition = int(profile.transition_step)
        return float(profile.initial_mu if t < transition else profile.target_mu)
    if profile.profile_type == "ramp":
        r_start = int(profile.ramp_start_step)
        r_end = int(profile.ramp_end_step)
        alpha = float(np.clip((t - r_start) / float(r_end - r_start), 0.0, 1.0))
        return float(profile.initial_mu + alpha * (profile.target_mu - profile.initial_mu))

    raise ContractViolationError(f"Unsupported friction profile_type: {profile.profile_type!r}")


class FrictionProfileAdapter:
    """Deterministic friction-ramp adapter with step-wise provenance logging."""

    ADAPTER_VERSION = "friction_profile_adapter_v1.0"

    def __init__(self, profile: FrictionProfileSpec) -> None:
        if not isinstance(profile, FrictionProfileSpec):
            raise ContractViolationError("profile must be a FrictionProfileSpec")
        self.profile = profile
        self._history: List[Tuple[int, float]] = []

    @property
    def requires_env_extension(self) -> bool:
        """True when CompliantPreLiftContactEnv needs an explicit extension (ramp profiles)."""
        return not self.profile.env_native_supported

    @property
    def profile_sha256(self) -> str:
        return _canonical_sha256(
            {
                "adapter_version": self.ADAPTER_VERSION,
                "profile_type": self.profile.profile_type,
                "initial_mu": float(self.profile.initial_mu),
                "target_mu": None if self.profile.target_mu is None else float(self.profile.target_mu),
                "transition_step": self.profile.transition_step,
                "ramp_start_step": self.profile.ramp_start_step,
                "ramp_end_step": self.profile.ramp_end_step,
                "env_native_supported": bool(self.profile.env_native_supported),
            }
        )

    @property
    def effective_mu_by_step(self) -> Tuple[Tuple[int, float], ...]:
        return tuple(self._history)

    @property
    def trajectory_sha256(self) -> str:
        return _canonical_sha256(
            {
                "profile_sha256": self.profile_sha256,
                "effective_mu_by_step": [[int(t), float(mu)] for t, mu in self._history],
            }
        )

    def evaluate_mu(self, step_timestamp: int, *, record: bool = False) -> float:
        """Evaluates mu(t) and optionally records it in monotonic timestamp order."""
        t = _require_non_bool_int(step_timestamp, "step_timestamp", minimum=0)
        mu = evaluate_friction_at_step(self.profile, t)
        if record:
            if self._history and t <= self._history[-1][0]:
                raise ContractViolationError(
                    f"Friction adapter step_timestamp {t} must be strictly > previous {self._history[-1][0]}"
                )
            self._history.append((t, mu))
        return mu

    def describe_native_support(self) -> Dict[str, Any]:
        """Documents exact CompliantPreLiftContactEnv compatibility for auditing."""
        return {
            "adapter_version": self.ADAPTER_VERSION,
            "profile_type": self.profile.profile_type,
            "env_native_supported": bool(self.profile.env_native_supported),
            "requires_env_extension": self.requires_env_extension,
            "profile_sha256": self.profile_sha256,
            "note": (
                "CompliantPreLiftContactEnv._apply_nonstationary_regime() natively supports "
                "constant and regime-A step friction only; continuous ramp profiles require "
                "this adapter or an authorized environment extension before execution."
            ),
        }


# ---------------------------------------------------------------------------
# 2. Unified Controller Observation Interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerObservation:
    """Typed observation carrying 23D state, 4x2 finger_ft, timestamp, and optional metadata."""

    state: np.ndarray
    finger_ft: np.ndarray
    timestamp: int
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        st = np.asarray(self.state, dtype=np.float32)
        if st.shape != (COMPLIANT_PRELIFT_STATE_DIM,):
            raise ContractViolationError(
                f"ControllerObservation.state must have shape ({COMPLIANT_PRELIFT_STATE_DIM},), got {st.shape}"
            )
        if not np.all(np.isfinite(st)):
            raise ContractViolationError("ControllerObservation.state contains NaN or Inf")

        if self.finger_ft is None:
            raise ContractViolationError("ControllerObservation.finger_ft is mandatory and cannot be None")
        ft = np.asarray(self.finger_ft, dtype=np.float32)
        if ft.shape != FINGER_FT_SHAPE:
            raise ContractViolationError(
                f"ControllerObservation.finger_ft must have shape {FINGER_FT_SHAPE}, got {ft.shape}"
            )
        if not np.all(np.isfinite(ft)):
            raise ContractViolationError("ControllerObservation.finger_ft contains NaN or Inf")

        ts = _require_non_bool_int(self.timestamp, "timestamp", minimum=0)
        object.__setattr__(self, "state", st.copy())
        object.__setattr__(self, "finger_ft", ft.copy())
        object.__setattr__(self, "timestamp", ts)
        if self.metadata is not None:
            object.__setattr__(self, "metadata", dict(self.metadata))


def _extract_required_array(
    obs_dict: Mapping[str, Any],
    key: str,
    expected_shape: Tuple[int, ...],
) -> np.ndarray:
    if key not in obs_dict or obs_dict[key] is None:
        raise ContractViolationError(f"Missing required observation key {key!r} (fail-closed)")
    arr = np.asarray(obs_dict[key], dtype=np.float32)
    if arr.shape != expected_shape:
        raise ContractViolationError(
            f"Observation key {key!r} must have shape {expected_shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ContractViolationError(f"Observation key {key!r} contains NaN or Inf")
    return arr


def observation_from_env_dict(
    obs_dict: Mapping[str, Any],
    timestamp: int,
    *,
    source: str = "CompliantPreLiftContactEnv",
) -> ControllerObservation:
    """Converts a CompliantPreLiftContactEnv._get_obs() dictionary into ControllerObservation.

    Never infers or zero-fills unavailable force measurements.
    """
    if not isinstance(obs_dict, Mapping):
        raise ContractViolationError(f"obs_dict must be a mapping, got {type(obs_dict).__name__}")

    ts = _require_non_bool_int(timestamp, "timestamp", minimum=0)
    finger_pos = _extract_required_array(obs_dict, "finger_pos", (4, 3))
    finger_fn = _extract_required_array(obs_dict, "finger_fn", (4,))
    finger_ft = _extract_required_array(obs_dict, "finger_ft", FINGER_FT_SHAPE)
    delta_dot_t = _extract_required_array(obs_dict, "delta_dot_t", (4,))
    obj_pos = _extract_required_array(obs_dict, "obj_pos", (3,))

    state_23 = np.concatenate(
        [
            finger_pos.reshape(12),
            finger_fn.reshape(4),
            delta_dot_t.reshape(4),
            obj_pos.reshape(3),
        ],
        axis=0,
    ).astype(np.float32)

    metadata: Dict[str, Any] = {"source": str(source)}
    for opt_key in ("obj_vel", "a_z", "dt_ms", "gamma"):
        if opt_key in obs_dict and obs_dict[opt_key] is not None:
            val = obs_dict[opt_key]
            if isinstance(val, np.ndarray):
                if not np.all(np.isfinite(val)):
                    raise ContractViolationError(f"Optional observation key {opt_key!r} contains NaN or Inf")
                metadata[opt_key] = val.copy()
            elif isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                if not np.isfinite(float(val)):
                    raise ContractViolationError(f"Optional observation key {opt_key!r} is non-finite")
                metadata[opt_key] = float(val)
            else:
                metadata[opt_key] = val

    return ControllerObservation(
        state=state_23,
        finger_ft=finger_ft,
        timestamp=ts,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# 3. Fail-Closed Safety Constraint Enforcement
# ---------------------------------------------------------------------------


def compute_finger_shear_magnitudes(finger_ft: Any) -> np.ndarray:
    """Computes per-finger resultant tangential force magnitude ||[ft_x, ft_z]||_2 from (4, 2) array."""
    if finger_ft is None:
        raise ContractViolationError("Shear-force measurement finger_ft is mandatory and cannot be None")
    ft_arr = np.asarray(finger_ft, dtype=np.float64)
    if ft_arr.shape != FINGER_FT_SHAPE:
        raise ContractViolationError(
            f"finger_ft must have shape {FINGER_FT_SHAPE}, got {ft_arr.shape}"
        )
    if not np.all(np.isfinite(ft_arr)):
        raise ContractViolationError("finger_ft contains NaN or Inf")
    return np.linalg.norm(ft_arr, axis=1)


@dataclass(frozen=True)
class SafetyCheckResult:
    safe: bool
    probe_contaminated: bool
    max_normal_force_n: float
    max_shear_force_n: float
    per_finger_shear_n: Tuple[float, float, float, float]
    max_slip_vel_mps: float
    violation_reason: Optional[str]


class ProbeSafetyValidator:
    """Enforces P64.2.1 fail-closed force, slip-contamination, and 5D action-contract limits."""

    def __init__(
        self,
        max_normal_force_n: float = MAX_PROBE_NORMAL_FORCE_N,
        max_shear_force_n: float = MAX_PROBE_SHEAR_FORCE_N,
        slip_threshold_mps: float = OBSERVABLE_SLIP_THRESHOLD_MPS,
    ) -> None:
        self.max_normal_force_n = _require_finite_float(max_normal_force_n, "max_normal_force_n")
        self.max_shear_force_n = _require_finite_float(max_shear_force_n, "max_shear_force_n")
        self.slip_threshold_mps = _require_finite_float(slip_threshold_mps, "slip_threshold_mps")
        if self.max_normal_force_n <= 0.0 or self.max_shear_force_n <= 0.0 or self.slip_threshold_mps <= 0.0:
            raise ContractViolationError("Safety thresholds must be strictly positive")

    @staticmethod
    def validate_action(action: np.ndarray) -> np.ndarray:
        """Validates 5D action shape, finiteness, and CompliantPreLiftContactEnv bounds."""
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (COMPLIANT_PRELIFT_ACTION_DIM,):
            raise ContractViolationError(
                f"Expected 5D action shape ({COMPLIANT_PRELIFT_ACTION_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ContractViolationError("Action contains NaN or Inf")
        if np.any(arr[:4] < ACTION_SQUEEZE_MIN_MM) or np.any(arr[:4] > ACTION_SQUEEZE_MAX_MM):
            raise ContractViolationError(
                f"Finger squeeze actions action[:4] must be in [{ACTION_SQUEEZE_MIN_MM}, {ACTION_SQUEEZE_MAX_MM}] mm, "
                f"got {arr[:4].tolist()}"
            )
        if float(arr[4]) < ACTION_ARM_DZ_MIN_MM or float(arr[4]) > ACTION_ARM_DZ_MAX_MM:
            raise ContractViolationError(
                f"Vertical arm delta action[4] must be in [{ACTION_ARM_DZ_MIN_MM}, {ACTION_ARM_DZ_MAX_MM}] mm, "
                f"got {float(arr[4])}"
            )
        return arr.copy()

    def check_state_safety(
        self,
        state: np.ndarray,
        finger_ft: Any,
    ) -> SafetyCheckResult:
        """Evaluates normal force, mandatory 4x2 shear force magnitude, and slip contamination."""
        st = np.asarray(state, dtype=np.float64)
        if st.shape != (COMPLIANT_PRELIFT_STATE_DIM,):
            raise ContractViolationError(
                f"Expected state shape ({COMPLIANT_PRELIFT_STATE_DIM},), got {st.shape}"
            )
        if not np.all(np.isfinite(st)):
            raise ContractViolationError("State contains NaN or Inf")

        fn_vals = st[NORMAL_FORCE_STATE_SLICE]
        max_fn = float(np.max(np.abs(fn_vals)))

        # Fail-closed: finger_ft must be present, shape (4, 2), and finite.
        shear_mags = compute_finger_shear_magnitudes(finger_ft)
        max_ft = float(np.max(shear_mags))
        per_finger_shear = tuple(float(x) for x in shear_mags.tolist())

        max_slip = float(np.max(np.abs(st[SLIP_STATE_SLICE])))
        contaminated = max_slip >= self.slip_threshold_mps

        reason: Optional[str] = None
        if max_fn > self.max_normal_force_n:
            reason = f"Normal force {max_fn:.3f} N exceeds limit {self.max_normal_force_n:.3f} N"
        elif max_ft > self.max_shear_force_n:
            reason = f"Shear force {max_ft:.3f} N exceeds limit {self.max_shear_force_n:.3f} N"
        elif contaminated:
            reason = (
                f"Observable slip {max_slip:.6e} m/s >= threshold {self.slip_threshold_mps:.6e} m/s "
                "(probe contaminated)"
            )

        return SafetyCheckResult(
            safe=(reason is None),
            probe_contaminated=contaminated,
            max_normal_force_n=max_fn,
            max_shear_force_n=max_ft,
            per_finger_shear_n=per_finger_shear,  # type: ignore[arg-type]
            max_slip_vel_mps=max_slip,
            violation_reason=reason,
        )


# ---------------------------------------------------------------------------
# 4. Shared Controller Contract & P0 / P1 Controllers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerActionRecord:
    step_timestamp: int
    arm_id: str
    action: Tuple[float, float, float, float, float]
    max_normal_force_n: float
    max_shear_force_n: float
    max_slip_vel_mps: float
    probe_contaminated: bool


@dataclass(frozen=True)
class P0PassiveHoldConfig:
    arm_id: str = "P0"
    controller_version: str = "p0_passive_hold_v1.0"
    max_normal_force_n: float = MAX_PROBE_NORMAL_FORCE_N
    max_shear_force_n: float = MAX_PROBE_SHEAR_FORCE_N

    def __post_init__(self) -> None:
        if self.arm_id != "P0":
            raise ContractViolationError(f"P0PassiveHoldConfig requires arm_id='P0', got {self.arm_id!r}")
        _require_finite_float(self.max_normal_force_n, "max_normal_force_n")
        _require_finite_float(self.max_shear_force_n, "max_shear_force_n")

    @property
    def config_sha256(self) -> str:
        return _canonical_sha256(
            {
                "arm_id": self.arm_id,
                "controller_version": self.controller_version,
                "action_mode": "zero_hold_5d",
                "max_normal_force_n": float(self.max_normal_force_n),
                "max_shear_force_n": float(self.max_shear_force_n),
            }
        )


@dataclass(frozen=True)
class P1SafeActiveProbeConfig:
    arm_id: str = "P1"
    controller_version: str = "p1_safe_active_probe_v2.0"
    squeeze_amplitude_mm: float = 0.25
    vertical_micro_lift_mm: float = 0.10
    probe_period_steps: int = 8
    soft_normal_margin_n: float = 17.5
    soft_shear_margin_n: float = 12.5
    max_normal_force_n: float = MAX_PROBE_NORMAL_FORCE_N
    max_shear_force_n: float = MAX_PROBE_SHEAR_FORCE_N

    def __post_init__(self) -> None:
        if self.arm_id != "P1":
            raise ContractViolationError(f"P1SafeActiveProbeConfig requires arm_id='P1', got {self.arm_id!r}")
        sq = _require_finite_float(self.squeeze_amplitude_mm, "squeeze_amplitude_mm")
        dz = _require_finite_float(self.vertical_micro_lift_mm, "vertical_micro_lift_mm")
        period = _require_non_bool_int(self.probe_period_steps, "probe_period_steps", minimum=2)
        if period % 2 != 0:
            raise ContractViolationError(
                f"probe_period_steps must be an even integer >= 2 for paired load/unload symmetry, got {period}"
            )
        sn = _require_finite_float(self.soft_normal_margin_n, "soft_normal_margin_n")
        ss = _require_finite_float(self.soft_shear_margin_n, "soft_shear_margin_n")
        mn = _require_finite_float(self.max_normal_force_n, "max_normal_force_n")
        ms = _require_finite_float(self.max_shear_force_n, "max_shear_force_n")
        if not (0.0 < sq <= ACTION_SQUEEZE_MAX_MM):
            raise ContractViolationError(
                f"squeeze_amplitude_mm must be in (0, {ACTION_SQUEEZE_MAX_MM}], got {sq}"
            )
        if not (0.0 <= dz <= ACTION_ARM_DZ_MAX_MM):
            raise ContractViolationError(
                f"vertical_micro_lift_mm must be in [0, {ACTION_ARM_DZ_MAX_MM}], got {dz}"
            )
        if not (0.0 < sn <= mn):
            raise ContractViolationError("soft_normal_margin_n must be in (0, max_normal_force_n]")
        if not (0.0 < ss <= ms):
            raise ContractViolationError("soft_shear_margin_n must be in (0, max_shear_force_n]")

    @property
    def config_sha256(self) -> str:
        return _canonical_sha256(
            {
                "arm_id": self.arm_id,
                "controller_version": self.controller_version,
                "squeeze_amplitude_mm": float(self.squeeze_amplitude_mm),
                "vertical_micro_lift_mm": float(self.vertical_micro_lift_mm),
                "probe_period_steps": int(self.probe_period_steps),
                "soft_normal_margin_n": float(self.soft_normal_margin_n),
                "soft_shear_margin_n": float(self.soft_shear_margin_n),
                "max_normal_force_n": float(self.max_normal_force_n),
                "max_shear_force_n": float(self.max_shear_force_n),
            }
        )


class BaseProbeController(ABC):
    """Shared contract for P0 passive and P1 active probing controllers."""

    def __init__(
        self,
        *,
        arm_id: str,
        controller_version: str,
        config_sha256: str,
        safety_validator: Optional[ProbeSafetyValidator] = None,
    ) -> None:
        self.arm_id = arm_id
        self.controller_version = controller_version
        self.config_sha256 = config_sha256
        self.safety_validator = safety_validator or ProbeSafetyValidator()
        self.stopped: bool = False
        self.halt_reason: Optional[str] = None
        self.probe_contaminated: bool = False
        self.first_slip_timestamp: Optional[int] = None
        self._action_history: List[ControllerActionRecord] = []

    @property
    def action_history(self) -> Tuple[ControllerActionRecord, ...]:
        return tuple(self._action_history)

    @abstractmethod
    def _compute_raw_action(
        self,
        latest_state: np.ndarray,
        current_timestamp: int,
        safety: SafetyCheckResult,
    ) -> np.ndarray:
        """Deterministically computes a candidate 5D action from current pre-decision state."""

    def _halt(self, reason: str) -> None:
        self.stopped = True
        self.halt_reason = reason

    def select_action_from_observation(
        self,
        observations: Union[ControllerObservation, Sequence[ControllerObservation]],
        decision_timestamp: int,
    ) -> np.ndarray:
        """Selects and validates a 5D action from typed ControllerObservation(s) in `0..t_dec`."""
        if self.stopped:
            raise ContractViolationError(
                f"Controller {self.arm_id} is stopped and cannot emit further actions: {self.halt_reason}"
            )

        t_dec = _require_non_bool_int(decision_timestamp, "decision_timestamp", minimum=0)
        obs_seq = [observations] if isinstance(observations, ControllerObservation) else list(observations)
        if not obs_seq:
            self._halt("Empty observation sequence")
            raise ContractViolationError("observations cannot be empty")

        parsed_ts: List[int] = []
        for idx, item in enumerate(obs_seq):
            if not isinstance(item, ControllerObservation):
                self._halt(f"Invalid observation object at index {idx}")
                raise ContractViolationError(
                    f"observations[{idx}] must be a ControllerObservation, got {type(item).__name__}"
                )
            ts = item.timestamp
            if parsed_ts and ts <= parsed_ts[-1]:
                self._halt(f"Non-monotonic observation timestamp {ts} <= {parsed_ts[-1]}")
                raise ContractViolationError(
                    f"observation timestamps must be strictly increasing, got {ts} after {parsed_ts[-1]}"
                )
            if ts > t_dec:
                self._halt(f"Future observation leakage: timestamp {ts} > decision_timestamp {t_dec}")
                raise ContractViolationError(
                    f"Future observation leakage: observation timestamp {ts} > decision_timestamp {t_dec}"
                )
            parsed_ts.append(ts)

        latest = obs_seq[-1]
        return self._validate_and_emit(
            latest_state=latest.state,
            current_ts=latest.timestamp,
            finger_ft=latest.finger_ft,
        )

    def select_action(
        self,
        observation_history: Any,
        observation_timestamps: Optional[Sequence[int]] = None,
        decision_timestamp: Optional[int] = None,
        finger_ft: Any = None,
    ) -> np.ndarray:
        """Unified action selection supporting ControllerObservation(s) or raw arrays + mandatory finger_ft.

        Fail-closed: missing or invalid shear-force measurements immediately stop the controller
        and raise ContractViolationError.
        """
        if isinstance(observation_history, ControllerObservation) or (
            isinstance(observation_history, Sequence)
            and not isinstance(observation_history, np.ndarray)
            and len(observation_history) > 0
            and isinstance(observation_history[0], ControllerObservation)
        ):
            t_dec_arg = (
                observation_timestamps
                if isinstance(observation_timestamps, (int, np.integer)) and not isinstance(observation_timestamps, bool)
                else decision_timestamp
            )
            if t_dec_arg is None:
                self._halt("decision_timestamp is required")
                raise ContractViolationError("decision_timestamp is required")
            return self.select_action_from_observation(observation_history, int(t_dec_arg))

        if self.stopped:
            raise ContractViolationError(
                f"Controller {self.arm_id} is stopped and cannot emit further actions: {self.halt_reason}"
            )
        if decision_timestamp is None:
            self._halt("decision_timestamp is required")
            raise ContractViolationError("decision_timestamp is required")
        if observation_timestamps is None:
            self._halt("observation_timestamps is required")
            raise ContractViolationError("observation_timestamps is required")

        t_dec = _require_non_bool_int(decision_timestamp, "decision_timestamp", minimum=0)
        obs = np.asarray(observation_history, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[0] == 0 or obs.shape[1] != COMPLIANT_PRELIFT_STATE_DIM:
            self._halt(f"Invalid observation_history shape {obs.shape}")
            raise ContractViolationError(
                f"observation_history must have shape (T, {COMPLIANT_PRELIFT_STATE_DIM}) with T >= 1, got {obs.shape}"
            )
        if len(observation_timestamps) != obs.shape[0]:
            self._halt("observation_timestamps length mismatch")
            raise ContractViolationError(
                f"observation_timestamps length ({len(observation_timestamps)}) != obs steps ({obs.shape[0]})"
            )

        parsed_ts: List[int] = []
        for idx, raw_ts in enumerate(observation_timestamps):
            ts = _require_non_bool_int(raw_ts, f"observation_timestamps[{idx}]", minimum=0)
            if parsed_ts and ts <= parsed_ts[-1]:
                self._halt(f"Non-monotonic observation timestamp {ts} <= {parsed_ts[-1]}")
                raise ContractViolationError(
                    f"observation_timestamps must be strictly increasing, got {ts} after {parsed_ts[-1]}"
                )
            if ts > t_dec:
                self._halt(f"Future observation leakage: {ts} > {t_dec}")
                raise ContractViolationError(
                    f"Future observation leakage: observation timestamp {ts} > decision_timestamp {t_dec}"
                )
            parsed_ts.append(ts)

        return self._validate_and_emit(
            latest_state=obs[-1],
            current_ts=parsed_ts[-1],
            finger_ft=finger_ft,
        )

    def _validate_and_emit(
        self,
        *,
        latest_state: np.ndarray,
        current_ts: int,
        finger_ft: Any,
    ) -> np.ndarray:
        if self._action_history and current_ts <= self._action_history[-1].step_timestamp:
            reason = f"Non-monotonic controller step {current_ts} <= previous {self._action_history[-1].step_timestamp}"
            self._halt(reason)
            raise ContractViolationError(reason)

        try:
            safety = self.safety_validator.check_state_safety(latest_state, finger_ft)
        except ContractViolationError as exc:
            self._halt(str(exc))
            raise

        if safety.probe_contaminated:
            self.probe_contaminated = True
            if self.first_slip_timestamp is None:
                self.first_slip_timestamp = current_ts
        if not safety.safe:
            self._halt(str(safety.violation_reason))
            raise ContractViolationError(f"Controller {self.arm_id} halted: {safety.violation_reason}")

        raw_action = self._compute_raw_action(latest_state, current_ts, safety)
        validated = self.safety_validator.validate_action(raw_action)
        self._action_history.append(
            ControllerActionRecord(
                step_timestamp=current_ts,
                arm_id=self.arm_id,
                action=tuple(float(x) for x in validated.tolist()),
                max_normal_force_n=safety.max_normal_force_n,
                max_shear_force_n=safety.max_shear_force_n,
                max_slip_vel_mps=safety.max_slip_vel_mps,
                probe_contaminated=self.probe_contaminated,
            )
        )
        return validated


class P0PassiveHoldController(BaseProbeController):
    """P0 baseline controller: holds current grasp without intentional active probing."""

    def __init__(self, config: Optional[P0PassiveHoldConfig] = None) -> None:
        self.config = config or P0PassiveHoldConfig()
        super().__init__(
            arm_id=self.config.arm_id,
            controller_version=self.config.controller_version,
            config_sha256=self.config.config_sha256,
            safety_validator=ProbeSafetyValidator(
                max_normal_force_n=self.config.max_normal_force_n,
                max_shear_force_n=self.config.max_shear_force_n,
            ),
        )

    def _compute_raw_action(
        self,
        latest_state: np.ndarray,
        current_timestamp: int,
        safety: SafetyCheckResult,
    ) -> np.ndarray:
        return np.zeros(COMPLIANT_PRELIFT_ACTION_DIM, dtype=np.float32)


class P1SafeActiveProbeController(BaseProbeController):
    """P1 active controller: deterministic, bounded, reversible squeeze & paired vertical probing."""

    def __init__(self, config: Optional[P1SafeActiveProbeConfig] = None) -> None:
        self.config = config or P1SafeActiveProbeConfig()
        self._cumulative_vertical_cmd_mm: float = 0.0
        super().__init__(
            arm_id=self.config.arm_id,
            controller_version=self.config.controller_version,
            config_sha256=self.config.config_sha256,
            safety_validator=ProbeSafetyValidator(
                max_normal_force_n=self.config.max_normal_force_n,
                max_shear_force_n=self.config.max_shear_force_n,
            ),
        )

    @property
    def cumulative_vertical_command_mm(self) -> float:
        return float(self._cumulative_vertical_cmd_mm)

    def _compute_raw_action(
        self,
        latest_state: np.ndarray,
        current_timestamp: int,
        safety: SafetyCheckResult,
    ) -> np.ndarray:
        period = self.config.probe_period_steps
        half_period = period // 2
        phase_idx = current_timestamp % period
        phase = float(phase_idx) / float(period)
        sq_wave = float(np.sin(2.0 * np.pi * phase))

        # Attenuate squeeze when approaching soft normal-force margin so Fn stays safely <= 20 N.
        if safety.max_normal_force_n >= self.config.soft_normal_margin_n:
            squeeze_delta = 0.0 if sq_wave > 0.0 else float(self.config.squeeze_amplitude_mm * sq_wave)
        else:
            squeeze_delta = float(self.config.squeeze_amplitude_mm * sq_wave)

        # Paired loading and unloading vertical perturbations bounded by vertical_micro_lift_mm.
        step_dz = float(self.config.vertical_micro_lift_mm) / float(half_period)
        if phase_idx < half_period:
            if safety.max_shear_force_n < self.config.soft_shear_margin_n:
                remaining_headroom = max(0.0, float(self.config.vertical_micro_lift_mm) - self._cumulative_vertical_cmd_mm)
                arm_dz = float(min(step_dz, remaining_headroom))
            else:
                arm_dz = 0.0
        else:
            arm_dz = -float(min(step_dz, max(0.0, self._cumulative_vertical_cmd_mm)))

        self._cumulative_vertical_cmd_mm = float(self._cumulative_vertical_cmd_mm + arm_dz)
        return np.array(
            [squeeze_delta, squeeze_delta, squeeze_delta, squeeze_delta, arm_dz],
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# 5. Action Trace & Provenance Integrity
# ---------------------------------------------------------------------------


def compute_action_trace_sha256(action_history: Sequence[ControllerActionRecord]) -> str:
    """Computes canonical SHA-256 digest over a controller's action history."""
    rows = [
        {
            "step_timestamp": int(rec.step_timestamp),
            "arm_id": str(rec.arm_id),
            "action": [round(float(x), 7) for x in rec.action],
            "probe_contaminated": bool(rec.probe_contaminated),
        }
        for rec in action_history
    ]
    return _canonical_sha256({"action_history": rows})


def verify_controller_decision_trace(
    *,
    controller: BaseProbeController,
    decision_record: FrozenDecisionRecord,
) -> None:
    """Verifies controller action_history and FrozenDecisionRecord describe the exact same trace."""
    if not isinstance(controller, BaseProbeController):
        raise ContractViolationError("controller must be a BaseProbeController")
    if not isinstance(decision_record, FrozenDecisionRecord):
        raise ContractViolationError("decision_record must be a FrozenDecisionRecord")
    if not decision_record.verify_integrity():
        raise ContractViolationError("FrozenDecisionRecord integrity verification failed")

    if decision_record.arm_id != controller.arm_id:
        raise ContractViolationError(
            f"Arm mismatch: decision_record.arm_id={decision_record.arm_id!r} != controller.arm_id={controller.arm_id!r}"
        )
    if decision_record.config_hash != controller.config_sha256:
        raise ContractViolationError(
            "Config hash mismatch between decision_record.config_hash and controller.config_sha256"
        )

    history = controller.action_history
    if len(history) == 0:
        raise ContractViolationError("Controller action_history cannot be empty when building event record")

    ctrl_ts = tuple(int(rec.step_timestamp) for rec in history)
    if ctrl_ts != decision_record.action_timestamps:
        raise ContractViolationError(
            f"Action timestamp mismatch: controller={ctrl_ts} != decision_record={decision_record.action_timestamps}"
        )
    if max(ctrl_ts) > decision_record.decision_timestamp:
        raise ContractViolationError(
            f"Post-decision action detected: max action timestamp {max(ctrl_ts)} > decision_timestamp {decision_record.decision_timestamp}"
        )
    if max(decision_record.observation_timestamps) > decision_record.decision_timestamp:
        raise ContractViolationError(
            "Future observation detected in decision_record.observation_timestamps"
        )

    ctrl_actions = np.asarray([rec.action for rec in history], dtype=np.float32)
    if ctrl_actions.shape != decision_record.action_history.shape:
        raise ContractViolationError(
            f"Action dimension mismatch: controller={ctrl_actions.shape} != decision_record={decision_record.action_history.shape}"
        )
    if not np.allclose(ctrl_actions, decision_record.action_history, atol=1e-6, rtol=0.0):
        raise ContractViolationError(
            "Action value mismatch between controller.action_history and decision_record.action_history"
        )


def build_controller_event_record(
    *,
    decision_record: FrozenDecisionRecord,
    challenge_outcome_record: ChallengeOutcomeRecord,
    controller: BaseProbeController,
    canonical_episode_id: str,
    generator_cluster_id: str,
    seed: int,
    simulator_version: str,
    split: str,
) -> ActiveProbeEventRecord:
    """Builds a provenance-verified ActiveProbeEventRecord with full action-trace verification."""
    if not isinstance(challenge_outcome_record, ChallengeOutcomeRecord):
        raise ContractViolationError("challenge_outcome_record must be a ChallengeOutcomeRecord")

    verify_controller_decision_trace(controller=controller, decision_record=decision_record)

    if challenge_outcome_record.episode_id != decision_record.episode_id:
        raise ContractViolationError("challenge_outcome_record.episode_id != decision_record.episode_id")

    contaminated = bool(decision_record.probe_contaminated or controller.probe_contaminated)
    provenance_hash = compute_active_probe_provenance_hash(
        schema_version=ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
        episode_id=decision_record.episode_id,
        canonical_episode_id=canonical_episode_id,
        scenario_id=decision_record.scenario_id,
        generator_cluster_id=generator_cluster_id,
        seed=seed,
        simulator_version=simulator_version,
        physics_config_sha256=decision_record.physics_config_sha256,
        probe_start_timestamp=decision_record.probe_start_timestamp,
        decision_timestamp=decision_record.decision_timestamp,
        challenge_start_timestamp=decision_record.challenge_start_timestamp,
        first_observable_slip_timestamp=challenge_outcome_record.first_observable_slip_timestamp,
        probe_contaminated=contaminated,
        challenge_outcome=challenge_outcome_record.challenge_outcome,
        split=split,
        decision_record_sha256=decision_record.record_sha256,
        controller_arm=controller.arm_id,
        controller_version=controller.controller_version,
        controller_config_sha256=controller.config_sha256,
    )
    return ActiveProbeEventRecord(
        schema_version=ACTIVE_PROBE_DATASET_SCHEMA_VERSION,
        episode_id=decision_record.episode_id,
        canonical_episode_id=canonical_episode_id,
        scenario_id=decision_record.scenario_id,
        generator_cluster_id=generator_cluster_id,
        seed=seed,
        simulator_version=simulator_version,
        physics_config_sha256=decision_record.physics_config_sha256,
        probe_start_timestamp=decision_record.probe_start_timestamp,
        decision_timestamp=decision_record.decision_timestamp,
        challenge_start_timestamp=decision_record.challenge_start_timestamp,
        first_observable_slip_timestamp=challenge_outcome_record.first_observable_slip_timestamp,
        probe_contaminated=contaminated,
        challenge_outcome=challenge_outcome_record.challenge_outcome,
        split=split,
        provenance_hash=provenance_hash,
        decision_record_sha256=decision_record.record_sha256,
        controller_arm=controller.arm_id,
        controller_version=controller.controller_version,
        controller_config_sha256=controller.config_sha256,
    )
