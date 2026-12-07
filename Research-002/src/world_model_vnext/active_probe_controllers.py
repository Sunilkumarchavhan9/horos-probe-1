"""P64.2 Simulator Adapter & Probe Controller Implementation for HOROS PROBE-1.

Provides:
1. Native friction-ramp adapter (`FrictionProfileAdapter`) evaluating
   `constant`, `step`, and `ramp` friction profiles deterministically at each
   step `t`, logging effective friction per timestamp with reproducible
   provenance, and explicitly reporting that `CompliantPreLiftContactEnv`
   does not natively implement continuous friction ramps.
2. Shared safety validation layer (`ProbeSafetyValidator`) enforcing verified
   5D action bounds (`squeeze_mm in [-2.0, 2.0]`, `arm_dz_mm in [-2.0, 5.0]`),
   normal force (`<= 20.0 N`), shear force (`<= 15.0 N`), observable slip
   contamination (`max(|slip_vel|) >= 1e-4 m/s`), and controller stop-on-violation.
3. Matched `P0PassiveHoldController` (`arm="P0"`) and
   `P1SafeActiveProbeController` (`arm="P1"`) sharing a common contract,
   observing only `0..t_dec`, emitting verified 5D actions, and producing
   auditable action histories and deterministic config hashes.
4. Provenance integration helper (`build_controller_event_record`) binding
   controller arm, version, and config SHA-256 into `ActiveProbeEventRecord`.

This module is strictly non-executing: it performs no simulator `step()`
rollouts, no dataset generation, and no model training.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
    PhysicalConditionConfig,
    compute_active_probe_provenance_hash,
)

# Verified CompliantPreLiftContactEnv 5D action bounds (lines 382-399 of compliant_prelift_env.py)
ACTION_SQUEEZE_MIN_MM = -2.0
ACTION_SQUEEZE_MAX_MM = 2.0
ACTION_ARM_DZ_MIN_MM = -2.0
ACTION_ARM_DZ_MAX_MM = 5.0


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
    """Evaluates deterministic effective friction mu(t) for constant, step, or ramp profiles.

    For `ramp` profiles:
        alpha = clip((t - ramp_start) / (ramp_end - ramp_start), 0.0, 1.0)
        mu(t) = mu_start + alpha * (mu_target - mu_start)
    """
    if not isinstance(profile, FrictionProfileSpec):
        raise ContractViolationError("profile must be a FrictionProfileSpec")
    t = _require_non_bool_int(step_timestamp, "step_timestamp", minimum=0)

    if profile.profile_type == "constant":
        return float(profile.initial_mu)
    if profile.profile_type == "step":
        transition = int(profile.transition_step)  # validated in FrictionProfileSpec.__post_init__
        return float(profile.initial_mu if t < transition else profile.target_mu)
    if profile.profile_type == "ramp":
        r_start = int(profile.ramp_start_step)
        r_end = int(profile.ramp_end_step)
        alpha = float(np.clip((t - r_start) / float(r_end - r_start), 0.0, 1.0))
        return float(profile.initial_mu + alpha * (profile.target_mu - profile.initial_mu))

    raise ContractViolationError(f"Unsupported friction profile_type: {profile.profile_type!r}")


class FrictionProfileAdapter:
    """Deterministic friction-ramp adapter with step-wise provenance logging.

    Explicitly tracks whether `CompliantPreLiftContactEnv` natively supports the
    configured profile (`requires_env_extension = not profile.env_native_supported`).
    """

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
# 2. Safety Constraint Enforcement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyCheckResult:
    safe: bool
    probe_contaminated: bool
    max_normal_force_n: float
    max_shear_force_n: float
    max_slip_vel_mps: float
    violation_reason: Optional[str]


class ProbeSafetyValidator:
    """Enforces P64.2 force, slip-contamination, and 5D action-contract limits."""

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
        finger_shear_forces_n: Optional[Sequence[float]] = None,
    ) -> SafetyCheckResult:
        """Evaluates normal force, shear force, and slip contamination on a 23D state."""
        st = np.asarray(state, dtype=np.float64)
        if st.shape != (COMPLIANT_PRELIFT_STATE_DIM,):
            raise ContractViolationError(
                f"Expected state shape ({COMPLIANT_PRELIFT_STATE_DIM},), got {st.shape}"
            )
        if not np.all(np.isfinite(st)):
            raise ContractViolationError("State contains NaN or Inf")

        fn_vals = st[NORMAL_FORCE_STATE_SLICE]
        max_fn = float(np.max(np.abs(fn_vals)))

        if finger_shear_forces_n is not None:
            ft_arr = np.asarray(finger_shear_forces_n, dtype=np.float64)
            if ft_arr.ndim != 1 or ft_arr.size == 0 or not np.all(np.isfinite(ft_arr)):
                raise ContractViolationError("finger_shear_forces_n must be a finite non-empty 1D sequence")
            max_ft = float(np.max(np.abs(ft_arr)))
        else:
            max_ft = 0.0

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
            max_slip_vel_mps=max_slip,
            violation_reason=reason,
        )


# ---------------------------------------------------------------------------
# 3. Shared Controller Contract & P0 / P1 Controllers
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
    controller_version: str = "p1_safe_active_probe_v1.0"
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
        _require_non_bool_int(self.probe_period_steps, "probe_period_steps", minimum=2)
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

    def select_action(
        self,
        observation_history: np.ndarray,
        observation_timestamps: Sequence[int],
        decision_timestamp: int,
        finger_shear_forces_n: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Selects and validates a 5D action using strictly `0..t_dec` observations."""
        if self.stopped:
            raise ContractViolationError(
                f"Controller {self.arm_id} is stopped and cannot emit further actions: {self.halt_reason}"
            )

        t_dec = _require_non_bool_int(decision_timestamp, "decision_timestamp", minimum=0)
        obs = np.asarray(observation_history, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[0] == 0 or obs.shape[1] != COMPLIANT_PRELIFT_STATE_DIM:
            raise ContractViolationError(
                f"observation_history must have shape (T, {COMPLIANT_PRELIFT_STATE_DIM}) with T >= 1, got {obs.shape}"
            )
        if len(observation_timestamps) != obs.shape[0]:
            raise ContractViolationError(
                f"observation_timestamps length ({len(observation_timestamps)}) != obs steps ({obs.shape[0]})"
            )

        parsed_ts: List[int] = []
        for idx, raw_ts in enumerate(observation_timestamps):
            ts = _require_non_bool_int(raw_ts, f"observation_timestamps[{idx}]", minimum=0)
            if parsed_ts and ts <= parsed_ts[-1]:
                raise ContractViolationError(
                    f"observation_timestamps must be strictly increasing, got {ts} after {parsed_ts[-1]}"
                )
            if ts > t_dec:
                raise ContractViolationError(
                    f"Future observation leakage: observation timestamp {ts} > decision_timestamp {t_dec}"
                )
            parsed_ts.append(ts)

        current_ts = parsed_ts[-1]
        if self._action_history and current_ts <= self._action_history[-1].step_timestamp:
            raise ContractViolationError(
                f"Non-monotonic controller step {current_ts} <= previous {self._action_history[-1].step_timestamp}"
            )

        latest_state = obs[-1]
        safety = self.safety_validator.check_state_safety(latest_state, finger_shear_forces_n)
        if safety.probe_contaminated:
            self.probe_contaminated = True
            if self.first_slip_timestamp is None:
                self.first_slip_timestamp = current_ts
        if not safety.safe:
            self.stopped = True
            self.halt_reason = safety.violation_reason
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
        # Verified 5D semantics in CompliantPreLiftContactEnv.step():
        # action[:4] = 0.0 holds radial finger indentation; action[4] = 0.0 commands zero vertical lift.
        return np.zeros(COMPLIANT_PRELIFT_ACTION_DIM, dtype=np.float32)


class P1SafeActiveProbeController(BaseProbeController):
    """P1 active controller: deterministic sub-threshold squeeze & micro-shear probing."""

    def __init__(self, config: Optional[P1SafeActiveProbeConfig] = None) -> None:
        self.config = config or P1SafeActiveProbeConfig()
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
        phase = float(current_timestamp % self.config.probe_period_steps) / float(self.config.probe_period_steps)
        sq_wave = float(np.sin(2.0 * np.pi * phase))

        # Attenuate squeeze when approaching soft normal-force margin so Fn stays safely <= 20 N.
        if safety.max_normal_force_n >= self.config.soft_normal_margin_n:
            squeeze_delta = 0.0 if sq_wave > 0.0 else float(self.config.squeeze_amplitude_mm * sq_wave)
        else:
            squeeze_delta = float(self.config.squeeze_amplitude_mm * sq_wave)

        # Apply small sub-threshold vertical micro-perturbation only while shear force is well below limit.
        half_period = self.config.probe_period_steps // 2
        if safety.max_shear_force_n < self.config.soft_shear_margin_n and (
            current_timestamp % self.config.probe_period_steps
        ) < half_period:
            arm_dz = float(self.config.vertical_micro_lift_mm)
        else:
            arm_dz = 0.0

        action = np.array(
            [squeeze_delta, squeeze_delta, squeeze_delta, squeeze_delta, arm_dz],
            dtype=np.float32,
        )
        return action


# ---------------------------------------------------------------------------
# 4. Provenance Integration
# ---------------------------------------------------------------------------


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
    """Builds a provenance-verified ActiveProbeEventRecord bound to controller metadata."""
    if not isinstance(decision_record, FrozenDecisionRecord):
        raise ContractViolationError("decision_record must be a FrozenDecisionRecord")
    if not isinstance(challenge_outcome_record, ChallengeOutcomeRecord):
        raise ContractViolationError("challenge_outcome_record must be a ChallengeOutcomeRecord")
    if not isinstance(controller, BaseProbeController):
        raise ContractViolationError("controller must be a BaseProbeController")
    if decision_record.arm_id != controller.arm_id:
        raise ContractViolationError(
            f"Arm mismatch: decision_record.arm_id={decision_record.arm_id!r} != controller.arm_id={controller.arm_id!r}"
        )
    if decision_record.config_hash != controller.config_sha256:
        raise ContractViolationError(
            "Config hash mismatch between decision_record.config_hash and controller.config_sha256"
        )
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
