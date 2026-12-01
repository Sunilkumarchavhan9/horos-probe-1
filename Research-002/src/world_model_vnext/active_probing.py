"""HOROS PROBE-1 — Active Physical Probing & System Identification.

Implements two complementary, non-destructive active probing channels and
mathematically defensible physical parameter identification:
1. Path 1: Tangential Micro-Probing
   - Friction identification (distinguishing sticking, lower bound, loading-transition
     incipient slip, gross sliding ratio, and unidentifiable/invalid observations)
   - Incremental compliance kc = ||Delta Fs|| / ||Delta delta|| with synchronized
     measurements and explicit measured vs. commanded-displacement provenance
2. Path 2: Controlled Micro-Lift & Rotational Dynamics
   - Force-balance mass identification (sum F_contact + F_ext + m*g = m*a)
   - Rigid-body rotational inertia tensor identification (tau = I*alpha + omega x (I*omega))
     with rank, condition number, symmetry, PSD, and triangle-inequality checks

All calculations use strictly non-privileged sensory streams with zero ground-truth
leakage and explicit identifiability status reporting.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contact_tokens import CoordinateFrame
from .contracts import ContractViolationError

GRAVITY_MPS2 = 9.80665
MIN_NORMAL_FORCE_FOR_FRICTION_N = 0.1
INCIPIENT_SLIP_MIN_VEL_MPS = 0.001
INCIPIENT_SLIP_MAX_VEL_MPS = 0.01
MIN_DEFORMATION_DELTA_MM = 1e-4
MIN_SHEAR_DELTA_N = 0.01
MIN_EFFECTIVE_GRAVITY_MPS2 = 1.0
MAX_INERTIA_CONDITION_NUMBER = 50.0
MAX_EULER_INERTIA_CONDITION_NUMBER = 1000.0
MIN_CONTACTS_FOR_LIFT_IDENT = 3


class IdentificationStatus(str, enum.Enum):
    """Unified physical parameter identifiability status."""
    IDENTIFIED = "IDENTIFIED"
    LOWER_BOUND = "LOWER_BOUND"
    PRIOR_OR_FALLBACK = "PRIOR_OR_FALLBACK"
    PARTIALLY_IDENTIFIABLE = "PARTIALLY_IDENTIFIABLE"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    INVALID_MEASUREMENT = "INVALID_MEASUREMENT"


@dataclass(frozen=True)
class PhysicalEstimate:
    """Standardized physical parameter identification result contract."""
    value: Any
    unit: str
    status: IdentificationStatus
    uncertainty: Optional[Any]
    uncertainty_note: str
    observation_count: int
    assumptions: Tuple[str, ...]
    validity_checks: Dict[str, bool]
    rejection_reason: Optional[str] = None

    @property
    def is_identified(self) -> bool:
        return self.status == IdentificationStatus.IDENTIFIED


@dataclass(frozen=True)
class InertiaIdentificationResult(PhysicalEstimate):
    """Rigid-body rotational inertia tensor identification result."""
    tensor_3x3: Optional[np.ndarray] = None
    diagonal_inertia: Optional[np.ndarray] = None
    inertia_identifiable: bool = False
    inertia_estimate_status: IdentificationStatus = IdentificationStatus.UNIDENTIFIABLE
    design_matrix_rank: int = 0
    condition_number: float = float("inf")
    eigenvalues: Optional[np.ndarray] = None
    residual_rms_nm: Optional[float] = None


@dataclass
class TangentialProbingResult:
    """Estimates derived from Path 1: Tangential Micro-Probing."""
    friction_coefficients: np.ndarray
    friction_uncertainties: np.ndarray
    local_compliances: np.ndarray
    incipient_slip_ratios: np.ndarray
    stability_margins: np.ndarray
    min_stability_margin: float
    friction_lower_bounds: Optional[np.ndarray] = None
    friction_identifiability: Optional[List[str]] = None
    compliance_identifiable: Optional[np.ndarray] = None
    compliance_uncertainties: Optional[np.ndarray] = None
    deformation_source: str = "COMMANDED_DISPLACEMENT_FALLBACK"
    friction_results: List[PhysicalEstimate] = field(default_factory=list)
    compliance_results: List[PhysicalEstimate] = field(default_factory=list)


@dataclass
class MicroLiftProbingResult:
    """Estimates derived from Path 2: Controlled Micro-Lift."""
    estimated_mass_kg: float
    mass_uncertainty_kg: float
    load_distribution: np.ndarray
    dynamic_inertia_diag: np.ndarray
    lift_identifiable: bool
    identifiability_condition_number: float
    mass_identifiable: bool = False
    inertia_identifiable: bool = False
    inertia_estimate_status: IdentificationStatus = IdentificationStatus.UNIDENTIFIABLE
    mass_result: Optional[PhysicalEstimate] = None
    inertia_result: Optional[InertiaIdentificationResult] = None


def _check_timestamps(
    timestamps_s: Optional[Sequence[float]],
    expected_len: int,
) -> Tuple[bool, Optional[str]]:
    if timestamps_s is None:
        return True, None
    ts = np.asarray(timestamps_s, dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] != expected_len:
        return False, f"Timestamp length {ts.shape} does not match observation count {expected_len}"
    if not np.all(np.isfinite(ts)):
        return False, "Non-finite timestamps detected"
    if expected_len >= 2 and not np.all(np.diff(ts) > 0.0):
        return False, "Timestamps are not strictly increasing (unsynchronized or out-of-order)"
    return True, None


def _validate_rotation_matrix(rot: np.ndarray) -> bool:
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        return False
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4):
        return False
    if not np.isclose(np.linalg.det(r), 1.0, atol=1e-4):
        return False
    return True


def _build_euler_regressor(omega: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Builds the 3T x 6 linear regressor A such that A * theta = tau.

    theta = [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]^T
    Euler rigid-body equation about COM: tau = I * alpha + omega x (I * omega).
    """
    T = omega.shape[0]
    A = np.zeros((3 * T, 6), dtype=np.float64)
    for t in range(T):
        wx, wy, wz = float(omega[t, 0]), float(omega[t, 1]), float(omega[t, 2])
        ax, ay, az = float(alpha[t, 0]), float(alpha[t, 1]), float(alpha[t, 2])
        row = 3 * t
        A[row + 0] = [ax, -wy * wz, wy * wz, ay - wx * wz, az + wx * wy, wy * wy - wz * wz]
        A[row + 1] = [wx * wz, ay, -wx * wz, ax + wy * wz, wz * wz - wx * wx, az - wx * wy]
        A[row + 2] = [-wx * wy, wx * wy, az, wx * wx - wy * wy, ax - wy * wz, ay + wx * wz]
    return A


class ActivePhysicalProbingEstimator:
    """Online estimator for Path 1 (tangential) and Path 2 (mass & inertia) physical parameters."""

    def __init__(
        self,
        nominal_compliance_n_per_mm: float = 2.5,
        default_min_friction: float = 0.2,
        default_max_friction: float = 1.2,
    ):
        self.nominal_compliance = nominal_compliance_n_per_mm
        self.default_min_friction = default_min_friction
        self.default_max_friction = default_max_friction

    # ==========================================================================
    # Workstream A: History-Aware Friction Identification
    # ==========================================================================

    def identify_friction(
        self,
        normal_forces: np.ndarray,
        shear_forces: np.ndarray,
        slip_velocities: np.ndarray,
        contact_mask: Optional[np.ndarray] = None,
        timestamps_s: Optional[Sequence[float]] = None,
        synchronized: bool = True,
        max_normal_force_cv: float = 0.15,
        force_noise_std_n: Optional[float] = None,
    ) -> PhysicalEstimate:
        """Identifies single-contact friction from synchronized loading history.

        Requires a controlled tangential loading ramp AND an observed sticking-to-slip
        transition under stable normal load to report IdentificationStatus.IDENTIFIED.
        A low nonzero slip velocity without a prior sticking phase and loading ramp is
        never classified as IDENTIFIED.
        """
        fn_raw = np.asarray(normal_forces, dtype=np.float64)
        fs_raw = np.asarray(shear_forces, dtype=np.float64)
        v_raw = np.asarray(slip_velocities, dtype=np.float64)

        if fn_raw.ndim != 1 or fs_raw.ndim not in (1, 2) or v_raw.ndim not in (1, 2):
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Unsupported array rank for friction identification (expected 1D/2D trajectories).",
                observation_count=0,
                assumptions=("Coulomb dry friction model mu = ||Ft|| / Fn at slip onset",),
                validity_checks={"synchronized": bool(synchronized), "valid_ranks": False},
                rejection_reason="Unsupported input array rank (scalar or >2D)",
            )

        fn_arr = fn_raw
        fs_arr = fs_raw.reshape(-1, 1) if fs_raw.ndim == 1 else fs_raw
        v_arr = v_raw.reshape(-1, 1) if v_raw.ndim == 1 else v_raw

        T = fn_arr.shape[0]
        checks: Dict[str, bool] = {
            "synchronized": bool(synchronized),
            "valid_ranks": True,
            "non_empty": T > 0,
            "shapes_match": fs_arr.shape[0] == T and v_arr.shape[0] == T,
            "finite": bool(np.all(np.isfinite(fn_arr)) and np.all(np.isfinite(fs_arr)) and np.all(np.isfinite(v_arr))),
        }

        if not checks["non_empty"] or not checks["shapes_match"] or not checks["finite"]:
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Invalid, empty, or non-finite force/velocity measurements.",
                observation_count=T,
                assumptions=("Coulomb dry friction model mu = ||Ft|| / Fn at slip onset",),
                validity_checks=checks,
                rejection_reason="Invalid or non-finite measurement arrays",
            )

        ts_ok, ts_err = _check_timestamps(timestamps_s, T)
        checks["timestamps_valid"] = ts_ok
        if not synchronized or not ts_ok:
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Measurements are unsynchronized.",
                observation_count=T,
                assumptions=("Synchronized force and slip velocity streams required",),
                validity_checks=checks,
                rejection_reason=ts_err or "Unsynchronized sensor measurements",
            )

        if contact_mask is not None:
            cmask = np.asarray(contact_mask, dtype=bool).reshape(-1)
            if cmask.shape[0] != T or not np.all(cmask):
                checks["contact_maintained"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="dimensionless",
                    status=IdentificationStatus.UNIDENTIFIABLE,
                    uncertainty=None,
                    uncertainty_note="Contact lost or invalid during observation window.",
                    observation_count=T,
                    assumptions=("Continuous physical contact throughout identification window",),
                    validity_checks=checks,
                    rejection_reason="Contact inactive or lost during loading window",
                )
        checks["contact_maintained"] = True

        if np.any(fn_arr < MIN_NORMAL_FORCE_FOR_FRICTION_N):
            checks["normal_force_sufficient"] = False
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Normal force below minimum threshold (0.1 N); ratio ||Ft||/Fn is ill-conditioned.",
                observation_count=T,
                assumptions=("Fn >= 0.1 N required to avoid division-by-near-zero noise amplification",),
                validity_checks=checks,
                rejection_reason="Near-zero normal force (Fn < 0.1 N)",
            )
        checks["normal_force_sufficient"] = True

        fs_mag = np.linalg.norm(fs_arr, axis=1)
        v_mag = np.linalg.norm(v_arr, axis=1)
        ratios = fs_mag / fn_arr

        # Validate force_noise_std_n if provided (reject negative or non-finite)
        if force_noise_std_n is not None:
            if not np.isfinite(force_noise_std_n) or float(force_noise_std_n) < 0.0:
                checks["snr_sufficient"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="dimensionless",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="force_noise_std_n must be non-negative and finite.",
                    observation_count=T,
                    assumptions=("Valid non-negative sensor noise specification required",),
                    validity_checks=checks,
                    rejection_reason="Invalid negative or non-finite force_noise_std_n",
                )

        # Noise check (explicit or high-frequency normal force jitter)
        mean_fn = float(np.mean(fn_arr))
        if force_noise_std_n is not None and float(force_noise_std_n) > 0.25 * mean_fn:
            checks["snr_sufficient"] = False
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Force sensor noise exceeds 25% of mean normal force.",
                observation_count=T,
                assumptions=("Sensor noise must remain small relative to normal load",),
                validity_checks=checks,
                rejection_reason="Excessive force measurement noise (SNR too low)",
            )
        checks["snr_sufficient"] = True

        # Single or <3 observation fallback: cannot establish controlled loading transition
        if T < 3:
            checks["loading_history_sufficient"] = False
            if v_mag[-1] < INCIPIENT_SLIP_MIN_VEL_MPS:
                return PhysicalEstimate(
                    value=float(ratios[-1]),
                    unit="dimensionless",
                    status=IdentificationStatus.LOWER_BOUND,
                    uncertainty=None,
                    uncertainty_note="Lower bound only (mu >= ||Ft||/Fn); upper bound unconstrained without slip transition.",
                    observation_count=T,
                    assumptions=("Sticking contact establishes only a lower bound on static friction",),
                    validity_checks=checks,
                    rejection_reason="Insufficient loading history (T < 3) for transition detection",
                )
            return PhysicalEstimate(
                value=float(ratios[-1]),
                unit="dimensionless",
                status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Observed force ratio during sliding without loading history; cannot confirm static Coulomb boundary.",
                observation_count=T,
                assumptions=("Kinetic/sliding force ratio only; static friction boundary unverified",),
                validity_checks=checks,
                rejection_reason="No loading history; velocity alone cannot establish incipient slip",
            )
        checks["loading_history_sufficient"] = True

        # Normal-force stability check
        fn_cv = float(np.std(fn_arr) / mean_fn)
        checks["normal_force_stable"] = fn_cv <= max_normal_force_cv
        if not checks["normal_force_stable"]:
            return PhysicalEstimate(
                value=None,
                unit="dimensionless",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note=f"Unstable normal force (CV={fn_cv:.3f} > {max_normal_force_cv}); transition confounded.",
                observation_count=T,
                assumptions=("Quasi-steady normal force during tangential loading ramp",),
                validity_checks=checks,
                rejection_reason=f"Unstable normal force (CV={fn_cv:.3f})",
            )

        # Check for sticking phase followed by incipient slip onset under increasing tangential load
        sticking_indices = np.where(v_mag < INCIPIENT_SLIP_MIN_VEL_MPS)[0]
        incipient_indices = np.where(
            (v_mag >= INCIPIENT_SLIP_MIN_VEL_MPS) & (v_mag <= INCIPIENT_SLIP_MAX_VEL_MPS)
        )[0]
        gross_indices = np.where(v_mag > INCIPIENT_SLIP_MAX_VEL_MPS)[0]

        if len(sticking_indices) == 0 and len(gross_indices) > 0 and len(incipient_indices) == 0:
            checks["observed_transition"] = False
            mean_k = float(np.mean(ratios[gross_indices]))
            std_k = float(np.std(ratios[gross_indices])) if len(gross_indices) > 1 else None
            return PhysicalEstimate(
                value=mean_k,
                unit="dimensionless",
                status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
                uncertainty=std_k,
                uncertainty_note=(
                    "Gross sliding kinetic friction ratio only; assumes steady dry Coulomb sliding and "
                    "does not directly identify static friction mu_s."
                ),
                observation_count=T,
                assumptions=(
                    "Steady kinetic sliding regime (v_slip > 0.01 m/s)",
                    "Measured ||Ft||/Fn reflects kinetic ratio, not necessarily static breakaway friction",
                ),
                validity_checks=checks,
                rejection_reason="Gross sliding observed without sticking-to-incipient-slip transition",
            )

        if len(sticking_indices) > 0 and len(incipient_indices) > 0:
            # Require an uninterrupted sticking segment immediately before candidate onset
            for cand in incipient_indices:
                first_inc = int(cand)
                if first_inc < 1 or v_mag[first_inc - 1] >= INCIPIENT_SLIP_MIN_VEL_MPS:
                    continue
                # Walk backwards through contiguous sticking samples immediately before first_inc
                stick_start = first_inc - 1
                while stick_start > 0 and v_mag[stick_start - 1] < INCIPIENT_SLIP_MIN_VEL_MPS:
                    stick_start -= 1
                t0 = stick_start
                delta_ft = float(fs_mag[first_inc] - fs_mag[t0])
                delta_r = float(ratios[first_inc] - ratios[t0])
                # Check tangential loading monotonicity/noise against force jitter
                ramp_diffs = np.diff(fs_mag[t0 : first_inc + 1])
                jitter_ratio = float(np.std(ramp_diffs) / max(abs(delta_ft), 1e-6)) if len(ramp_diffs) >= 2 else 0.0
                if delta_ft >= 0.05 and delta_r >= 0.02 and jitter_ratio <= 0.75:
                    checks["observed_transition"] = True
                    checks["controlled_tangential_ramp"] = True
                    checks["timestamps_supplied"] = timestamps_s is not None
                    mu_hat = float(ratios[first_inc])
                    if timestamps_s is None:
                        return PhysicalEstimate(
                            value=mu_hat,
                            unit="dimensionless",
                            status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
                            uncertainty=None,
                            uncertainty_note=(
                                "Transition observed, but finite strictly-increasing timestamps are required "
                                "before returning IDENTIFIED."
                            ),
                            observation_count=T,
                            assumptions=("Synchronized finite timestamps required for identified friction",),
                            validity_checks=checks,
                            rejection_reason="Missing timestamps_s for identified friction transition",
                        )
                    if force_noise_std_n is not None:
                        # First-order error propagation for mu = Ft / Fn
                        unc = float(force_noise_std_n * np.hypot(1.0 / fn_arr[first_inc], mu_hat / fn_arr[first_inc]))
                        note = "First-order uncertainty propagated from provided force sensor noise std."
                    else:
                        unc = None
                        note = "Identified at observed sticking-to-slip onset; statistical CI requires sensor noise covariance."
                    return PhysicalEstimate(
                        value=mu_hat,
                        unit="dimensionless",
                        status=IdentificationStatus.IDENTIFIED,
                        uncertainty=unc,
                        uncertainty_note=note,
                        observation_count=T,
                        assumptions=(
                            "Quasi-static tangential ramp reached Coulomb static friction boundary",
                            "Dry Coulomb friction law holds locally at slip onset",
                        ),
                        validity_checks=checks,
                        rejection_reason=None,
                    )

        # Case: All sticking (no slip occurred even if tangential load increased)
        if len(incipient_indices) == 0 and len(gross_indices) == 0:
            checks["observed_transition"] = False
            return PhysicalEstimate(
                value=float(np.max(ratios)),
                unit="dimensionless",
                status=IdentificationStatus.LOWER_BOUND,
                uncertainty=None,
                uncertainty_note="Lower bound only: contact remained sticking; true mu >= max(||Ft||/Fn).",
                observation_count=T,
                assumptions=("Sticking contact proves mu >= observed tangential traction ratio",),
                validity_checks=checks,
                rejection_reason="No slip transition observed; friction boundary not reached",
            )

        # Case: Sliding without uninterrupted sticking-to-slipping transition under controlled ramp
        checks["observed_transition"] = False
        sliding_mask = v_mag >= INCIPIENT_SLIP_MIN_VEL_MPS
        sliding_ratios = ratios[sliding_mask] if np.any(sliding_mask) else ratios
        has_gross = bool(np.any(v_mag > INCIPIENT_SLIP_MAX_VEL_MPS))
        slide_desc = "gross sliding" if has_gross else "slow sliding"
        return PhysicalEstimate(
            value=float(np.mean(sliding_ratios)),
            unit="dimensionless",
            status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
            uncertainty=None,
            uncertainty_note=(
                f"Observed {slide_desc} force ratio across sliding samples without an uninterrupted "
                "sticking-to-incipient-slip transition; cannot be claimed as identified static friction."
            ),
            observation_count=T,
            assumptions=("Velocity threshold alone does not establish static friction boundary",),
            validity_checks=checks,
            rejection_reason=f"{slide_desc.capitalize()} without uninterrupted sticking-to-slip transition",
        )

    # ==========================================================================
    # Workstream E: Synchronized Incremental Compliance Identification
    # ==========================================================================

    def identify_compliance(
        self,
        shear_forces: np.ndarray,
        measured_deformations: Optional[np.ndarray] = None,
        commanded_displacements: Optional[np.ndarray] = None,
        contact_mask: Optional[np.ndarray] = None,
        timestamps_s: Optional[Sequence[float]] = None,
        synchronized: bool = True,
    ) -> PhysicalEstimate:
        """Identifies incremental tangential stiffness kc = ||Delta Fs|| / ||Delta delta|| (N/mm).

        Requires >= 2 synchronized observations and never reports a single snapshot
        as identified incremental stiffness.
        """
        fs_raw = np.asarray(shear_forces, dtype=np.float64)
        uses_measured = measured_deformations is not None
        disp_raw = measured_deformations if uses_measured else commanded_displacements

        if fs_raw.ndim not in (1, 2):
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Unsupported shear_forces array rank for compliance identification.",
                observation_count=0,
                assumptions=("Incremental stiffness requires 1D/2D force trajectory",),
                validity_checks={"synchronized": bool(synchronized), "valid_ranks": False},
                rejection_reason="Unsupported shear_forces array rank",
            )

        fs_arr = fs_raw.reshape(-1, 1) if fs_raw.ndim == 1 else fs_raw
        T = fs_arr.shape[0]

        checks: Dict[str, bool] = {
            "synchronized": bool(synchronized),
            "multi_step_increment": T >= 2,
            "has_displacement_signal": disp_raw is not None,
            "measured_deformation": uses_measured,
        }

        if not synchronized:
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Unsynchronized force and deformation streams.",
                observation_count=T,
                assumptions=("Synchronized force and deformation measurements required",),
                validity_checks=checks,
                rejection_reason="Unsynchronized measurements",
            )

        ts_ok, ts_err = _check_timestamps(timestamps_s, T)
        checks["timestamps_valid"] = ts_ok
        if not ts_ok:
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Invalid or non-monotonic timestamps.",
                observation_count=T,
                assumptions=("Strictly increasing synchronized timestamps required",),
                validity_checks=checks,
                rejection_reason=ts_err,
            )

        if disp_raw is None:
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Neither measured deformation nor commanded displacement provided.",
                observation_count=T,
                assumptions=("Deformation measurement required for stiffness estimation",),
                validity_checks=checks,
                rejection_reason="Missing deformation and displacement signals",
            )

        disp_raw_arr = np.asarray(disp_raw, dtype=np.float64)
        if disp_raw_arr.ndim not in (1, 2):
            checks["valid_ranks"] = False
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Unsupported displacement/deformation array rank.",
                observation_count=T,
                assumptions=("Aligned 1D/2D trajectories required",),
                validity_checks=checks,
                rejection_reason="Unsupported displacement/deformation array rank",
            )
        disp_arr = disp_raw_arr.reshape(-1, 1) if disp_raw_arr.ndim == 1 else disp_raw_arr

        if disp_arr.shape[0] != T or not np.all(np.isfinite(fs_arr)) or not np.all(np.isfinite(disp_arr)):
            checks["finite_and_aligned"] = False
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Mismatched or non-finite force/deformation arrays.",
                observation_count=T,
                assumptions=("Aligned finite arrays required",),
                validity_checks=checks,
                rejection_reason="Array shape mismatch or non-finite values",
            )
        checks["finite_and_aligned"] = True

        if T < 2:
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Single snapshot cannot distinguish preload from incremental stiffness.",
                observation_count=T,
                assumptions=("Incremental stiffness requires >= 2 synchronized steps",),
                validity_checks=checks,
                rejection_reason="Insufficient observations (single snapshot cannot identify incremental stiffness)",
            )

        if contact_mask is not None:
            cmask = np.asarray(contact_mask, dtype=bool).reshape(-1)
            if cmask.shape[0] != T or not np.all(cmask):
                checks["contact_maintained"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="N/mm",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Contact lost during deformation increment.",
                    observation_count=T,
                    assumptions=("Continuous contact required across increment",),
                    validity_checks=checks,
                    rejection_reason="Contact lost during measurement sequence",
                )
        checks["contact_maintained"] = True

        d_fs = np.linalg.norm(np.diff(fs_arr, axis=0), axis=1)
        d_delta = np.linalg.norm(np.diff(disp_arr, axis=0), axis=1)
        valid_steps = (d_delta >= MIN_DEFORMATION_DELTA_MM) & (d_fs >= MIN_SHEAR_DELTA_N)
        checks["sufficient_excitation"] = bool(np.any(valid_steps))

        if not checks["sufficient_excitation"]:
            return PhysicalEstimate(
                value=None,
                unit="N/mm",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Near-zero deformation or force increment; stiffness is unidentifiable.",
                observation_count=T,
                assumptions=("||Delta delta|| >= 1e-4 mm and ||Delta Fs|| >= 0.01 N required",),
                validity_checks=checks,
                rejection_reason="Near-zero displacement or shear force increment",
            )

        dx_v = d_delta[valid_steps]
        df_v = d_fs[valid_steps]
        kc_hat = float(np.dot(dx_v, df_v) / np.dot(dx_v, dx_v))

        # Check linearity over valid increments when >= 2 increments exist
        linearity_r2: Optional[float] = None
        std_err: Optional[float] = None
        if len(dx_v) >= 2:
            residuals = df_v - kc_hat * dx_v
            ss_res = float(np.sum(residuals ** 2))
            ss_tot = float(np.sum((df_v - np.mean(df_v)) ** 2))
            linearity_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
            std_err = float(np.sqrt((ss_res / max(len(dx_v) - 1, 1)) / np.dot(dx_v, dx_v)))
            checks["locally_linear"] = linearity_r2 >= 0.70
        else:
            checks["locally_linear"] = True

        if uses_measured and not checks["locally_linear"]:
            status = IdentificationStatus.PARTIALLY_IDENTIFIABLE
            note = (
                f"Nonlinear force-displacement behavior (R^2={linearity_r2:.3f} < 0.70); linear OLS slope "
                "cannot be reported as identified stiffness."
            )
            assumptions = (
                "Linear elastic stiffness assumption failed across measured deformation range",
                "Local secant/tangent stiffness varies with preload/deformation",
            )
            rej = f"Failed linearity check (R^2={linearity_r2:.3f} < 0.70)"
        elif uses_measured:
            status = IdentificationStatus.IDENTIFIED
            note = (
                f"OLS incremental stiffness over {len(dx_v)} step(s); valid only within measured deformation range."
                if std_err is not None
                else "Single two-point increment; statistical SE unavailable (0 residual DOF)."
            )
            assumptions = (
                "Locally linear elastic pad behavior within measured increment range",
                "Zero gross slip confounding measured pad deformation",
            )
            rej = None
        else:
            status = IdentificationStatus.PRIOR_OR_FALLBACK
            note = (
                "Fallback using commanded displacement; includes series robot/transmission compliance "
                "and potential slip."
            )
            assumptions = (
                "COMMANDED_DISPLACEMENT_FALLBACK: assumes negligible actuator compliance and zero slip",
                "Valid only as effective system stiffness within commanded range",
            )
            rej = "Measured pad deformation unavailable; commanded displacement fallback used"

        return PhysicalEstimate(
            value=kc_hat,
            unit="N/mm",
            status=status,
            uncertainty=std_err,
            uncertainty_note=note,
            observation_count=T,
            assumptions=assumptions,
            validity_checks=checks,
            rejection_reason=rej,
        )

    # ==========================================================================
    # Workstream B: Newton Force-Balance Mass Identification
    # ==========================================================================

    def identify_mass(
        self,
        contact_forces: np.ndarray,
        object_accelerations: Optional[np.ndarray],
        gravity_vector: Sequence[float] = (0.0, 0.0, -GRAVITY_MPS2),
        external_forces: Optional[np.ndarray] = None,
        external_forces_observed: bool = True,
        frame: Any = "WORLD",
        sensor_to_world_rotation: Optional[np.ndarray] = None,
        contact_mask: Optional[np.ndarray] = None,
        force_noise_std_n: Optional[float] = None,
    ) -> PhysicalEstimate:
        """Identifies object mass via Newton's second law: sum(F_contact) + F_ext = m * (a - g).

        Explicitly accounts for gravity, sensor coordinate frame, orientation rotation,
        external forces, and least-squares residual error across observations.
        """
        checks: Dict[str, bool] = {
            "has_acceleration": object_accelerations is not None,
            "external_forces_observed": bool(external_forces_observed),
        }

        if object_accelerations is None:
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Object acceleration is required for force-balance mass identification.",
                observation_count=0,
                assumptions=("Newton's second law F_net = m * (a - g)",),
                validity_checks=checks,
                rejection_reason="Missing object acceleration measurement",
            )

        if not external_forces_observed:
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Unobserved external forces render Newton's second law underconstrained.",
                observation_count=0,
                assumptions=("All external forces acting on object must be observed or accounted for",),
                validity_checks=checks,
                rejection_reason="External forces unobserved; mass cannot be uniquely identified",
            )

        frame_str = frame.value if isinstance(frame, CoordinateFrame) else str(frame)
        frame_norm = frame_str.upper()
        if frame_norm not in ("WORLD", "SENSOR_FRAME"):
            checks["frame_valid"] = False
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note=f"Unsupported or unknown force coordinate frame '{frame}'.",
                observation_count=0,
                assumptions=("Forces must be in WORLD frame or rotated from SENSOR_FRAME",),
                validity_checks=checks,
                rejection_reason=f"Invalid coordinate frame '{frame}'",
            )

        if frame_norm == "SENSOR_FRAME":
            if sensor_to_world_rotation is None or not _validate_rotation_matrix(sensor_to_world_rotation):
                checks["frame_valid"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="kg",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Valid 3x3 rotation matrix required to transform SENSOR_FRAME to WORLD.",
                    observation_count=0,
                    assumptions=("Proper SO(3) rotation required for sensor orientation",),
                    validity_checks=checks,
                    rejection_reason="Missing or invalid sensor_to_world_rotation matrix",
                )
            rot = np.asarray(sensor_to_world_rotation, dtype=np.float64)
        else:
            if sensor_to_world_rotation is not None:
                if not _validate_rotation_matrix(sensor_to_world_rotation) or not np.allclose(
                    sensor_to_world_rotation, np.eye(3), atol=1e-4
                ):
                    checks["frame_valid"] = False
                    return PhysicalEstimate(
                        value=None,
                        unit="kg",
                        status=IdentificationStatus.INVALID_MEASUREMENT,
                        uncertainty=None,
                        uncertainty_note="Contradictory non-identity sensor_to_world_rotation supplied for WORLD frame.",
                        observation_count=0,
                        assumptions=("WORLD frame forces must not carry a non-identity sensor rotation",),
                        validity_checks=checks,
                        rejection_reason="Contradictory sensor_to_world_rotation for WORLD frame",
                    )
            rot = np.eye(3, dtype=np.float64)
        checks["frame_valid"] = True

        g_vec = np.asarray(gravity_vector, dtype=np.float64).reshape(-1)
        g_norm = float(np.linalg.norm(g_vec)) if g_vec.shape == (3,) and np.all(np.isfinite(g_vec)) else 0.0
        checks["gravity_valid"] = g_vec.shape == (3,) and bool(np.all(np.isfinite(g_vec))) and (8.0 <= g_norm <= 11.5)
        if not checks["gravity_valid"]:
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Gravity vector must be a finite 3D vector with Earth-like magnitude [8.0, 11.5] m/s^2.",
                observation_count=0,
                assumptions=("Known 3D gravity vector in world frame",),
                validity_checks=checks,
                rejection_reason="Invalid gravity vector",
            )

        f_raw = np.asarray(contact_forces, dtype=np.float64)
        acc_raw = np.asarray(object_accelerations, dtype=np.float64)
        # Normalize shapes to (T, 3) total contact force
        if f_raw.ndim == 2 and f_raw.shape[1] == 3:
            if acc_raw.shape == (3,):
                T = 1
                acc = acc_raw.reshape(1, 3)
                if contact_mask is not None:
                    cm = np.asarray(contact_mask, dtype=bool).reshape(-1)
                    if cm.shape[0] != f_raw.shape[0]:
                        checks["shapes_valid"] = False
                        return PhysicalEstimate(
                            value=None,
                            unit="kg",
                            status=IdentificationStatus.INVALID_MEASUREMENT,
                            uncertainty=None,
                            uncertainty_note="contact_mask length does not match contact_forces.",
                            observation_count=0,
                            assumptions=(),
                            validity_checks=checks,
                            rejection_reason="contact_mask shape mismatch",
                        )
                    f_tot = np.sum(f_raw[cm], axis=0, keepdims=True)
                else:
                    f_tot = np.sum(f_raw, axis=0, keepdims=True)
            elif acc_raw.ndim == 2 and acc_raw.shape[1] == 3:
                T = acc_raw.shape[0]
                if f_raw.shape[0] != T:
                    checks["shapes_valid"] = False
                    return PhysicalEstimate(
                        value=None,
                        unit="kg",
                        status=IdentificationStatus.INVALID_MEASUREMENT,
                        uncertainty=None,
                        uncertainty_note="Contact force and acceleration timestep counts do not match.",
                        observation_count=0,
                        assumptions=(),
                        validity_checks=checks,
                        rejection_reason="Shape mismatch between contact_forces and object_accelerations",
                    )
                f_tot = f_raw
                acc = acc_raw
            else:
                checks["shapes_valid"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="kg",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="object_accelerations must have shape (3,) or (T, 3).",
                    observation_count=0,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid object_accelerations shape",
                )
        elif f_raw.ndim == 3 and f_raw.shape[2] == 3:
            T, N, _ = f_raw.shape
            if acc_raw.shape == (3,):
                acc = np.broadcast_to(acc_raw[None, :], (T, 3))
            elif acc_raw.shape == (T, 3):
                acc = acc_raw
            else:
                checks["shapes_valid"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="kg",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="object_accelerations must have shape (3,) or (T, 3) matching contact_forces.",
                    observation_count=0,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid object_accelerations shape",
                )
            if contact_mask is not None:
                cm = np.asarray(contact_mask, dtype=bool)
                if cm.shape == (N,):
                    cm = np.broadcast_to(cm[None, :], (T, N))
                elif cm.shape != (T, N):
                    checks["shapes_valid"] = False
                    return PhysicalEstimate(
                        value=None,
                        unit="kg",
                        status=IdentificationStatus.INVALID_MEASUREMENT,
                        uncertainty=None,
                        uncertainty_note="contact_mask must have shape (N,) or (T, N).",
                        observation_count=0,
                        assumptions=(),
                        validity_checks=checks,
                        rejection_reason="Invalid contact_mask shape",
                    )
                # Exclude inactive contact entries BEFORE summing so inactive NaNs do not poison active sums
                f_masked = np.where(cm[..., None], f_raw, 0.0)
                f_tot = np.sum(f_masked, axis=1)
            else:
                f_tot = np.sum(f_raw, axis=1)
        else:
            checks["shapes_valid"] = False
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Expected contact_forces shape (N,3), (T,3), or (T,N,3).",
                observation_count=0,
                assumptions=(),
                validity_checks=checks,
                rejection_reason="Invalid contact_forces shape",
            )
        checks["shapes_valid"] = True

        if external_forces is not None:
            f_ext_raw = np.asarray(external_forces, dtype=np.float64)
            if f_ext_raw.shape == (3,):
                f_ext = np.broadcast_to(f_ext_raw[None, :], (T, 3))
            elif f_ext_raw.shape == (1, 3):
                f_ext = np.broadcast_to(f_ext_raw, (T, 3))
            elif f_ext_raw.shape == (T, 3):
                f_ext = f_ext_raw
            else:
                checks["shapes_valid"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="kg",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="external_forces must have shape (3,), (1, 3), or (T, 3).",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid external_forces shape",
                )
        else:
            f_ext = np.zeros((T, 3), dtype=np.float64)

        if not (np.all(np.isfinite(f_tot)) and np.all(np.isfinite(acc)) and np.all(np.isfinite(f_ext))):
            checks["finite"] = False
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Non-finite force or acceleration measurements.",
                observation_count=T,
                assumptions=(),
                validity_checks=checks,
                rejection_reason="Non-finite values in force or acceleration",
            )
        checks["finite"] = True

        # Rotate sensor forces to world frame
        f_world = (rot @ f_tot.T).T + f_ext
        u = acc - g_vec[None, :]  # (T, 3) net inertial acceleration opposing gravity
        u_flat = u.reshape(-1)
        y_flat = f_world.reshape(-1)
        u_energy = float(np.dot(u_flat, u_flat))
        rms_u = float(np.sqrt(u_energy / max(T, 1)))
        checks["effective_acceleration_sufficient"] = rms_u >= MIN_EFFECTIVE_GRAVITY_MPS2

        if not checks["effective_acceleration_sufficient"]:
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Effective acceleration ||a - g|| < 1.0 m/s^2 (free-fall/unexcited); mass unidentifiable.",
                observation_count=T,
                assumptions=("Requires ||a - g|| >= 1.0 m/s^2 for force-balance identifiability",),
                validity_checks=checks,
                rejection_reason="Insufficient effective acceleration ||a - g|| < 1.0 m/s^2",
            )

        m_hat = float(np.dot(u_flat, y_flat) / u_energy)
        if m_hat <= 0.0:
            checks["positive_mass"] = False
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note=f"Estimated mass {m_hat:.4f} kg is non-positive (force/frame sign error).",
                observation_count=T,
                assumptions=("Physical mass must be strictly positive",),
                validity_checks=checks,
                rejection_reason=f"Non-positive mass estimate ({m_hat:.4f} kg)",
            )
        checks["positive_mass"] = True

        residuals = y_flat - m_hat * u_flat
        res_norm = float(np.linalg.norm(residuals))
        y_norm = float(np.linalg.norm(y_flat))
        max_abs_res = float(np.max(np.abs(residuals)))
        rms_res = float(np.sqrt(np.mean(residuals ** 2)))

        if force_noise_std_n is not None:
            if not np.isfinite(force_noise_std_n) or float(force_noise_std_n) < 0.0:
                checks["force_balance_consistent"] = False
                return PhysicalEstimate(
                    value=None,
                    unit="kg",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="force_noise_std_n must be non-negative and finite.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid negative or non-finite force_noise_std_n",
                )
            residual_ok = rms_res <= max(3.5 * float(force_noise_std_n), 1e-6)
        else:
            # Grounded against contact force measurement floor (0.25 N) and 15% relative residual
            residual_ok = not ((res_norm / max(y_norm, 1e-9)) > 0.15 and max_abs_res > 0.25)

        checks["force_balance_consistent"] = residual_ok
        if not residual_ok:
            return PhysicalEstimate(
                value=None,
                unit="kg",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note=(
                    f"Unexplained force-balance residual (RMS={rms_res:.3f} N, max={max_abs_res:.3f} N) "
                    "exceeds measurement-noise bound; unmodeled external force or frame error."
                ),
                observation_count=T,
                assumptions=("Rigid-body Newton force balance sum(F_contact) + F_ext = m * (a - g)",),
                validity_checks=checks,
                rejection_reason=f"Unexplained force-balance residual (max={max_abs_res:.3f} N)",
            )

        dof = 3 * T - 1
        if T >= 2 and dof > 0:
            s2 = float(np.dot(residuals, residuals) / dof)
            sigma_m: Optional[float] = float(np.sqrt(s2 / u_energy))
            note = f"OLS standard error across {T} synchronized 3D force-balance observations ({dof} DOF)."
        else:
            sigma_m = None
            note = "Single-timestep estimate; statistical uncertainty requires >= 2 independent observations."

        return PhysicalEstimate(
            value=m_hat,
            unit="kg",
            status=IdentificationStatus.IDENTIFIED,
            uncertainty=sigma_m,
            uncertainty_note=note,
            observation_count=T,
            assumptions=(
                "Rigid-body Newton force balance sum(F_contact) + F_ext = m * (a - g)",
                f"Forces expressed in {frame_norm} frame and aligned to WORLD",
            ),
            validity_checks=checks,
            rejection_reason=None,
        )

    # ==========================================================================
    # Workstream C: Rigid-Body Euler Inertia Tensor Identification
    # ==========================================================================

    def identify_inertia(
        self,
        angular_velocities: Optional[np.ndarray],
        angular_accelerations: Optional[np.ndarray],
        torques: Optional[np.ndarray] = None,
        contact_forces: Optional[np.ndarray] = None,
        com_relative_positions_m: Optional[np.ndarray] = None,
        geometry_valid_mask: Optional[np.ndarray] = None,
        frame: Any = "COM_RELATIVE",
        synchronized: bool = True,
        max_condition_number: float = MAX_EULER_INERTIA_CONDITION_NUMBER,
    ) -> InertiaIdentificationResult:
        """Identifies the symmetric 3x3 inertia tensor from rigid-body Euler dynamics.

        Equation: tau = I * alpha + omega x (I * omega), linearized in
        theta = [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]^T.

        Requires COM-relative coordinates, synchronized omega/alpha/tau, T >= 2,
        full design-matrix rank (rank == 6), bounded condition number, and physical
        tensor validity (symmetry, positive-semidefiniteness, triangle inequality).
        """
        frame_str = frame.value if isinstance(frame, CoordinateFrame) else str(frame)
        frame_norm = frame_str.upper()
        checks: Dict[str, bool] = {
            "synchronized": bool(synchronized),
            "com_relative_frame": frame_norm in ("COM_RELATIVE", "BODY_COM", "OBJECT_COM"),
            "has_omega": angular_velocities is not None,
            "has_alpha": angular_accelerations is not None,
        }

        if not synchronized:
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Unsynchronized angular kinematics and torque.",
                observation_count=0,
                assumptions=("Synchronized tau, omega, alpha required",),
                validity_checks=checks,
                rejection_reason="Unsynchronized rotational measurements",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
            )

        if not checks["com_relative_frame"]:
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note=f"Frame '{frame}' is not COM-relative; parallel-axis theorem offset required.",
                observation_count=0,
                assumptions=("Euler equation tau = I*alpha + omega x (I*omega) requires COM-relative frame",),
                validity_checks=checks,
                rejection_reason=f"Invalid coordinate frame '{frame}': must be COM_RELATIVE",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
            )

        if angular_velocities is None or angular_accelerations is None:
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Both angular velocity and angular acceleration are required.",
                observation_count=0,
                assumptions=("Euler rotational dynamics require omega and alpha",),
                validity_checks=checks,
                rejection_reason="Missing angular velocity or angular acceleration",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
            )

        omega_raw = np.asarray(angular_velocities, dtype=np.float64)
        alpha_raw = np.asarray(angular_accelerations, dtype=np.float64)
        if (
            omega_raw.ndim not in (1, 2)
            or alpha_raw.ndim not in (1, 2)
            or (omega_raw.ndim == 1 and omega_raw.shape != (3,))
            or (alpha_raw.ndim == 1 and alpha_raw.shape != (3,))
        ):
            checks["finite_kinematics"] = False
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Malformed angular velocity or angular acceleration vector shape.",
                observation_count=0,
                assumptions=(),
                validity_checks=checks,
                rejection_reason="Malformed angular velocity/acceleration vector shape",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
            )

        omega = omega_raw.reshape(1, 3) if omega_raw.ndim == 1 else omega_raw
        alpha = alpha_raw.reshape(1, 3) if alpha_raw.ndim == 1 else alpha_raw
        T = omega.shape[0]

        if alpha.shape != (T, 3) or omega.shape != (T, 3) or not np.all(np.isfinite(omega)) or not np.all(np.isfinite(alpha)):
            checks["finite_kinematics"] = False
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note="Invalid or non-finite angular velocity/acceleration arrays.",
                observation_count=T,
                assumptions=(),
                validity_checks=checks,
                rejection_reason="Invalid angular velocity/acceleration shape or non-finite values",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
            )
        checks["finite_kinematics"] = True

        # Resolve torque vector (direct or from COM-relative lever arms x contact forces)
        if torques is not None:
            tau_raw = np.asarray(torques, dtype=np.float64)
            if tau_raw.ndim not in (1, 2) or (tau_raw.ndim == 1 and tau_raw.shape != (3,)):
                checks["has_valid_torque"] = False
                return InertiaIdentificationResult(
                    value=None,
                    unit="kg*m^2",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Malformed torque vector shape.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Malformed torque vector shape",
                    inertia_identifiable=False,
                    inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                )
            tau = tau_raw.reshape(1, 3) if tau_raw.ndim == 1 else tau_raw
            if tau.shape != (T, 3) or not np.all(np.isfinite(tau)):
                checks["has_valid_torque"] = False
                return InertiaIdentificationResult(
                    value=None,
                    unit="kg*m^2",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Invalid or non-finite torque array.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid torque shape or non-finite values",
                    inertia_identifiable=False,
                    inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                )
            checks["has_valid_torque"] = True
        elif contact_forces is not None and com_relative_positions_m is not None:
            f_c_raw = np.asarray(contact_forces, dtype=np.float64)
            r_c_raw = np.asarray(com_relative_positions_m, dtype=np.float64)
            if (
                f_c_raw.ndim not in (2, 3)
                or r_c_raw.ndim not in (2, 3)
                or f_c_raw.shape[-1] != 3
                or r_c_raw.shape[-1] != 3
            ):
                checks["has_valid_torque"] = False
                return InertiaIdentificationResult(
                    value=None,
                    unit="kg*m^2",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Malformed contact_forces or com_relative_positions_m rank/shape.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid contact_forces or com_relative_positions_m rank",
                    inertia_identifiable=False,
                    inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                )
            f_c = f_c_raw.reshape(1, -1, 3) if f_c_raw.ndim == 2 else f_c_raw
            if f_c.shape[0] != T:
                checks["has_valid_torque"] = False
                return InertiaIdentificationResult(
                    value=None,
                    unit="kg*m^2",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="contact_forces timestep count does not match kinematics.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="contact_forces timestep mismatch",
                    inertia_identifiable=False,
                    inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                )
            if r_c_raw.ndim == 2:
                if r_c_raw.shape != f_c.shape[1:]:
                    checks["has_valid_torque"] = False
                    return InertiaIdentificationResult(
                        value=None,
                        unit="kg*m^2",
                        status=IdentificationStatus.INVALID_MEASUREMENT,
                        uncertainty=None,
                        uncertainty_note="com_relative_positions_m contact count does not match contact_forces.",
                        observation_count=T,
                        assumptions=(),
                        validity_checks=checks,
                        rejection_reason="com_relative_positions_m contact count mismatch",
                        inertia_identifiable=False,
                        inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                    )
                r_c = np.broadcast_to(r_c_raw[None, :, :], f_c.shape)
            else:
                r_c = r_c_raw
            if r_c.shape != f_c.shape or not np.all(np.isfinite(f_c)) or not np.all(np.isfinite(r_c)):
                checks["has_valid_torque"] = False
                return InertiaIdentificationResult(
                    value=None,
                    unit="kg*m^2",
                    status=IdentificationStatus.INVALID_MEASUREMENT,
                    uncertainty=None,
                    uncertainty_note="Invalid contact forces or COM-relative geometry.",
                    observation_count=T,
                    assumptions=(),
                    validity_checks=checks,
                    rejection_reason="Invalid contact_forces or com_relative_positions_m",
                    inertia_identifiable=False,
                    inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                )
            if geometry_valid_mask is not None:
                gmask_raw = np.asarray(geometry_valid_mask, dtype=bool)
                N_contacts = f_c.shape[1]
                if gmask_raw.shape == (N_contacts,):
                    gmask = np.broadcast_to(gmask_raw[None, :], (T, N_contacts))
                elif gmask_raw.shape == (T, N_contacts):
                    gmask = gmask_raw
                else:
                    checks["has_valid_torque"] = False
                    return InertiaIdentificationResult(
                        value=None,
                        unit="kg*m^2",
                        status=IdentificationStatus.INVALID_MEASUREMENT,
                        uncertainty=None,
                        uncertainty_note=f"geometry_valid_mask must have shape ({N_contacts},) or ({T}, {N_contacts}), got {gmask_raw.shape}.",
                        observation_count=T,
                        assumptions=("Explicit geometry validity required per contact and timestep",),
                        validity_checks=checks,
                        rejection_reason=f"Invalid geometry_valid_mask shape {gmask_raw.shape}",
                        inertia_identifiable=False,
                        inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                    )
                if not np.all(gmask):
                    checks["has_valid_torque"] = False
                    return InertiaIdentificationResult(
                        value=None,
                        unit="kg*m^2",
                        status=IdentificationStatus.UNIDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Missing or invalid COM-relative contact geometry prevents torque computation.",
                        observation_count=T,
                        assumptions=("All active contacts require valid COM-relative geometry",),
                        validity_checks=checks,
                        rejection_reason="Missing or invalid COM-relative contact geometry",
                        inertia_identifiable=False,
                        inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
                    )
            tau = np.sum(np.cross(r_c, f_c), axis=1)
            checks["has_valid_torque"] = True
        else:
            checks["has_valid_torque"] = False
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="Applied COM torque (or forces + COM-relative lever arms) is required.",
                observation_count=T,
                assumptions=("Torque about COM is required for Euler inertia identification",),
                validity_checks=checks,
                rejection_reason="Missing torque and/or COM-relative geometry",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
            )

        if T < 2:
            checks["sufficient_observations"] = False
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note="At least 2 independent rotational samples (6 equations) are required for 6 inertia parameters.",
                observation_count=T,
                assumptions=("6-DOF symmetric inertia tensor requires >= 6 independent scalar equations",),
                validity_checks=checks,
                rejection_reason="Insufficient observations (T < 2) for 6-parameter inertia tensor",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
            )
        checks["sufficient_observations"] = True

        # Build 3T x 6 design matrix and evaluate rank / conditioning
        A = _build_euler_regressor(omega, alpha)
        tau_flat = tau.reshape(-1)
        svals = np.linalg.svd(A, compute_uv=False)
        tol = max(A.shape) * np.finfo(np.float64).eps * float(svals[0]) if svals[0] > 0.0 else 0.0
        rank = int(np.sum(svals > max(tol, 1e-10)))
        cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-12 else float("inf")
        checks["full_rank"] = rank == 6
        checks["well_conditioned"] = np.isfinite(cond) and (cond <= max_condition_number)

        if not (checks["full_rank"] and checks["well_conditioned"]):
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.UNIDENTIFIABLE,
                uncertainty=None,
                uncertainty_note=(
                    f"Insufficient rotational excitation: design matrix rank={rank}/6, cond={cond:.2e}."
                ),
                observation_count=T,
                assumptions=("Multi-axis angular velocity/acceleration excitation required for full-rank regressor",),
                validity_checks=checks,
                rejection_reason=f"Insufficient rotational excitation (rank={rank}/6, cond={cond:.2e})",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
                design_matrix_rank=rank,
                condition_number=cond,
            )

        theta, _, _, _ = np.linalg.lstsq(A, tau_flat, rcond=None)
        Ixx, Iyy, Izz, Ixy, Ixz, Iyz = [float(v) for v in theta]
        I_mat = np.array(
            [
                [Ixx, Ixy, Ixz],
                [Ixy, Iyy, Iyz],
                [Ixz, Iyz, Izz],
            ],
            dtype=np.float64,
        )

        # Validate physical rigid-body constraints: symmetry, PSD, triangle inequality
        eigvals = np.linalg.eigvalsh(I_mat)
        is_symmetric = bool(np.allclose(I_mat, I_mat.T, atol=1e-10))
        is_psd = bool(eigvals[0] > 0.0)
        triangle_ok = bool(eigvals[0] + eigvals[1] >= eigvals[2] - 1e-9)
        checks["symmetric"] = is_symmetric
        checks["positive_definite"] = is_psd
        checks["triangle_inequality"] = triangle_ok

        if not (is_symmetric and is_psd and triangle_ok):
            return InertiaIdentificationResult(
                value=None,
                unit="kg*m^2",
                status=IdentificationStatus.INVALID_MEASUREMENT,
                uncertainty=None,
                uncertainty_note=(
                    f"Estimated tensor violates physical inertia constraints (eigenvalues={eigvals})."
                ),
                observation_count=T,
                assumptions=("Physical inertia tensor must be symmetric, positive definite, and satisfy triangle inequality",),
                validity_checks=checks,
                rejection_reason="Nonphysical inertia tensor estimate (violates PSD or triangle inequality)",
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.INVALID_MEASUREMENT,
                design_matrix_rank=rank,
                condition_number=cond,
                eigenvalues=eigvals,
            )

        residuals = A @ theta - tau_flat
        rms_res = float(np.sqrt(np.mean(residuals ** 2)))
        dof = 3 * T - 6
        if dof > 0:
            s2 = float(np.dot(residuals, residuals) / dof)
            cov = s2 * np.linalg.inv(A.T @ A)
            se_theta: Optional[np.ndarray] = np.sqrt(np.maximum(np.diag(cov), 0.0))
            note = f"OLS parameter standard errors over {3 * T} torque equations ({dof} DOF)."
        else:
            se_theta = None
            note = "Exact 6-equation fit (0 residual DOF); statistical SE unavailable."

        return InertiaIdentificationResult(
            value=I_mat,
            unit="kg*m^2",
            status=IdentificationStatus.IDENTIFIED,
            uncertainty=se_theta,
            uncertainty_note=note,
            observation_count=T,
            assumptions=(
                "Rigid-body Euler dynamics tau = I * alpha + omega x (I * omega) about COM",
                "Moments expressed in COM_RELATIVE frame",
            ),
            validity_checks=checks,
            rejection_reason=None,
            tensor_3x3=I_mat,
            diagonal_inertia=np.array([Ixx, Iyy, Izz], dtype=np.float64),
            inertia_identifiable=True,
            inertia_estimate_status=IdentificationStatus.IDENTIFIED,
            design_matrix_rank=rank,
            condition_number=cond,
            eigenvalues=eigvals,
            residual_rms_nm=rms_res,
        )

    # ==========================================================================
    # Legacy-Compatible Path 1 & Path 2 Probing Methods (Updated with P62.3)
    # ==========================================================================

    def estimate_tangential_path(
        self,
        normal_forces: np.ndarray,
        shear_forces: np.ndarray,
        displacements: np.ndarray,
        contact_mask: np.ndarray,
        slip_velocities: Optional[np.ndarray] = None,
        prev_shear_forces: Optional[np.ndarray] = None,
        prev_displacements: Optional[np.ndarray] = None,
        measured_deformations: Optional[np.ndarray] = None,
        prev_measured_deformations: Optional[np.ndarray] = None,
    ) -> TangentialProbingResult:
        """Path 1 tangential micro-probing estimator (preserves P62.1/P62.2 fields + P62.3 results)."""
        N = len(normal_forces)
        mu_est = np.zeros(N, dtype=np.float32)
        mu_lower = np.zeros(N, dtype=np.float32)
        mu_sigma = np.full(N, 1.0, dtype=np.float32)
        kc_est = np.full(N, self.nominal_compliance, dtype=np.float32)
        kc_identifiable = np.zeros(N, dtype=bool)
        kc_sigma = np.full(N, 1.0, dtype=np.float32)
        slip_ratio = np.zeros(N, dtype=np.float32)
        stability_margins = np.zeros(N, dtype=np.float32)
        regimes: List[str] = ["UNIDENTIFIABLE"] * N
        friction_results: List[PhysicalEstimate] = []
        compliance_results: List[PhysicalEstimate] = []

        uses_measured_def = measured_deformations is not None
        has_measured_priors = uses_measured_def and (prev_shear_forces is not None) and (prev_measured_deformations is not None)
        has_fallback_priors = (not uses_measured_def) and (prev_shear_forces is not None) and (prev_displacements is not None)
        has_prev_step = has_measured_priors or has_fallback_priors
        deformation_source = (
            "MEASURED_DEFORMATION" if uses_measured_def else "COMMANDED_DISPLACEMENT_FALLBACK"
        )

        identifiable_mus: List[float] = []
        active_obs_ratios: List[float] = []

        for i in range(N):
            if not contact_mask[i] or float(normal_forces[i]) < MIN_NORMAL_FORCE_FOR_FRICTION_N:
                friction_results.append(
                    PhysicalEstimate(
                        value=None,
                        unit="dimensionless",
                        status=IdentificationStatus.UNIDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Inactive contact or normal force < 0.1 N.",
                        observation_count=1,
                        assumptions=(),
                        validity_checks={"contact_active": bool(contact_mask[i])},
                        rejection_reason="Inactive contact or near-zero normal force",
                    )
                )
                compliance_results.append(
                    PhysicalEstimate(
                        value=None,
                        unit="N/mm",
                        status=IdentificationStatus.UNIDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Inactive contact or normal force < 0.1 N.",
                        observation_count=1,
                        assumptions=(),
                        validity_checks={"contact_active": bool(contact_mask[i])},
                        rejection_reason="Inactive contact or near-zero normal force",
                    )
                )
                continue

            fn = float(normal_forces[i])
            fs_vec = np.asarray(shear_forces[i], dtype=np.float64)
            fs_mag = float(np.linalg.norm(fs_vec))
            obs_ratio = fs_mag / fn
            active_obs_ratios.append(obs_ratio)
            mu_lower[i] = float(obs_ratio)

            v_mag = float(np.linalg.norm(np.asarray(slip_velocities[i], dtype=np.float64))) if slip_velocities is not None else 0.0

            if prev_shear_forces is not None:
                delta_fs_vec = fs_vec - np.asarray(prev_shear_forces[i], dtype=np.float64)
            else:
                delta_fs_vec = fs_vec
            delta_fs_mag = float(np.linalg.norm(delta_fs_vec))

            if uses_measured_def:
                cur_def = np.asarray(measured_deformations[i], dtype=np.float64)
                if prev_measured_deformations is not None:
                    prev_def = np.asarray(prev_measured_deformations[i], dtype=np.float64)
                    delta_def_mag = float(np.linalg.norm(cur_def - prev_def))
                else:
                    delta_def_mag = float(np.linalg.norm(cur_def))
            else:
                cur_disp = np.asarray(displacements[i], dtype=np.float64)
                if prev_displacements is not None:
                    prev_disp = np.asarray(prev_displacements[i], dtype=np.float64)
                    delta_def_mag = float(np.linalg.norm(cur_disp - prev_disp))
                else:
                    delta_def_mag = float(np.linalg.norm(cur_disp))

            if has_prev_step and delta_def_mag >= MIN_DEFORMATION_DELTA_MM and delta_fs_mag >= MIN_SHEAR_DELTA_N:
                raw_kc = float(delta_fs_mag / delta_def_mag)
                kc_est[i] = float(np.clip(raw_kc, 0.01, 1000.0))
                kc_identifiable[i] = True
                base_kc_sigma = 0.05 if uses_measured_def else 0.30
                kc_sigma[i] = float(np.clip(base_kc_sigma / (1.0 + delta_def_mag * 2.0), 0.02, 0.50))
            else:
                raw_kc = float(self.nominal_compliance)
                kc_est[i] = float(self.nominal_compliance)
                kc_identifiable[i] = False
                kc_sigma[i] = 1.0

            # P62.3 honest PhysicalEstimate for compliance (never claim single snapshot as identified!)
            if not has_prev_step:
                compliance_results.append(
                    PhysicalEstimate(
                        value=None,
                        unit="N/mm",
                        status=IdentificationStatus.UNIDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Single-snapshot or partial-prior call without complete prior force & deformation cannot establish incremental stiffness.",
                        observation_count=1,
                        assumptions=("Incremental stiffness requires >= 2 synchronized steps with both prior force and prior deformation",),
                        validity_checks={"multi_step_increment": False},
                        rejection_reason="Missing required prior shear force and/or prior deformation",
                    )
                )
            elif kc_identifiable[i]:
                compliance_results.append(
                    PhysicalEstimate(
                        value=raw_kc,
                        unit="N/mm",
                        status=IdentificationStatus.IDENTIFIED if uses_measured_def else IdentificationStatus.PRIOR_OR_FALLBACK,
                        uncertainty=None,
                        uncertainty_note="Two-point increment; statistical SE unavailable without >= 3 steps.",
                        observation_count=2,
                        assumptions=("Measured pad deformation increment",) if uses_measured_def else ("Commanded displacement fallback",),
                        validity_checks={"multi_step_increment": True, "measured_deformation": uses_measured_def},
                        rejection_reason=None if uses_measured_def else "Commanded displacement fallback used",
                    )
                )
            else:
                compliance_results.append(
                    PhysicalEstimate(
                        value=None,
                        unit="N/mm",
                        status=IdentificationStatus.UNIDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Near-zero deformation or shear increment.",
                        observation_count=2,
                        assumptions=(),
                        validity_checks={"multi_step_increment": True, "sufficient_excitation": False},
                        rejection_reason="Near-zero deformation or shear force increment",
                    )
                )

            if INCIPIENT_SLIP_MIN_VEL_MPS <= v_mag <= INCIPIENT_SLIP_MAX_VEL_MPS:
                regimes[i] = "INCIPIENT_SLIP_IDENTIFIABLE"
                mu_val = float(np.clip(obs_ratio, 0.05, 2.5))
                mu_est[i] = mu_val
                mu_sigma[i] = float(np.clip(0.12 / (1.0 + fn * 2.0), 0.01, 0.15))
                identifiable_mus.append(mu_val)
                friction_results.append(
                    PhysicalEstimate(
                        value=mu_val,
                        unit="dimensionless",
                        status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Single-step velocity threshold only; use identify_friction() with loading history to confirm incipient slip.",
                        observation_count=1,
                        assumptions=("Single-snapshot observation; loading history unverified",),
                        validity_checks={"loading_history_sufficient": False},
                        rejection_reason="No loading history; velocity alone cannot establish Coulomb boundary",
                    )
                )
            elif v_mag > INCIPIENT_SLIP_MAX_VEL_MPS:
                regimes[i] = "GROSS_SLIP"
                mu_val = float(np.clip(obs_ratio, 0.05, 2.5))
                mu_est[i] = mu_val
                mu_sigma[i] = float(np.clip(0.25 / (1.0 + fn * 1.5), 0.05, 0.35))
                friction_results.append(
                    PhysicalEstimate(
                        value=mu_val,
                        unit="dimensionless",
                        status=IdentificationStatus.PARTIALLY_IDENTIFIABLE,
                        uncertainty=None,
                        uncertainty_note="Kinetic sliding ratio only.",
                        observation_count=1,
                        assumptions=("Steady kinetic sliding",),
                        validity_checks={"loading_history_sufficient": False},
                        rejection_reason="Gross sliding ratio only",
                    )
                )
            else:
                regimes[i] = "STICKING_LOWER_BOUND"
                mu_est[i] = float(obs_ratio)
                has_excitation = delta_fs_mag >= MIN_SHEAR_DELTA_N or delta_def_mag >= MIN_DEFORMATION_DELTA_MM
                mu_sigma[i] = float(
                    np.clip(0.45 / (1.0 + fn * 0.25) + 0.15, 0.25, 0.70)
                    if has_excitation
                    else 0.85
                )
                if slip_velocities is None:
                    friction_results.append(
                        PhysicalEstimate(
                            value=None,
                            unit="dimensionless",
                            status=IdentificationStatus.UNIDENTIFIABLE,
                            uncertainty=None,
                            uncertainty_note="Slip velocity was not measured; cannot confirm sticking vs sliding.",
                            observation_count=1,
                            assumptions=("Measured slip velocity required to establish static sticking lower bound",),
                            validity_checks={"slip_measured": False, "observed_transition": False},
                            rejection_reason="Missing slip velocity measurement",
                        )
                    )
                else:
                    friction_results.append(
                        PhysicalEstimate(
                            value=float(obs_ratio),
                            unit="dimensionless",
                            status=IdentificationStatus.LOWER_BOUND,
                            uncertainty=None,
                            uncertainty_note="Sticking contact establishes only lower bound mu >= ||Ft||/Fn.",
                            observation_count=1,
                            assumptions=("Sticking lower bound only",),
                            validity_checks={"slip_measured": True, "observed_transition": False},
                            rejection_reason="Sticking contact; friction boundary not reached",
                        )
                    )

        max_obs_ratio = max(active_obs_ratios) if active_obs_ratios else self.default_min_friction
        shared_mu_ref = (
            float(np.median(identifiable_mus))
            if identifiable_mus
            else float(max(self.default_min_friction, max_obs_ratio * 1.1))
        )

        active_margins: List[float] = []
        for i in range(N):
            if not contact_mask[i] or float(normal_forces[i]) < MIN_NORMAL_FORCE_FOR_FRICTION_N:
                continue
            if regimes[i] in ("INCIPIENT_SLIP_IDENTIFIABLE", "GROSS_SLIP"):
                ratio = 1.0
            else:
                mu_denom = max(shared_mu_ref, float(mu_lower[i]), 1e-4)
                ratio = float(np.clip(float(mu_lower[i]) / mu_denom, 0.0, 1.0))
            slip_ratio[i] = ratio
            stability_margins[i] = 1.0 - ratio
            active_margins.append(float(stability_margins[i]))

        min_sm = float(min(active_margins)) if active_margins else 0.0

        return TangentialProbingResult(
            friction_coefficients=mu_est,
            friction_uncertainties=mu_sigma,
            local_compliances=kc_est,
            incipient_slip_ratios=slip_ratio,
            stability_margins=stability_margins,
            min_stability_margin=min_sm,
            friction_lower_bounds=mu_lower,
            friction_identifiability=regimes,
            compliance_identifiable=kc_identifiable,
            compliance_uncertainties=kc_sigma,
            deformation_source=deformation_source,
            friction_results=friction_results,
            compliance_results=compliance_results,
        )

    def estimate_microlift_path(
        self,
        vertical_forces: np.ndarray,
        vertical_accelerations: Optional[np.ndarray],
        contact_mask: np.ndarray,
        lever_arms: Optional[np.ndarray] = None,
    ) -> MicroLiftProbingResult:
        """Path 2 controlled micro-lift estimator.

        Separates mass_identifiable (force balance) from inertia_identifiable (requires
        rotational excitation tau, omega, alpha via identify_inertia). Mass identification
        is independent of lever-arm rank/conditioning, and missing vertical_accelerations
        is never converted into a measured zero-acceleration observation.
        """
        N = len(vertical_forces)
        mask_arr = np.asarray(contact_mask, dtype=bool)
        active_count = int(np.sum(mask_arr))
        active_fz = [float(vertical_forces[i]) for i in range(N) if mask_arr[i]]
        total_fz = float(sum(active_fz))

        has_accel = vertical_accelerations is not None and np.asarray(vertical_accelerations).size > 0
        if has_accel:
            az_arr = np.asarray(vertical_accelerations, dtype=np.float64)
            if az_arr.shape[0] == N and active_count > 0:
                mean_az = float(np.mean(az_arr[mask_arr]))
            else:
                mean_az = float(np.mean(az_arr))
            accel_for_mass: Optional[np.ndarray] = np.array([0.0, 0.0, mean_az], dtype=np.float64)
        else:
            mean_az = float("nan")
            accel_for_mass = None

        if not has_accel or not np.isfinite(mean_az) or not np.isfinite(total_fz):
            status_err = IdentificationStatus.UNIDENTIFIABLE if not has_accel else IdentificationStatus.INVALID_MEASUREMENT
            reason_err = "Missing vertical acceleration measurement" if not has_accel else "Non-finite vertical force or acceleration"
            mass_err_res = PhysicalEstimate(
                value=None,
                unit="kg",
                status=status_err,
                uncertainty=None,
                uncertainty_note=reason_err,
                observation_count=0 if not has_accel else 1,
                assumptions=("Newton's second law F_net = m * (a - g)",),
                validity_checks={"has_acceleration": has_accel},
                rejection_reason=reason_err,
            )
            return MicroLiftProbingResult(
                estimated_mass_kg=0.0,
                mass_uncertainty_kg=1.0,
                load_distribution=np.zeros(N, dtype=np.float32),
                dynamic_inertia_diag=np.zeros(3, dtype=np.float32),
                lift_identifiable=False,
                identifiability_condition_number=float("inf"),
                mass_identifiable=False,
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
                mass_result=mass_err_res,
            )

        effective_accel = GRAVITY_MPS2 + mean_az
        if (
            active_count < MIN_CONTACTS_FOR_LIFT_IDENT
            or total_fz <= 0.05
            or abs(effective_accel) < MIN_EFFECTIVE_GRAVITY_MPS2
            or effective_accel <= 0.0
        ):
            return MicroLiftProbingResult(
                estimated_mass_kg=0.0,
                mass_uncertainty_kg=1.0,
                load_distribution=np.zeros(N, dtype=np.float32),
                dynamic_inertia_diag=np.zeros(3, dtype=np.float32),
                lift_identifiable=False,
                identifiability_condition_number=float("inf"),
                mass_identifiable=False,
                inertia_identifiable=False,
                inertia_estimate_status=IdentificationStatus.UNIDENTIFIABLE,
            )

        # Mass identification runs independently of lever-arm rank/conditioning
        forces_3d = np.zeros((N, 3), dtype=np.float64)
        forces_3d[:, 2] = np.asarray(vertical_forces, dtype=np.float64)
        mass_res = self.identify_mass(
            contact_forces=forces_3d,
            object_accelerations=accel_for_mass,
            contact_mask=mask_arr,
        )
        m_hat = float(mass_res.value) if mass_res.value is not None else 0.0

        # Evaluate lever-arm geometry conditioning ONLY for inertia proxy / lift_identifiable
        if lever_arms is not None:
            arms = np.asarray(lever_arms, dtype=np.float64)
            active_arms = arms[mask_arr]
            if active_arms.shape[0] < MIN_CONTACTS_FOR_LIFT_IDENT or not np.all(np.isfinite(active_arms)):
                cond = float("inf")
            else:
                try:
                    cond = float(np.linalg.cond(active_arms))
                except np.linalg.LinAlgError:
                    cond = float("inf")
        else:
            cond = 1.0

        geom_ok = np.isfinite(cond) and (cond <= MAX_INERTIA_CONDITION_NUMBER)
        cond_penalty = 1.0 + max(0.0, (min(cond, 100.0) - 1.0) / 25.0)
        sigma_m = float(np.clip((0.15 / (1.0 + total_fz * 0.5)) * cond_penalty, 0.01, 0.5)) if mass_res.is_identified else 1.0

        load_dist = np.zeros(N, dtype=np.float32)
        for i in range(N):
            if mask_arr[i]:
                load_dist[i] = float(max(0.0, float(vertical_forces[i])) / max(total_fz, 1e-4))
        load_sum = float(np.sum(load_dist))
        if load_sum > 0.0:
            load_dist = load_dist / load_sum

        # Separate inertia identifiability: vertical micro-lift alone NEVER identifies rigid-body inertia
        if lever_arms is not None and geom_ok and mass_res.is_identified:
            arms = np.asarray(lever_arms, dtype=np.float64)
            Ixx, Iyy, Izz = 0.0, 0.0, 0.0
            for i in range(N):
                if mask_arr[i]:
                    m_i = float(load_dist[i]) * m_hat
                    x_i, y_i, z_i = float(arms[i, 0]), float(arms[i, 1]), float(arms[i, 2])
                    Ixx += m_i * (y_i * y_i + z_i * z_i)
                    Iyy += m_i * (x_i * x_i + z_i * z_i)
                    Izz += m_i * (x_i * x_i + y_i * y_i)
            diag_I = np.array([Ixx, Iyy, Izz], dtype=np.float32)
            inertia_status = IdentificationStatus.PRIOR_OR_FALLBACK
            inertia_note = (
                "Load-weighted contact moment proxy only; contact load shares do not identify internal "
                "mass distribution. Use identify_inertia() with rotational excitation (tau, omega, alpha)."
            )
        else:
            diag_I = np.zeros(3, dtype=np.float32)
            inertia_status = IdentificationStatus.UNIDENTIFIABLE
            inertia_note = (
                "Missing or ill-conditioned lever arms and rotational excitation; inertia unidentifiable."
            )

        inertia_res = InertiaIdentificationResult(
            value=None,
            unit="kg*m^2",
            status=inertia_status,
            uncertainty=None,
            uncertainty_note=inertia_note,
            observation_count=1,
            assumptions=("Vertical micro-lift without rotational excitation cannot identify inertia tensor",),
            validity_checks={"has_rotational_excitation": False, "has_lever_arms": lever_arms is not None, "lever_arms_well_conditioned": geom_ok},
            rejection_reason="Rotational dynamics (tau, omega, alpha) not provided in vertical micro-lift",
            tensor_3x3=None,
            diagonal_inertia=diag_I if (lever_arms is not None and geom_ok) else None,
            inertia_identifiable=False,
            inertia_estimate_status=inertia_status,
            condition_number=cond,
        )

        return MicroLiftProbingResult(
            estimated_mass_kg=m_hat,
            mass_uncertainty_kg=sigma_m,
            load_distribution=load_dist,
            dynamic_inertia_diag=diag_I,
            lift_identifiable=mass_res.is_identified and geom_ok,
            identifiability_condition_number=cond,
            mass_identifiable=mass_res.is_identified,
            inertia_identifiable=False,
            inertia_estimate_status=inertia_status,
            mass_result=mass_res,
            inertia_result=inertia_res,
        )
