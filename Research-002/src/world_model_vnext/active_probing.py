"""HOROS PROBE-1 — Active Physical Probing Pathways.

Implements two complementary, non-destructive active probing channels:
1. Path 1: Tangential Micro-Probing
   - Micro-perturbation in tangential plane without breaking grasp
   - Identifies contact friction coefficient mu, local compliance kc, incipient slip onset,
     and grasp stability margin sm.
2. Path 2: Controlled Micro-Lift
   - Vertical differential loading/unloading
   - Identifies total object mass m, dynamic inertia/load distribution alpha_i among N contacts,
     and multi-finger load-sharing feasibility.

All calculations use strictly non-privileged sensory streams (tactile taxel forces,
optical slip vectors, commanded displacements) with zero ground-truth leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .contracts import ContractViolationError

GRAVITY_MPS2 = 9.80665
MIN_NORMAL_FORCE_FOR_FRICTION_N = 0.1
INCIPIENT_SLIP_MIN_VEL_MPS = 0.001
INCIPIENT_SLIP_MAX_VEL_MPS = 0.01
MIN_DEFORMATION_DELTA_MM = 1e-4
MIN_SHEAR_DELTA_N = 0.01
MIN_EFFECTIVE_GRAVITY_MPS2 = 1.0
MAX_INERTIA_CONDITION_NUMBER = 50.0
MIN_CONTACTS_FOR_LIFT_IDENT = 3


@dataclass
class TangentialProbingResult:
    """Estimates derived from Path 1: Tangential Micro-Probing."""
    friction_coefficients: np.ndarray       # (N,) estimated mu (exact at incipient slip, lower bound when sticking)
    friction_uncertainties: np.ndarray      # (N,) epistemic uncertainty sigma_mu
    local_compliances: np.ndarray           # (N,) stiffness kc = ||dFs|| / ||d_delta|| in N/mm
    incipient_slip_ratios: np.ndarray       # (N,) ||Fs|| / (mu_ref * Fn) in [0, 1]
    stability_margins: np.ndarray           # (N,) 1.0 - ratio
    min_stability_margin: float             # overall minimum stability margin
    friction_lower_bounds: Optional[np.ndarray] = None  # (N,) ||Fs|| / Fn lower bound
    friction_identifiability: Optional[List[str]] = None  # per-contact identification regime
    compliance_identifiable: Optional[np.ndarray] = None  # (N,) bool
    compliance_uncertainties: Optional[np.ndarray] = None  # (N,) epistemic uncertainty sigma_kc
    deformation_source: str = "COMMANDED_DISPLACEMENT_FALLBACK"


@dataclass
class MicroLiftProbingResult:
    """Estimates derived from Path 2: Controlled Micro-Lift."""
    estimated_mass_kg: float                # total mass m in kg
    mass_uncertainty_kg: float              # epistemic uncertainty sigma_m
    load_distribution: np.ndarray           # (N,) fraction of total load per finger (sums to 1.0)
    dynamic_inertia_diag: np.ndarray        # (3,) effective diagonal inertia (Ixx, Iyy, Izz) in kg*m^2
    lift_identifiable: bool                 # whether perturbation & geometry suffice for identification
    identifiability_condition_number: float # matrix condition number


class ActivePhysicalProbingEstimator:
    """Online estimator for Path 1 (tangential) and Path 2 (micro-lift) physical parameters."""

    def __init__(
        self,
        nominal_compliance_n_per_mm: float = 2.5,
        default_min_friction: float = 0.2,
        default_max_friction: float = 1.2,
    ):
        self.nominal_compliance = nominal_compliance_n_per_mm
        self.default_min_friction = default_min_friction
        self.default_max_friction = default_max_friction

    def estimate_tangential_path(
        self,
        normal_forces: np.ndarray,      # (N,) Fn
        shear_forces: np.ndarray,       # (N, 2) Fs
        displacements: np.ndarray,      # (N, 2) commanded tangential displacement (mm)
        contact_mask: np.ndarray,       # (N,) bool
        slip_velocities: Optional[np.ndarray] = None,  # (N, 2) or (N,) in m/s
        prev_shear_forces: Optional[np.ndarray] = None,
        prev_displacements: Optional[np.ndarray] = None,
        measured_deformations: Optional[np.ndarray] = None,  # (N,) or (N, 2) in mm
        prev_measured_deformations: Optional[np.ndarray] = None,
    ) -> TangentialProbingResult:
        """Estimates friction, incremental compliance, and stability margin from tangential probing.

        Physical Identification Rules:
        - Friction:
          * Fn < 0.1 N or inactive: UNIDENTIFIABLE (high uncertainty, mu=0).
          * v_slip < 0.001 m/s (or unmeasured): STICKING_LOWER_BOUND. ||Fs|| / Fn only proves
            mu >= mu_bound; point estimate equals lower bound with conservatively high uncertainty.
          * 0.001 <= v_slip <= 0.01 m/s: INCIPIENT_SLIP_IDENTIFIABLE. Static friction limit
            mu_hat = ||Fs|| / Fn is directly observable with low uncertainty.
          * v_slip > 0.01 m/s: GROSS_SLIP. Kinetic friction ratio ||Fs|| / Fn observed with moderate uncertainty.
        - Compliance:
          * Incremental formulation kc = ||Delta Fs|| / ||Delta delta|| in N/mm.
          * Distinguishes measured pad deformation from commanded displacement fallback.
          * Requires ||Delta delta|| >= 1e-4 mm and ||Delta Fs|| >= 0.01 N; otherwise marks
            unidentifiable with fallback nominal compliance and high uncertainty.
        """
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

        uses_measured_def = measured_deformations is not None
        deformation_source = (
            "MEASURED_DEFORMATION" if uses_measured_def else "COMMANDED_DISPLACEMENT_FALLBACK"
        )

        # First pass: classify contact regimes, lower bounds, directly identified mus, and incremental kc
        identifiable_mus: List[float] = []
        active_obs_ratios: List[float] = []

        for i in range(N):
            if not contact_mask[i] or float(normal_forces[i]) < MIN_NORMAL_FORCE_FOR_FRICTION_N:
                continue

            fn = float(normal_forces[i])
            fs_vec = np.asarray(shear_forces[i], dtype=np.float64)
            fs_mag = float(np.linalg.norm(fs_vec))
            obs_ratio = fs_mag / fn
            active_obs_ratios.append(obs_ratio)
            mu_lower[i] = float(obs_ratio)

            # Slip speed
            if slip_velocities is not None:
                v_raw = np.asarray(slip_velocities[i], dtype=np.float64)
                v_mag = float(np.linalg.norm(v_raw))
            else:
                v_mag = 0.0

            # Compute incremental shear delta_Fs
            if prev_shear_forces is not None:
                delta_fs_vec = fs_vec - np.asarray(prev_shear_forces[i], dtype=np.float64)
            else:
                delta_fs_vec = fs_vec
            delta_fs_mag = float(np.linalg.norm(delta_fs_vec))

            # Compute incremental deformation delta_delta (preferring measured pad deformation)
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

            # Incremental compliance identification with near-zero guard
            if delta_def_mag >= MIN_DEFORMATION_DELTA_MM and delta_fs_mag >= MIN_SHEAR_DELTA_N:
                kc_est[i] = float(np.clip(delta_fs_mag / delta_def_mag, 0.01, 1000.0))
                kc_identifiable[i] = True
                base_kc_sigma = 0.05 if uses_measured_def else 0.30
                kc_sigma[i] = float(np.clip(base_kc_sigma / (1.0 + delta_def_mag * 2.0), 0.02, 0.50))
            else:
                kc_est[i] = float(self.nominal_compliance)
                kc_identifiable[i] = False
                kc_sigma[i] = 1.0

            # Friction regime classification (sticking lower bound vs incipient slip identifiable)
            if INCIPIENT_SLIP_MIN_VEL_MPS <= v_mag <= INCIPIENT_SLIP_MAX_VEL_MPS:
                regimes[i] = "INCIPIENT_SLIP_IDENTIFIABLE"
                mu_val = float(np.clip(obs_ratio, 0.05, 2.5))
                mu_est[i] = mu_val
                mu_sigma[i] = float(np.clip(0.12 / (1.0 + fn * 2.0), 0.01, 0.15))
                identifiable_mus.append(mu_val)
            elif v_mag > INCIPIENT_SLIP_MAX_VEL_MPS:
                regimes[i] = "GROSS_SLIP"
                mu_val = float(np.clip(obs_ratio, 0.05, 2.5))
                mu_est[i] = mu_val
                mu_sigma[i] = float(np.clip(0.25 / (1.0 + fn * 1.5), 0.05, 0.35))
            else:
                regimes[i] = "STICKING_LOWER_BOUND"
                # Sticking only establishes lower bound mu >= ||Fs|| / Fn
                mu_est[i] = float(obs_ratio)
                # Conservative uncertainty: cannot narrow upper bound without slip excitation
                has_excitation = delta_fs_mag >= MIN_SHEAR_DELTA_N or delta_def_mag >= MIN_DEFORMATION_DELTA_MM
                mu_sigma[i] = float(
                    np.clip(0.45 / (1.0 + fn * 0.25) + 0.15, 0.25, 0.70)
                    if has_excitation
                    else 0.85
                )

        # Reference friction limit for grasp stability margin comparison
        max_obs_ratio = max(active_obs_ratios) if active_obs_ratios else self.default_min_friction
        if identifiable_mus:
            shared_mu_ref = float(np.median(identifiable_mus))
        else:
            # No contact reached incipient slip yet; use conservative working upper margin above max lower bound
            shared_mu_ref = float(max(self.default_min_friction, max_obs_ratio * 1.1))

        active_margins: List[float] = []
        for i in range(N):
            if not contact_mask[i] or float(normal_forces[i]) < MIN_NORMAL_FORCE_FOR_FRICTION_N:
                continue
            if regimes[i] == "INCIPIENT_SLIP_IDENTIFIABLE":
                # Contact is at incipient slip boundary -> margin ~ 0
                ratio = 1.0
            elif regimes[i] == "GROSS_SLIP":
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
        )

    def estimate_microlift_path(
        self,
        vertical_forces: np.ndarray,    # (N,) Fz
        vertical_accelerations: np.ndarray, # (N,) or (1,) object/contact az in m/s^2
        contact_mask: np.ndarray,       # (N,) bool
        lever_arms: Optional[np.ndarray] = None, # (N, 3) relative contact positions in meters
    ) -> MicroLiftProbingResult:
        """Estimates total object mass, load sharing, and diagonal rotational inertia from micro-lift."""
        N = len(vertical_forces)
        mask_arr = np.asarray(contact_mask, dtype=bool)
        active_count = int(np.sum(mask_arr))
        active_fz = [float(vertical_forces[i]) for i in range(N) if mask_arr[i]]
        total_fz = float(sum(active_fz))

        az_arr = np.asarray(vertical_accelerations, dtype=np.float64)
        if az_arr.size == 0:
            mean_az = 0.0
        elif az_arr.shape[0] == N and active_count > 0:
            mean_az = float(np.mean(az_arr[mask_arr]))
        else:
            mean_az = float(np.mean(az_arr))

        if not np.isfinite(mean_az) or not np.isfinite(total_fz):
            return MicroLiftProbingResult(
                estimated_mass_kg=0.0,
                mass_uncertainty_kg=1.0,
                load_distribution=np.zeros(N, dtype=np.float32),
                dynamic_inertia_diag=np.zeros(3, dtype=np.float32),
                lift_identifiable=False,
                identifiability_condition_number=float("inf"),
            )

        # Equilibrium in micro-lift: sum(Fz) = m * (g + az)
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
            )

        # Check lever-arm geometry conditioning before claiming identifiability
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
            active_arms = None
            cond = 1.0

        if not np.isfinite(cond) or cond > MAX_INERTIA_CONDITION_NUMBER:
            return MicroLiftProbingResult(
                estimated_mass_kg=0.0,
                mass_uncertainty_kg=1.0,
                load_distribution=np.zeros(N, dtype=np.float32),
                dynamic_inertia_diag=np.zeros(3, dtype=np.float32),
                lift_identifiable=False,
                identifiability_condition_number=cond,
            )

        m_hat = float(np.clip(total_fz / effective_accel, 0.05, 10.0))
        # Epistemic uncertainty scales with signal SNR and geometry conditioning
        cond_penalty = 1.0 + max(0.0, (cond - 1.0) / 25.0)
        sigma_m = float(np.clip((0.15 / (1.0 + total_fz * 0.5)) * cond_penalty, 0.01, 0.5))

        # Load distribution among active contacts
        load_dist = np.zeros(N, dtype=np.float32)
        for i in range(N):
            if mask_arr[i]:
                load_dist[i] = float(max(0.0, float(vertical_forces[i])) / max(total_fz, 1e-4))
        load_sum = float(np.sum(load_dist))
        if load_sum > 0.0:
            load_dist = load_dist / load_sum

        # Multi-axis diagonal rotational inertia:
        # Ixx = sum m_i (y_i^2 + z_i^2), Iyy = sum m_i (x_i^2 + z_i^2), Izz = sum m_i (x_i^2 + y_i^2)
        if lever_arms is not None:
            arms = np.asarray(lever_arms, dtype=np.float64)
            Ixx = 0.0
            Iyy = 0.0
            Izz = 0.0
            for i in range(N):
                if mask_arr[i]:
                    m_i = float(load_dist[i]) * m_hat
                    x_i, y_i, z_i = float(arms[i, 0]), float(arms[i, 1]), float(arms[i, 2])
                    Ixx += m_i * (y_i * y_i + z_i * z_i)
                    Iyy += m_i * (x_i * x_i + z_i * z_i)
                    Izz += m_i * (x_i * x_i + y_i * y_i)
            diag_I = np.array([Ixx, Iyy, Izz], dtype=np.float32)
        else:
            diag_I = np.full(3, m_hat * (0.05 ** 2), dtype=np.float32)

        return MicroLiftProbingResult(
            estimated_mass_kg=m_hat,
            mass_uncertainty_kg=sigma_m,
            load_distribution=load_dist,
            dynamic_inertia_diag=diag_I,
            lift_identifiable=True,
            identifiability_condition_number=cond,
        )
