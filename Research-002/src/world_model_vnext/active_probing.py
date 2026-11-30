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


@dataclass
class TangentialProbingResult:
    """Estimates derived from Path 1: Tangential Micro-Probing."""
    friction_coefficients: np.ndarray       # (N,) estimated mu per contact
    friction_uncertainties: np.ndarray      # (N,) epistemic uncertainty sigma_mu
    local_compliances: np.ndarray           # (N,) stiffness kc in N/mm
    incipient_slip_ratios: np.ndarray       # (N,) ||Fs|| / (mu * Fn) in [0, 1]
    stability_margins: np.ndarray           # (N,) 1.0 - ratio
    min_stability_margin: float             # overall minimum stability margin


@dataclass
class MicroLiftProbingResult:
    """Estimates derived from Path 2: Controlled Micro-Lift."""
    estimated_mass_kg: float                # total mass m in kg
    mass_uncertainty_kg: float              # epistemic uncertainty sigma_m
    load_distribution: np.ndarray           # (N,) fraction of total load per finger (sums to 1.0)
    dynamic_inertia_diag: np.ndarray        # (3,) effective diagonal inertia (Ixx, Iyy, Izz) in kg*m^2
    lift_identifiable: bool                 # whether perturbation was sufficient for identification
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
        displacements: np.ndarray,      # (N, 2) delta_x
        contact_mask: np.ndarray,       # (N,) bool
    ) -> TangentialProbingResult:
        """Estimates friction, compliance, and stability margin from tangential micro-probing."""
        N = len(normal_forces)
        mu_est = np.full(N, 0.5, dtype=np.float32)
        mu_sigma = np.full(N, 0.25, dtype=np.float32)
        kc_est = np.full(N, self.nominal_compliance, dtype=np.float32)
        slip_ratio = np.zeros(N, dtype=np.float32)
        stability_margins = np.ones(N, dtype=np.float32)

        # Estimate shared surface friction from the most stressed contact interface
        obs_ratios = [
            float(np.hypot(shear_forces[i, 0], shear_forces[i, 1]) / max(float(normal_forces[i]), 1e-3))
            for i in range(N)
            if contact_mask[i] and normal_forces[i] >= 0.05
        ]
        max_ratio = max(obs_ratios) if obs_ratios else 0.5
        shared_mu = float(np.clip(max_ratio / 0.85, self.default_min_friction, self.default_max_friction))

        for i in range(N):
            if not contact_mask[i] or normal_forces[i] < 0.05:
                mu_est[i] = 0.0
                mu_sigma[i] = 1.0
                stability_margins[i] = 0.0
                continue

            fn = float(normal_forces[i])
            fs_mag = float(np.hypot(shear_forces[i, 0], shear_forces[i, 1]))
            disp_mag = float(np.hypot(displacements[i, 0], displacements[i, 1]))

            # Compliance estimation: kc = delta_Fs / delta_x
            if disp_mag > 1e-4:
                kc_est[i] = float(np.clip(fs_mag / disp_mag, 0.1, 50.0))

            mu_est[i] = shared_mu
            # Uncertainty decreases with higher normal force and displacement SNR
            mu_sigma[i] = float(np.clip(0.4 / (1.0 + fn * 2.0), 0.02, 0.5))

            # Stability margin: 1.0 - ||Fs|| / (mu * Fn)
            ratio = float(np.clip(fs_mag / (shared_mu * fn), 0.0, 1.0))
            slip_ratio[i] = ratio
            stability_margins[i] = 1.0 - ratio

        active_margins = [stability_margins[i] for i in range(N) if contact_mask[i]]
        min_sm = float(min(active_margins)) if active_margins else 0.0

        return TangentialProbingResult(
            friction_coefficients=mu_est,
            friction_uncertainties=mu_sigma,
            local_compliances=kc_est,
            incipient_slip_ratios=slip_ratio,
            stability_margins=stability_margins,
            min_stability_margin=min_sm,
        )

    def estimate_microlift_path(
        self,
        vertical_forces: np.ndarray,    # (N,) Fz
        vertical_accelerations: np.ndarray, # (N,) az or object az
        contact_mask: np.ndarray,       # (N,) bool
        lever_arms: Optional[np.ndarray] = None, # (N, 3) relative contact positions
    ) -> MicroLiftProbingResult:
        """Estimates total object mass and load distribution from controlled micro-lift."""
        N = len(vertical_forces)
        active_fz = [vertical_forces[i] for i in range(N) if contact_mask[i]]
        total_fz = float(sum(active_fz))

        # Equilibrium in micro-lift: sum(Fz) = m * (g + az)
        mean_az = float(np.mean(vertical_accelerations)) if len(vertical_accelerations) > 0 else 0.0
        effective_accel = GRAVITY_MPS2 + mean_az

        if total_fz <= 0.05 or effective_accel <= 0.5:
            return MicroLiftProbingResult(
                estimated_mass_kg=0.0,
                mass_uncertainty_kg=1.0,
                load_distribution=np.zeros(N, dtype=np.float32),
                dynamic_inertia_diag=np.zeros(3, dtype=np.float32),
                lift_identifiable=False,
                identifiability_condition_number=float("inf"),
            )

        m_hat = float(np.clip(total_fz / effective_accel, 0.05, 10.0))
        # Epistemic uncertainty
        sigma_m = float(np.clip(0.15 / (1.0 + total_fz * 0.5), 0.01, 0.5))

        # Load distribution among active contacts
        load_dist = np.zeros(N, dtype=np.float32)
        for i in range(N):
            if contact_mask[i]:
                load_dist[i] = float(vertical_forces[i] / max(total_fz, 1e-4))

        # Dynamic inertia tensor estimate from spatial load distribution
        if lever_arms is not None:
            r_sq = np.sum(lever_arms ** 2, axis=1)  # (N,)
            diag_I = np.zeros(3, dtype=np.float32)
            for i in range(N):
                if contact_mask[i]:
                    diag_I += float(load_dist[i] * m_hat * r_sq[i])
            diag_I = np.clip(diag_I, 1e-4, 1.0)
            cond = float(np.linalg.cond(lever_arms[contact_mask])) if np.sum(contact_mask) >= 3 else 10.0
        else:
            diag_I = np.full(3, m_hat * (0.05 ** 2), dtype=np.float32)
            cond = 1.0

        return MicroLiftProbingResult(
            estimated_mass_kg=m_hat,
            mass_uncertainty_kg=sigma_m,
            load_distribution=load_dist,
            dynamic_inertia_diag=diag_I,
            lift_identifiable=True,
            identifiability_condition_number=cond,
        )
