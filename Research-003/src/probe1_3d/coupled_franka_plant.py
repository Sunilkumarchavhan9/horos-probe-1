"""Coupled 7-DoF Franka rigid-body articulation plant (offline effective model).

Implements:
    M(q) q_ddot + C(q, q_dot) q_dot + g(q) + tau_friction = tau_actuator

Because the Franka Panda URDF inertial tensors and stock Isaac Lab ``FRANKA_PANDA_CFG``
actuator constants are NOT vendored locally in this repository, this module strictly
separates:
  1. Physically known parameters (DOF=7, joint position/velocity bounds, peg mass 0.350 kg)
  2. Simulator configuration parameters (physics_dt=0.002 s, decimation=5, robot disable_gravity=True)
  3. Telemetry-estimated effective parameters (fitted from Smoke-22/24/26 100 Hz telemetry)
  4. Effective coupling parameters approximating unmodeled M(q) / C(q, q_dot) interactions
     between J0, J2, and J6.

Symmetry and positive definiteness of M(q) are guaranteed by construction:
    M(q) = diag(I_eff + armature) + R @ R.T
where R encodes configurable off-diagonal coupling modes (J0-J2, J0-J6, J2-J6).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)

# 1. Physically known / repo-configured constants
FRANKA_NUM_DOF = 7
DEFAULT_PHYSICS_DT_S = 0.002
DEFAULT_DECIMATION = 5
DEFAULT_PEG_MASS_KG = 0.350
DEFAULT_GRAVITY_M_S2 = 9.81
DEFAULT_JOINT_VEL_LIMIT_RAD_S = 2.175


@dataclass(frozen=True)
class CoupledFrankaPlantConfig:
    """Configuration for the effective coupled 7-DoF Franka articulation plant.

    All parameter lists have length 7 (joints J0..J6).
    """

    # Diagonal effective inertia + armature (kg*m^2 equivalent normalized to unit scale)
    inertia_diag: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    armature: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Off-diagonal SPD coupling weights (effective inertia coupling)
    coupling_j0_j2: float = 0.0
    coupling_j0_j6: float = 0.0
    coupling_j2_j6: float = 0.0

    # Velocity-dependent coupling / Coriolis-like effective cross-damping
    # (tau_coriolis_j = sum_k coriolis_gain_jk * q_dot_k)
    coriolis_j0_on_j6: float = 0.0
    coriolis_j2_on_j6: float = 0.0
    coriolis_j6_on_j0: float = 0.0

    # Actuator PD drive parameters (effective when effort telemetry is absent)
    stiffness: Tuple[float, ...] = (29.7569, 91.3031, 15.7640, 183.9741, 299.9991, 300.0, 37.7005)
    damping: Tuple[float, ...] = (1.5698, 6.5345, 2.8379, 10.2687, 0.2, 15.6691, 2.0845)

    # Saturation limits (large default = effectively unsaturated unless explicitly configured)
    effort_limits: Tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    velocity_limits: Tuple[float, ...] = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)

    # Friction & static bias (effective)
    static_bias: Tuple[float, ...] = (0.2372, 1.4297, 0.0840, -1.8972, -1.3888, -1.0267, -0.3164)
    coulomb_friction: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.6769, 1.0600, 0.0460, 0.0)
    viscous_friction: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    friction_tanh_eps: float = 0.002

    # Uncompensated peg gravity bias coefficient (0.0 when already absorbed into static_bias)
    peg_gravity_gain: float = 0.0
    peg_mass_kg: float = DEFAULT_PEG_MASS_KG

    # Simulator timing
    physics_dt_s: float = DEFAULT_PHYSICS_DT_S
    decimation: int = DEFAULT_DECIMATION

    # Provenance tags
    provenance: Dict[str, str] = field(
        default_factory=lambda: {
            "dof_and_joint_limits": "physically_known_franka_specs",
            "physics_dt_and_decimation": "simulator_config_isaac_live_scene_py",
            "effort_and_velocity_limits": "effective_prior_unverified_external_cfg",
            "stiffness_damping_bias_coulomb": "estimated_from_smoke22_24_26_telemetry",
            "coupling_and_coriolis": "effective_unmodeled_rigid_body_coupling",
        }
    )

    def __post_init__(self) -> None:
        for fname in (
            "inertia_diag",
            "armature",
            "stiffness",
            "damping",
            "effort_limits",
            "velocity_limits",
            "static_bias",
            "coulomb_friction",
            "viscous_friction",
        ):
            vals = getattr(self, fname)
            if len(vals) != FRANKA_NUM_DOF:
                raise ValueError(f"{fname} must have length {FRANKA_NUM_DOF}, got {len(vals)}.")
            for idx, v in enumerate(vals):
                if not math.isfinite(float(v)):
                    raise ValueError(f"{fname}[{idx}] must be finite, got {v!r}.")
        for idx in range(FRANKA_NUM_DOF):
            if self.inertia_diag[idx] + self.armature[idx] <= 0.0:
                raise ValueError(f"Total diagonal inertia at joint {idx} must be > 0.")
            if self.effort_limits[idx] <= 0.0:
                raise ValueError(f"effort_limits[{idx}] must be > 0.")
            if self.velocity_limits[idx] <= 0.0:
                raise ValueError(f"velocity_limits[{idx}] must be > 0.")
        if self.physics_dt_s <= 0.0 or self.decimation <= 0:
            raise ValueError("physics_dt_s and decimation must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CoupledFrankaPlant:
    """Deterministic coupled 7-DoF articulation simulator using RK2/substep integration."""

    def __init__(self, config: CoupledFrankaPlantConfig) -> None:
        self.cfg = config
        self._i_base = np.asarray(config.inertia_diag, dtype=np.float64) + np.asarray(config.armature, dtype=np.float64)
        self._kp = np.asarray(config.stiffness, dtype=np.float64)
        self._kd = np.asarray(config.damping, dtype=np.float64)
        self._tau_lim = np.asarray(config.effort_limits, dtype=np.float64)
        self._vel_lim = np.asarray(config.velocity_limits, dtype=np.float64)
        self._bias = np.asarray(config.static_bias, dtype=np.float64)
        self._coul = np.asarray(config.coulomb_friction, dtype=np.float64)
        self._visc = np.asarray(config.viscous_friction, dtype=np.float64)

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute symmetric positive-definite effective mass matrix M(q) (7x7).

        Built as M(q) = diag(I_eff) + sum_k r_k r_k^T so SPD holds for all finite parameters.
        """
        q_arr = np.asarray(q, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        M = np.diag(self._i_base.copy())
        # Slight configuration dependence from cos(q1 - q3) on pitch/arm inertia
        cfg_mod = 1.0 + 0.05 * math.cos(float(q_arr[1] - q_arr[3]))

        # Rank-1 PSD coupling factors for J0-J2, J0-J6, and J2-J6
        pairs = [
            (0, 2, float(self.cfg.coupling_j0_j2)),
            (0, 6, float(self.cfg.coupling_j0_j6)),
            (2, 6, float(self.cfg.coupling_j2_j6)),
        ]
        for i, j, w in pairs:
            if abs(w) > 1e-12:
                r = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
                s = math.sqrt(abs(w) * cfg_mod)
                r[i] = s
                r[j] = s if w >= 0.0 else -s
                M += np.outer(r, r)
        return 0.5 * (M + M.T)

    def coriolis_torque(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Compute effective velocity-dependent cross-coupling torque C(q, dq) dq."""
        _ = q
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        tau_c = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
        tau_c[6] += self.cfg.coriolis_j0_on_j6 * dq_arr[0]
        tau_c[6] += self.cfg.coriolis_j2_on_j6 * dq_arr[2]
        tau_c[0] += self.cfg.coriolis_j6_on_j0 * dq_arr[6]
        return tau_c

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """Compute static bias plus optional peg gravity moment on pitch joints (J1, J3, J5)."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        g = -self._bias.copy()  # g(q) enters on LHS: M*qdd + C*dq + g + tau_f = tau_act
        if abs(self.cfg.peg_gravity_gain) > 1e-12:
            m_g = self.cfg.peg_mass_kg * DEFAULT_GRAVITY_M_S2 * self.cfg.peg_gravity_gain
            g[1] += m_g * math.sin(float(q_arr[1]))
            g[3] += 0.5 * m_g * math.sin(float(q_arr[1] + q_arr[3]))
            g[5] += 0.25 * m_g * math.sin(float(q_arr[1] + q_arr[3] + q_arr[5]))
        return g

    def friction_torque(self, dq: np.ndarray) -> np.ndarray:
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        eps = max(float(self.cfg.friction_tanh_eps), 1e-4)
        return self._coul * np.tanh(dq_arr / eps) + self._visc * dq_arr

    def actuator_torque(self, q: np.ndarray, dq: np.ndarray, q_target: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Compute saturated PD drive torque tau_actuator and saturation flag."""
        raw_tau = self._kp * (q_target - q) - self._kd * dq
        sat_tau = np.clip(raw_tau, -self._tau_lim, self._tau_lim)
        saturated = bool(np.any(np.abs(sat_tau - raw_tau) > 1e-9))
        return sat_tau, saturated

    def step_substep(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
        dt_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Advance one physics substep using semi-implicit Euler with coupled M(q) solve."""
        dt = float(self.cfg.physics_dt_s if dt_s is None else dt_s)
        M = self.mass_matrix(q)
        tau_act, sat = self.actuator_torque(q, dq, q_target)
        rhs = tau_act - self.coriolis_torque(q, dq) - self.gravity_torque(q) - self.friction_torque(dq)
        qdd = np.linalg.solve(M, rhs)
        dq_next = np.clip(dq + qdd * dt, -self._vel_lim, self._vel_lim)
        q_next = np.clip(q + dq_next * dt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        return q_next, dq_next, tau_act, sat

    def rollout_open_loop(
        self,
        q_targets: np.ndarray,
        q0: np.ndarray,
        dq0: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Roll out recorded 100 Hz q_target sequence across all steps."""
        qt_arr = np.asarray(q_targets, dtype=np.float64)
        n = qt_arr.shape[0]
        q = np.asarray(q0, dtype=np.float64).copy()
        dq = np.zeros(FRANKA_NUM_DOF, dtype=np.float64) if dq0 is None else np.asarray(dq0, dtype=np.float64).copy()
        q_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        dq_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        tau_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        sat_hist = np.zeros(n, dtype=bool)
        for k in range(n):
            q_hist[k] = q
            dq_hist[k] = dq
            sat_any = False
            tau_last = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
            for _ in range(self.cfg.decimation):
                q, dq, tau_last, sat = self.step_substep(q, dq, qt_arr[k], self.cfg.physics_dt_s)
                sat_any = sat_any or sat
            tau_hist[k] = tau_last
            sat_hist[k] = sat_any
        return {
            "q_rad": q_hist,
            "dq_rad_s": dq_hist,
            "tau_act": tau_hist,
            "saturated": sat_hist,
        }
