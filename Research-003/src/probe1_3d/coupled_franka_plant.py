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
FRANKA_JOINT_NAMES: Tuple[str, ...] = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)
DEFAULT_PHYSICS_DT_S = 0.002
DEFAULT_DECIMATION = 5
DEFAULT_PEG_MASS_KG = 0.350
DEFAULT_GRAVITY_M_S2 = 9.81
DEFAULT_JOINT_VEL_LIMIT_RAD_S = 2.175

UNITS_CONVENTION: Dict[str, str] = {
    "joint_position": "rad",
    "joint_velocity": "rad/s",
    "joint_acceleration": "rad/s^2",
    "torque_effort": "N*m (effective normalized when unverified)",
    "time": "s",
    "mass": "kg",
    "gravity": "m/s^2",
}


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
    """Deterministic coupled 7-DoF articulation simulator using semi-implicit Euler integration.

    NOTE: This is an *effective* coupled model (``is_physical_urdf_model = False``).
    It does NOT replace a URDF-derived rigid-body inertia/Coriolis model until the
    actual Franka Panda URDF inertial tensors and live ``FRANKA_PANDA_CFG`` actuator
    constants are captured and verified.
    """

    is_physical_urdf_model: bool = False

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

    @staticmethod
    def _validate_vec7(name: str, arr: np.ndarray) -> np.ndarray:
        vec = np.asarray(arr, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"{name} must contain only finite values, got {vec!r}.")
        return vec

    def kinetic_energy(self, q: np.ndarray, dq: np.ndarray) -> float:
        """Compute instantaneous generalized kinetic energy T = 0.5 * dq^T M(q) dq."""
        q_vec = self._validate_vec7("q", q)
        dq_vec = self._validate_vec7("dq", dq)
        M = self.mass_matrix(q_vec)
        return float(0.5 * dq_vec @ M @ dq_vec)

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute symmetric positive-definite effective mass matrix M(q) (7x7).

        Built as M(q) = diag(I_eff) + sum_k r_k r_k^T so SPD holds for all finite parameters.
        """
        q_arr = self._validate_vec7("q", q)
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
        dq_arr = self._validate_vec7("dq", dq)
        tau_c = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
        tau_c[6] += self.cfg.coriolis_j0_on_j6 * dq_arr[0]
        tau_c[6] += self.cfg.coriolis_j2_on_j6 * dq_arr[2]
        tau_c[0] += self.cfg.coriolis_j6_on_j0 * dq_arr[6]
        return tau_c

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """Compute static bias plus optional peg gravity moment on pitch joints (J1, J3, J5)."""
        q_arr = self._validate_vec7("q", q)
        g = -self._bias.copy()  # g(q) enters on LHS: M*qdd + C*dq + g + tau_f = tau_act
        if abs(self.cfg.peg_gravity_gain) > 1e-12:
            m_g = self.cfg.peg_mass_kg * DEFAULT_GRAVITY_M_S2 * self.cfg.peg_gravity_gain
            g[1] += m_g * math.sin(float(q_arr[1]))
            g[3] += 0.5 * m_g * math.sin(float(q_arr[1] + q_arr[3]))
            g[5] += 0.25 * m_g * math.sin(float(q_arr[1] + q_arr[3] + q_arr[5]))
        return g

    def friction_torque(self, dq: np.ndarray) -> np.ndarray:
        dq_arr = self._validate_vec7("dq", dq)
        eps = max(float(self.cfg.friction_tanh_eps), 1e-4)
        return self._coul * np.tanh(dq_arr / eps) + self._visc * dq_arr

    def actuator_torque_with_mask(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute saturated PD drive torque and per-joint boolean saturation mask."""
        q_vec = self._validate_vec7("q", q)
        dq_vec = self._validate_vec7("dq", dq)
        qt_vec = self._validate_vec7("q_target", q_target)
        raw_tau = self._kp * (qt_vec - q_vec) - self._kd * dq_vec
        sat_tau = np.clip(raw_tau, -self._tau_lim, self._tau_lim)
        sat_mask = np.abs(sat_tau - raw_tau) > 1e-9
        return sat_tau, sat_mask

    def actuator_torque(self, q: np.ndarray, dq: np.ndarray, q_target: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Compute saturated PD drive torque tau_actuator and scalar saturation flag."""
        sat_tau, sat_mask = self.actuator_torque_with_mask(q, dq, q_target)
        return sat_tau, bool(np.any(sat_mask))

    def compute_acceleration(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve M(q) qdd = tau_act - C(q, dq) dq - g(q) - tau_friction."""
        q_vec = self._validate_vec7("q", q)
        dq_vec = self._validate_vec7("dq", dq)
        qt_vec = self._validate_vec7("q_target", q_target)
        M = self.mass_matrix(q_vec)
        tau_act, sat_mask = self.actuator_torque_with_mask(q_vec, dq_vec, qt_vec)
        rhs = tau_act - self.coriolis_torque(q_vec, dq_vec) - self.gravity_torque(q_vec) - self.friction_torque(dq_vec)
        qdd = np.linalg.solve(M, rhs)
        return qdd, tau_act, sat_mask

    def step_substep(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
        dt_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Advance one physics substep using semi-implicit Euler with coupled M(q) solve."""
        dt = float(self.cfg.physics_dt_s if dt_s is None else dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt_s must be finite and > 0, got {dt_s!r}.")
        qdd, tau_act, sat_mask = self.compute_acceleration(q, dq, q_target)
        q_vec = np.asarray(q, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        dq_vec = np.asarray(dq, dtype=np.float64).reshape(FRANKA_NUM_DOF)
        dq_next = np.clip(dq_vec + qdd * dt, -self._vel_lim, self._vel_lim)
        q_next = np.clip(q_vec + dq_next * dt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        return q_next, dq_next, tau_act, bool(np.any(sat_mask))

    def rollout_open_loop(
        self,
        q_targets: np.ndarray,
        q0: np.ndarray,
        dq0: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Roll out recorded 100 Hz q_target sequence across all steps."""
        qt_arr = np.asarray(q_targets, dtype=np.float64)
        if qt_arr.ndim != 2 or qt_arr.shape[1] != FRANKA_NUM_DOF:
            raise ValueError(f"q_targets must have shape (N, {FRANKA_NUM_DOF}), got {qt_arr.shape}.")
        if not np.all(np.isfinite(qt_arr)):
            raise ValueError("q_targets must contain only finite values.")
        n = qt_arr.shape[0]
        q = self._validate_vec7("q0", q0).copy()
        dq = np.zeros(FRANKA_NUM_DOF, dtype=np.float64) if dq0 is None else self._validate_vec7("dq0", dq0).copy()
        q_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        dq_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        qdd_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        tau_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        sat_hist = np.zeros(n, dtype=bool)
        sat_joint_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=bool)
        ctrl_dt = float(self.cfg.physics_dt_s) * float(self.cfg.decimation)
        timestamps = np.arange(n, dtype=np.float64) * ctrl_dt
        for k in range(n):
            q_hist[k] = q
            dq_hist[k] = dq
            sat_any_joint = np.zeros(FRANKA_NUM_DOF, dtype=bool)
            tau_last = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
            qdd_last = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
            for _ in range(self.cfg.decimation):
                qdd_last, tau_last, sat_mask = self.compute_acceleration(q, dq, qt_arr[k])
                dq = np.clip(dq + qdd_last * self.cfg.physics_dt_s, -self._vel_lim, self._vel_lim)
                q = np.clip(q + dq * self.cfg.physics_dt_s, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
                sat_any_joint |= sat_mask
            qdd_hist[k] = qdd_last
            tau_hist[k] = tau_last
            sat_joint_hist[k] = sat_any_joint
            sat_hist[k] = bool(np.any(sat_any_joint))
        return {
            "timestamp_s": timestamps,
            "q_rad": q_hist,
            "dq_rad_s": dq_hist,
            "qdd_rad_s2": qdd_hist,
            "tau_act": tau_hist,
            "saturated": sat_hist,
            "saturated_per_joint": sat_joint_hist,
        }
