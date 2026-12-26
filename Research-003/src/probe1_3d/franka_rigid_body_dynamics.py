"""Physically consistent 7-DoF Franka Emika Panda rigid-body dynamics (Lagrangian).

Derived directly from the pinned Apache-2.0 Franka Emika Panda kinematics and
Gaz et al. inertial parameters vendored in ``probe1_3d.sim_assets``:
  - Repository: https://github.com/frankaemika/franka_ros
  - Pinned commit: ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98
  - License: Apache-2.0

Equation of motion:
    M(q) q_ddot + C(q, q_dot) q_dot + g(q) + tau_friction(q_dot) = tau_actuator

Properties guaranteed by construction (no hand-authored Coriolis approximations):
  - M(q) is symmetric positive-definite for all q (sum of m J_v^T J_v + J_w^T I_w J_w).
  - C(q, q_dot) is computed from Christoffel symbols of the first kind using central
    finite differences of M(q), so M_dot(q, q_dot) - 2 C(q, q_dot) is skew-symmetric.
  - g(q) = grad_q U(q) = -sum_b m_b J_v,b(q)^T g_world is consistent with potential energy U(q).
  - Robot link gravity and rigidly mounted peg gravity can be enabled/disabled
    independently to match ``isaac_live_scene.py`` (robot disable_gravity=True, peg default False).

Unresolved live Isaac Lab v2.3.2 parameters (explicitly NOT fabricated):
  - ``panda_hand`` exact USD mass/inertia (not in ``sim_assets.PANDA_INERTIALS``).
  - Live ``FRANKA_PANDA_CFG`` actuator ``stiffness``, ``damping``, ``armature``,
    ``effort_limit``, and ``velocity_limit``.
  - PhysX articulation solver iteration counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import numpy as np

from probe1_3d.sim_assets import (
    FRANKA_LICENSE,
    FRANKA_PINNED_COMMIT,
    FRANKA_UPSTREAM_REPO,
    PANDA_INERTIALS,
    PANDA_JOINTS,
    _se3,
)

FRANKA_NUM_DOF = 7
FRANKA_JOINT_NAMES: Tuple[str, ...] = tuple(str(j["name"]) for j in PANDA_JOINTS)
FRANKA_JOINT_LOWER_RAD = np.array([float(j["lower"]) for j in PANDA_JOINTS], dtype=np.float64)
FRANKA_JOINT_UPPER_RAD = np.array([float(j["upper"]) for j in PANDA_JOINTS], dtype=np.float64)
FRANKA_URDF_VEL_LIMITS_RAD_S = np.array([float(j["velocity"]) for j in PANDA_JOINTS], dtype=np.float64)
FRANKA_URDF_EFFORT_LIMITS_NM = np.array([float(j["effort"]) for j in PANDA_JOINTS], dtype=np.float64)

DEFAULT_GRAVITY_WORLD_M_S2: Tuple[float, float, float] = (0.0, 0.0, -9.81)
DEFAULT_PEG_MASS_KG = 0.350
DEFAULT_PEG_LENGTH_M = 0.060
DEFAULT_PEG_RADIUS_M = 0.010
# From isaac_live_scene.py: Peg mounted to panda_hand at (0, 0, 0.1334); panda_link8 flange at (0, 0, 0.107)
DEFAULT_PEG_ORIGIN_FROM_LINK7_M: Tuple[float, float, float] = (0.0, 0.0, 0.107 + 0.1334)


def _inertia_matrix_from_tuple(iner_6: Tuple[float, ...]) -> np.ndarray:
    """Convert sim_assets (ixx, iyy, izz, ixy, ixz, iyz) tuple to symmetric 3x3 matrix."""
    ixx, iyy, izz, ixy, ixz, iyz = [float(v) for v in iner_6]
    return np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=np.float64,
    )


def _solid_cylinder_inertia(mass_kg: float, radius_m: float, height_m: float) -> np.ndarray:
    """Inertia tensor of a uniform solid cylinder about its CoM, axis along local Z."""
    i_xx = (1.0 / 12.0) * mass_kg * (3.0 * radius_m * radius_m + height_m * height_m)
    i_zz = 0.5 * mass_kg * radius_m * radius_m
    return np.diag([i_xx, i_xx, i_zz]).astype(np.float64)


@dataclass(frozen=True)
class RigidBodyLinkParams:
    """Local inertial properties of one rigid body attached to joint ``joint_idx``."""

    name: str
    joint_idx: int  # 0..6 for panda_link1..panda_link7 (and attached peg on joint 6)
    mass_kg: float
    com_local_m: Tuple[float, float, float]
    inertia_local_kg_m2: np.ndarray
    gravity_enabled: bool = True


@dataclass(frozen=True)
class FrankaRigidBodyConfig:
    """Configuration for the physically consistent 7-DoF Franka Panda rigid-body model."""

    # Gravity configuration (matches isaac_live_scene.py defaults)
    gravity_world_m_s2: Tuple[float, float, float] = DEFAULT_GRAVITY_WORLD_M_S2
    robot_disable_gravity: bool = True
    peg_disable_gravity: bool = False

    # Rigidly attached cylindrical peg tool (matches isaac_live_scene.py)
    include_peg_payload: bool = True
    peg_mass_kg: float = DEFAULT_PEG_MASS_KG
    peg_radius_m: float = DEFAULT_PEG_RADIUS_M
    peg_length_m: float = DEFAULT_PEG_LENGTH_M
    peg_origin_from_link7_m: Tuple[float, float, float] = DEFAULT_PEG_ORIGIN_FROM_LINK7_M

    # Optional rotor armature (0.0 until live FRANKA_PANDA_CFG is captured)
    armature: Tuple[float, ...] = (0.0,) * FRANKA_NUM_DOF

    # Actuator PD gains (UNVERIFIED external FRANKA_PANDA_CFG until captured live)
    stiffness: Tuple[float, ...] = (80.0, 80.0, 80.0, 80.0, 40.0, 40.0, 40.0)
    damping: Tuple[float, ...] = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0)

    # Joint friction (effective until torque telemetry is captured)
    coulomb_friction: Tuple[float, ...] = (0.0,) * FRANKA_NUM_DOF
    viscous_friction: Tuple[float, ...] = (0.0,) * FRANKA_NUM_DOF
    friction_tanh_eps: float = 0.002

    # URDF joint limits (from franka_ros joint_limits.yaml)
    effort_limits: Tuple[float, ...] = tuple(float(x) for x in FRANKA_URDF_EFFORT_LIMITS_NM)
    velocity_limits: Tuple[float, ...] = tuple(float(x) for x in FRANKA_URDF_VEL_LIMITS_RAD_S)

    # Finite-difference step for Christoffel symbols & Jacobian verification
    christoffel_fd_eps: float = 1e-6

    # Timing (matches isaac_live_scene.py)
    physics_dt_s: float = 0.002
    decimation: int = 5

    provenance: Dict[str, str] = field(
        default_factory=lambda: {
            "kinematics_and_inertials": f"{FRANKA_UPSTREAM_REPO}@{FRANKA_PINNED_COMMIT} ({FRANKA_LICENSE})",
            "peg_payload": "isaac_live_scene.py (mass=0.350 kg, radius=0.010 m, length=0.060 m)",
            "robot_disable_gravity": "isaac_live_scene.py:439 (True)",
            "peg_disable_gravity": "isaac_live_scene.py:457 (default False)",
            "urdf_joint_limits": f"{FRANKA_UPSTREAM_REPO}@{FRANKA_PINNED_COMMIT} joint_limits.yaml",
            "actuator_stiffness_damping_armature": "UNVERIFIED_EXTERNAL_FRANKA_PANDA_CFG",
            "panda_hand_inertial": "UNRESOLVED_NOT_IN_SIM_ASSETS",
        }
    )

    def __post_init__(self) -> None:
        for fname in (
            "armature",
            "stiffness",
            "damping",
            "coulomb_friction",
            "viscous_friction",
            "effort_limits",
            "velocity_limits",
        ):
            vals = getattr(self, fname)
            if len(vals) != FRANKA_NUM_DOF:
                raise ValueError(f"{fname} must have length {FRANKA_NUM_DOF}, got {len(vals)}.")
            for idx, v in enumerate(vals):
                if not math.isfinite(float(v)):
                    raise ValueError(f"{fname}[{idx}] must be finite, got {v!r}.")
        for idx in range(FRANKA_NUM_DOF):
            if self.armature[idx] < 0.0:
                raise ValueError(f"armature[{idx}] must be >= 0.")
            if self.effort_limits[idx] <= 0.0:
                raise ValueError(f"effort_limits[{idx}] must be > 0.")
            if self.velocity_limits[idx] <= 0.0:
                raise ValueError(f"velocity_limits[{idx}] must be > 0.")
        if self.peg_mass_kg <= 0.0 or self.peg_radius_m <= 0.0 or self.peg_length_m <= 0.0:
            raise ValueError("Peg mass, radius, and length must be > 0.")
        if self.christoffel_fd_eps <= 0.0 or self.physics_dt_s <= 0.0 or self.decimation <= 0:
            raise ValueError("christoffel_fd_eps, physics_dt_s, and decimation must be > 0.")


def _validate_vec7(name: str, arr: np.ndarray) -> np.ndarray:
    vec = np.asarray(arr, dtype=np.float64).reshape(FRANKA_NUM_DOF)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must contain only finite values, got {vec!r}.")
    return vec


class FrankaRigidBodyDynamics:
    """Lagrangian 7-DoF Franka Panda rigid-body dynamics derived from ``sim_assets``."""

    is_physical_urdf_model: bool = True
    coriolis_method: str = "christoffel_central_fd"

    def __init__(self, config: FrankaRigidBodyConfig | None = None) -> None:
        self.cfg = FrankaRigidBodyConfig() if config is None else config
        self._g_world = np.asarray(self.cfg.gravity_world_m_s2, dtype=np.float64)
        self._armature = np.asarray(self.cfg.armature, dtype=np.float64)
        self._kp = np.asarray(self.cfg.stiffness, dtype=np.float64)
        self._kd = np.asarray(self.cfg.damping, dtype=np.float64)
        self._coul = np.asarray(self.cfg.coulomb_friction, dtype=np.float64)
        self._visc = np.asarray(self.cfg.viscous_friction, dtype=np.float64)
        self._tau_lim = np.asarray(self.cfg.effort_limits, dtype=np.float64)
        self._vel_lim = np.asarray(self.cfg.velocity_limits, dtype=np.float64)
        self._joint_origins: List[np.ndarray] = [
            _se3(j["xyz"], j["rpy"])  # type: ignore[arg-type]
            for j in PANDA_JOINTS
        ]
        self._bodies: List[RigidBodyLinkParams] = self._build_bodies()

    def _build_bodies(self) -> List[RigidBodyLinkParams]:
        bodies: List[RigidBodyLinkParams] = []
        for idx in range(FRANKA_NUM_DOF):
            lname = f"panda_link{idx + 1}"
            iner = PANDA_INERTIALS[lname]
            bodies.append(
                RigidBodyLinkParams(
                    name=lname,
                    joint_idx=idx,
                    mass_kg=float(iner["mass"]),  # type: ignore[arg-type]
                    com_local_m=tuple(float(v) for v in iner["xyz"]),  # type: ignore[attr-defined]
                    inertia_local_kg_m2=_inertia_matrix_from_tuple(iner["i"]),  # type: ignore[arg-type]
                    gravity_enabled=not self.cfg.robot_disable_gravity,
                )
            )
        if self.cfg.include_peg_payload:
            bodies.append(
                RigidBodyLinkParams(
                    name="peg_payload",
                    joint_idx=6,
                    mass_kg=float(self.cfg.peg_mass_kg),
                    com_local_m=self.cfg.peg_origin_from_link7_m,
                    inertia_local_kg_m2=_solid_cylinder_inertia(
                        float(self.cfg.peg_mass_kg),
                        float(self.cfg.peg_radius_m),
                        float(self.cfg.peg_length_m),
                    ),
                    gravity_enabled=not self.cfg.peg_disable_gravity,
                )
            )
        return bodies

    def _forward_frames(self, q: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """Return world transforms T[0..6], joint origins o[0..6], and joint axes z[0..6]."""
        t_cur = np.eye(4, dtype=np.float64)
        transforms: List[np.ndarray] = []
        origins: List[np.ndarray] = []
        axes: List[np.ndarray] = []
        for j in range(FRANKA_NUM_DOF):
            qj = float(q[j])
            cq, sq = math.cos(qj), math.sin(qj)
            t_rot = np.array(
                [
                    [cq, -sq, 0.0, 0.0],
                    [sq, cq, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            t_cur = t_cur @ self._joint_origins[j] @ t_rot
            transforms.append(t_cur.copy())
            origins.append(t_cur[:3, 3].copy())
            axes.append(t_cur[:3, 2].copy())
        return transforms, origins, axes

    def _body_jacobians_and_pose(
        self,
        body: RigidBodyLinkParams,
        transforms: List[np.ndarray],
        origins: List[np.ndarray],
        axes: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_b = transforms[body.joint_idx]
        r_b = t_b[:3, :3]
        p_c = t_b[:3, 3] + r_b @ np.asarray(body.com_local_m, dtype=np.float64)
        j_v = np.zeros((3, FRANKA_NUM_DOF), dtype=np.float64)
        j_w = np.zeros((3, FRANKA_NUM_DOF), dtype=np.float64)
        for j in range(body.joint_idx + 1):
            j_v[:, j] = np.cross(axes[j], p_c - origins[j])
            j_w[:, j] = axes[j]
        return j_v, j_w, p_c, r_b

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute exact symmetric positive-definite 7x7 rigid-body inertia matrix M(q)."""
        q_vec = _validate_vec7("q", q)
        transforms, origins, axes = self._forward_frames(q_vec)
        M = np.diag(self._armature.copy())
        for body in self._bodies:
            j_v, j_w, _, r_b = self._body_jacobians_and_pose(body, transforms, origins, axes)
            i_w = r_b @ body.inertia_local_kg_m2 @ r_b.T
            M += body.mass_kg * (j_v.T @ j_v) + j_w.T @ i_w @ j_w
        return 0.5 * (M + M.T)

    def mass_matrix_partials(self, q: np.ndarray, *, eps: float | None = None) -> np.ndarray:
        """Compute dM/dq_k via central finite differences; returns shape (7, 7, 7) [k, i, j]."""
        q_vec = _validate_vec7("q", q)
        h = float(self.cfg.christoffel_fd_eps if eps is None else eps)
        dM = np.zeros((FRANKA_NUM_DOF, FRANKA_NUM_DOF, FRANKA_NUM_DOF), dtype=np.float64)
        for k in range(FRANKA_NUM_DOF):
            qp = q_vec.copy()
            qm = q_vec.copy()
            qp[k] += h
            qm[k] -= h
            dM[k] = (self.mass_matrix(qp) - self.mass_matrix(qm)) / (2.0 * h)
        return dM

    def coriolis_matrix(self, q: np.ndarray, dq: np.ndarray, *, eps: float | None = None) -> np.ndarray:
        """Compute Christoffel-symbol Coriolis/centrifugal matrix C(q, dq) (7x7).

        Satisfies skew-symmetry of M_dot(q, dq) - 2 C(q, dq).
        """
        q_vec = _validate_vec7("q", q)
        dq_vec = _validate_vec7("dq", dq)
        dM = self.mass_matrix_partials(q_vec, eps=eps)
        # c_{ijk} = 0.5 * (dM_{ij}/dq_k + dM_{ik}/dq_j - dM_{jk}/dq_i)
        C = np.zeros((FRANKA_NUM_DOF, FRANKA_NUM_DOF), dtype=np.float64)
        for i in range(FRANKA_NUM_DOF):
            for j in range(FRANKA_NUM_DOF):
                c_ij = 0.0
                for k in range(FRANKA_NUM_DOF):
                    c_ijk = 0.5 * (dM[k, i, j] + dM[j, i, k] - dM[i, j, k])
                    c_ij += c_ijk * dq_vec[k]
                C[i, j] = c_ij
        return C

    def mass_matrix_time_derivative(self, q: np.ndarray, dq: np.ndarray, *, eps: float | None = None) -> np.ndarray:
        """Compute M_dot(q, dq) = sum_k (dM/dq_k) * dq_k."""
        dq_vec = _validate_vec7("dq", dq)
        dM = self.mass_matrix_partials(q, eps=eps)
        return np.tensordot(dq_vec, dM, axes=(0, 0))

    def coriolis_torque(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        return self.coriolis_matrix(q, dq) @ _validate_vec7("dq", dq)

    def potential_energy(self, q: np.ndarray) -> float:
        """Compute gravitational potential energy U(q) = -sum_b m_b g_world^T p_c,b(q)."""
        q_vec = _validate_vec7("q", q)
        transforms, origins, axes = self._forward_frames(q_vec)
        u_total = 0.0
        for body in self._bodies:
            if not body.gravity_enabled:
                continue
            _, _, p_c, _ = self._body_jacobians_and_pose(body, transforms, origins, axes)
            u_total -= body.mass_kg * float(np.dot(self._g_world, p_c))
        return u_total

    def kinetic_energy(self, q: np.ndarray, dq: np.ndarray) -> float:
        q_vec = _validate_vec7("q", q)
        dq_vec = _validate_vec7("dq", dq)
        return float(0.5 * dq_vec @ self.mass_matrix(q_vec) @ dq_vec)

    def total_energy(self, q: np.ndarray, dq: np.ndarray) -> float:
        return self.kinetic_energy(q, dq) + self.potential_energy(q)

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """Compute exact generalized gravity torque g(q) = grad_q U(q) = -sum_b m_b J_v,b^T g_world."""
        q_vec = _validate_vec7("q", q)
        transforms, origins, axes = self._forward_frames(q_vec)
        g = np.zeros(FRANKA_NUM_DOF, dtype=np.float64)
        for body in self._bodies:
            if not body.gravity_enabled:
                continue
            j_v, _, _, _ = self._body_jacobians_and_pose(body, transforms, origins, axes)
            g -= body.mass_kg * (j_v.T @ self._g_world)
        return g

    def friction_torque(self, dq: np.ndarray) -> np.ndarray:
        dq_vec = _validate_vec7("dq", dq)
        eps = max(float(self.cfg.friction_tanh_eps), 1e-4)
        return self._coul * np.tanh(dq_vec / eps) + self._visc * dq_vec

    def actuator_torque_with_mask(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q_vec = _validate_vec7("q", q)
        dq_vec = _validate_vec7("dq", dq)
        qt_vec = _validate_vec7("q_target", q_target)
        raw_tau = self._kp * (qt_vec - q_vec) - self._kd * dq_vec
        sat_tau = np.clip(raw_tau, -self._tau_lim, self._tau_lim)
        sat_mask = np.abs(sat_tau - raw_tau) > 1e-9
        return sat_tau, sat_mask

    def compute_acceleration(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
        *,
        external_torque: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve M(q) qdd = tau_act + tau_ext - C(q, dq) dq - g(q) - tau_friction."""
        q_vec = _validate_vec7("q", q)
        dq_vec = _validate_vec7("dq", dq)
        qt_vec = _validate_vec7("q_target", q_target)
        M = self.mass_matrix(q_vec)
        tau_act, sat_mask = self.actuator_torque_with_mask(q_vec, dq_vec, qt_vec)
        tau_ext = np.zeros(FRANKA_NUM_DOF, dtype=np.float64) if external_torque is None else _validate_vec7("external_torque", external_torque)
        rhs = (
            tau_act
            + tau_ext
            - self.coriolis_torque(q_vec, dq_vec)
            - self.gravity_torque(q_vec)
            - self.friction_torque(dq_vec)
        )
        qdd = np.linalg.solve(M, rhs)
        return qdd, tau_act, sat_mask

    def step_rk4(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
        dt_s: float | None = None,
        *,
        enforce_limits: bool = True,
        external_torque: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance one substep via classic RK4 for high-accuracy energy conservation."""
        dt = float(self.cfg.physics_dt_s if dt_s is None else dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt_s must be finite and > 0, got {dt_s!r}.")
        q0 = _validate_vec7("q", q)
        dq0 = _validate_vec7("dq", dq)
        qt = _validate_vec7("q_target", q_target)

        def deriv(qv: np.ndarray, dqv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            qdd, _, _ = self.compute_acceleration(qv, dqv, qt, external_torque=external_torque)
            return dqv, qdd

        _, tau0, sat_mask0 = self.compute_acceleration(q0, dq0, qt, external_torque=external_torque)
        k1_q, k1_v = deriv(q0, dq0)
        k2_q, k2_v = deriv(q0 + 0.5 * dt * k1_q, dq0 + 0.5 * dt * k1_v)
        k3_q, k3_v = deriv(q0 + 0.5 * dt * k2_q, dq0 + 0.5 * dt * k2_v)
        k4_q, k4_v = deriv(q0 + dt * k3_q, dq0 + dt * k3_v)

        q_next = q0 + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        dq_next = dq0 + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        if enforce_limits:
            dq_next = np.clip(dq_next, -self._vel_lim, self._vel_lim)
            q_next = np.clip(q_next, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        return q_next, dq_next, tau0, sat_mask0

    def rollout_open_loop(
        self,
        q_targets: np.ndarray,
        q0: np.ndarray,
        dq0: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        """Deterministically roll out a 100 Hz q_target sequence using RK4 substeps."""
        qt_arr = np.asarray(q_targets, dtype=np.float64)
        if qt_arr.ndim != 2 or qt_arr.shape[1] != FRANKA_NUM_DOF:
            raise ValueError(f"q_targets must have shape (N, {FRANKA_NUM_DOF}), got {qt_arr.shape}.")
        if not np.all(np.isfinite(qt_arr)):
            raise ValueError("q_targets must contain only finite values.")
        n = qt_arr.shape[0]
        q = _validate_vec7("q0", q0).copy()
        dq = np.zeros(FRANKA_NUM_DOF, dtype=np.float64) if dq0 is None else _validate_vec7("dq0", dq0).copy()
        q_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
        dq_hist = np.zeros((n, FRANKA_NUM_DOF), dtype=np.float64)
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
            for _ in range(self.cfg.decimation):
                q, dq, tau_last, sat_mask = self.step_rk4(q, dq, qt_arr[k], self.cfg.physics_dt_s)
                sat_any_joint |= sat_mask
            tau_hist[k] = tau_last
            sat_joint_hist[k] = sat_any_joint
            sat_hist[k] = bool(np.any(sat_any_joint))
        return {
            "timestamp_s": timestamps,
            "q_rad": q_hist,
            "dq_rad_s": dq_hist,
            "tau_act": tau_hist,
            "saturated": sat_hist,
            "saturated_per_joint": sat_joint_hist,
        }

    def body_names(self) -> Tuple[str, ...]:
        return tuple(b.name for b in self._bodies)

    def body_masses(self) -> Dict[str, float]:
        return {b.name: b.mass_kg for b in self._bodies}
