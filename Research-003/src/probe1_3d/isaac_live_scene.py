"""Real Isaac Sim 5.1.0 / Isaac Lab v2.3.2 Franka Peg-in-Hole physical scene & sensor validation.

Provides:
- CPU-testable physical specifications for the Franka Panda robot, table, peg rigid body,
  hollow 4-wall hole fixture with real collision geometry, physics material, RGB-D cameras,
  and contact/wrench sensors.
- Lazy Isaac Lab `InteractiveSceneCfg` builder using `ArticulationCfg`, `RigidObjectCfg`,
  `CameraCfg`, and `ContactSensorCfg` (imported only when Isaac Lab is present).
- Strict tensor validation for RGB, depth, contact forces, and 6-axis wrench without ever
  fabricating sensor readings or marking unimplemented sensors (e.g. 64-taxel TacSL) as live.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from probe1_3d.isaac_peginhole_env import IsaacLabPegInHoleEnvConfig, PhysicsMaterialConfig
from probe1_3d.sim_assets import FRANKA_PINNED_COMMIT


def _check_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")


def _check_finite_nonneg(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")


@dataclass(frozen=True)
class TableSpec:
    """Physical table supporting the hole fixture and workspace."""

    prim_path: str = "{ENV_REGEX_NS}/Table"
    size_xyz: Tuple[float, float, float] = (1.0, 1.2, 0.05)
    center_xyz: Tuple[float, float, float] = (0.50, 0.0, -0.025)

    def __post_init__(self) -> None:
        for idx, dim in enumerate(self.size_xyz):
            _check_finite_positive(f"TableSpec.size_xyz[{idx}]", dim)
        for idx, coord in enumerate(self.center_xyz):
            if not math.isfinite(coord):
                raise ValueError(f"TableSpec.center_xyz[{idx}] must be finite, got {coord!r}.")


@dataclass(frozen=True)
class PegRigidBodySpec:
    """Dynamic rigid-body peg with explicit mass, radius, length, and collision properties."""

    prim_path: str = "{ENV_REGEX_NS}/Peg"
    mass_kg: float = 0.350
    radius_m: float = 0.010
    length_m: float = 0.060
    init_pos_xyz: Tuple[float, float, float] = (0.50, 0.0, 0.120)

    def __post_init__(self) -> None:
        _check_finite_positive("PegRigidBodySpec.mass_kg", self.mass_kg)
        _check_finite_positive("PegRigidBodySpec.radius_m", self.radius_m)
        _check_finite_positive("PegRigidBodySpec.length_m", self.length_m)
        for idx, coord in enumerate(self.init_pos_xyz):
            if not math.isfinite(coord):
                raise ValueError(f"PegRigidBodySpec.init_pos_xyz[{idx}] must be finite.")


@dataclass(frozen=True)
class HoleFixtureSpec:
    """Hollow 4-wall hole fixture with physical aperture matching peg_radius + clearance."""

    prim_prefix: str = "{ENV_REGEX_NS}/HoleFixture"
    center_xy: Tuple[float, float] = (0.50, 0.0)
    hole_radius_m: float = 0.01045
    hole_depth_m: float = 0.035
    outer_half_width_m: float = 0.060

    def __post_init__(self) -> None:
        _check_finite_positive("HoleFixtureSpec.hole_radius_m", self.hole_radius_m)
        _check_finite_positive("HoleFixtureSpec.hole_depth_m", self.hole_depth_m)
        _check_finite_positive("HoleFixtureSpec.outer_half_width_m", self.outer_half_width_m)
        if self.outer_half_width_m <= self.hole_radius_m:
            raise ValueError("outer_half_width_m must exceed hole_radius_m.")

    def wall_cuboids(self) -> Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Return (size_xyz, center_xyz) for 4 surrounding walls forming the square-approximated hole."""
        r = self.hole_radius_m
        w = self.outer_half_width_m
        h = self.hole_depth_m
        cx, cy = self.center_xy
        wall_t = w - r
        full_span = 2.0 * w
        inner_span = 2.0 * r
        z_mid = 0.5 * h
        return {
            "wall_pos_x": ((wall_t, full_span, h), (cx + r + 0.5 * wall_t, cy, z_mid)),
            "wall_neg_x": ((wall_t, full_span, h), (cx - r - 0.5 * wall_t, cy, z_mid)),
            "wall_pos_y": ((inner_span, wall_t, h), (cx, cy + r + 0.5 * wall_t, z_mid)),
            "wall_neg_y": ((inner_span, wall_t, h), (cx, cy - r - 0.5 * wall_t, z_mid)),
        }


@dataclass(frozen=True)
class PegHandAttachmentSpec:
    """Explicit rigid tool-mount transform attaching the peg to panda_hand.

    NOTE: This is a rigid tool mount (UsdPhysics.FixedJoint), NOT a physical
    two-finger gripper grasp.
    """

    hand_body_name: str = "panda_hand"
    offset_pos_m: Tuple[float, float, float] = (0.0, 0.0, 0.1334)
    offset_quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    attachment_type: str = "rigid_tool_mount"
    max_pos_drift_m: float = 0.002
    max_rot_drift_rad: float = 0.02

    def __post_init__(self) -> None:
        if not self.hand_body_name.strip():
            raise ValueError("hand_body_name must be non-empty.")
        if self.attachment_type != "rigid_tool_mount":
            raise ValueError(f"Unsupported attachment_type: {self.attachment_type!r}")
        for idx, c in enumerate(self.offset_pos_m):
            if not math.isfinite(c):
                raise ValueError(f"offset_pos_m[{idx}] must be finite.")
        q_norm = math.sqrt(sum(float(x) * float(x) for x in self.offset_quat_wxyz))
        if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 1e-3:
            raise ValueError(f"offset_quat_wxyz must be unit-norm, got norm={q_norm}.")
        _check_finite_positive("max_pos_drift_m", self.max_pos_drift_m)
        _check_finite_positive("max_rot_drift_rad", self.max_rot_drift_rad)


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 1e-12:
        raise ValueError("Zero-norm quaternion.")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in np.asarray(q1, dtype=np.float64).reshape(4)]
    w2, x2, y2, z2 = [float(v) for v in np.asarray(q2, dtype=np.float64).reshape(4)]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=np.float64)


def compute_expected_peg_pose_from_hand(
    hand_pos_w: np.ndarray,
    hand_quat_wxyz: np.ndarray,
    attachment: PegHandAttachmentSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world peg pose from panda_hand pose and rigid tool-mount transform."""
    r_hand = _quat_wxyz_to_rotmat(hand_quat_wxyz)
    pos = np.asarray(hand_pos_w, dtype=np.float64).reshape(3) + r_hand @ np.asarray(
        attachment.offset_pos_m, dtype=np.float64
    )
    quat = _quat_mul_wxyz(hand_quat_wxyz, np.asarray(attachment.offset_quat_wxyz, dtype=np.float64))
    return pos.astype(np.float32), quat.astype(np.float32)


def compute_peg_pose_relative_to_hand(
    hand_pos_w: np.ndarray,
    hand_quat_wxyz: np.ndarray,
    peg_pos_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute peg pose expressed in panda_hand local frame."""
    r_hand = _quat_wxyz_to_rotmat(hand_quat_wxyz)
    rel_pos = r_hand.T @ (
        np.asarray(peg_pos_w, dtype=np.float64).reshape(3) - np.asarray(hand_pos_w, dtype=np.float64).reshape(3)
    )
    rel_quat = _quat_mul_wxyz(_quat_conj_wxyz(hand_quat_wxyz), peg_quat_wxyz)
    return rel_pos.astype(np.float32), rel_quat.astype(np.float32)


def compute_peg_endpoints_w(
    peg_pos_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
    peg_length_m: float = 0.060,
    *,
    hand_quat_wxyz: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute both physical endpoints of the peg cylinder in world coordinates.

    When attached to ``panda_hand`` with identity local rotation ``(1, 0, 0, 0)``,
    ``panda_hand`` local ``+Z`` points downward toward the table (``-Z_world`` at
    ``FRANKA_HOME_Q_RAD``), so ``local_pos_z_endpoint_w`` (``+0.5 * L``) is the
    physical insertion tip. Passing ``hand_quat_wxyz`` verifies the peg local
    ``+Z`` axis matches the hand local ``+Z`` axis.
    """
    pos = np.asarray(peg_pos_w, dtype=np.float64).reshape(3)
    q_arr = np.asarray(peg_quat_wxyz, dtype=np.float64).reshape(4)
    q_norm = float(np.linalg.norm(q_arr))
    if not bool(np.all(np.isfinite(q_arr))) or q_norm <= 1e-12:
        raise ValueError("Invalid or zero-norm peg quaternion.")
    q_unit = q_arr / q_norm
    r_peg = _quat_wxyz_to_rotmat(q_unit)
    half_len = 0.5 * float(peg_length_m)
    peg_local_z_w = r_peg @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Desired downward world axis is (0, 0, -1) since insertion tip is along local +Z.
    dot_down = max(-1.0, min(1.0, float(np.dot(peg_local_z_w, np.array([0.0, 0.0, -1.0], dtype=np.float64)))))
    peg_axis_error_rad = float(math.acos(dot_down))
    pos_z_end = pos + r_peg @ np.array([0.0, 0.0, half_len], dtype=np.float64)
    neg_z_end = pos + r_peg @ np.array([0.0, 0.0, -half_len], dtype=np.float64)
    aligned_with_hand_z: Optional[bool] = None
    if hand_quat_wxyz is not None:
        r_hand = _quat_wxyz_to_rotmat(hand_quat_wxyz)
        hand_local_z_w = r_hand @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        aligned_with_hand_z = bool(float(np.dot(peg_local_z_w, hand_local_z_w)) > 0.999)
    return {
        "peg_root_w": pos.astype(np.float32),
        "peg_root_quat_wxyz": q_unit.astype(np.float32),
        "peg_local_z_w": peg_local_z_w.astype(np.float32),
        "peg_axis_z_world": peg_local_z_w.astype(np.float32),
        "peg_axis_error_rad": peg_axis_error_rad,
        "local_pos_z_endpoint_w": pos_z_end.astype(np.float32),
        "local_neg_z_endpoint_w": neg_z_end.astype(np.float32),
        "insertion_tip_w": pos_z_end.astype(np.float32),
        "insertion_tip_local_sign": "+0.5*L",
        "pointing_down_in_world": bool(float(peg_local_z_w[2]) < -0.5),
        "aligned_with_hand_z": aligned_with_hand_z,
        "peg_length_m": float(peg_length_m),
    }


def compute_peg_tip_pos_w(
    peg_pos_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
    peg_length_m: float = 0.060,
) -> np.ndarray:
    """Compute world-frame peg insertion tip position (half peg_length_m along peg local +Z).

    NOTE: When rigidly attached to ``panda_hand`` with ``offset_quat_wxyz=(1,0,0,0)``,
    peg local ``+Z`` matches ``panda_hand`` local ``+Z`` (pointing down toward the table).
    If the peg is unattached with world-identity orientation, local ``+Z`` points up.
    """
    return compute_peg_endpoints_w(
        peg_pos_w, peg_quat_wxyz, peg_length_m=peg_length_m
    )["insertion_tip_w"]


def compute_peg_tip_velocity_w(
    peg_lin_vel_w: np.ndarray,
    peg_ang_vel_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
    peg_length_m: float = 0.060,
) -> np.ndarray:
    """Compute world-frame peg tip velocity: v_tip = v_root + cross(omega_world, r_tip_world)."""
    v_root = np.asarray(peg_lin_vel_w, dtype=np.float64).reshape(3)
    omega_world = np.asarray(peg_ang_vel_w, dtype=np.float64).reshape(3)
    r_peg = _quat_wxyz_to_rotmat(peg_quat_wxyz)
    r_tip_world = r_peg @ np.array([0.0, 0.0, 0.5 * float(peg_length_m)], dtype=np.float64)
    v_tip = v_root + np.cross(omega_world, r_tip_world)
    return v_tip.astype(np.float32)


def compute_peg_geometry_metrics(
    *,
    ee_pos_w: np.ndarray,
    peg_pos_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
    hole_mouth_xyz: Tuple[float, float, float],
    hole_depth_m: float,
    peg_length_m: float = 0.060,
    contact_force_n: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute explicit EE, peg-center, peg-tip, hole-mouth, and insertion-depth geometry."""
    ee = np.asarray(ee_pos_w, dtype=np.float32).reshape(3)
    peg_c = np.asarray(peg_pos_w, dtype=np.float32).reshape(3)
    peg_tip = compute_peg_tip_pos_w(peg_c, peg_quat_wxyz, peg_length_m=peg_length_m)
    hx, hy, hz = [float(v) for v in hole_mouth_xyz]
    radial_err = float(math.hypot(float(peg_tip[0]) - hx, float(peg_tip[1]) - hy))
    insertion_depth_m = float(hz - float(peg_tip[2]))
    force_norm = (
        float(np.linalg.norm(np.asarray(contact_force_n, dtype=np.float32)))
        if contact_force_n is not None
        else 0.0
    )
    return {
        "ee_pos_m": [round(float(v), 6) for v in ee],
        "peg_center_pos_m": [round(float(v), 6) for v in peg_c],
        "peg_tip_pos_m": [round(float(v), 6) for v in peg_tip],
        "hole_mouth_pos_m": [round(hx, 6), round(hy, 6), round(hz, 6)],
        "hole_depth_m": round(float(hole_depth_m), 6),
        "insertion_depth_m": round(insertion_depth_m, 6),
        "radial_alignment_error_m": round(radial_err, 6),
        "peg_wall_contact_force_n": round(force_norm, 6),
    }


def verify_peg_hand_attachment(
    hand_pos_w: np.ndarray,
    hand_quat_wxyz: np.ndarray,
    peg_pos_w: np.ndarray,
    peg_quat_wxyz: np.ndarray,
    attachment: PegHandAttachmentSpec,
) -> Dict[str, Any]:
    """Verify peg-to-hand relative transform stays within numerical tolerance."""
    rel_pos, rel_quat = compute_peg_pose_relative_to_hand(hand_pos_w, hand_quat_wxyz, peg_pos_w, peg_quat_wxyz)
    expected_pos = np.asarray(attachment.offset_pos_m, dtype=np.float32)
    pos_err_m = float(np.linalg.norm(rel_pos - expected_pos))
    dot = abs(float(np.dot(rel_quat, np.asarray(attachment.offset_quat_wxyz, dtype=np.float32))))
    dot = min(1.0, max(-1.0, dot))
    rot_err_rad = float(2.0 * math.acos(dot))
    ok = pos_err_m <= attachment.max_pos_drift_m and rot_err_rad <= attachment.max_rot_drift_rad
    return {
        "attached": ok,
        "attachment_type": attachment.attachment_type,
        "peg_rel_hand_pos_m": rel_pos.tolist(),
        "peg_rel_hand_quat_wxyz": rel_quat.tolist(),
        "pos_err_m": pos_err_m,
        "rot_err_rad": rot_err_rad,
    }


def attach_peg_to_hand_usd(
    stage: Any,
    *,
    robot_prim_path: str,
    peg_prim_path: str,
    attachment: PegHandAttachmentSpec,
    joint_prim_path: str = "/World/envs/env_0/PegHandFixedJoint",
) -> str:  # pragma: no cover - requires pxr / live Isaac Sim USD stage
    """Idempotently create or reuse a UsdPhysics.FixedJoint rigidly mounting the peg to panda_hand."""
    from pxr import Gf, UsdPhysics  # type: ignore

    hand_path = f"{robot_prim_path.replace('{ENV_REGEX_NS}', '/World/envs/env_0')}/{attachment.hand_body_name}"
    peg_path = peg_prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
    existing = stage.GetPrimAtPath(joint_prim_path) if hasattr(stage, "GetPrimAtPath") else None
    if existing is not None and getattr(existing, "IsValid", lambda: False)():
        joint = UsdPhysics.FixedJoint(existing)
    else:
        joint = UsdPhysics.FixedJoint.Define(stage, joint_prim_path)
    joint.CreateBody0Rel().SetTargets([hand_path])
    joint.CreateBody1Rel().SetTargets([peg_path])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(x) for x in attachment.offset_pos_m]))
    qw, qx, qy, qz = [float(x) for x in attachment.offset_quat_wxyz]
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    return joint_prim_path


def resolve_hole_geometry(spec: "LivePegInHoleSceneSpec") -> Dict[str, Any]:
    """Single source of truth for physical USD HoleFixture, controller target, and telemetry."""
    hx, hy = float(spec.hole.center_xy[0]), float(spec.hole.center_xy[1])
    hz = float(spec.hole.hole_depth_m)
    return {
        "hole_center_xy_m": (hx, hy),
        "hole_mouth_xyz_m": (hx, hy, hz),
        "hole_depth_m": hz,
        "hole_radius_m": float(spec.hole.hole_radius_m),
        "peg_radius_m": float(spec.peg.radius_m),
        "radial_clearance_m": float(spec.hole.hole_radius_m - spec.peg.radius_m),
        "prim_prefix": spec.hole.prim_prefix,
        "wall_prim_paths": build_contact_sensor_filter_paths(spec),
    }


@dataclass(frozen=True)
class LivePegInHoleSceneSpec:
    """Complete validated specification for the real Isaac Lab Franka peg-in-hole scene."""

    physics_dt: float = 0.002
    decimation: int = 5
    robot_prim_path: str = "{ENV_REGEX_NS}/Robot"
    franka_commit: str = FRANKA_PINNED_COMMIT
    table: TableSpec = field(default_factory=TableSpec)
    peg: PegRigidBodySpec = field(default_factory=PegRigidBodySpec)
    hole: HoleFixtureSpec = field(default_factory=HoleFixtureSpec)
    material: PhysicsMaterialConfig = field(default_factory=PhysicsMaterialConfig)
    peg_attachment: PegHandAttachmentSpec = field(default_factory=PegHandAttachmentSpec)
    env_cfg: IsaacLabPegInHoleEnvConfig = field(default_factory=IsaacLabPegInHoleEnvConfig)
    enable_cameras: bool = True

    def __post_init__(self) -> None:
        _check_finite_positive("LivePegInHoleSceneSpec.physics_dt", self.physics_dt)
        if self.decimation <= 0:
            raise ValueError("decimation must be positive.")
        if self.hole.hole_radius_m <= self.peg.radius_m:
            raise ValueError("hole_radius_m must strictly exceed peg.radius_m for positive clearance.")
        _check_finite_nonneg("material.static_friction", self.material.static_friction)
        _check_finite_nonneg("material.dynamic_friction", self.material.dynamic_friction)
        if self.material.dynamic_friction > self.material.static_friction:
            raise ValueError("dynamic_friction cannot exceed static_friction.")
        _check_finite_nonneg("material.restitution", self.material.restitution)
        if not (0.0 <= self.material.restitution <= 1.0):
            raise ValueError("restitution must be in [0, 1].")
        _check_finite_positive("material.contact_offset_m", self.material.contact_offset_m)
        _check_finite_nonneg("material.rest_offset_m", self.material.rest_offset_m)
        if self.material.contact_offset_m <= self.material.rest_offset_m:
            raise ValueError("contact_offset_m must exceed rest_offset_m.")

    def summary(self) -> Dict[str, Any]:
        return {
            "physics_dt": self.physics_dt,
            "decimation": self.decimation,
            "robot_prim_path": self.robot_prim_path,
            "franka_commit": self.franka_commit,
            "table": asdict(self.table),
            "peg": asdict(self.peg),
            "hole": asdict(self.hole),
            "hole_walls": list(self.hole.wall_cuboids().keys()),
            "material": asdict(self.material),
            "peg_attachment": asdict(self.peg_attachment),
            "enable_cameras": self.enable_cameras,
        }


def resolve_hole_fixture_parent_prim_path(
    spec: LivePegInHoleSceneSpec,
    *,
    env_index: int = 0,
) -> str:
    """Resolve the concrete USD parent Xform path for HoleFixture walls."""
    return spec.hole.prim_prefix.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_index}")


def ensure_hole_fixture_parent_prim(
    spec: LivePegInHoleSceneSpec,
    *,
    stage: Any = None,
    env_index: int = 0,
) -> str:
    """Ensure the parent Xform prim for HoleFixture exists before InteractiveScene spawns walls."""
    parent_path = resolve_hole_fixture_parent_prim_path(spec, env_index=env_index)
    if stage is None:
        import omni.usd  # type: ignore

        stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError(f"USD stage is not initialized; cannot create parent prim {parent_path!r}.")

    existing = stage.GetPrimAtPath(parent_path)
    if existing is not None and getattr(existing, "IsValid", lambda: False)():
        return parent_path

    from pxr import UsdGeom  # type: ignore

    parts = [p for p in parent_path.split("/") if p]
    accum = ""
    for part in parts:
        accum = f"{accum}/{part}"
        prim = stage.GetPrimAtPath(accum)
        if prim is None or not getattr(prim, "IsValid", lambda: False)():
            UsdGeom.Xform.Define(stage, accum)
    return parent_path


def build_contact_sensor_filter_paths(spec: LivePegInHoleSceneSpec) -> List[str]:
    """Return explicit per-wall USD prim paths for ContactSensorCfg.filter_prim_paths_expr."""
    return [
        f"{spec.hole.prim_prefix}/wall_pos_x",
        f"{spec.hole.prim_prefix}/wall_neg_x",
        f"{spec.hole.prim_prefix}/wall_pos_y",
        f"{spec.hole.prim_prefix}/wall_neg_y",
    ]


def build_isaac_lab_interactive_scene_cfg(
    spec: LivePegInHoleSceneSpec,
    *,
    num_envs: int = 1,
    env_spacing: float = 2.0,
) -> Any:
    """Construct an Isaac Lab InteractiveSceneCfg using real Isaac Lab v2.3.2 APIs."""
    import isaaclab.sim as sim_utils  # type: ignore
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg  # type: ignore
    from isaaclab.scene import InteractiveSceneCfg  # type: ignore
    from isaaclab.sensors import CameraCfg, ContactSensorCfg  # type: ignore
    from isaaclab.utils import configclass  # type: ignore
    from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG  # type: ignore

    phys_mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=spec.material.static_friction,
        dynamic_friction=spec.material.dynamic_friction,
        restitution=spec.material.restitution,
    )
    collision_props = sim_utils.CollisionPropertiesCfg(
        collision_enabled=True,
        contact_offset=spec.material.contact_offset_m,
        rest_offset=spec.material.rest_offset_m,
    )

    robot_cfg: ArticulationCfg = FRANKA_PANDA_CFG.replace(prim_path=spec.robot_prim_path)
    if getattr(robot_cfg, "spawn", None) is not None:
        robot_cfg.spawn.activate_contact_sensors = True
        if getattr(robot_cfg.spawn, "rigid_props", None) is not None:
            robot_cfg.spawn.rigid_props.disable_gravity = True

    table_cfg = RigidObjectCfg(
        prim_path=spec.table.prim_path,
        spawn=sim_utils.CuboidCfg(
            size=spec.table.size_xyz,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=collision_props,
            physics_material=phys_mat,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=spec.table.center_xyz),
    )

    peg_cfg = RigidObjectCfg(
        prim_path=spec.peg.prim_path,
        spawn=sim_utils.CylinderCfg(
            radius=spec.peg.radius_m,
            height=spec.peg.length_m,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=spec.peg.mass_kg),
            collision_props=collision_props,
            physics_material=phys_mat,
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=spec.peg.init_pos_xyz),
    )

    walls = spec.hole.wall_cuboids()

    def _wall_cfg(name: str) -> RigidObjectCfg:
        size_xyz, pos_xyz = walls[name]
        return RigidObjectCfg(
            prim_path=f"{spec.hole.prim_prefix}/{name}",
            spawn=sim_utils.CuboidCfg(
                size=size_xyz,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=collision_props,
                physics_material=phys_mat,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos_xyz),
        )

    peg_contact_cfg = ContactSensorCfg(
        prim_path=spec.peg.prim_path,
        update_period=0.0,
        history_length=1,
        track_friction_forces=True,
        filter_prim_paths_expr=build_contact_sensor_filter_paths(spec),
    )

    light_cfg = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.95, 0.95, 0.95)),
    )

    wrist_cam_cfg: Optional[CameraCfg] = None
    workspace_cam_cfg: Optional[CameraCfg] = None
    if spec.enable_cameras:
        wrist_cam_cfg = CameraCfg(
            prim_path=f"{spec.robot_prim_path}/panda_hand/wrist_rgbd",
            update_period=0.0,
            height=spec.env_cfg.wrist_camera.height,
            width=spec.env_cfg.wrist_camera.width,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                horizontal_aperture=20.955,
                clipping_range=(
                    spec.env_cfg.wrist_camera.min_depth_m,
                    spec.env_cfg.wrist_camera.max_depth_m,
                ),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.05, 0.0, 0.04),
                rot=(1.0, 0.0, 0.0, 0.0),
                convention="ros",
            ),
        )
        workspace_cam_cfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/workspace_rgbd",
            update_period=0.0,
            height=spec.env_cfg.workspace_camera.height,
            width=spec.env_cfg.workspace_camera.width,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                horizontal_aperture=20.955,
                clipping_range=(
                    spec.env_cfg.workspace_camera.min_depth_m,
                    spec.env_cfg.workspace_camera.max_depth_m,
                ),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.85, 0.0, 0.35),
                rot=(0.5, 0.5, -0.5, -0.5),
                convention="ros",
            ),
        )

    @configclass
    class PegInHoleInteractiveSceneCfg(InteractiveSceneCfg):
        light: AssetBaseCfg = light_cfg
        robot: ArticulationCfg = robot_cfg
        table: RigidObjectCfg = table_cfg
        peg: RigidObjectCfg = peg_cfg
        hole_wall_pos_x: RigidObjectCfg = _wall_cfg("wall_pos_x")
        hole_wall_neg_x: RigidObjectCfg = _wall_cfg("wall_neg_x")
        hole_wall_pos_y: RigidObjectCfg = _wall_cfg("wall_pos_y")
        hole_wall_neg_y: RigidObjectCfg = _wall_cfg("wall_neg_y")
        peg_contact_sensor: ContactSensorCfg = peg_contact_cfg
        wrist_rgbd: Optional[CameraCfg] = wrist_cam_cfg
        workspace_rgbd: Optional[CameraCfg] = workspace_cam_cfg

    return PegInHoleInteractiveSceneCfg(num_envs=num_envs, env_spacing=env_spacing)


def _to_numpy(tensor_or_arr: Any) -> np.ndarray:
    if hasattr(tensor_or_arr, "detach"):
        return tensor_or_arr.detach().cpu().numpy()
    return np.asarray(tensor_or_arr)


def validate_rgbd_sensor_output(
    camera_obj: Any,
    *,
    expected_height: int = 180,
    expected_width: int = 320,
) -> Dict[str, Any]:
    """Validate live RGB and depth camera tensors without fabricating missing buffers."""
    data = getattr(camera_obj, "data", None)
    output = getattr(data, "output", None)
    if output is None or "rgb" not in output or "distance_to_image_plane" not in output:
        return {
            "passed": False,
            "status": "UNAVAILABLE",
            "reason": "Camera output buffers ('rgb', 'distance_to_image_plane') not populated.",
        }

    rgb_np = _to_numpy(output["rgb"])
    depth_np = _to_numpy(output["distance_to_image_plane"])

    rgb_shape_ok = (
        rgb_np.ndim >= 3
        and rgb_np.shape[-3:-1] == (expected_height, expected_width)
        and rgb_np.shape[-1] in (3, 4)
    )
    depth_shape = depth_np.shape[:-1] if (depth_np.ndim >= 3 and depth_np.shape[-1] == 1) else depth_np.shape
    depth_shape_ok = len(depth_shape) >= 2 and depth_shape[-2:] == (expected_height, expected_width)

    rgb_finite = bool(np.isfinite(rgb_np).all()) if rgb_np.size > 0 else False
    depth_finite = bool(np.isfinite(depth_np).all()) if depth_np.size > 0 else False
    depth_positive = bool((depth_np > 0.0).all()) if (depth_shape_ok and depth_finite) else False

    passed = bool(rgb_shape_ok and depth_shape_ok and rgb_finite and depth_finite and depth_positive)
    return {
        "passed": passed,
        "status": "PASSED" if passed else "FAILED",
        "rgb_shape": list(rgb_np.shape),
        "rgb_dtype": str(rgb_np.dtype),
        "depth_shape": list(depth_np.shape),
        "depth_dtype": str(depth_np.dtype),
        "rgb_finite": rgb_finite,
        "rgb_shape_valid": bool(rgb_shape_ok),
        "depth_finite": depth_finite,
        "depth_shape_valid": bool(depth_shape_ok),
        "depth_positive": depth_positive,
        "depth_nonnegative": bool((depth_np >= 0.0).all()) if depth_finite else False,
        "depth_min": float(depth_np.min()) if depth_np.size else None,
        "depth_max": float(depth_np.max()) if depth_np.size else None,
    }


def extract_filtered_peg_wall_contact_force(
    contact_sensor_obj: Any,
    *,
    expected_num_filters: int = 4,
    require_friction: bool = False,
) -> Dict[str, Any]:
    """Extract peg-vs-HoleFixture wall normal (``force_matrix_w``) and friction (``friction_forces_w``) forces.

    Adapted from InsertAnything's filtered `force_matrix_w` contact pattern
    (BSD 3-Clause, Copyright (c) 2026 InsertAnything contributors): sums only
    across filtered wall collision partners so panda_hand / FixedJoint coupling
    forces in `net_forces_w` are excluded. Never falls back to `net_forces_w`.

    When `friction_forces_w` is present and shape-matched, computes
    `F_resultant_world = F_normal_world + F_friction_world` per wall and net.
    Never treats missing friction data as zero friction.
    """
    cs_data = getattr(contact_sensor_obj, "data", None)
    force_matrix = getattr(cs_data, "force_matrix_w", None)
    if force_matrix is None:
        return {
            "passed": False,
            "status": "UNAVAILABLE",
            "source": "force_matrix_w_missing",
            "net_wall_force_n": None,
            "friction_available": False,
            "net_wall_friction_force_n": None,
            "net_wall_resultant_force_n": None,
            "torque_available": False,
            "wrench_6d_available": False,
            "reason": (
                "ContactSensor.data.force_matrix_w is unavailable; refusing to substitute "
                "unfiltered net_forces_w (which includes gripper/FixedJoint coupling)."
            ),
        }

    fm_np = _to_numpy(force_matrix)
    if fm_np.ndim != 4 or fm_np.shape[-1] != 3 or fm_np.shape[0] < 1 or fm_np.shape[1] < 1 or fm_np.shape[2] < 1:
        return {
            "passed": False,
            "status": "FAILED",
            "source": "force_matrix_w",
            "net_wall_force_n": None,
            "friction_available": False,
            "net_wall_friction_force_n": None,
            "net_wall_resultant_force_n": None,
            "torque_available": False,
            "wrench_6d_available": False,
            "shape": list(fm_np.shape),
            "reason": f"Expected 4D force_matrix_w (N_env, N_body, N_filter, 3), got {fm_np.shape}.",
        }
    if not bool(np.isfinite(fm_np).all()):
        return {
            "passed": False,
            "status": "FAILED",
            "source": "force_matrix_w",
            "net_wall_force_n": None,
            "friction_available": False,
            "net_wall_friction_force_n": None,
            "net_wall_resultant_force_n": None,
            "torque_available": False,
            "wrench_6d_available": False,
            "shape": list(fm_np.shape),
            "finite": False,
            "reason": "ContactSensor.data.force_matrix_w contains non-finite/NaN values.",
        }
    if expected_num_filters > 0 and fm_np.shape[2] != expected_num_filters:
        return {
            "passed": False,
            "status": "FAILED",
            "source": "force_matrix_w",
            "net_wall_force_n": None,
            "friction_available": False,
            "net_wall_friction_force_n": None,
            "net_wall_resultant_force_n": None,
            "torque_available": False,
            "wrench_6d_available": False,
            "shape": list(fm_np.shape),
            "reason": f"Expected {expected_num_filters} HoleFixture wall filters, got {fm_np.shape[2]}.",
        }

    wall_forces = fm_np[0, 0]  # (N_filter, 3) in order [wall_pos_x, wall_neg_x, wall_pos_y, wall_neg_y]
    filter_names = ["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"][: int(fm_np.shape[2])]
    net_wall_vec = wall_forces.sum(axis=0).astype(np.float32)
    per_filter_vectors = [[float(c) for c in wall_forces[i]] for i in range(int(fm_np.shape[2]))]
    per_filter_norms = [float(x) for x in np.linalg.norm(wall_forces, axis=-1)]

    # AC.37P5: friction_forces_w integration (never substitutes normal or assumes zero)
    friction_raw = getattr(cs_data, "friction_forces_w", None)
    friction_available = False
    friction_error: Optional[str] = None
    net_fric_vec: Optional[np.ndarray] = None
    fric_norm: Optional[float] = None
    per_filter_fric_vectors: Optional[List[List[float]]] = None
    per_filter_fric_norms: Optional[List[float]] = None
    net_res_vec: Optional[np.ndarray] = None
    res_norm: Optional[float] = None
    per_filter_res_vectors: Optional[List[List[float]]] = None
    per_filter_res_norms: Optional[List[float]] = None

    if friction_raw is None:
        friction_error = "ContactSensor.data.friction_forces_w is unavailable"
    else:
        fr_np = _to_numpy(friction_raw)
        if fr_np.shape != fm_np.shape:
            friction_error = (
                f"friction_forces_w shape {fr_np.shape} does not match force_matrix_w shape {fm_np.shape}."
            )
        elif not bool(np.isfinite(fr_np).all()):
            friction_error = "ContactSensor.data.friction_forces_w contains non-finite/NaN values."
        else:
            friction_available = True
            wall_fric = fr_np[0, 0]
            wall_res = (wall_forces + wall_fric).astype(np.float32)
            net_fric_vec = wall_fric.sum(axis=0).astype(np.float32)
            fric_norm = float(np.linalg.norm(net_fric_vec))
            per_filter_fric_vectors = [[float(c) for c in wall_fric[i]] for i in range(int(fr_np.shape[2]))]
            per_filter_fric_norms = [float(x) for x in np.linalg.norm(wall_fric, axis=-1)]
            net_res_vec = wall_res.sum(axis=0).astype(np.float32)
            res_norm = float(np.linalg.norm(net_res_vec))
            per_filter_res_vectors = [[float(c) for c in wall_res[i]] for i in range(int(fr_np.shape[2]))]
            per_filter_res_norms = [float(x) for x in np.linalg.norm(wall_res, axis=-1)]

    if require_friction and not friction_available:
        return {
            "passed": False,
            "status": "FAILED",
            "source": "force_matrix_w+friction_forces_w_missing",
            "coordinate_frame": "world",
            "units": "N",
            "filter_names": filter_names,
            "net_wall_force_n": net_wall_vec,
            "force_norm_n": float(np.linalg.norm(net_wall_vec)),
            "per_filter_vectors_n": per_filter_vectors,
            "per_filter_norms_n": per_filter_norms,
            "friction_available": False,
            "net_wall_friction_force_n": None,
            "friction_norm_n": None,
            "per_filter_friction_vectors_n": None,
            "per_filter_friction_norms_n": None,
            "net_wall_resultant_force_n": None,
            "resultant_norm_n": None,
            "per_filter_resultant_vectors_n": None,
            "per_filter_resultant_norms_n": None,
            "torque_available": False,
            "wrench_6d_available": False,
            "shape": list(fm_np.shape),
            "finite": True,
            "reason": friction_error or "Missing or invalid friction_forces_w.",
        }

    return {
        "passed": True,
        "status": "PASSED",
        "source": "force_matrix_w+friction_forces_w" if friction_available else "force_matrix_w",
        "coordinate_frame": "world",
        "units": "N",
        "filter_names": filter_names,
        "net_wall_force_n": net_wall_vec,
        "force_norm_n": float(np.linalg.norm(net_wall_vec)),
        "per_filter_vectors_n": per_filter_vectors,
        "per_filter_norms_n": per_filter_norms,
        "friction_available": friction_available,
        "net_wall_friction_force_n": net_fric_vec,
        "friction_norm_n": fric_norm,
        "per_filter_friction_vectors_n": per_filter_fric_vectors,
        "per_filter_friction_norms_n": per_filter_fric_norms,
        "net_wall_resultant_force_n": net_res_vec,
        "resultant_norm_n": res_norm,
        "per_filter_resultant_vectors_n": per_filter_res_vectors,
        "per_filter_resultant_norms_n": per_filter_res_norms,
        "torque_available": False,
        "wrench_6d_available": False,
        "shape": list(fm_np.shape),
        "finite": True,
        **({"friction_warning": friction_error} if friction_error and not friction_available else {}),
    }


def validate_contact_and_wrench_outputs(
    *,
    contact_sensor_obj: Any = None,
    wrench_6d: Any = None,
    tactile_array: Any = None,
) -> Dict[str, Any]:
    """Validate real contact force, 6-axis wrench, and tactile tensors; mark missing ones honestly."""
    report: Dict[str, Any] = {}

    # 1. Contact sensor (net_forces_w + filtered force_matrix_w)
    cs_data = getattr(contact_sensor_obj, "data", None)
    net_forces = getattr(cs_data, "net_forces_w", None)
    if net_forces is None:
        report["contact_sensor"] = {
            "passed": False,
            "status": "UNAVAILABLE",
            "reason": "ContactSensor net_forces_w buffer is not populated.",
        }
    else:
        nf_np = _to_numpy(net_forces)
        nf_ok = nf_np.ndim >= 2 and nf_np.shape[-1] == 3 and bool(np.isfinite(nf_np).all())
        report["contact_sensor"] = {
            "passed": nf_ok,
            "status": "PASSED" if nf_ok else "FAILED",
            "shape": list(nf_np.shape),
            "dtype": str(nf_np.dtype),
            "finite": bool(np.isfinite(nf_np).all()),
            "max_force_norm_n": float(np.linalg.norm(nf_np, axis=-1).max()) if nf_ok else None,
        }
    report["filtered_wall_contact"] = extract_filtered_peg_wall_contact_force(contact_sensor_obj)

    # 2. Six-axis force/torque wrench
    if wrench_6d is None:
        report["wrench_6d"] = {
            "passed": False,
            "status": "NOT_IMPLEMENTED",
            "reason": "6-axis wrist force/torque joint readout is not attached in this scene.",
        }
    else:
        w_np = _to_numpy(wrench_6d)
        w_ok = w_np.ndim >= 1 and w_np.shape[-1] == 6 and bool(np.isfinite(w_np).all())
        report["wrench_6d"] = {
            "passed": w_ok,
            "status": "PASSED" if w_ok else "FAILED",
            "shape": list(w_np.shape),
            "dtype": str(w_np.dtype),
            "finite": bool(np.isfinite(w_np).all()),
        }

    # 3. Visuotactile taxel array
    if tactile_array is None:
        report["tactile_sensor"] = {
            "passed": False,
            "status": "NOT_IMPLEMENTED",
            "reason": "TacSL / 64-taxel visuotactile sensor is not implemented in Isaac Lab v2.3.2 scene.",
        }
    else:
        t_np = _to_numpy(tactile_array)
        t_ok = t_np.ndim >= 2 and t_np.shape[-2:] == (64, 3) and bool(np.isfinite(t_np).all())
        report["tactile_sensor"] = {
            "passed": t_ok,
            "status": "PASSED" if t_ok else "FAILED",
            "shape": list(t_np.shape),
            "dtype": str(t_np.dtype),
            "finite": bool(np.isfinite(t_np).all()),
        }

    return report
