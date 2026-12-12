"""Isaac Lab v2.3 / Isaac Sim 5.1 Peg-in-Hole simulation & telemetry infrastructure.

Defines:
- Two RGB-D camera configurations (`wrist_rgbd`, `workspace_rgbd`) with intrinsics & extrinsics
- Observable telemetry (`q`, `dq`, `ee_pose_se3`, `ee_twist`, `wrench_6d`, explicit tactile array)
- Privileged simulator ground truth (`PrivilegedPegInHoleTargets`) strictly separated from inputs
- Deterministic episode recorder enforcing clock alignment and counterfactual pair rules
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .sim_assets import FRANKA_PINNED_COMMIT, PegFixtureGeometrySpec


ACTION_REPRESENTATION_ID = "ee_delta_pose_world_m_rad_per_10ms"
CONTROL_HZ = 100
OBSERVATION_HZ = 20
CONTROL_SUBSTEPS_PER_OBS = CONTROL_HZ // OBSERVATION_HZ

PRIVILEGED_KEYS = frozenset({
    "peg_pose_se3",
    "hole_pose_se3",
    "contact_points_w",
    "contact_normals_w",
    "contact_mode",
    "friction_mu",
    "mass_kg",
    "clearance_mm",
    "compliance_stiffness_n_m",
})


@dataclass(frozen=True)
class RGBDCameraConfig:
    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    extrinsic_t_cam_base: Tuple[Tuple[float, float, float, float], ...]
    min_depth_m: float = 0.05
    max_depth_m: float = 2.50

    def intrinsics_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def extrinsics_matrix(self) -> np.ndarray:
        mat = np.asarray(self.extrinsic_t_cam_base, dtype=np.float64)
        if mat.shape != (4, 4):
            raise ValueError(f"Expected 4x4 extrinsic matrix, got {mat.shape}.")
        return mat


@dataclass(frozen=True)
class TactilePadInterface:
    """Explicit visuotactile / per-taxel force array interface (distinct from 6-axis wrist wrench)."""

    sensor_id: str = "peg_finger_tacsl_pad"
    taxel_grid_shape: Tuple[int, int] = (8, 8)
    force_frame: str = "sensor_local_N"

    @property
    def num_taxels(self) -> int:
        return int(self.taxel_grid_shape[0] * self.taxel_grid_shape[1])

    def validate_taxel_forces(self, taxel_forces_3d: np.ndarray) -> None:
        if taxel_forces_3d.shape != (self.num_taxels, 3):
            raise ValueError(
                f"Expected taxel_forces_3d shape ({self.num_taxels}, 3), got {taxel_forces_3d.shape}."
            )
        if not np.all(np.isfinite(taxel_forces_3d)):
            raise ValueError("Non-finite tactile taxel force values detected.")


@dataclass(frozen=True)
class IsaacLabPegInHoleEnvConfig:
    isaac_lab_version: str = "2.3"
    isaac_sim_version: str = "5.1"
    control_hz: int = CONTROL_HZ
    observation_hz: int = OBSERVATION_HZ
    action_representation: str = ACTION_REPRESENTATION_ID
    geometry: PegFixtureGeometrySpec = field(default_factory=PegFixtureGeometrySpec)
    wrist_camera: RGBDCameraConfig = field(
        default_factory=lambda: RGBDCameraConfig(
            camera_id="wrist_rgbd",
            width=320,
            height=180,
            fx=260.0,
            fy=260.0,
            cx=160.0,
            cy=90.0,
            extrinsic_t_cam_base=(
                (1.0, 0.0, 0.0, 0.05),
                (0.0, 1.0, 0.0, 0.00),
                (0.0, 0.0, 1.0, 0.28),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )
    )
    workspace_camera: RGBDCameraConfig = field(
        default_factory=lambda: RGBDCameraConfig(
            camera_id="workspace_rgbd",
            width=320,
            height=180,
            fx=280.0,
            fy=280.0,
            cx=160.0,
            cy=90.0,
            extrinsic_t_cam_base=(
                (0.0, -1.0, 0.0, 0.45),
                (-0.707107, 0.0, 0.707107, 0.00),
                (-0.707107, 0.0, -0.707107, 0.35),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )
    )
    tactile: TactilePadInterface = field(default_factory=TactilePadInterface)


@dataclass
class ObservableStepFrame:
    timestamp_s: float
    q: np.ndarray              # (7,) rad
    dq: np.ndarray             # (7,) rad/s
    ee_pose_se3: np.ndarray    # (4, 4) world frame
    ee_twist: np.ndarray       # (6,) [vx, vy, vz, wx, wy, wz]
    wrench_6d: np.ndarray      # (6,) [Fx, Fy, Fz, Tx, Ty, Tz]
    taxel_forces_3d: np.ndarray  # (64, 3) N
    wrist_rgb_shape: Tuple[int, int, int]
    wrist_depth_shape: Tuple[int, int]
    workspace_rgb_shape: Tuple[int, int, int]
    workspace_depth_shape: Tuple[int, int]
    control_subactions: np.ndarray  # (5, 6) ee_delta_pose_world_m_rad_per_10ms


@dataclass
class PrivilegedPegInHoleTargets:
    peg_pose_se3: np.ndarray          # (4, 4)
    hole_pose_se3: np.ndarray         # (4, 4)
    contact_points_w: np.ndarray      # (K, 3)
    contact_normals_w: np.ndarray     # (K, 3)
    contact_mode: int                 # 0..4
    friction_mu: float
    mass_kg: float
    clearance_mm: float
    compliance_stiffness_n_m: float


def assert_no_privileged_keys(obs_dict: Dict[str, Any]) -> None:
    leaked = PRIVILEGED_KEYS & set(obs_dict.keys())
    if leaked:
        raise ValueError(f"Privileged ground-truth keys forbidden in observable inputs: {sorted(leaked)}")


@dataclass(frozen=True)
class PhysicsMaterialConfig:
    static_friction: float = 0.50
    dynamic_friction: float = 0.45
    restitution: float = 0.05
    contact_offset_m: float = 0.001
    rest_offset_m: float = 0.0


def check_isaac_lab_runtime() -> Dict[str, Any]:
    """Detects whether Isaac Sim 5.1 / Isaac Lab 2.3 are installed in the active Python environment."""
    found = {}
    for mod in ("isaacsim", "isaaclab", "omni.isaac.lab"):
        try:
            m = importlib.import_module(mod)
            found[mod] = getattr(m, "__version__", "installed")
        except Exception:
            found[mod] = None
    available = any(v is not None for v in found.values())
    return {
        "isaac_lab_available": available,
        "modules": found,
        "target_isaac_lab_version": "2.3",
        "target_isaac_sim_version": "5.1",
    }


def build_isaac_lab_scene_descriptor(
    env_cfg: IsaacLabPegInHoleEnvConfig,
    material: Optional[PhysicsMaterialConfig] = None,
) -> Dict[str, Any]:
    """Builds the complete static Isaac Lab v2.3 / Isaac Sim 5.1 scene descriptor without faking physics."""
    mat = material or PhysicsMaterialConfig()
    return {
        "isaac_lab_version": env_cfg.isaac_lab_version,
        "isaac_sim_version": env_cfg.isaac_sim_version,
        "robot_articulation": {
            "name": "panda",
            "upstream_commit": FRANKA_PINNED_COMMIT,
            "num_dof": 7,
            "base_frame": "panda_link0",
            "flange_frame": "panda_link8",
            "tool_link": "peg_link",
        },
        "peg_rigid_body": {
            "link_name": "peg_link",
            "attachment_frame": "panda_link8",
            "mass_kg": env_cfg.geometry.peg_mass_kg,
            "length_m": env_cfg.geometry.peg_length_m,
            "diameter_m": env_cfg.geometry.peg_diameter_m,
            "radius_m": env_cfg.geometry.peg_radius_m,
        },
        "hole_fixture": {
            "clearance_mm": env_cfg.geometry.clearance_mm,
            "hole_depth_m": env_cfg.geometry.hole_depth_m,
            "inner_radius_m": env_cfg.geometry.hole_radius_m,
            "collision_approximation": "mesh_decomposition",
        },
        "physics_material": asdict(mat),
        "cameras": {
            "wrist_rgbd": {
                "resolution": [env_cfg.wrist_camera.width, env_cfg.wrist_camera.height],
                "min_depth_m": env_cfg.wrist_camera.min_depth_m,
                "max_depth_m": env_cfg.wrist_camera.max_depth_m,
                "intrinsics": env_cfg.wrist_camera.intrinsics_matrix().tolist(),
                "extrinsics": env_cfg.wrist_camera.extrinsics_matrix().tolist(),
            },
            "workspace_rgbd": {
                "resolution": [env_cfg.workspace_camera.width, env_cfg.workspace_camera.height],
                "min_depth_m": env_cfg.workspace_camera.min_depth_m,
                "max_depth_m": env_cfg.workspace_camera.max_depth_m,
                "intrinsics": env_cfg.workspace_camera.intrinsics_matrix().tolist(),
                "extrinsics": env_cfg.workspace_camera.extrinsics_matrix().tolist(),
            },
        },
        "wrench_interface": {
            "frame": "panda_link8",
            "num_axes": 6,
            "units": ["N", "N", "N", "N*m", "N*m", "N*m"],
        },
        "tactile_sensor": asdict(env_cfg.tactile),
    }


def _require_finite_float(mapping: Dict[str, Any], key: str, *, context: str) -> float:
    import math

    if key not in mapping:
        raise ValueError(f"{context} missing required field {key!r}.")
    try:
        val = float(mapping[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}.{key} must be numeric, got {mapping[key]!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{context}.{key} must be finite (no NaN/Inf), got {val!r}.")
    return val


def validate_static_scene_descriptor(desc: Dict[str, Any]) -> Dict[str, Any]:
    """Validates all required static Isaac Lab scene components, physical ranges, SO(3), and finiteness."""
    required_keys = (
        "isaac_lab_version",
        "isaac_sim_version",
        "robot_articulation",
        "peg_rigid_body",
        "hole_fixture",
        "physics_material",
        "cameras",
        "wrench_interface",
        "tactile_sensor",
    )
    missing = [k for k in required_keys if k not in desc]
    if missing:
        raise ValueError(f"Scene descriptor missing required keys: {missing}")

    if desc["robot_articulation"].get("num_dof") != 7:
        raise ValueError("Robot articulation must have 7 DoF.")

    peg = desc["peg_rigid_body"]
    peg_mass = _require_finite_float(peg, "mass_kg", context="peg_rigid_body")
    peg_len = _require_finite_float(peg, "length_m", context="peg_rigid_body")
    peg_diam = _require_finite_float(peg, "diameter_m", context="peg_rigid_body")
    peg_rad = _require_finite_float(peg, "radius_m", context="peg_rigid_body")
    if peg_mass <= 0.0 or peg_len <= 0.0 or peg_diam <= 0.0 or peg_rad <= 0.0:
        raise ValueError("Peg rigid body mass_kg, length_m, diameter_m, and radius_m must be positive.")
    if abs(peg_rad - (peg_diam * 0.5)) > 1e-9:
        raise ValueError(f"Peg radius_m ({peg_rad}) != diameter_m / 2 ({peg_diam * 0.5}).")

    hole = desc["hole_fixture"]
    clearance = _require_finite_float(hole, "clearance_mm", context="hole_fixture")
    hole_depth = _require_finite_float(hole, "hole_depth_m", context="hole_fixture")
    inner_rad = _require_finite_float(hole, "inner_radius_m", context="hole_fixture")
    if clearance <= 0.0 or hole_depth <= 0.0 or inner_rad <= 0.0:
        raise ValueError("Hole fixture clearance_mm, hole_depth_m, and inner_radius_m must be positive.")

    mat = desc["physics_material"]
    sf = _require_finite_float(mat, "static_friction", context="physics_material")
    df = _require_finite_float(mat, "dynamic_friction", context="physics_material")
    rest = _require_finite_float(mat, "restitution", context="physics_material")
    c_off = _require_finite_float(mat, "contact_offset_m", context="physics_material")
    r_off = _require_finite_float(mat, "rest_offset_m", context="physics_material")
    if not (0.0 <= sf <= 5.0 and 0.0 <= df <= 5.0 and df <= sf):
        raise ValueError(f"Invalid friction coefficients: static={sf}, dynamic={df}.")
    if not (0.0 <= rest <= 1.0):
        raise ValueError(f"Invalid restitution {rest}; expected [0.0, 1.0].")
    if c_off <= 0.0 or r_off < 0.0 or r_off >= c_off:
        raise ValueError(f"Invalid contact/rest offsets: contact={c_off}, rest={r_off}.")

    for cam_name in ("wrist_rgbd", "workspace_rgbd"):
        if cam_name not in desc["cameras"]:
            raise ValueError(f"Missing required camera {cam_name!r}.")
        cam = desc["cameras"][cam_name]
        res = cam.get("resolution", [])
        if len(res) != 2 or int(res[0]) <= 0 or int(res[1]) <= 0:
            raise ValueError(f"Invalid camera resolution on {cam_name!r}: {res}.")
        min_d = _require_finite_float(cam, "min_depth_m", context=f"cameras.{cam_name}")
        max_d = _require_finite_float(cam, "max_depth_m", context=f"cameras.{cam_name}")
        if min_d <= 0.0 or max_d <= min_d:
            raise ValueError(f"Invalid depth range on {cam_name!r}: [{min_d}, {max_d}].")
        k_mat = np.asarray(cam["intrinsics"], dtype=np.float64)
        t_mat = np.asarray(cam["extrinsics"], dtype=np.float64)
        if (
            k_mat.shape != (3, 3)
            or not np.all(np.isfinite(k_mat))
            or k_mat[0, 0] <= 0
            or k_mat[1, 1] <= 0
            or k_mat[0, 2] < 0
            or k_mat[1, 2] < 0
        ):
            raise ValueError(f"Invalid intrinsics matrix on {cam_name!r}.")
        if t_mat.shape != (4, 4) or not np.all(np.isfinite(t_mat)):
            raise ValueError(f"Invalid extrinsics matrix on {cam_name!r}.")
        if not np.allclose(t_mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError(f"Extrinsics bottom row must be [0,0,0,1] on {cam_name!r}.")
        rot = t_mat[:3, :3]
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5):
            raise ValueError(f"Extrinsics rotation is not orthogonal (R.T @ R != I) on {cam_name!r}.")
        if abs(float(np.linalg.det(rot)) - 1.0) > 1e-5:
            raise ValueError(f"Extrinsics rotation must have det(R) == +1 (no reflections) on {cam_name!r}.")

    wrench = desc["wrench_interface"]
    if wrench.get("frame") not in ("panda_link8", "peg_link"):
        raise ValueError(f"Invalid wrench_interface frame: {wrench.get('frame')!r}.")
    if wrench.get("num_axes") != 6:
        raise ValueError("Wrench interface must have num_axes == 6.")
    if list(wrench.get("units", [])) != ["N", "N", "N", "N*m", "N*m", "N*m"]:
        raise ValueError(f"Invalid wrench_interface units: {wrench.get('units')!r}.")

    if tuple(desc["tactile_sensor"].get("taxel_grid_shape", ())) != (8, 8):
        raise ValueError("Expected (8, 8) tactile grid shape.")
    return {"static_scene_valid": True, "live_physics_validated": False}


def instantiate_isaac_lab_scene(env_cfg: IsaacLabPegInHoleEnvConfig) -> Any:
    """Instantiates the actual Isaac Lab scene; fails closed if Isaac Lab/Sim is not installed."""
    rt = check_isaac_lab_runtime()
    if not rt["isaac_lab_available"]:
        raise RuntimeError(
            "Isaac Lab v2.3 / Isaac Sim 5.1 runtime is not installed in this environment; "
            "refusing to substitute synthetic physics."
        )
    raise NotImplementedError("Isaac Lab InteractiveScene instantiation requires live Isaac Sim app context.")


class DeterministicEpisodeRecorder:
    """Records synchronized 20 Hz observations + 100 Hz control sub-actions with strict input/target separation."""

    def __init__(self, *, episode_id: str, seed: int, env_config: IsaacLabPegInHoleEnvConfig) -> None:
        self.episode_id = episode_id
        self.seed = int(seed)
        self.env_config = env_config
        self.observables: List[ObservableStepFrame] = []
        self.privileged_targets: List[PrivilegedPegInHoleTargets] = []

    def record_step(self, obs: ObservableStepFrame, priv: PrivilegedPegInHoleTargets) -> None:
        if obs.q.shape != (7,) or obs.dq.shape != (7,):
            raise ValueError("Joint state q and dq must have shape (7,).")
        if obs.ee_pose_se3.shape != (4, 4) or obs.ee_twist.shape != (6,) or obs.wrench_6d.shape != (6,):
            raise ValueError("Invalid EE pose, twist, or 6-axis wrench shape.")
        if obs.control_subactions.shape != (CONTROL_SUBSTEPS_PER_OBS, 6):
            raise ValueError(f"Expected control_subactions shape ({CONTROL_SUBSTEPS_PER_OBS}, 6).")
        self.env_config.tactile.validate_taxel_forces(obs.taxel_forces_3d)
        if self.observables:
            dt = obs.timestamp_s - self.observables[-1].timestamp_s
            if abs(dt - (1.0 / OBSERVATION_HZ)) > 1e-5:
                raise ValueError(f"Observation timestamp misalignment: dt={dt:.6f} s (expected 0.05 s).")
        self.observables.append(obs)
        self.privileged_targets.append(priv)

    def initial_observation_digest(self) -> str:
        if not self.observables:
            raise ValueError("Cannot hash empty episode.")
        first = self.observables[0]
        payload = {
            "q": first.q.tolist(),
            "ee_pose_se3": first.ee_pose_se3.tolist(),
            "clearance_mm": self.env_config.geometry.clearance_mm,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def validate_counterfactual_pair_initialization(
    *,
    intervention_type: str,
    base_clearance_mm: float,
    variant_clearance_mm: float,
    reused_initial_rgbd: bool,
) -> None:
    """Enforces Benchmark v0.1 counterfactual initialization rules (PR #109 Finding 2)."""
    if intervention_type == "clearance":
        if abs(base_clearance_mm - variant_clearance_mm) > 1e-9 and reused_initial_rgbd:
            raise ValueError(
                "Clearance intervention alters hole geometry; initial RGB-D (I_0, D_0) MUST be rendered separately."
            )
    elif intervention_type in ("friction", "mass"):
        if abs(base_clearance_mm - variant_clearance_mm) > 1e-9:
            raise ValueError(f"Geometry-preserving intervention '{intervention_type}' cannot alter clearance.")
    else:
        raise ValueError(f"Unsupported counterfactual intervention_type={intervention_type!r}.")
