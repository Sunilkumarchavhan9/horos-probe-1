"""Phase 2.1 — Fail-closed real single-episode collector for Franka Panda peg-in-hole.

Targets ``p16_nominal_approach_00`` from the SHA-256-verified Phase 1.6 pilot manifest.
Enforces:
  - Explicit owner authorization (never set automatically).
  - Exact runtime qualification (``SIMULATOR_RUNTIME_READY``).
  - 500 Hz physics, 100 Hz control, 20 Hz observations, 100 Hz raw telemetry (exact 1:5).
  - Read-only telemetry via ``extract_actuator_config_snapshot`` / ``capture_articulation_step_telemetry``.
  - Canonical payload SHA-256 provenance and validation via ``validate_first_episode_payload``.
  - Guaranteed simulator shutdown in a ``finally`` block.

An injectable ``SimulatorBackendProtocol`` enables pure CPU unit testing of the full
collector lifecycle using explicitly labeled SYNTHETIC test doubles without fabricating
live simulator data.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    NOMINAL_HOLE_CENTER_XY,
    FrankaPegInHoleController,
)
from probe1_3d.isaac_live_scene import (
    HoleFixtureSpec,
    LivePegInHoleSceneSpec,
    PegRigidBodySpec,
    attach_peg_to_hand_usd,
    compute_expected_peg_pose_from_hand,
    compute_peg_endpoints_w,
    compute_peg_tip_pos_w,
    compute_peg_tip_velocity_w,
    extract_filtered_peg_wall_contact_force,
    resolve_hole_geometry,
    verify_peg_hand_attachment,
)
from probe1_3d.isaac_peginhole_env import PhysicsMaterialConfig
from probe1_3d.live_actuator_telemetry import (
    extract_actuator_config_snapshot,
)
from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
    load_verified_target_episode,
    probe_simulator_runtime,
    validate_first_episode_payload,
)

EXPECTED_FRANKA_ARM_JOINT_COUNT = 7
CONTROLLER_VERSION_V1 = "probe1_controller_v1"
CONTROLLER_VERSION_V2 = "probe1_controller_v2"
CONTROLLER_VERSION_V2_1 = "probe1_controller_v2_1"
ALLOWED_CONTROLLER_VERSIONS = (
    CONTROLLER_VERSION_V1,
    CONTROLLER_VERSION_V2,
    CONTROLLER_VERSION_V2_1,
)
CONTROLLER_V1_COMMIT = "e6fe623991d75dbd87630bd0a3560fccd5a14315"
CONTROLLER_V2_COMMIT = "e5df420c8c48c3b08672c5786aea852ed55f4a70"
CONTROLLER_V2_1_COMMIT = "a656af07fbb9642e4885db8cb6d6ef56e0552931"
CONTROLLER_V2_1_EXPECTED_SHA256 = "e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75"
_CONTROLLER_SOURCE_MAP: Dict[str, tuple[str, str]] = {
    CONTROLLER_VERSION_V1: (CONTROLLER_V1_COMMIT, "probe1_3d/franka_peginhole_controller.py"),
    CONTROLLER_VERSION_V2: (CONTROLLER_V2_COMMIT, "probe1_3d/franka_peginhole_controller_v2.py"),
    CONTROLLER_VERSION_V2_1: (CONTROLLER_V2_1_COMMIT, "probe1_3d/franka_peginhole_controller_v2_1.py"),
}
_EXPECTED_IMPL_SHA256: Dict[str, str] = {
    CONTROLLER_VERSION_V2_1: CONTROLLER_V2_1_EXPECTED_SHA256,
}


def resolve_controller_provenance(controller_version: str) -> Dict[str, str]:
    """Resolve immutable Git commit, source path, and raw-file SHA-256 for a controller version."""
    if controller_version not in _CONTROLLER_SOURCE_MAP:
        raise ValueError(
            f"Unsupported controller_version {controller_version!r}; allowed: {ALLOWED_CONTROLLER_VERSIONS!r}."
        )
    commit_sha, rel_from_src = _CONTROLLER_SOURCE_MAP[controller_version]
    src_root = Path(__file__).resolve().parents[1]
    src_path = src_root / rel_from_src
    if not src_path.is_file():
        raise FileNotFoundError(
            f"Controller source file missing for {controller_version!r}: {src_path}"
        )
    impl_sha256 = hashlib.sha256(src_path.read_bytes()).hexdigest()
    expected_sha = _EXPECTED_IMPL_SHA256.get(controller_version)
    if expected_sha is not None and impl_sha256.lower() != expected_sha.lower():
        raise ValueError(
            f"Controller implementation SHA-256 mismatch for {controller_version!r}: "
            f"expected {expected_sha}, got {impl_sha256}."
        )
    return {
        "controller_version": controller_version,
        "controller_commit": commit_sha,
        "controller_source_path": f"Research-003/src/{rel_from_src}",
        "controller_implementation_sha256": impl_sha256,
        "controller_hash_algorithm": "sha256_raw_file_bytes",
    }


def build_controller_for_version(
    controller_version: str,
    *,
    peg_radius_m: float,
    hole_radius_m: float,
) -> Any:
    """Explicitly construct the requested controller version with zero implicit fallback."""
    if controller_version == CONTROLLER_VERSION_V1:
        return FrankaPegInHoleController(
            peg_radius_m=peg_radius_m,
            hole_radius_m=hole_radius_m,
        )
    if controller_version == CONTROLLER_VERSION_V2:
        from probe1_3d.franka_peginhole_controller_v2 import FrankaPegInHoleControllerV2

        return FrankaPegInHoleControllerV2(
            peg_radius_m=peg_radius_m,
            hole_radius_m=hole_radius_m,
        )
    if controller_version == CONTROLLER_VERSION_V2_1:
        resolve_controller_provenance(CONTROLLER_VERSION_V2_1)
        from probe1_3d.franka_peginhole_controller_v2_1 import FrankaPegInHoleControllerV21

        return FrankaPegInHoleControllerV21(
            peg_radius_m=peg_radius_m,
            hole_radius_m=hole_radius_m,
        )
    raise ValueError(
        f"Unsupported controller_version {controller_version!r}; allowed: {ALLOWED_CONTROLLER_VERSIONS!r}."
    )
FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)
PINNED_PHYSICS_ONLY_EXPERIENCE = "isaaclab.python.headless.kit"
DEFAULT_ISAACLAB_REPO = "/opt/IsaacLab"
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 15.0


def resolve_franka_arm_joint_ids(joint_names: List[str]) -> List[int]:
    """Resolve the exact 7 Franka arm joint indices by name (excluding finger joints)."""
    ids: List[int] = []
    for name in FRANKA_ARM_JOINT_NAMES:
        matches = [i for i, jn in enumerate(joint_names) if str(jn) == name]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly 1 joint named {name!r} in {joint_names!r}, found {len(matches)}."
            )
        ids.append(matches[0])
    return ids


def build_arm_hold_target_tensor(hold_target: List[float], joint_pos_ref: Any) -> Any:
    """Build a (1, 7) arm hold-target tensor matching ``joint_pos_ref`` device and dtype."""
    arr = np.asarray(hold_target, dtype=np.float64).reshape(-1)
    if arr.size != EXPECTED_FRANKA_ARM_JOINT_COUNT or not bool(np.all(np.isfinite(arr))):
        raise ValueError(
            f"hold_target must contain exactly {EXPECTED_FRANKA_ARM_JOINT_COUNT} finite values, got shape {arr.shape}."
        )
    if isinstance(joint_pos_ref, np.ndarray):
        return arr.reshape(1, EXPECTED_FRANKA_ARM_JOINT_COUNT)
    if joint_pos_ref is not None and hasattr(joint_pos_ref, "device") and hasattr(joint_pos_ref, "dtype"):
        import torch  # type: ignore

        return torch.as_tensor(
            arr.tolist(),
            device=joint_pos_ref.device,
            dtype=joint_pos_ref.dtype,
        ).reshape(1, EXPECTED_FRANKA_ARM_JOINT_COUNT)
    return arr.reshape(1, EXPECTED_FRANKA_ARM_JOINT_COUNT)


def _apply_arm_joint_position_target(franka: Any, target_tensor: Any, arm_joint_ids: List[int]) -> None:
    """Apply arm-only position target with explicit ``joint_ids`` when supported."""
    setter = franka.set_joint_position_target
    try:
        sig = inspect.signature(setter)
        if "joint_ids" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            setter(target_tensor, joint_ids=arm_joint_ids)
            return
    except (TypeError, ValueError):
        pass
    setter(target_tensor)


def emit_stage_marker(stage: str, *, t0: Optional[float] = None) -> Dict[str, Any]:
    """Emit a timestamped, immediately flushed stage marker to stderr (no secrets)."""
    now_utc = datetime.now(timezone.utc).isoformat()
    elapsed_s = round(time.monotonic() - t0, 3) if t0 is not None else None
    pid = os.getpid()
    record = {
        "ts_utc": now_utc,
        "pid": pid,
        "stage": stage,
        "elapsed_s": elapsed_s,
    }
    print(f"[HOROS_STAGE] {json.dumps(record, separators=(',', ':'))}", file=sys.stderr, flush=True)
    return record


def build_physics_only_launcher_config(
    *,
    isaaclab_repo: str = DEFAULT_ISAACLAB_REPO,
    headless: bool = True,
    enable_cameras: bool = False,
) -> Dict[str, Any]:
    """Build the pinned Isaac Lab AppLauncher config matching working phase03g/phase043 runs.

    Uses ``isaaclab.python.headless.kit`` and ``enable_cameras=False`` for physics-only
    execution to avoid loading the full RTX Hydra renderer (which segfaulted under
    Modal's ``4.19.0-gvisor`` kernel in Phase 2.3C).
    """
    exp_path = PINNED_PHYSICS_ONLY_EXPERIENCE
    candidate = Path(isaaclab_repo) / "apps" / PINNED_PHYSICS_ONLY_EXPERIENCE
    if candidate.is_file():
        exp_path = str(candidate)
    kwargs: Dict[str, Any] = {
        "headless": bool(headless),
        "enable_cameras": bool(enable_cameras),
    }
    env_overrides: Dict[str, str] = {}
    if not enable_cameras:
        kwargs["experience"] = exp_path
        env_overrides = {
            "ENABLE_CAMERAS": "0",
            "XR": "0",
            "LIVESTREAM": "0",
        }
    return {
        "launcher_class": "isaaclab.app.AppLauncher",
        "experience": PINNED_PHYSICS_ONLY_EXPERIENCE if not enable_cameras else None,
        "experience_path": exp_path if not enable_cameras else None,
        "render_on_step": bool(enable_cameras),
        "kwargs": kwargs,
        "env_overrides": env_overrides,
    }


def _step_sim_context(sim_ctx: Any, *, render: bool) -> None:
    """Advance physics with explicit ``render`` kwarg when supported (never silently render in physics-only mode)."""
    step_fn = sim_ctx.step
    try:
        sig = inspect.signature(step_fn)
        if "render" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            step_fn(render=render)
            return
    except (TypeError, ValueError):
        pass
    step_fn()


def _to_float_list(value: Any, length: int) -> Optional[List[float]]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < length:
        return None
    sliced = arr[:length]
    if not bool(np.all(np.isfinite(sliced))):
        return None
    return [float(x) for x in sliced]


def compute_canonical_payload_sha256(payload: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of an episode payload excluding ``payload_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SimulatorBackendProtocol(Protocol):
    """Minimal contract between the Phase 2.1 episode collector and a simulator runtime."""

    def start(self) -> Dict[str, Any]:
        """Start simulator and return startup/scene metadata."""

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Reset scene and controller to the manifest episode spec."""

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        """Execute ``substeps`` physics substeps for one 100 Hz control step and return raw telemetry."""

    def shutdown(self) -> Dict[str, Any]:
        """Cleanly shut down the simulator and return shutdown status."""


class IsaacLabFrankaBackend:
    """Real lazy Isaac Sim 5.1.0 / Isaac Lab v2.3.2 Franka Panda peg-in-hole backend.

    Completes the full lifecycle:
      start() -> SimulationApp, SimulationContext, InteractiveScene, articulation & Smoke-25 controller binding
      reset_episode() -> articulation reset, controller reset, initial state readback
      step_control() -> 5 physics substeps @ 500 Hz, Smoke-25 target application, raw telemetry readback
      shutdown() -> SimulationContext stop, reference cleanup, SimulationApp close (idempotent)

    ``runtime_hooks`` allows pure CPU unit tests to exercise the full backend state
    machine without fabricating live simulator evidence.
    """

    def __init__(
        self,
        *,
        headless: bool = True,
        physics_dt_s: float = 0.002,
        device: str = "cuda:0",
        enable_cameras: bool = False,
        shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
        call_sim_ctx_stop: bool = False,
        shutdown_on_owner_thread: bool = False,
        runtime_hooks: Optional[Dict[str, Any]] = None,
        episode_spec: Optional[Dict[str, Any]] = None,
        controller_version: str = CONTROLLER_VERSION_V1,
    ) -> None:
        if controller_version not in ALLOWED_CONTROLLER_VERSIONS:
            raise ValueError(
                f"Unsupported controller_version {controller_version!r}; allowed: {ALLOWED_CONTROLLER_VERSIONS!r}."
            )
        self.controller_version = str(controller_version)
        self.headless = headless
        self.physics_dt_s = float(physics_dt_s)
        self.device = device
        self.enable_cameras = enable_cameras
        self.shutdown_timeout_seconds = max(0.01, float(shutdown_timeout_seconds))
        self.call_sim_ctx_stop = bool(call_sim_ctx_stop)
        self.shutdown_on_owner_thread = bool(shutdown_on_owner_thread)
        self._runtime_hooks = runtime_hooks
        self._initial_episode_spec: Optional[Dict[str, Any]] = dict(episode_spec) if episode_spec is not None else None
        self._t0 = time.monotonic()
        self._last_stage: Optional[str] = None
        self._lifecycle_lock = threading.Lock()
        self._owner_thread_id: Optional[int] = None
        self._shutdown_in_progress = False
        self._shutdown_worker: Optional[threading.Thread] = None
        self._shutdown_result: Optional[Dict[str, Any]] = None
        self._shutdown_attempts = 0
        self._sim_app: Any = None
        self._sim_ctx: Any = None
        self._scene: Any = None
        self._franka: Any = None
        self._peg: Any = None
        self._contact_sensor: Any = None
        self._controller: Optional[FrankaPegInHoleController] = None
        self._controller_invocation_count = 0
        self._episode_num_steps = EXPECTED_CONTROL_STEPS
        self._episode_hole_offset_xy: tuple[float, float] = (0.0, 0.0)
        self._episode_action_scale = 0.015
        self._scene_spec: Optional[LivePegInHoleSceneSpec] = None
        self._actuator_snapshot: Optional[Dict[str, Any]] = None
        self._joint_names: List[str] = []
        self._sim_step_count = 0
        self._last_q_target: np.ndarray = FRANKA_HOME_Q_RAD.copy()
        self._peg_hand_joint_prim_path: Optional[str] = None
        self._resolved_hole_geometry: Optional[Dict[str, Any]] = None

    def _mark(self, stage: str) -> None:
        self._last_stage = stage
        emit_stage_marker(stage, t0=self._t0)

    def _build_default_runtime_objects(self, spec: LivePegInHoleSceneSpec) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim
        launcher_cfg = build_physics_only_launcher_config(
            headless=self.headless,
            enable_cameras=self.enable_cameras,
        )
        for k, v in launcher_cfg["env_overrides"].items():
            os.environ[str(k)] = str(v)

        self._mark("launcher_start")
        from isaaclab.app import AppLauncher  # type: ignore

        app_launcher = AppLauncher(**launcher_cfg["kwargs"])
        sim_app = app_launcher.app
        self._mark("launcher_ready")

        import isaaclab.sim as sim_utils  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from probe1_3d.isaac_live_scene import (  # type: ignore
            build_isaac_lab_interactive_scene_cfg,
            ensure_hole_fixture_parent_prim,
        )

        self._mark("simulation_context_create_start")
        sim_cfg = sim_utils.SimulationCfg(dt=self.physics_dt_s, device=self.device)
        sim_ctx = sim_utils.SimulationContext(sim_cfg)
        self._mark("simulation_context_create_done")

        scene_cfg = build_isaac_lab_interactive_scene_cfg(spec, num_envs=1)

        self._mark("ensure_prim_start")
        ensure_hole_fixture_parent_prim(spec, env_index=0)
        self._mark("ensure_prim_done")

        self._mark("interactive_scene_start")
        scene = InteractiveScene(scene_cfg)
        self._mark("interactive_scene_done")

        self._mark("peg_hand_attach_start")
        import omni.usd  # type: ignore

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("USD stage unavailable; cannot attach peg to panda_hand.")
        joint_prim_path = attach_peg_to_hand_usd(
            stage,
            robot_prim_path=spec.robot_prim_path,
            peg_prim_path=spec.peg.prim_path,
            attachment=spec.peg_attachment,
        )
        self._mark("peg_hand_attach_done")

        self._mark("sim_ctx_reset_start")
        sim_ctx.reset()
        self._mark("sim_ctx_reset_done")
        return {
            "sim_app": sim_app,
            "sim_ctx": sim_ctx,
            "scene": scene,
            "franka": scene["robot"],
            "peg": scene["peg"],
            "contact_sensor": scene["peg_contact_sensor"],
            "peg_hand_joint_prim_path": joint_prim_path,
            "launcher_config": launcher_cfg,
        }

    def _build_scene_spec(self, episode_spec: Optional[Dict[str, Any]] = None) -> LivePegInHoleSceneSpec:
        """Build LivePegInHoleSceneSpec applying canonical manifest physics/hole parameters."""
        ep = episode_spec if episode_spec is not None else self._initial_episode_spec
        if ep is None:
            return LivePegInHoleSceneSpec(
                physics_dt=self.physics_dt_s,
                decimation=EXPECTED_SUBSTEPS_PER_CONTROL,
                enable_cameras=self.enable_cameras,
            )
        mass_kg = float(ep["peg_mass_kg"]) if "peg_mass_kg" in ep and ep["peg_mass_kg"] is not None else PegRigidBodySpec().mass_kg
        s_mu = float(ep["static_friction"]) if "static_friction" in ep and ep["static_friction"] is not None else PhysicsMaterialConfig().static_friction
        d_mu = float(ep["dynamic_friction"]) if "dynamic_friction" in ep and ep["dynamic_friction"] is not None else PhysicsMaterialConfig().dynamic_friction
        raw_offset = ep.get("hole_offset_xy_m")
        if raw_offset is not None:
            if not isinstance(raw_offset, (list, tuple)) or len(raw_offset) != 2:
                raise ValueError(f"Invalid hole_offset_xy_m: {raw_offset!r}")
            ox, oy = float(raw_offset[0]), float(raw_offset[1])
        else:
            ox, oy = 0.0, 0.0
        hole_xy = (float(NOMINAL_HOLE_CENTER_XY[0]) + ox, float(NOMINAL_HOLE_CENTER_XY[1]) + oy)
        return LivePegInHoleSceneSpec(
            physics_dt=float(ep.get("physics_dt_s", self.physics_dt_s)),
            decimation=int(ep.get("decimation", EXPECTED_SUBSTEPS_PER_CONTROL)),
            peg=PegRigidBodySpec(mass_kg=mass_kg, init_pos_xyz=(hole_xy[0], hole_xy[1], 0.120)),
            hole=HoleFixtureSpec(center_xy=hole_xy),
            material=PhysicsMaterialConfig(static_friction=s_mu, dynamic_friction=d_mu),
            enable_cameras=self.enable_cameras,
        )

    def start(self, episode_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        spec = self._build_scene_spec(episode_spec)
        self._scene_spec = spec
        with self._lifecycle_lock:
            self._owner_thread_id = threading.get_ident()
            self._shutdown_result = None
            self._shutdown_in_progress = False
            self._shutdown_worker = None
        try:
            objs = (
                self._runtime_hooks["create_runtime"](spec)
                if self._runtime_hooks is not None
                else self._build_default_runtime_objects(spec)
            )
            self._sim_app = objs["sim_app"]
            self._sim_ctx = objs["sim_ctx"]
            self._scene = objs["scene"]
            self._franka = objs["franka"]
            self._peg = objs.get("peg")
            self._contact_sensor = objs.get("contact_sensor")
            self._peg_hand_joint_prim_path = objs.get("peg_hand_joint_prim_path")
            self._resolved_hole_geometry = resolve_hole_geometry(spec)

            self._mark("franka_articulation_start")
            raw_names = list(getattr(self._franka, "joint_names", ()) or ())
            if len(raw_names) < EXPECTED_FRANKA_ARM_JOINT_COUNT:
                raise RuntimeError(
                    f"Franka articulation requires >= {EXPECTED_FRANKA_ARM_JOINT_COUNT} joints, got {raw_names!r}."
                )
            self._joint_names = [str(n) for n in raw_names]
            self._actuator_snapshot = extract_actuator_config_snapshot(
                self._franka,
                physics_dt_s=self.physics_dt_s,
                decimation=EXPECTED_SUBSTEPS_PER_CONTROL,
            )
            self._mark("franka_articulation_ready")
            self._controller = build_controller_for_version(
                self.controller_version,
                peg_radius_m=spec.peg.radius_m,
                hole_radius_m=spec.hole.hole_radius_m,
            )
            self._sim_step_count = 0
            default_launcher_cfg = build_physics_only_launcher_config(
                headless=self.headless,
                enable_cameras=self.enable_cameras,
            )
            return {
                "backend": "isaacsim_5_1_0_isaaclab_2_3_2",
                "headless": self.headless,
                "enable_cameras": self.enable_cameras,
                "launcher_config": objs.get("launcher_config", default_launcher_cfg),
                "device": self.device,
                "physics_dt_s": self.physics_dt_s,
                **resolve_controller_provenance(self.controller_version),
                "scene_spec_present": True,
                "joint_names": self._joint_names,
                "actuator_config_snapshot": self._actuator_snapshot,
                "contact_sensor_bound": self._contact_sensor is not None,
                "peg_hand_joint_prim_path": self._peg_hand_joint_prim_path,
                "resolved_hole_geometry": self._resolved_hole_geometry,
                "configured_scene_params": {
                    "peg_mass_kg": float(spec.peg.mass_kg),
                    "static_friction": float(spec.material.static_friction),
                    "dynamic_friction": float(spec.material.dynamic_friction),
                    "hole_center_xy_m": [float(spec.hole.center_xy[0]), float(spec.hole.center_xy[1])],
                },
            }
        except Exception:
            self.shutdown()
            raise

    def _sync_peg_pose_to_hand(self) -> Optional[Dict[str, Any]]:
        """Align the peg root pose to panda_hand + attachment offset after reset (if live poses available)."""
        if self._franka is None or self._peg is None or self._scene_spec is None:
            return None
        fdata = getattr(self._franka, "data", None)
        pdata = getattr(self._peg, "data", None)
        bnames = list(getattr(self._franka, "body_names", ()) or ())
        bs = getattr(fdata, "body_state_w", None)
        hand_name = self._scene_spec.peg_attachment.hand_body_name
        if bs is None or hand_name not in bnames:
            return None
        hand_idx = bnames.index(hand_name)
        row = bs[0, hand_idx]
        if hasattr(row, "detach"):
            row = row.detach().cpu().numpy()
        hand_state = np.asarray(row, dtype=np.float32).reshape(-1)
        if hand_state.size < 7 or not bool(np.all(np.isfinite(hand_state[:7]))):
            return None
        exp_pos, exp_quat = compute_expected_peg_pose_from_hand(
            hand_state[0:3], hand_state[3:7], self._scene_spec.peg_attachment
        )
        if hasattr(self._peg, "write_root_pose_to_sim") and pdata is not None:
            root_state = getattr(pdata, "root_state_w", None)
            if root_state is not None:
                if hasattr(root_state, "clone"):
                    import torch  # type: ignore

                    pose_t = root_state[:, :7].clone()
                    pose_t[0, 0:3] = torch.tensor(exp_pos, device=pose_t.device, dtype=pose_t.dtype)
                    pose_t[0, 3:7] = torch.tensor(exp_quat, device=pose_t.device, dtype=pose_t.dtype)
                    self._peg.write_root_pose_to_sim(pose_t)
                    if hasattr(self._peg, "write_root_velocity_to_sim"):
                        self._peg.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:13]))
        p_pos = _to_float_list(getattr(pdata, "root_pos_w", None), 3)
        p_quat = _to_float_list(getattr(pdata, "root_quat_w", None), 4)
        if p_pos is None or p_quat is None:
            return None
        att_res = verify_peg_hand_attachment(
            hand_state[0:3],
            hand_state[3:7],
            np.asarray(p_pos, dtype=np.float32),
            np.asarray(p_quat, dtype=np.float32),
            self._scene_spec.peg_attachment,
        )
        return att_res

    def reset_episode(
        self,
        episode_spec: Dict[str, Any],
        *,
        apply_initial_state_contract: bool = True,
    ) -> Dict[str, Any]:
        if self._sim_app is None or self._franka is None or self._controller is None:
            raise RuntimeError("Simulator backend not started.")
        if self._sim_ctx is not None and hasattr(self._sim_ctx, "reset"):
            self._sim_ctx.reset()
        init_state_result: Optional[Dict[str, Any]] = None
        if apply_initial_state_contract and callable(getattr(self._franka, "write_joint_state_to_sim", None)):
            from probe1_world_model.phase23r_initial_state import (
                InitialStateContract,
                InitialStateStrategy,
                apply_deterministic_initial_state,
            )

            contract = InitialStateContract(
                strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL,
                readback_atol=1e-6,
            )
            init_state_result = apply_deterministic_initial_state(
                franka=self._franka,
                joint_names=list(self._joint_names),
                contract=contract,
            )
        attachment_check = self._sync_peg_pose_to_hand()
        if attachment_check is not None and not attachment_check.get("attached"):
            raise RuntimeError(f"Peg-to-hand attachment failed verification after reset: {attachment_check}")
        self._controller.reset(seed=int(episode_spec.get("seed", 0)))
        self._controller_invocation_count = 0
        self._episode_num_steps = int(episode_spec.get("horizon_steps", EXPECTED_CONTROL_STEPS))
        raw_offset = episode_spec.get("hole_offset_xy_m")
        if isinstance(raw_offset, (list, tuple)) and len(raw_offset) == 2:
            self._episode_hole_offset_xy = (float(raw_offset[0]), float(raw_offset[1]))
        else:
            self._episode_hole_offset_xy = (0.0, 0.0)
        self._episode_action_scale = float(episode_spec.get("action_scale_m_rad", 0.015))
        self._sim_step_count = 0
        self._episode_start_sim_time_ns = 0
        self._prev_frame_timestamp_ns: Optional[int] = None
        self._prev_substep_timestamp_ns: Optional[int] = None
        self._last_q_target = FRANKA_HOME_Q_RAD.copy()
        data = getattr(self._franka, "data", None)
        return {
            "episode_id": episode_spec.get("episode_id"),
            "reset_ok": True,
            "initial_q_rad": _to_float_list(getattr(data, "joint_pos", None), 7),
            "initial_dq_rad_s": _to_float_list(getattr(data, "joint_vel", None), 7),
            "joint_names": list(self._joint_names),
            "initial_state_result": init_state_result,
            "attachment_check": attachment_check,
            "resolved_hole_geometry": self._resolved_hole_geometry,
        }

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        if self._sim_app is None or self._franka is None or self._sim_ctx is None or self._controller is None:
            raise RuntimeError("Simulator backend not started.")
        if substeps <= 0:
            raise ValueError(f"substeps must be > 0, got {substeps}.")

        self._mark("controller_observation_start")
        data = getattr(self._franka, "data", None)
        raw_joint_pos = getattr(data, "joint_pos", None)
        q_cur = _to_float_list(raw_joint_pos, 7)
        dq_cur = _to_float_list(getattr(data, "joint_vel", None), 7)
        if q_cur is None or dq_cur is None:
            raise RuntimeError("Franka joint_pos / joint_vel unavailable from articulation.")

        if self._resolved_hole_geometry is None and self._scene_spec is not None:
            self._resolved_hole_geometry = resolve_hole_geometry(self._scene_spec)
        if self._resolved_hole_geometry is not None:
            hole_mouth = tuple(self._resolved_hole_geometry["hole_mouth_xyz_m"])
        else:
            hole_mouth = (0.50, 0.0, self._scene_spec.hole.hole_depth_m if self._scene_spec else 0.035)

        # Filtered wall contact force (never falls back to unfiltered net_forces_w).
        wall_res = (
            extract_filtered_peg_wall_contact_force(self._contact_sensor)
            if self._contact_sensor is not None
            else {"passed": False, "net_wall_force_n": None}
        )
        c_force = (
            [float(x) for x in wall_res["net_wall_force_n"]]
            if wall_res.get("passed") and wall_res.get("net_wall_force_n") is not None
            else None
        )

        # Compute pre-step peg-tip kinematics from peg rigid body (None if unavailable — never fabricated).
        pre_peg_tip_pos: Optional[np.ndarray] = None
        pre_peg_tip_vel: Optional[np.ndarray] = None
        if self._peg is not None and getattr(self._peg, "data", None) is not None:
            pdata0 = self._peg.data
            p0_pos = _to_float_list(getattr(pdata0, "root_pos_w", None), 3)
            p0_quat = _to_float_list(getattr(pdata0, "root_quat_w", None), 4)
            p0_lin = _to_float_list(getattr(pdata0, "root_lin_vel_w", None), 3)
            p0_ang = _to_float_list(getattr(pdata0, "root_ang_vel_w", None), 3)
            if p0_pos is not None and p0_quat is not None:
                try:
                    pre_peg_tip_pos = compute_peg_tip_pos_w(np.asarray(p0_pos), np.asarray(p0_quat))
                    if p0_lin is not None and p0_ang is not None:
                        pre_peg_tip_vel = compute_peg_tip_velocity_w(
                            np.asarray(p0_lin), np.asarray(p0_ang), np.asarray(p0_quat)
                        )
                except ValueError:
                    pre_peg_tip_pos = None
                    pre_peg_tip_vel = None
        self._mark("controller_observation_done")

        # Invoke the canonical controller; for V2.1 consume compute_safe_action()
        # directly to preserve target_altitude_m and diagnostics with a single call.
        self._mark("controller_compute_action_start")
        pre_control_sim_time_ns = int(round(self._sim_step_count * self.physics_dt_s * 1e9))
        controller_target_altitude_m: Optional[float] = None
        controller_state: Optional[str] = None
        altitude_hold_active: Optional[bool] = None
        insertion_allowed: Optional[bool] = None
        commanded_cartesian_delta_m: Optional[List[float]] = None

        common_ctrl_kwargs = dict(
            step_idx=int(step_idx),
            num_steps=int(self._episode_num_steps),
            q_curr=np.asarray(q_cur, dtype=np.float32),
            hole_center_xyz=hole_mouth,
            contact_force_n=np.asarray(c_force, dtype=np.float32) if c_force is not None else None,
            action_scale=float(self._episode_action_scale),
            dt_s=float(substeps) * self.physics_dt_s,
            peg_tip_pos_m=pre_peg_tip_pos,
            peg_tip_velocity_m_s=pre_peg_tip_vel,
            contact_sensor_valid=(c_force is not None),
        )
        if (
            self.controller_version == CONTROLLER_VERSION_V2_1
            and callable(getattr(self._controller, "compute_safe_action", None))
        ):
            step_res = self._controller.compute_safe_action(**common_ctrl_kwargs)
            q_target_arr = step_res.q_target
            task_stage = step_res.task_stage
            operational_mode = step_res.operational_mode
            if getattr(step_res, "target_altitude_m", None) is not None:
                controller_target_altitude_m = float(step_res.target_altitude_m)
            controller_state = getattr(step_res, "controller_state", None)
            altitude_hold_active = getattr(step_res, "altitude_hold_active", None)
            insertion_allowed = getattr(step_res, "insertion_allowed", None)
            cmd_delta = getattr(step_res, "commanded_cartesian_delta_m", None)
            if cmd_delta is not None:
                commanded_cartesian_delta_m = [float(x) for x in cmd_delta]
        else:
            q_target_arr, task_stage, operational_mode = self._controller.compute_action(
                **common_ctrl_kwargs
            )
        self._controller_invocation_count += 1
        self._mark("controller_compute_action_done")

        # Strictly validate controller output (reject non-7, NaN/Inf, or out-of-limit targets).
        q_tgt_np = np.asarray(q_target_arr, dtype=np.float64).reshape(-1)
        if q_tgt_np.size != EXPECTED_FRANKA_ARM_JOINT_COUNT or not bool(np.all(np.isfinite(q_tgt_np))):
            raise ValueError(
                f"Controller returned invalid action target (expected 7 finite values): {q_tgt_np!r}"
            )
        if not bool(
            np.all(q_tgt_np >= FRANKA_JOINT_LOWER_RAD - 1e-4)
            and np.all(q_tgt_np <= FRANKA_JOINT_UPPER_RAD + 1e-4)
        ):
            raise ValueError(f"Controller returned out-of-limit joint target: {q_tgt_np.tolist()!r}")
        q_tgt = [float(x) for x in q_tgt_np]
        self._last_q_target = q_tgt_np.astype(np.float32)
        arm_joint_ids = resolve_franka_arm_joint_ids(self._joint_names)
        action_tensor = build_arm_hold_target_tensor(q_tgt, raw_joint_pos)
        self._mark("controller_action_validation_done")

        # Apply arm-only tensor target, advance physics substeps at 500 Hz,
        # and capture filtered wall contact force after each physics substep.
        substep_contact_forces: List[Dict[str, Any]] = []
        for substep_i in range(substeps):
            if hasattr(self._franka, "set_joint_position_target"):
                _apply_arm_joint_position_target(self._franka, action_tensor, arm_joint_ids)
            if self._scene is not None and hasattr(self._scene, "write_data_to_sim"):
                self._scene.write_data_to_sim()
            _step_sim_context(self._sim_ctx, render=bool(self.enable_cameras))
            if self._scene is not None and hasattr(self._scene, "update"):
                self._scene.update(self.physics_dt_s)
            self._sim_step_count += 1
            sub_ts_ns = int(round(self._sim_step_count * self.physics_dt_s * 1e9))
            prev_sub_ts = (
                self._prev_substep_timestamp_ns
                if self._prev_substep_timestamp_ns is not None
                else self._episode_start_sim_time_ns
            )
            sub_dt_s = float(sub_ts_ns - prev_sub_ts) * 1e-9
            self._prev_substep_timestamp_ns = sub_ts_ns
            sub_wall = (
                extract_filtered_peg_wall_contact_force(self._contact_sensor)
                if self._contact_sensor is not None
                else {"passed": False, "status": "UNAVAILABLE", "source": "no_contact_sensor", "net_wall_force_n": None}
            )
            if sub_wall.get("passed") and sub_wall.get("net_wall_force_n") is not None:
                sub_vec = [float(x) for x in sub_wall["net_wall_force_n"]]
                substep_contact_forces.append(
                    {
                        "substep_idx": int(substep_i),
                        "simulation_step": int(self._sim_step_count),
                        "timestamp_ns": sub_ts_ns,
                        "dt_s": sub_dt_s,
                        "contact_force_n": sub_vec,
                        "contact_force_norm_n": float(sub_wall.get("force_norm_n", math.sqrt(sum(v * v for v in sub_vec)))),
                        "per_filter_vectors_n": sub_wall.get("per_filter_vectors_n"),
                        "per_filter_norms_n": sub_wall.get("per_filter_norms_n"),
                        "filter_names": sub_wall.get("filter_names"),
                        "source": str(sub_wall.get("source", "force_matrix_w")),
                        "coordinate_frame": str(sub_wall.get("coordinate_frame", "world")),
                        "units": str(sub_wall.get("units", "N")),
                        "status": "AVAILABLE",
                    }
                )
            else:
                substep_contact_forces.append(
                    {
                        "substep_idx": int(substep_i),
                        "simulation_step": int(self._sim_step_count),
                        "timestamp_ns": sub_ts_ns,
                        "dt_s": sub_dt_s,
                        "contact_force_n": None,
                        "contact_force_norm_n": None,
                        "per_filter_vectors_n": None,
                        "per_filter_norms_n": None,
                        "filter_names": None,
                        "source": str(sub_wall.get("source", "unavailable")),
                        "coordinate_frame": "world",
                        "units": "N",
                        "status": str(sub_wall.get("status", "UNAVAILABLE")),
                    }
                )
        self._mark("controller_action_apply_done")

        # Read post-step raw articulation measurements.
        post_data = getattr(self._franka, "data", None)
        q_post = _to_float_list(getattr(post_data, "joint_pos", None), 7)
        dq_post = _to_float_list(getattr(post_data, "joint_vel", None), 7)
        if q_post is None or dq_post is None:
            raise RuntimeError("Post-step Franka joint_pos / joint_vel unavailable.")

        applied_trq = _to_float_list(getattr(post_data, "applied_torque", None), 7)
        computed_trq = _to_float_list(getattr(post_data, "computed_torque", None), 7)
        wrench_6d = None  # 6-axis wrist F/T sensor not attached in current scene.

        # Simulation timestamp & exact frame dt_s derived from validated adjacent timestamps.
        frame_timestamp_ns = int(round(self._sim_step_count * self.physics_dt_s * 1e9))
        prev_frame_ts = (
            self._prev_frame_timestamp_ns
            if self._prev_frame_timestamp_ns is not None
            else self._episode_start_sim_time_ns
        )
        if frame_timestamp_ns <= prev_frame_ts:
            raise ValueError(
                f"Non-increasing simulation timestamp: current={frame_timestamp_ns}, prev={prev_frame_ts}"
            )
        frame_dt_s = float(frame_timestamp_ns - prev_frame_ts) * 1e-9
        self._prev_frame_timestamp_ns = frame_timestamp_ns

        peg_tip_pos: Optional[List[float]] = None
        peg_tip_vel: Optional[List[float]] = None
        peg_tip_lateral_speed_m_s: Optional[float] = None
        peg_tip_axial_vel_m_s: Optional[float] = None
        peg_ang_vel_rad_s: Optional[List[float]] = None
        hole_rel_pos: Optional[List[float]] = None
        radial_alignment_err_m: Optional[float] = None
        insertion_depth_m: Optional[float] = None
        peg_root_quat_wxyz: Optional[List[float]] = None
        peg_axis_z_world: Optional[List[float]] = None
        peg_pointing_down_in_world: Optional[bool] = None
        peg_axis_error_rad: Optional[float] = None
        if self._peg is not None and getattr(self._peg, "data", None) is not None:
            pdata = self._peg.data
            p_pos = _to_float_list(getattr(pdata, "root_pos_w", None), 3)
            p_quat = _to_float_list(getattr(pdata, "root_quat_w", None), 4)
            p_lin = _to_float_list(getattr(pdata, "root_lin_vel_w", None), 3)
            p_ang = _to_float_list(getattr(pdata, "root_ang_vel_w", None), 3)
            if p_ang is not None:
                peg_ang_vel_rad_s = [float(x) for x in p_ang]
            if p_pos is not None and p_quat is not None:
                try:
                    endpoints = compute_peg_endpoints_w(np.asarray(p_pos), np.asarray(p_quat))
                    tip = endpoints["insertion_tip_w"]
                    peg_tip_pos = [float(x) for x in tip]
                    peg_root_quat_wxyz = [float(x) for x in endpoints["peg_root_quat_wxyz"]]
                    peg_axis_z_world = [float(x) for x in endpoints["peg_axis_z_world"]]
                    peg_pointing_down_in_world = bool(endpoints["pointing_down_in_world"])
                    peg_axis_error_rad = float(endpoints["peg_axis_error_rad"])
                    hole_rel_pos = [
                        peg_tip_pos[0] - hole_mouth[0],
                        peg_tip_pos[1] - hole_mouth[1],
                        peg_tip_pos[2] - hole_mouth[2],
                    ]
                    radial_alignment_err_m = float(math.hypot(hole_rel_pos[0], hole_rel_pos[1]))
                    insertion_depth_m = float(hole_mouth[2] - peg_tip_pos[2])
                    if p_lin is not None and p_ang is not None:
                        vtip = compute_peg_tip_velocity_w(
                            np.asarray(p_lin), np.asarray(p_ang), np.asarray(peg_root_quat_wxyz)
                        )
                        peg_tip_vel = [float(x) for x in vtip]
                        peg_tip_lateral_speed_m_s = float(math.hypot(peg_tip_vel[0], peg_tip_vel[1]))
                        peg_tip_axial_vel_m_s = float(peg_tip_vel[2])
                except ValueError:
                    # Invalid/zero-norm quaternion remains None (fail-closed, never fabricated).
                    pass

        post_step_altitude_error_m: Optional[float] = None
        if controller_target_altitude_m is not None and peg_tip_pos is not None:
            post_step_altitude_error_m = abs(float(peg_tip_pos[2]) - float(controller_target_altitude_m))

        last_sub_cf = substep_contact_forces[-1]["contact_force_n"] if substep_contact_forces else None
        utc_ts = datetime.now(timezone.utc).isoformat()
        ctrl_in_cf = c_force
        ctrl_in_cf_norm = (
            float(math.sqrt(sum(v * v for v in ctrl_in_cf))) if ctrl_in_cf is not None else None
        )

        return {
            "timestamp_ns": frame_timestamp_ns,
            "dt_s": frame_dt_s,
            "utc_timestamp": utc_ts,
            "altitude_target_timestamp_ns": pre_control_sim_time_ns,
            "altitude_measurement_timestamp_ns": frame_timestamp_ns,
            "simulation_step": int(self._sim_step_count),
            "control_step_idx": int(step_idx),
            "controller_invocation_count": int(self._controller_invocation_count),
            "task_stage": str(task_stage),
            "operational_mode": int(operational_mode),
            "controller_state": controller_state,
            "target_altitude_m": controller_target_altitude_m,
            "post_step_altitude_error_m": post_step_altitude_error_m,
            "altitude_hold_active": altitude_hold_active,
            "insertion_allowed": insertion_allowed,
            "commanded_cartesian_delta_m": commanded_cartesian_delta_m,
            "arm_joint_ids": arm_joint_ids,
            "q_rad": q_post,
            "dq_rad_s": dq_post,
            "q_target_rad": q_tgt,
            "applied_torque_nm": applied_trq,
            "computed_torque_nm": computed_trq,
            "controller_input_contact_force_n": ctrl_in_cf,
            "controller_input_contact_force_norm_n": ctrl_in_cf_norm,
            "contact_force_n": last_sub_cf,
            "substep_contact_forces": substep_contact_forces,
            "wrench_6d": wrench_6d,
            "peg_tip_position_m": peg_tip_pos,
            "peg_tip_velocity_m_s": peg_tip_vel,
            "peg_tip_lateral_speed_m_s": peg_tip_lateral_speed_m_s,
            "peg_tip_axial_velocity_m_s": peg_tip_axial_vel_m_s,
            "peg_angular_velocity_rad_s": peg_ang_vel_rad_s,
            "peg_root_quat_wxyz": peg_root_quat_wxyz,
            "peg_axis_z_world": peg_axis_z_world,
            "peg_pointing_down_in_world": peg_pointing_down_in_world,
            "peg_axis_error_rad": peg_axis_error_rad,
            "hole_relative_position_m": hole_rel_pos,
            "radial_alignment_error_m": radial_alignment_err_m,
            "insertion_depth_m": insertion_depth_m,
            "collision_violation": False,
            "torque_limit_violation": False,
            "availability": {
                "applied_torque_nm": "AVAILABLE" if applied_trq is not None else "UNAVAILABLE",
                "computed_torque_nm": "AVAILABLE" if computed_trq is not None else "UNAVAILABLE",
                "controller_input_contact_force_n": "AVAILABLE" if ctrl_in_cf is not None else "UNAVAILABLE",
                "contact_force_n": "AVAILABLE" if last_sub_cf is not None else "UNAVAILABLE",
                "peg_orientation": "AVAILABLE" if peg_root_quat_wxyz is not None else "UNAVAILABLE",
                "target_altitude_m": "AVAILABLE" if controller_target_altitude_m is not None else "UNAVAILABLE",
                "wrench_6d": "UNAVAILABLE",
            },
        }

    def run_neutral_physics_qualification(
        self,
        *,
        control_intervals: int = 5,
        substeps_per_interval: int = EXPECTED_SUBSTEPS_PER_CONTROL,
    ) -> Dict[str, Any]:
        """Dedicated Phase 2.3A qualification-only neutral physics check.

        Never calls ``FrankaPegInHoleController.compute_step()``, never runs
        peg-in-hole task logic, never creates an episode ID, dataset record, or
        training artifact. Guarantees clean shutdown in ``finally``.
        """
        if control_intervals <= 0 or substeps_per_interval <= 0:
            raise ValueError("control_intervals and substeps_per_interval must be positive.")

        startup_info: Dict[str, Any] = {}
        frames: List[Dict[str, Any]] = []
        shutdown_info: Dict[str, Any] = {"shutdown_ok": False}
        initial_q: Optional[List[float]] = None
        initial_dq: Optional[List[float]] = None
        try:
            startup_info = self.start()
            if self._sim_ctx is not None and hasattr(self._sim_ctx, "reset"):
                self._sim_ctx.reset()
            self._sim_step_count = 0

            data = getattr(self._franka, "data", None)
            raw_joint_pos = getattr(data, "joint_pos", None)
            initial_q = _to_float_list(raw_joint_pos, 7)
            initial_dq = _to_float_list(getattr(data, "joint_vel", None), 7)
            if initial_q is None or initial_dq is None:
                raise RuntimeError("Initial Franka joint_pos / joint_vel unavailable or non-finite.")

            arm_joint_ids = resolve_franka_arm_joint_ids(self._joint_names)

            # Hold stationary initial joint positions for exact physics-only stepping.
            hold_target = list(initial_q)
            self._mark("hold_target_tensor_create_start")
            hold_target_tensor = build_arm_hold_target_tensor(hold_target, raw_joint_pos)
            self._mark("hold_target_tensor_create_done")

            for interval_idx in range(control_intervals):
                for _ in range(substeps_per_interval):
                    next_step = self._sim_step_count + 1
                    self._mark(f"physics_step_{next_step}_start")
                    if hasattr(self._franka, "set_joint_position_target"):
                        self._mark("set_joint_position_target_start")
                        _apply_arm_joint_position_target(self._franka, hold_target_tensor, arm_joint_ids)
                        self._mark("set_joint_position_target_done")
                    if self._scene is not None and hasattr(self._scene, "write_data_to_sim"):
                        self._scene.write_data_to_sim()
                    _step_sim_context(self._sim_ctx, render=False)
                    if self._scene is not None and hasattr(self._scene, "update"):
                        self._scene.update(self.physics_dt_s)
                    self._sim_step_count = next_step
                    self._mark(f"physics_step_{next_step}_done")

                post_data = getattr(self._franka, "data", None)
                q_post = _to_float_list(getattr(post_data, "joint_pos", None), 7)
                dq_post = _to_float_list(getattr(post_data, "joint_vel", None), 7)
                if q_post is None or dq_post is None:
                    raise RuntimeError("Post-step Franka joint_pos / joint_vel unavailable or non-finite.")

                applied_trq = _to_float_list(getattr(post_data, "applied_torque", None), 7)
                computed_trq = _to_float_list(getattr(post_data, "computed_torque", None), 7)
                frames.append(
                    {
                        "interval_idx": int(interval_idx),
                        "simulation_step": int(self._sim_step_count),
                        "timestamp_ns": int(round(self._sim_step_count * self.physics_dt_s * 1e9)),
                        "q_rad": q_post,
                        "dq_rad_s": dq_post,
                        "hold_target_rad": hold_target,
                        "applied_torque_nm": applied_trq,
                        "computed_torque_nm": computed_trq,
                        "availability": {
                            "applied_torque_nm": "AVAILABLE" if applied_trq is not None else "UNAVAILABLE",
                            "computed_torque_nm": "AVAILABLE" if computed_trq is not None else "UNAVAILABLE",
                        },
                    }
                )
        except Exception:
            now_utc = datetime.now(timezone.utc).isoformat()
            print(
                f"[HOROS_ERROR] ts_utc={now_utc} stage={self._last_stage!r}\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            raise
        finally:
            shutdown_info = self.shutdown()

        return {
            "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
            "task_controller_invoked": False,
            "arm_joint_ids": arm_joint_ids,
            "control_intervals": int(control_intervals),
            "substeps_per_interval": int(substeps_per_interval),
            "physics_substeps_executed": int(control_intervals * substeps_per_interval),
            "startup_info": startup_info,
            "initial_q_rad": initial_q,
            "initial_dq_rad_s": initial_dq,
            "frames": frames,
            "shutdown_info": shutdown_info,
        }

    def shutdown(self) -> Dict[str, Any]:
        """Thread-safe, idempotent bounded shutdown with explicit ownership telemetry.

        Preserves Strategy B default (``call_sim_ctx_stop=False``) and bounded
        daemon-thread execution unless ``shutdown_on_owner_thread=True`` is
        explicitly requested. Sticky shutdown state guarantees that repeated or
        concurrent calls after a failed/timed-out teardown never falsely report
        ``shutdown_ok=True``.
        """
        caller_thread_id = threading.get_ident()
        t0 = time.monotonic()

        with self._lifecycle_lock:
            self._shutdown_attempts += 1
            attempt_no = self._shutdown_attempts
            owner_thread_id = self._owner_thread_id

            if self._shutdown_in_progress:
                worker_alive = bool(self._shutdown_worker is not None and self._shutdown_worker.is_alive())
                return {
                    "shutdown_ok": False,
                    "shutdown_timed_out": False,
                    "shutdown_mode": "SHUTDOWN_INCOMPLETE",
                    "stop_duration_seconds": None,
                    "close_duration_seconds": None,
                    "shutdown_duration_seconds": round(time.monotonic() - t0, 3),
                    "last_stage": self._last_stage,
                    "errors": ["concurrent shutdown request ignored while teardown is in progress."],
                    "owner_thread_id": owner_thread_id,
                    "shutdown_caller_thread_id": caller_thread_id,
                    "shutdown_exec_thread_id": None,
                    "cross_thread_teardown": (
                        owner_thread_id is not None and caller_thread_id != owner_thread_id
                    ),
                    "call_sim_ctx_stop": self.call_sim_ctx_stop,
                    "shutdown_on_owner_thread": self.shutdown_on_owner_thread,
                    "worker_alive": worker_alive,
                    "already_shutdown": False,
                    "shutdown_attempt": attempt_no,
                }

            if self._shutdown_result is not None:
                cached = dict(self._shutdown_result)
                cached["errors"] = list(self._shutdown_result.get("errors", []))
                cached["already_shutdown"] = True
                cached["shutdown_attempt"] = attempt_no
                cached["shutdown_caller_thread_id"] = caller_thread_id
                if self._shutdown_worker is not None:
                    cached["worker_alive"] = bool(self._shutdown_worker.is_alive())
                return cached

            sim_ctx_ref = self._sim_ctx
            sim_app_ref = self._sim_app

            if (
                self.shutdown_on_owner_thread
                and owner_thread_id is not None
                and caller_thread_id != owner_thread_id
                and (sim_ctx_ref is not None or sim_app_ref is not None)
            ):
                err_msg = (
                    f"ownership violation: shutdown called from thread {caller_thread_id}, "
                    f"expected owner thread {owner_thread_id}."
                )
                return {
                    "shutdown_ok": False,
                    "shutdown_timed_out": False,
                    "shutdown_mode": "SHUTDOWN_INCOMPLETE",
                    "stop_duration_seconds": None,
                    "close_duration_seconds": None,
                    "shutdown_duration_seconds": round(time.monotonic() - t0, 3),
                    "last_stage": self._last_stage,
                    "errors": [err_msg],
                    "owner_thread_id": owner_thread_id,
                    "shutdown_caller_thread_id": caller_thread_id,
                    "shutdown_exec_thread_id": None,
                    "cross_thread_teardown": True,
                    "call_sim_ctx_stop": self.call_sim_ctx_stop,
                    "shutdown_on_owner_thread": self.shutdown_on_owner_thread,
                    "worker_alive": False,
                    "already_shutdown": False,
                    "shutdown_attempt": attempt_no,
                }

            self._shutdown_in_progress = True
            self._sim_ctx = None
            self._sim_app = None
            self._scene = None
            self._franka = None
            self._peg = None
            self._contact_sensor = None
            self._controller = None

        errors: List[str] = []
        shutdown_timed_out = False
        stop_duration_s: Optional[float] = None
        close_duration_s: Optional[float] = None
        exec_thread_id: Optional[int] = None
        worker_alive = False
        self._mark("shutdown_start")

        if sim_ctx_ref is not None or sim_app_ref is not None:
            worker_state: Dict[str, Any] = {
                "errors": [],
                "stop_duration_s": None,
                "close_duration_s": None,
                "exec_thread_id": None,
            }

            def _do_shutdown() -> None:
                worker_state["exec_thread_id"] = threading.get_ident()
                if self.call_sim_ctx_stop and sim_ctx_ref is not None and hasattr(sim_ctx_ref, "stop"):
                    self._mark("shutdown_stop_start")
                    ts0 = time.monotonic()
                    try:
                        sim_ctx_ref.stop()
                    except BaseException as exc:
                        worker_state["errors"].append(
                            f"sim_ctx.stop failed: {type(exc).__name__}: {exc}"
                        )
                    finally:
                        worker_state["stop_duration_s"] = round(time.monotonic() - ts0, 3)
                        self._mark("shutdown_stop_done")

                if sim_app_ref is not None:
                    self._mark("shutdown_close_start")
                    tc0 = time.monotonic()
                    try:
                        sim_app_ref.close()
                    except BaseException as exc:
                        worker_state["errors"].append(
                            f"sim_app.close failed: {type(exc).__name__}: {exc}"
                        )
                    finally:
                        worker_state["close_duration_s"] = round(time.monotonic() - tc0, 3)
                        self._mark("shutdown_close_done")

            if self.shutdown_on_owner_thread:
                _do_shutdown()
                stop_duration_s = worker_state["stop_duration_s"]
                close_duration_s = worker_state["close_duration_s"]
                exec_thread_id = worker_state["exec_thread_id"]
                if worker_state["errors"]:
                    errors.extend(worker_state["errors"])
            else:
                closer = threading.Thread(target=_do_shutdown, name="isaac-sim-shutdown", daemon=True)
                with self._lifecycle_lock:
                    self._shutdown_worker = closer
                try:
                    closer.start()
                    closer.join(timeout=self.shutdown_timeout_seconds)
                except BaseException as exc:
                    errors.append(f"shutdown wait interrupted: {type(exc).__name__}: {exc}")
                stop_duration_s = worker_state["stop_duration_s"]
                close_duration_s = worker_state["close_duration_s"]
                exec_thread_id = worker_state["exec_thread_id"]
                worker_alive = bool(closer.is_alive())
                if worker_alive:
                    shutdown_timed_out = True
                    errors.append(
                        f"simulator shutdown timed out after {self.shutdown_timeout_seconds:.1f}s."
                    )
                if worker_state["errors"]:
                    errors.extend(worker_state["errors"])

        duration_s = round(time.monotonic() - t0, 3)
        shutdown_ok = (not shutdown_timed_out) and (not worker_alive) and (len(errors) == 0)
        cross_thread = bool(
            owner_thread_id is not None
            and exec_thread_id is not None
            and exec_thread_id != owner_thread_id
        )
        self._mark("shutdown_done")
        result: Dict[str, Any] = {
            "shutdown_ok": shutdown_ok,
            "shutdown_timed_out": shutdown_timed_out,
            "shutdown_mode": "GRACEFUL" if shutdown_ok else "SHUTDOWN_INCOMPLETE",
            "stop_duration_seconds": stop_duration_s,
            "close_duration_seconds": close_duration_s,
            "shutdown_duration_seconds": duration_s,
            "last_stage": self._last_stage,
            "errors": errors,
            "owner_thread_id": owner_thread_id,
            "shutdown_caller_thread_id": caller_thread_id,
            "shutdown_exec_thread_id": exec_thread_id,
            "cross_thread_teardown": cross_thread,
            "call_sim_ctx_stop": self.call_sim_ctx_stop,
            "shutdown_on_owner_thread": self.shutdown_on_owner_thread,
            "worker_alive": worker_alive,
            "already_shutdown": False,
            "shutdown_attempt": attempt_no,
        }
        with self._lifecycle_lock:
            self._shutdown_in_progress = False
            self._shutdown_result = dict(result)
            self._shutdown_result["errors"] = list(errors)
        return result


def collect_first_episode(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    owner_authorized: bool = False,
    backend: Optional[SimulatorBackendProtocol] = None,
    runtime_report: Optional[Dict[str, Any]] = None,
    output_path: Optional[Path] = None,
    episode_id: str = TARGET_EPISODE_ID,
    data_origin: str = "SIMULATOR_LIVE",
) -> Dict[str, Any]:
    """Run the fail-closed Phase 2.1 single-episode collector."""
    target = load_verified_target_episode(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
        episode_id=episode_id,
    )
    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()

    if not owner_authorized:
        return {
            "status": "EXECUTION_NOT_AUTHORIZED",
            "episode_id": episode_id,
            "runtime_verdict": rt.get("runtime_verdict"),
            "data_collected": False,
        }

    if rt.get("runtime_verdict") != "SIMULATOR_RUNTIME_READY":
        return {
            "status": rt.get("runtime_verdict", "SIMULATOR_RUNTIME_BLOCKED"),
            "episode_id": episode_id,
            "runtime_blockers": rt.get("blockers", []),
            "data_collected": False,
        }

    active_backend = backend if backend is not None else IsaacLabFrankaBackend(headless=True)
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False}
    try:
        startup_info = active_backend.start()
        reset_info = active_backend.reset_episode(target["episode_spec"])

        telemetry_frames: List[Dict[str, Any]] = []
        obs_step_indices: List[int] = []
        for step_idx in range(EXPECTED_CONTROL_STEPS):
            frame = active_backend.step_control(step_idx, EXPECTED_SUBSTEPS_PER_CONTROL)
            telemetry_frames.append(frame)
            if (step_idx + 1) % EXPECTED_SUBSTEPS_PER_CONTROL == 0:
                obs_step_indices.append(step_idx)
    finally:
        shutdown_info = active_backend.shutdown()

    payload: Dict[str, Any] = {
        "schema_version": "probe1_p21_episode_v1.0",
        "data_origin": data_origin,
        "episode_id": episode_id,
        "manifest_plan_sha256": expected_manifest_sha256,
        "controller_commit": "e6fe623991d75dbd87630bd0a3560fccd5a14315",
        "runtime_verdict": rt.get("runtime_verdict"),
        "startup_info": startup_info,
        "reset_info": reset_info,
        "shutdown_info": shutdown_info,
        "physics_substeps_executed": EXPECTED_CONTROL_STEPS * EXPECTED_SUBSTEPS_PER_CONTROL,
        "observation_step_indices": obs_step_indices,
        "observation_frame_count": len(obs_step_indices),
        "telemetry_frames": telemetry_frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)

    validation = validate_first_episode_payload(payload)
    if output_path is not None and validation["qualified"]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "status": "LIVE_EPISODE_COLLECTED" if validation["qualified"] and data_origin == "SIMULATOR_LIVE" else validation["verdict"],
        "episode_id": episode_id,
        "data_origin": data_origin,
        "data_collected": bool(validation["qualified"] and data_origin == "SIMULATOR_LIVE"),
        "validation": validation,
        "payload_sha256": payload["payload_sha256"],
        "shutdown_info": shutdown_info,
    }
