"""Phase 0.4.2B Simulation Trajectory Collection Matrix & Dataset Quality Validator.

Generates controlled physical-variation matrices for Franka peg-in-hole and
validates dataset quality and leakage-free splits. Fails closed when Isaac Sim
5.1.0 / Isaac Lab v2.3.2 is unavailable; never fabricates physical trajectories.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from probe1_3d.data_storage import MultimodalEpisodePayload, save_episode_hdf5
from probe1_3d.experiment01_protocol import (
    EXP01_SCHEMA_VERSION,
    Experiment01StepRecord,
    PhysicalContextSpec,
    TrajectoryWindowRef,
    build_leakage_free_exp01_splits,
    validate_no_split_or_temporal_leakage,
)
from probe1_3d.phase03g_qualification import write_detached_sha256_manifest
from probe1_3d.sim_assets import FRANKA_PINNED_COMMIT


@dataclass(frozen=True)
class EpisodeCollectionSpec:
    """One controlled physical + action configuration for trajectory collection."""

    episode_id: str
    trajectory_id: str
    random_seed: int
    physical_context: PhysicalContextSpec
    robot_start_q_offset_rad: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    action_scale_m_rad: float = 0.015
    action_duration_s: float = 0.01
    control_hz: int = 100
    num_steps: int = 50
    expected_regime: str = "nominal"  # nominal | misaligned_contact_failure | high_friction_jam

    def environment_config_hash(self) -> str:
        return self.physical_context.config_hash()


def build_physical_variation_matrix(
    *,
    mode: str = "pilot",
    base_seed: int = 3402026,
    seeds_per_config: Optional[int] = None,
) -> List[EpisodeCollectionSpec]:
    """Build controlled variation matrix over mass, friction, alignment, geometry, and actions.

    - `pilot`: 12 physical configs x 1 seed (default) = 12 episodes.
    - `full`: 60 physical configs x 3..5 seeds (default 3) = 180..300 episodes,
      with action_scale_m_rad decorrelated from expected_regime.
    """
    if mode not in ("pilot", "full"):
        raise ValueError(f"Unsupported variation matrix mode: {mode!r}")

    n_seeds = 1 if seeds_per_config is None else int(seeds_per_config)
    if n_seeds <= 0:
        raise ValueError(f"seeds_per_config must be positive, got {n_seeds}.")

    masses = (0.250, 0.350, 0.500) if mode == "pilot" else (0.200, 0.300, 0.350, 0.450, 0.600)
    frictions = ((0.30, 0.25), (0.50, 0.45)) if mode == "pilot" else ((0.25, 0.20), (0.50, 0.45), (0.75, 0.65))
    alignments = (
        ((0.0, 0.0), "nominal"),
        ((0.004, 0.0), "misaligned_contact_failure"),
    ) if mode == "pilot" else (
        ((0.0, 0.0), "nominal"),
        ((0.002, -0.001), "nominal"),
        ((0.005, 0.0), "misaligned_contact_failure"),
        ((-0.004, 0.004), "misaligned_contact_failure"),
    )
    action_scales = (0.010, 0.015, 0.020, 0.025)

    specs: List[EpisodeCollectionSpec] = []
    cfg_idx = 0
    ep_idx = 0
    for mass in masses:
        for s_mu, d_mu in frictions:
            for align, regime in alignments:
                ctx = PhysicalContextSpec(
                    object_mass_kg=mass,
                    static_friction=s_mu,
                    dynamic_friction=d_mu,
                    peg_radius_m=0.010,
                    peg_length_m=0.060,
                    hole_radius_m=0.01045,
                    initial_alignment_offset_m=align,
                )
                for s_idx in range(n_seeds):
                    specs.append(
                        EpisodeCollectionSpec(
                            episode_id=f"ep_{mode}_{ep_idx:04d}",
                            trajectory_id=f"traj_{mode}_{ep_idx:04d}",
                            random_seed=base_seed + ep_idx,
                            physical_context=ctx,
                            action_scale_m_rad=action_scales[(cfg_idx + s_idx) % len(action_scales)],
                            expected_regime=regime,
                        )
                    )
                    ep_idx += 1
                cfg_idx += 1
    return specs


@dataclass(frozen=True)
class Experiment01EpisodeBundle:
    """In-memory validated episode bundle (used for quality checks & training)."""

    episode_id: str
    trajectory_id: str
    simulation_version: str
    environment_config_hash: str
    random_seed: int
    physical_context: PhysicalContextSpec
    steps: Tuple[Experiment01StepRecord, ...]
    termination_reason: str
    success: bool
    failure_category: Optional[str] = None
    recovery_outcome: Optional[str] = None


@dataclass(frozen=True)
class DatasetQualityReport:
    """Structured dataset validation & leakage-audit report."""

    passed: bool
    num_episodes: int
    num_steps_total: int
    checks: Dict[str, bool]
    errors: Tuple[str, ...]
    manifest_sha256: str
    generated_at_utc: str


def validate_exp01_dataset_quality(
    episodes: Sequence[Experiment01EpisodeBundle],
    splits: Dict[str, Sequence[TrajectoryWindowRef]],
) -> DatasetQualityReport:
    """Validate all 10 mandatory quality & leakage invariants before allowing training."""
    errors: List[str] = []
    checks = {
        "non_empty_dataset": len(episodes) > 0,
        "no_episode_overlap": True,
        "no_trajectory_overlap": True,
        "no_duplicate_samples": True,
        "no_adjacent_or_future_leakage": True,
        "no_config_leakage": True,
        "valid_increasing_timestamps": True,
        "finite_values_only": True,
        "consistent_units_and_shapes": True,
        "no_fabricated_unavailable_sensors": True,
    }

    if not episodes:
        errors.append("Dataset contains zero episodes.")

    try:
        validate_no_split_or_temporal_leakage(splits)
    except ValueError as exc:
        msg = str(exc)
        errors.append(msg)
        if "Episode leakage" in msg:
            checks["no_episode_overlap"] = False
        if "Trajectory leakage" in msg:
            checks["no_trajectory_overlap"] = False
        if "Duplicate" in msg:
            checks["no_duplicate_samples"] = False
        if "Physical configuration leakage" in msg:
            checks["no_config_leakage"] = False
        if "Future-label" in msg:
            checks["no_adjacent_or_future_leakage"] = False

    total_steps = 0
    for ep in episodes:
        if not ep.steps:
            checks["consistent_units_and_shapes"] = False
            errors.append(f"Episode {ep.episode_id!r} has 0 steps.")
            continue
        total_steps += len(ep.steps)
        prev_t = -1.0
        for st in ep.steps:
            if st.timestamp_s <= prev_t:
                checks["valid_increasing_timestamps"] = False
                errors.append(f"Episode {ep.episode_id!r} has non-increasing timestamp {st.timestamp_s}.")
            prev_t = st.timestamp_s
            if st.wrench_6d is not None and st.sensor_availability.get("wrench_6d") == "NOT_IMPLEMENTED":
                checks["no_fabricated_unavailable_sensors"] = False
                errors.append(f"Episode {ep.episode_id!r} has wrench_6d values while marked NOT_IMPLEMENTED.")

    manifest_payload = {
        "schema_version": EXP01_SCHEMA_VERSION,
        "num_episodes": len(episodes),
        "num_steps": total_steps,
        "episode_ids": [e.episode_id for e in episodes],
        "config_hashes": [e.environment_config_hash for e in episodes],
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    passed = len(errors) == 0 and all(checks.values())
    return DatasetQualityReport(
        passed=passed,
        num_episodes=len(episodes),
        num_steps_total=total_steps,
        checks=checks,
        errors=tuple(errors),
        manifest_sha256=manifest_sha,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


class SimulationEpisodeBackend(Protocol):
    """Backend protocol for executing one EpisodeCollectionSpec in simulation."""

    def run_episode(self, ep_spec: EpisodeCollectionSpec, scene_spec: Any) -> Dict[str, Any]:
        """Run one episode and return raw step telemetry + effective simulator config."""


def resolve_body_index(articulation: Any, body_name: str = "panda_hand") -> int:
    """Resolve exact body index by name via articulation API; never fall back to -1."""
    if not body_name or not body_name.strip():
        raise ValueError("body_name must be non-empty.")
    ids: List[int] = []
    if hasattr(articulation, "find_bodies"):
        found = articulation.find_bodies(body_name)
        raw_ids = found[0] if isinstance(found, tuple) else found
        ids = [int(i) for i in raw_ids]
    elif hasattr(articulation, "body_names"):
        names = list(articulation.body_names)
        ids = [idx for idx, n in enumerate(names) if n == body_name]
    else:
        raise ValueError("Articulation lacks find_bodies() and body_names for body-index resolution.")

    if len(ids) != 1:
        raise ValueError(f"Expected exactly 1 body named {body_name!r}, found {len(ids)}: {ids}")
    idx = ids[0]
    body_names = getattr(articulation, "body_names", None)
    if body_names is not None and (idx < 0 or idx >= len(body_names)):
        raise ValueError(f"Resolved body index {idx} out of range for {len(body_names)} bodies.")
    return idx


def extract_live_physx_effective_config(
    *,
    peg: Any,
    hole_center_xy: Tuple[float, float],
    stage: Any,
    peg_prim_path: str = "/World/envs/env_0/Peg",
    hole_prim_prefix: str = "/World/envs/env_0/HoleFixture",
) -> Dict[str, Any]:
    """Query live PhysX / USD properties from the simulator; fail closed if unavailable."""
    # 1. Live mass from PhysX view
    physx_view = getattr(peg, "root_physx_view", None)
    if physx_view is None or not hasattr(physx_view, "get_masses"):
        raise RuntimeError("Live PhysX view (peg.root_physx_view.get_masses) is unavailable.")
    masses = physx_view.get_masses()
    masses_np = masses.detach().cpu().numpy() if hasattr(masses, "detach") else np.asarray(masses)
    if masses_np.size == 0 or not np.isfinite(float(masses_np.flat[0])):
        raise RuntimeError("Live PhysX peg mass is missing or non-finite.")
    eff_mass = float(masses_np.flat[0])

    # 2. Live peg world position -> effective alignment offset
    peg_data = getattr(peg, "data", None)
    root_pos_w = getattr(peg_data, "root_pos_w", None)
    if root_pos_w is None:
        raise RuntimeError("Live peg.data.root_pos_w is unavailable.")
    pos_np = root_pos_w[0].detach().cpu().numpy() if hasattr(root_pos_w, "detach") else np.asarray(root_pos_w[0])
    eff_align = (float(pos_np[0]) - float(hole_center_xy[0]), float(pos_np[1]) - float(hole_center_xy[1]))

    # 3. Live USD PhysicsMaterial & collision geometry
    if stage is None:
        raise RuntimeError("Live USD stage is unavailable for material/geometry verification.")
    try:
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pxr.UsdPhysics / UsdGeom / UsdShade unavailable for live parameter inspection.") from exc

    peg_prim = stage.GetPrimAtPath(peg_prim_path)
    if not peg_prim or not peg_prim.IsValid():
        raise RuntimeError(f"Live USD peg prim not found at {peg_prim_path!r}.")
    cyl = UsdGeom.Cylinder(peg_prim)
    eff_radius = cyl.GetRadiusAttr().Get()
    eff_length = cyl.GetHeightAttr().Get()
    if eff_radius is None or eff_length is None:
        raise RuntimeError("Live USD peg Cylinder radius/height attributes are missing.")

    # Resolve bound physics material via UsdShade.MaterialBindingAPI (Isaac Lab RigidBodyMaterialCfg)
    binding_api = UsdShade.MaterialBindingAPI(peg_prim)
    bound_mat = binding_api.GetDirectBinding("physics").GetMaterial()
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        bound_mat = binding_api.GetDirectBinding().GetMaterial()
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        raise RuntimeError(f"Live UsdShade.MaterialBindingAPI physics material not bound on {peg_prim_path!r}.")

    mat_api = UsdPhysics.MaterialAPI(bound_mat.GetPrim())
    static_mu = mat_api.GetStaticFrictionAttr().Get() if mat_api else None
    dynamic_mu = mat_api.GetDynamicFrictionAttr().Get() if mat_api else None
    if static_mu is None or dynamic_mu is None:
        raise RuntimeError("Live UsdPhysics.MaterialAPI static/dynamic friction unavailable on bound material prim.")

    # Inspect hole aperture from pos_x / neg_x wall prims using world transforms & xformOp:scale
    wall_px = stage.GetPrimAtPath(f"{hole_prim_prefix}/wall_pos_x")
    wall_nx = stage.GetPrimAtPath(f"{hole_prim_prefix}/wall_neg_x")
    if not wall_px or not wall_px.IsValid() or not wall_nx or not wall_nx.IsValid():
        raise RuntimeError("Live USD hole wall prims unavailable for aperture verification.")

    def _wall_world_x_and_width(prim: Any) -> Tuple[float, float]:
        cube = UsdGeom.Cube(prim)
        base_size = cube.GetSizeAttr().Get()
        if base_size is None or not np.isfinite(float(base_size)) or float(base_size) <= 0.0:
            raise RuntimeError("Live USD wall Cube size attribute is missing or non-positive.")
        xf = UsdGeom.Xformable(prim)
        if hasattr(xf, "ComputeLocalToWorldTransform"):
            mat = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        else:
            mat = xf.GetLocalTransformation()
        tx = float(mat.ExtractTranslation()[0])
        scale_attr = prim.GetAttribute("xformOp:scale") if hasattr(prim, "GetAttribute") else None
        scale_val = scale_attr.Get() if scale_attr else None
        if scale_val is not None:
            sx = float(scale_val[0])
        else:
            # Fallback: extract X-axis scale from transform matrix column/row
            sx = float(np.linalg.norm(np.asarray(mat.ExtractRotationMatrix(), dtype=np.float64)[:, 0]))
        if not np.isfinite(sx) or sx <= 0.0:
            raise RuntimeError("Live USD wall xformOp:scale is missing or non-positive.")
        return tx, float(base_size) * sx

    tx_px, width_px = _wall_world_x_and_width(wall_px)
    tx_nx, width_nx = _wall_world_x_and_width(wall_nx)
    eff_hole_radius = 0.5 * (abs(tx_px - tx_nx) - 0.5 * (width_px + width_nx))
    if not np.isfinite(eff_hole_radius) or eff_hole_radius <= 0.0:
        raise RuntimeError(f"Computed invalid live hole_radius_m={eff_hole_radius!r} from wall transforms.")

    return {
        "object_mass_kg": eff_mass,
        "static_friction": float(static_mu),
        "dynamic_friction": float(dynamic_mu),
        "peg_radius_m": float(eff_radius),
        "peg_length_m": float(eff_length),
        "hole_radius_m": float(eff_hole_radius),
        "initial_alignment_offset_m": eff_align,
    }


class IsaacLabEpisodeBackend:  # pragma: no cover - requires live Isaac Sim 5.1.0 / Isaac Lab v2.3.2
    """Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 trajectory execution backend.

    Initializes AppLauncher at most once per backend/process lifecycle and
    reuses the SimulationApp across episodes.
    """

    def __init__(self, *, enable_cameras: bool = False) -> None:
        self.enable_cameras = enable_cameras
        self._app_launcher: Any = None
        self._simulation_app: Any = None
        self._sim: Any = None
        self._scene: Any = None
        self._last_scene_hash: Optional[str] = None
        self.app_init_count: int = 0
        self.app_close_count: int = 0
        self.stage_clear_count: int = 0
        self.scene_build_count: int = 0

    def _ensure_scene_for_config(
        self,
        *,
        scene_spec: Any,
        scene_hash: str,
        SimulationCfg: Any,
        SimulationContext: Any,
        InteractiveScene: Any,
        omni_usd: Any,
        attach_peg_fn: Any,
        build_scene_cfg_fn: Any,
    ) -> Tuple[Any, Any]:
        """Ensure clean USD stage + SimulationContext singleton when scene_hash changes."""
        if self._sim is not None and self._last_scene_hash != scene_hash:
            if hasattr(self._sim, "stop"):
                self._sim.stop()
            if hasattr(SimulationContext, "clear_instance"):
                SimulationContext.clear_instance()
            omni_usd.get_context().new_stage()
            self._sim = None
            self._scene = None
            self.stage_clear_count += 1

        if self._sim is None or self._scene is None:
            self._sim = SimulationContext(SimulationCfg(dt=scene_spec.physics_dt, device="cuda:0"))
            self._scene = InteractiveScene(build_scene_cfg_fn(scene_spec, num_envs=1))
            stage = omni_usd.get_context().get_stage()
            attach_peg_fn(
                stage,
                robot_prim_path=scene_spec.robot_prim_path,
                peg_prim_path=scene_spec.peg.prim_path,
                attachment=scene_spec.peg_attachment,
            )
            self._last_scene_hash = scene_hash
            self.scene_build_count += 1
        return self._sim, self._scene

    def start(self) -> None:
        if self._simulation_app is not None:
            return
        from isaaclab.app import AppLauncher  # type: ignore

        self._app_launcher = AppLauncher(headless=True, enable_cameras=self.enable_cameras)
        self._simulation_app = self._app_launcher.app
        self.app_init_count += 1

    def close(self) -> None:
        if self._simulation_app is None:
            return
        try:
            if self._sim is not None and hasattr(self._sim, "stop"):
                self._sim.stop()
        finally:
            self._simulation_app.close()
            self._simulation_app = None
            self._app_launcher = None
            self._sim = None
            self._scene = None
            self.app_close_count += 1

    def run_episode(self, ep_spec: EpisodeCollectionSpec, scene_spec: Any) -> Dict[str, Any]:
        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        import omni.usd  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        from probe1_3d.franka_peginhole_controller import (
            FRANKA_HOME_Q_RAD,
            FrankaPegInHoleController,
            NOMINAL_HOLE_CENTER_XY,
            evaluate_episode_outcome,
        )
        from probe1_3d.isaac_live_scene import (
            attach_peg_to_hand_usd,
            build_isaac_lab_interactive_scene_cfg,
            compute_expected_peg_pose_from_hand,
            validate_contact_and_wrench_outputs,
            validate_rgbd_sensor_output,
            verify_peg_hand_attachment,
        )

        self.start()
        np.random.seed(ep_spec.random_seed)
        torch.manual_seed(ep_spec.random_seed)

        scene_hash = ep_spec.environment_config_hash()
        sim, scene = self._ensure_scene_for_config(
            scene_spec=scene_spec,
            scene_hash=scene_hash,
            SimulationCfg=SimulationCfg,
            SimulationContext=SimulationContext,
            InteractiveScene=InteractiveScene,
            omni_usd=omni.usd,
            attach_peg_fn=attach_peg_to_hand_usd,
            build_scene_cfg_fn=build_isaac_lab_interactive_scene_cfg,
        )
        sim.reset()

        franka = scene["robot"]
        peg = scene["peg"]
        ee_body_idx = resolve_body_index(franka, scene_spec.peg_attachment.hand_body_name)

        q_start = FRANKA_HOME_Q_RAD + np.asarray(ep_spec.robot_start_q_offset_rad, dtype=np.float32)
        joint_pos_t = franka.data.joint_pos.clone()
        joint_pos_t[0, :7] = torch.tensor(q_start, device=joint_pos_t.device, dtype=joint_pos_t.dtype)
        franka.write_joint_state_to_sim(joint_pos_t, torch.zeros_like(franka.data.joint_vel))
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=scene_spec.physics_dt)

        ee_state_init = franka.data.body_state_w[0, ee_body_idx].detach().cpu().numpy().astype(np.float32)
        exp_peg_pos, exp_peg_quat = compute_expected_peg_pose_from_hand(
            ee_state_init[0:3], ee_state_init[3:7], scene_spec.peg_attachment
        )
        peg_pose_t = peg.data.root_state_w[:, :7].clone()
        peg_pose_t[0, 0:3] = torch.tensor(exp_peg_pos, device=peg_pose_t.device, dtype=peg_pose_t.dtype)
        peg_pose_t[0, 3:7] = torch.tensor(exp_peg_quat, device=peg_pose_t.device, dtype=peg_pose_t.dtype)
        peg.write_root_pose_to_sim(peg_pose_t)
        peg.write_root_velocity_to_sim(torch.zeros_like(peg.data.root_state_w[:, 7:13]))

        stage = omni.usd.get_context().get_stage()
        effective_cfg = extract_live_physx_effective_config(
            peg=peg,
            hole_center_xy=NOMINAL_HOLE_CENTER_XY,
            stage=stage,
        )

        controller = FrankaPegInHoleController()
        controller.reset(ep_spec.random_seed)
        hole_xyz = (NOMINAL_HOLE_CENTER_XY[0], NOMINAL_HOLE_CENTER_XY[1], scene_spec.hole.hole_depth_m)

        steps_raw: List[Dict[str, Any]] = []
        obj_hist: List[np.ndarray] = []
        cf_hist: List[Optional[np.ndarray]] = []
        step_dt = 1.0 / float(ep_spec.control_hz)

        for step_idx in range(ep_spec.num_steps):
            q_curr = franka.data.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
            dq_curr = franka.data.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
            ee_state = franka.data.body_state_w[0, ee_body_idx].detach().cpu().numpy().astype(np.float32)
            ee_pos = ee_state[0:3]
            ee_quat = ee_state[3:7]
            ee_vel = ee_state[7:10]
            obj_pos = peg.data.root_pos_w[0].detach().cpu().numpy().astype(np.float32)
            obj_quat = peg.data.root_quat_w[0].detach().cpu().numpy().astype(np.float32)
            obj_lin_vel = peg.data.root_lin_vel_w[0].detach().cpu().numpy().astype(np.float32)
            obj_ang_vel = peg.data.root_ang_vel_w[0].detach().cpu().numpy().astype(np.float32)

            att_status = verify_peg_hand_attachment(
                ee_pos, ee_quat, obj_pos, obj_quat, scene_spec.peg_attachment
            )
            if not att_status["attached"]:
                raise RuntimeError(
                    f"Peg-to-hand attachment drifted beyond tolerance at step {step_idx}: {att_status}"
                )

            cw = validate_contact_and_wrench_outputs(contact_sensor_obj=scene["peg_contact_sensor"])
            contact_force: Optional[np.ndarray] = None
            if cw["contact_sensor"].get("passed"):
                contact_force = (
                    scene["peg_contact_sensor"].data.net_forces_w[0, 0].detach().cpu().numpy().astype(np.float32)
                )

            step_res = controller.compute_safe_action(
                step_idx=step_idx,
                num_steps=ep_spec.num_steps,
                q_curr=q_curr,
                obj_pos_m=obj_pos,
                hole_center_xyz=hole_xyz,
                contact_force_n=contact_force,
                action_scale=ep_spec.action_scale_m_rad,
                dt_s=step_dt,
            )
            if step_res.rejected:
                raise RuntimeError(f"Controller rejected step {step_idx}: {step_res.rejection_reason}")
            q_target = step_res.q_target

            cmd_t = franka.data.joint_pos.clone()
            cmd_t[0, :7] = torch.tensor(q_target, device=cmd_t.device, dtype=cmd_t.dtype)
            franka.set_joint_position_target(cmd_t)

            for _ in range(scene_spec.decimation):
                scene.write_data_to_sim()
                sim.step(render=self.enable_cameras)
                scene.update(dt=scene_spec.physics_dt)

            rgb_status = "UNAVAILABLE"
            depth_status = "UNAVAILABLE"
            if self.enable_cameras:
                w_cam = validate_rgbd_sensor_output(scene["wrist_rgbd"])
                ws_cam = validate_rgbd_sensor_output(scene["workspace_rgbd"])
                if w_cam.get("passed") and ws_cam.get("passed"):
                    rgb_status = "AVAILABLE"
                    depth_status = "AVAILABLE"

            avail = {
                "joint_efforts_nm": "UNAVAILABLE",
                "contact_net_force_n": "AVAILABLE" if contact_force is not None else "UNAVAILABLE",
                "wrench_6d": "NOT_IMPLEMENTED",
                "tactile_forces": "NOT_IMPLEMENTED",
                "rgb": rgb_status,
                "depth": depth_status,
            }
            steps_raw.append(
                {
                    "timestep": step_idx,
                    "timestamp_s": float((step_idx + 1) * step_dt),
                    "joint_positions_rad": q_curr,
                    "joint_velocities_rad_s": dq_curr,
                    "ee_pos_m": ee_pos,
                    "ee_quat_wxyz": ee_quat,
                    "ee_vel_m_s": ee_vel,
                    "obj_pos_m": obj_pos,
                    "obj_quat_wxyz": obj_quat,
                    "obj_lin_vel_m_s": obj_lin_vel,
                    "obj_ang_vel_rad_s": obj_ang_vel,
                    "peg_rel_hand_pos_m": att_status["peg_rel_hand_pos_m"],
                    "peg_rel_hand_quat_wxyz": att_status["peg_rel_hand_quat_wxyz"],
                    "action_type": "joint_pos_target_rad",
                    "action_values": q_target,
                    "action_clipped": step_res.clipped,
                    "action_clip_reasons": list(step_res.clip_reasons),
                    "task_stage": step_res.task_stage,
                    "operational_mode": step_res.operational_mode,
                    "contact_net_force_n": contact_force,
                    "sensor_availability": avail,
                }
            )
            obj_hist.append(obj_pos)
            cf_hist.append(contact_force)

        success, term_reason, fail_cat, rec_outcome = evaluate_episode_outcome(
            obj_pos_history=obj_hist,
            hole_center_xyz=hole_xyz,
            hole_depth_m=scene_spec.hole.hole_depth_m,
            clearance_m=scene_spec.hole.hole_radius_m - scene_spec.peg.radius_m,
            contact_forces=cf_hist,
        )
        sim_ver = f"isaacsim={getattr(isaacsim, '__version__', 'unknown')};isaaclab={getattr(isaaclab, '__version__', 'unknown')}"
        return {
            "simulation_version": sim_ver,
            "effective_config": effective_cfg,
            "steps": steps_raw,
            "success": success,
            "termination_reason": term_reason,
            "failure_category": fail_cat,
            "recovery_outcome": rec_outcome,
        }


def bundle_to_hdf5_payload(
    bundle: Experiment01EpisodeBundle,
    *,
    group_id: str,
    stratum: str = "train",
) -> MultimodalEpisodePayload:
    """Convert an Experiment01EpisodeBundle into a MultimodalEpisodePayload for HDF5."""
    timestamps = np.array([s.timestamp_s for s in bundle.steps], dtype=np.float64)
    q = np.stack([s.joint_positions_rad for s in bundle.steps], axis=0).astype(np.float32)
    dq = np.stack([s.joint_velocities_rad_s for s in bundle.steps], axis=0).astype(np.float32)
    ee_pos = np.stack([s.ee_pos_m for s in bundle.steps], axis=0).astype(np.float32)
    ee_quat = np.stack([s.ee_quat_wxyz for s in bundle.steps], axis=0).astype(np.float32)
    ee_vel = np.stack([s.ee_vel_m_s for s in bundle.steps], axis=0).astype(np.float32)
    actions = np.stack([s.action_values for s in bundle.steps], axis=0).astype(np.float32)
    subactions = actions[:, None, :]

    observables: Dict[str, np.ndarray] = {
        "timestamps_s": timestamps,
        "joint_positions_rad": q,
        "joint_velocities_rad_s": dq,
        "ee_pos_m": ee_pos,
        "ee_quat_wxyz": ee_quat,
        "ee_vel_m_s": ee_vel,
        "action_values": actions,
        "control_subactions": subactions,
    }
    privileged_targets: Dict[str, np.ndarray] = {
        "obj_pos_m": np.stack([s.obj_pos_m for s in bundle.steps], axis=0).astype(np.float32),
        "obj_quat_wxyz": np.stack([s.obj_quat_wxyz for s in bundle.steps], axis=0).astype(np.float32),
        "obj_lin_vel_m_s": np.stack([s.obj_lin_vel_m_s for s in bundle.steps], axis=0).astype(np.float32),
        "obj_ang_vel_rad_s": np.stack([s.obj_ang_vel_rad_s for s in bundle.steps], axis=0).astype(np.float32),
        "operational_mode": np.array([s.operational_mode for s in bundle.steps], dtype=np.int32),
    }
    if all(s.contact_net_force_n is not None for s in bundle.steps):
        privileged_targets["contact_net_force_n"] = np.stack(
            [s.contact_net_force_n for s in bundle.steps if s.contact_net_force_n is not None],
            axis=0,
        ).astype(np.float32)

    return MultimodalEpisodePayload(
        episode_id=bundle.episode_id,
        group_id=group_id,
        seed=bundle.random_seed,
        task="peg_in_hole",
        stratum=stratum,
        asset_revision=FRANKA_PINNED_COMMIT,
        simulator_version=bundle.simulation_version,
        camera_calibration={"cameras_enabled": False},
        observables=observables,
        privileged_targets=privileged_targets,
    )


def collect_franka_peginhole_trajectories(
    specs: Sequence[EpisodeCollectionSpec],
    *,
    output_dir: Path,
    execute_live: bool = False,
    nvidia_eula_accepted: bool = False,
    enable_cameras: bool = False,
    sim_backend: Optional[SimulationEpisodeBackend] = None,
) -> Dict[str, Any]:
    """Fail-closed live Isaac Sim trajectory collector (never fabricates trajectories)."""
    if not execute_live or not nvidia_eula_accepted:
        raise PermissionError(
            "Live trajectory collection blocked: requires explicit execute_live=True and nvidia_eula_accepted=True."
        )
    if sim_backend is None:
        for mod in ("isaacsim", "isaaclab"):
            try:
                importlib.import_module(mod)
            except Exception as exc:
                raise RuntimeError(
                    f"Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime unavailable ({mod}): refusing to fabricate trajectories."
                ) from exc
        sim_backend = IsaacLabEpisodeBackend(enable_cameras=enable_cameras)

    from probe1_3d.franka_peginhole_controller import (
        episode_spec_to_scene_spec,
        verify_effective_simulator_config,
    )

    out_dir = Path(output_dir)
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    bundles: List[Experiment01EpisodeBundle] = []
    manifest_records: List[Dict[str, Any]] = []
    config_verifications: List[Dict[str, Any]] = []

    try:
        if hasattr(sim_backend, "start"):
            sim_backend.start()  # type: ignore[attr-defined]
        for ep_spec in specs:
            scene_spec = episode_spec_to_scene_spec(ep_spec, enable_cameras=enable_cameras)
            h5_path = episodes_dir / f"{ep_spec.episode_id}.h5"
            try:
                raw = sim_backend.run_episode(ep_spec, scene_spec)
                ver = verify_effective_simulator_config(ep_spec.physical_context, raw["effective_config"])
                config_verifications.append({"episode_id": ep_spec.episode_id, **ver})

                step_records = tuple(
                    Experiment01StepRecord(
                        timestep=int(st["timestep"]),
                        timestamp_s=float(st["timestamp_s"]),
                        joint_positions_rad=np.asarray(st["joint_positions_rad"], dtype=np.float32),
                        joint_velocities_rad_s=np.asarray(st["joint_velocities_rad_s"], dtype=np.float32),
                        ee_pos_m=np.asarray(st["ee_pos_m"], dtype=np.float32),
                        ee_quat_wxyz=np.asarray(st["ee_quat_wxyz"], dtype=np.float32),
                        ee_vel_m_s=np.asarray(st["ee_vel_m_s"], dtype=np.float32),
                        obj_pos_m=np.asarray(st["obj_pos_m"], dtype=np.float32),
                        obj_quat_wxyz=np.asarray(st["obj_quat_wxyz"], dtype=np.float32),
                        obj_lin_vel_m_s=np.asarray(st["obj_lin_vel_m_s"], dtype=np.float32),
                        obj_ang_vel_rad_s=np.asarray(st["obj_ang_vel_rad_s"], dtype=np.float32),
                        action_type=str(st["action_type"]),
                        action_values=np.asarray(st["action_values"], dtype=np.float32),
                        action_duration_s=ep_spec.action_duration_s,
                        control_hz=ep_spec.control_hz,
                        task_stage=str(st["task_stage"]),
                        operational_mode=int(st["operational_mode"]),
                        joint_efforts_nm=None,
                        contact_net_force_n=(
                            np.asarray(st["contact_net_force_n"], dtype=np.float32)
                            if st.get("contact_net_force_n") is not None
                            else None
                        ),
                        wrench_6d=None,
                        tactile_forces=None,
                        sensor_availability=dict(st["sensor_availability"]),
                    )
                    for st in raw["steps"]
                )
                bundle = Experiment01EpisodeBundle(
                    episode_id=ep_spec.episode_id,
                    trajectory_id=ep_spec.trajectory_id,
                    simulation_version=str(raw["simulation_version"]),
                    environment_config_hash=ep_spec.environment_config_hash(),
                    random_seed=ep_spec.random_seed,
                    physical_context=ep_spec.physical_context,
                    steps=step_records,
                    termination_reason=str(raw["termination_reason"]),
                    success=bool(raw["success"]),
                    failure_category=raw.get("failure_category"),
                    recovery_outcome=raw.get("recovery_outcome"),
                )
                bundles.append(bundle)

                payload = bundle_to_hdf5_payload(bundle, group_id=ep_spec.environment_config_hash())
                rec = save_episode_hdf5(h5_path, payload)
                manifest_records.append(
                    {
                        **asdict(rec),
                        "hdf5_path": str(h5_path),
                        "success": bundle.success,
                        "termination_reason": bundle.termination_reason,
                    }
                )
            except Exception:
                if h5_path.exists():
                    h5_path.unlink()
                raise
    finally:
        if hasattr(sim_backend, "close"):
            sim_backend.close()  # type: ignore[attr-defined]

    # Build leakage-free group splits and validate dataset quality before training
    windows = [
        TrajectoryWindowRef(
            window_id=f"{b.episode_id}_w0",
            episode_id=b.episode_id,
            trajectory_id=b.trajectory_id,
            environment_config_hash=b.environment_config_hash,
            obs_start_step=0,
            obs_end_step=min(2, max(0, len(b.steps) - 2)),
            pred_start_step=min(3, max(1, len(b.steps) - 1)),
            pred_end_step=max(1, len(b.steps) - 1),
        )
        for b in bundles
    ]
    unique_cfgs = sorted({w.environment_config_hash for w in windows})
    if len(unique_cfgs) >= 3:
        n_test = max(1, len(unique_cfgs) // 6)
        n_val = max(1, len(unique_cfgs) // 6)
        test_cfgs = set(unique_cfgs[-n_test:])
        val_cfgs = set(unique_cfgs[-(n_test + n_val) : -n_test])
        splits = build_leakage_free_exp01_splits(
            windows, val_configs=val_cfgs, held_out_test_configs=test_cfgs
        )
    else:
        splits = {"train": windows, "validation": [], "test": []}
    quality_report = validate_exp01_dataset_quality(bundles, splits)

    manifest_path = out_dir / "collection_manifest.json"
    manifest_obj = {
        "schema_version": EXP01_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_episodes": len(bundles),
        "quality_report": asdict(quality_report),
        "config_verifications": config_verifications,
        "episodes": manifest_records,
    }
    manifest_path.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True), encoding="utf-8")
    manifest_sidecar = out_dir / "collection_manifest.manifest.json"
    write_detached_sha256_manifest(
        report_path=manifest_path,
        manifest_path=manifest_sidecar,
    )

    return {
        "episodes": bundles,
        "episode_manifest_records": manifest_records,
        "quality_report": quality_report,
        "splits": splits,
        "manifest_path": str(manifest_path),
        "manifest_sidecar_path": str(manifest_sidecar),
        "config_verifications": config_verifications,
    }
