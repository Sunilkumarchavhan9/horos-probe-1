"""Phase 0.4.2B Simulation Trajectory Collection Matrix & Dataset Quality Validator.

Generates controlled physical-variation matrices for Franka peg-in-hole and
validates dataset quality and leakage-free splits. Fails closed when Isaac Sim
5.1.0 / Isaac Lab v2.3.2 is unavailable; never fabricates physical trajectories.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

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


DEFAULT_EPISODE_STEPS = 50
MAX_EPISODE_STEPS = 1000


def validate_episode_steps(episode_steps: int) -> int:
    """Validate that episode_steps is positive and within the safe maximum."""
    if isinstance(episode_steps, bool) or not isinstance(episode_steps, int):
        raise ValueError(f"episode_steps must be an int, got {episode_steps!r}.")
    if episode_steps <= 0 or episode_steps > MAX_EPISODE_STEPS:
        raise ValueError(
            f"episode_steps must be in [1, {MAX_EPISODE_STEPS}], got {episode_steps}."
        )
    return int(episode_steps)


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
    num_steps: int = DEFAULT_EPISODE_STEPS
    expected_regime: str = "nominal"  # nominal | misaligned_contact_failure | high_friction_jam

    def __post_init__(self) -> None:
        validate_episode_steps(self.num_steps)

    def environment_config_hash(self) -> str:
        return self.physical_context.config_hash()


def build_physical_variation_matrix(
    *,
    mode: str = "pilot",
    base_seed: int = 3402026,
    seeds_per_config: Optional[int] = None,
    episode_steps: int = DEFAULT_EPISODE_STEPS,
) -> List[EpisodeCollectionSpec]:
    """Build controlled variation matrix over mass, friction, alignment, geometry, and actions.

    - `pilot`: 12 physical configs x 1 seed (default) = 12 episodes.
    - `full`: 60 physical configs x 3..5 seeds (default 3) = 180..300 episodes,
      with action_scale_m_rad decorrelated from expected_regime.
    """
    validated_steps = validate_episode_steps(episode_steps)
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
                            num_steps=validated_steps,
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


def classify_episode_outcome(bundle: Experiment01EpisodeBundle) -> str:
    """Classify episode into SUCCESS, FAILED, INTERRUPTED, or INVALID; never promote interrupted to SUCCESS."""
    if not bundle.steps:
        return "INVALID"
    term = (bundle.termination_reason or "").lower()
    if any(tok in term for tok in ("interrupt", "timeout", "abort", "crash", "sig")):
        return "INTERRUPTED"
    for st in bundle.steps:
        for arr in (
            st.joint_positions_rad,
            st.joint_velocities_rad_s,
            st.ee_pos_m,
            st.ee_quat_wxyz,
            st.obj_pos_m,
            st.obj_quat_wxyz,
            st.action_values,
        ):
            if not np.all(np.isfinite(arr)):
                return "INVALID"
        if st.contact_net_force_n is not None and not np.all(np.isfinite(st.contact_net_force_n)):
            return "INVALID"
    return "SUCCESS" if bundle.success else "FAILED"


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
            for arr_name, arr in (
                ("joint_positions_rad", st.joint_positions_rad),
                ("joint_velocities_rad_s", st.joint_velocities_rad_s),
                ("ee_pos_m", st.ee_pos_m),
                ("ee_quat_wxyz", st.ee_quat_wxyz),
                ("obj_pos_m", st.obj_pos_m),
                ("obj_quat_wxyz", st.obj_quat_wxyz),
                ("action_values", st.action_values),
            ):
                if not np.all(np.isfinite(arr)):
                    checks["finite_values_only"] = False
                    errors.append(f"Episode {ep.episode_id!r} step {st.timestep} has non-finite {arr_name}.")
            if st.contact_net_force_n is not None and not np.all(np.isfinite(st.contact_net_force_n)):
                checks["finite_values_only"] = False
                errors.append(f"Episode {ep.episode_id!r} step {st.timestep} has non-finite contact_net_force_n.")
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


def _iter_prim_and_descendants(root_prim: Any) -> List[Any]:
    """Return root_prim followed by any USD descendants, safely handling test stubs."""
    out: List[Any] = [root_prim]
    get_children = getattr(root_prim, "GetChildren", None)
    if not callable(get_children):
        return out
    stack = list(get_children() or [])
    while stack:
        node = stack.pop(0)
        out.append(node)
        node_children = getattr(node, "GetChildren", None)
        if callable(node_children):
            stack.extend(list(node_children() or []))
    return out


def extract_live_physx_effective_config(
    *,
    peg: Any,
    hole_center_xy: Tuple[float, float],
    stage: Any,
    peg_prim_path: str = "/World/envs/env_0/Peg",
    hole_prim_prefix: str = "/World/envs/env_0/HoleFixture",
    joint_prim_path: str = "/World/envs/env_0/PegHandFixedJoint",
) -> Dict[str, Any]:
    """Query live PhysX / USD properties from the simulator; fail closed if unavailable.

    Distinguishes simulator ground-truth measurements from robot-observable state
    and records explicit availability metadata without ever fabricating defaults.
    """
    availability: Dict[str, Dict[str, Any]] = {}

    if getattr(peg, "is_initialized", True) is False:
        raise RuntimeError("Peg RigidObject is not initialized before extract_live_physx_effective_config().")

    # 1. Live mass from PhysX view
    physx_view = getattr(peg, "root_physx_view", None)
    if physx_view is None or not hasattr(physx_view, "get_masses"):
        raise RuntimeError("Live PhysX view (peg.root_physx_view.get_masses) is unavailable.")
    masses = physx_view.get_masses()
    if masses is None:
        raise RuntimeError("Live PhysX view peg.root_physx_view.get_masses() returned None.")
    masses_np = masses.detach().cpu().numpy() if hasattr(masses, "detach") else np.asarray(masses)
    if masses_np.size == 0 or not np.isfinite(float(masses_np.flat[0])) or float(masses_np.flat[0]) <= 0.0:
        raise RuntimeError("Live PhysX peg mass is missing, non-positive, or non-finite.")
    eff_mass = float(masses_np.flat[0])
    availability["object_mass_kg"] = {
        "available": True,
        "source": "physx_root_view.get_masses",
        "prim_path": peg_prim_path,
        "reason": None,
    }

    # 2. Live peg world position (validated finite; kept distinct from target alignment)
    peg_data = getattr(peg, "data", None)
    root_pos_w = getattr(peg_data, "root_pos_w", None)
    if root_pos_w is None:
        raise RuntimeError("Live peg.data.root_pos_w is unavailable.")
    pos_np = root_pos_w[0].detach().cpu().numpy() if hasattr(root_pos_w, "detach") else np.asarray(root_pos_w[0])
    if pos_np.size < 2 or not np.all(np.isfinite(pos_np[:2])):
        raise RuntimeError("Live peg.data.root_pos_w is missing or non-finite.")

    # 3. Live USD PhysicsMaterial & collision geometry
    if stage is None:
        raise RuntimeError("Live USD stage is unavailable for material/geometry verification.")
    try:
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pxr.UsdPhysics / UsdGeom / UsdShade unavailable for live parameter inspection.") from exc

    # Target hole-alignment offset: prefer live UsdPhysics.FixedJoint.localPos0 (peg-to-hand mount),
    # which directly encodes the configured target alignment independent of Franka's home pose.
    eff_align: Optional[Tuple[float, float]] = None
    align_source = "physx_rigid_object.data.root_pos_w_minus_hole_center"
    align_prim_path = peg_prim_path
    joint_prim = stage.GetPrimAtPath(joint_prim_path)
    if joint_prim and joint_prim.IsValid() and hasattr(UsdPhysics, "FixedJoint"):
        fj = UsdPhysics.FixedJoint(joint_prim)
        lp0_attr = fj.GetLocalPos0Attr() if hasattr(fj, "GetLocalPos0Attr") else None
        lp0 = lp0_attr.Get() if lp0_attr is not None else None
        if lp0 is not None and len(lp0) >= 2 and np.isfinite(float(lp0[0])) and np.isfinite(float(lp0[1])):
            eff_align = (float(lp0[0]), float(lp0[1]))
            align_source = "usd_physics.FixedJoint.localPos0"
            align_prim_path = joint_prim_path

    if eff_align is None:
        eff_align = (float(pos_np[0]) - float(hole_center_xy[0]), float(pos_np[1]) - float(hole_center_xy[1]))
    availability["initial_alignment_offset_m"] = {
        "available": True,
        "source": align_source,
        "prim_path": align_prim_path,
        "reason": None,
    }

    peg_prim = stage.GetPrimAtPath(peg_prim_path)
    if not peg_prim or not peg_prim.IsValid():
        raise RuntimeError(f"Live USD peg prim not found at {peg_prim_path!r}.")

    peg_candidates = _iter_prim_and_descendants(peg_prim)

    eff_radius = None
    eff_length = None
    cyl_prim_path = peg_prim_path
    for cand in peg_candidates:
        cyl = UsdGeom.Cylinder(cand)
        r_attr = cyl.GetRadiusAttr() if hasattr(cyl, "GetRadiusAttr") else None
        h_attr = cyl.GetHeightAttr() if hasattr(cyl, "GetHeightAttr") else None
        r_val = r_attr.Get() if r_attr is not None else None
        h_val = h_attr.Get() if h_attr is not None else None
        if r_val is not None and h_val is not None and np.isfinite(float(r_val)) and np.isfinite(float(h_val)):
            eff_radius = float(r_val)
            eff_length = float(h_val)
            cyl_prim_path = str(cand.GetPath()) if hasattr(cand, "GetPath") else peg_prim_path
            break
    if eff_radius is None or eff_length is None:
        raise RuntimeError(
            f"Live USD peg Cylinder radius/height attributes are missing on {peg_prim_path!r} and its descendants."
        )
    availability["peg_radius_m"] = {
        "available": True,
        "source": "usd_geom.Cylinder.radius",
        "prim_path": cyl_prim_path,
        "reason": None,
    }
    availability["peg_length_m"] = {
        "available": True,
        "source": "usd_geom.Cylinder.height",
        "prim_path": cyl_prim_path,
        "reason": None,
    }

    # Resolve bound physics material via UsdShade.MaterialBindingAPI (Isaac Lab RigidBodyMaterialCfg)
    bound_mat = None
    mat_binding_prim_path = peg_prim_path
    for cand in peg_candidates:
        binding_api = UsdShade.MaterialBindingAPI(cand)
        mat = binding_api.GetDirectBinding("physics").GetMaterial()
        if not mat or not mat.GetPrim().IsValid():
            mat = binding_api.GetDirectBinding().GetMaterial()
        if (not mat or not mat.GetPrim().IsValid()) and hasattr(binding_api, "ComputeBoundMaterial"):
            try:
                computed = binding_api.ComputeBoundMaterial("physics")
                mat = computed[0] if isinstance(computed, tuple) else computed
            except Exception:
                mat = None
        if mat and mat.GetPrim().IsValid():
            bound_mat = mat
            mat_binding_prim_path = str(cand.GetPath()) if hasattr(cand, "GetPath") else peg_prim_path
            break
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        raise RuntimeError(
            f"Live UsdShade.MaterialBindingAPI physics material not bound on {peg_prim_path!r} or its descendants."
        )

    mat_api = UsdPhysics.MaterialAPI(bound_mat.GetPrim())
    static_attr = mat_api.GetStaticFrictionAttr() if mat_api else None
    dynamic_attr = mat_api.GetDynamicFrictionAttr() if mat_api else None
    static_mu = static_attr.Get() if static_attr is not None else None
    dynamic_mu = dynamic_attr.Get() if dynamic_attr is not None else None
    if (
        static_mu is None
        or dynamic_mu is None
        or not np.isfinite(float(static_mu))
        or not np.isfinite(float(dynamic_mu))
    ):
        raise RuntimeError(
            f"Live UsdPhysics.MaterialAPI static/dynamic friction unavailable on bound material prim at {mat_binding_prim_path!r}."
        )
    availability["static_friction"] = {
        "available": True,
        "source": "usd_physics.MaterialAPI.staticFriction",
        "prim_path": mat_binding_prim_path,
        "reason": None,
    }
    availability["dynamic_friction"] = {
        "available": True,
        "source": "usd_physics.MaterialAPI.dynamicFriction",
        "prim_path": mat_binding_prim_path,
        "reason": None,
    }

    # Inspect hole aperture from pos_x / neg_x wall prims using world transforms & xformOp:scale
    wall_px = stage.GetPrimAtPath(f"{hole_prim_prefix}/wall_pos_x")
    wall_nx = stage.GetPrimAtPath(f"{hole_prim_prefix}/wall_neg_x")
    if not wall_px or not wall_px.IsValid() or not wall_nx or not wall_nx.IsValid():
        raise RuntimeError("Live USD hole wall prims unavailable for aperture verification.")

    def _wall_world_x_and_width(prim: Any) -> Tuple[float, float]:
        cube_prim = None
        base_size = None
        for cand in _iter_prim_and_descendants(prim):
            cube = UsdGeom.Cube(cand)
            sz_attr = cube.GetSizeAttr() if hasattr(cube, "GetSizeAttr") else None
            sz_val = sz_attr.Get() if sz_attr is not None else None
            if sz_val is not None and np.isfinite(float(sz_val)) and float(sz_val) > 0.0:
                cube_prim = cand
                base_size = float(sz_val)
                break
        if cube_prim is None or base_size is None:
            raise RuntimeError("Live USD wall Cube size attribute is missing or non-positive.")
        xf = UsdGeom.Xformable(cube_prim)
        if hasattr(xf, "ComputeLocalToWorldTransform"):
            mat = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        else:
            mat = xf.GetLocalTransformation()
        tx = float(mat.ExtractTranslation()[0])
        scale_attr = cube_prim.GetAttribute("xformOp:scale") if hasattr(cube_prim, "GetAttribute") else None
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
    availability["hole_radius_m"] = {
        "available": True,
        "source": "usd_geom.Cube_wall_aperture",
        "prim_path": hole_prim_prefix,
        "reason": None,
    }

    return {
        "object_mass_kg": eff_mass,
        "static_friction": float(static_mu),
        "dynamic_friction": float(dynamic_mu),
        "peg_radius_m": float(eff_radius),
        "peg_length_m": float(eff_length),
        "hole_radius_m": float(eff_hole_radius),
        "initial_alignment_offset_m": eff_align,
        "measurement_source": "live_physx_and_usd_ground_truth",
        "robot_observable": False,
        "availability": availability,
    }


DEFAULT_OP_WATCHDOG_SECONDS = 30.0


def _run_tracked_op(
    progress_cb: Optional[Callable[[str, Optional[str], Optional[Dict[str, Any]]], None]],
    stage_prefix: str,
    episode_id: Optional[str],
    fn: Callable[[], Any],
    *,
    watchdog_seconds: Optional[float] = DEFAULT_OP_WATCHDOG_SECONDS,
) -> Any:
    """Execute fn with start/complete/failed stage markers, traceback flushing, and optional watchdog."""
    import threading

    if progress_cb is not None:
        progress_cb(
            f"{stage_prefix}_start",
            episode_id,
            {
                "perf_counter_start": round(time.perf_counter(), 6),
                "last_operation_entered": stage_prefix,
            },
        )
    t0 = time.perf_counter()
    timer: Optional[threading.Timer] = None
    if watchdog_seconds is not None and float(watchdog_seconds) > 0.0:
        def _on_watchdog() -> None:
            elapsed_w = round(time.perf_counter() - t0, 3)
            print(
                f"[HOROS][OP_WATCHDOG] stage={stage_prefix} episode_id={episode_id} "
                f"elapsed_s={elapsed_w} status=STILL_RUNNING",
                file=sys.stderr,
                flush=True,
            )
            if progress_cb is not None:
                try:
                    progress_cb(
                        f"{stage_prefix}_watchdog_timeout",
                        episode_id,
                        {
                            "duration_ms": round(elapsed_w * 1000.0, 3),
                            "success": False,
                            "last_operation_entered": stage_prefix,
                            "failed_at_stage": f"{stage_prefix}_watchdog_timeout",
                            "error": f"Operation {stage_prefix!r} still running after {float(watchdog_seconds):.1f}s",
                        },
                    )
                except Exception:
                    pass

        timer = threading.Timer(float(watchdog_seconds), _on_watchdog)
        timer.daemon = True
        timer.start()

    try:
        out = fn()
    except Exception as op_exc:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        tb_text = traceback.format_exc()
        exc_type = type(op_exc).__name__
        exc_msg = str(op_exc)
        print(
            f"[HOROS][OP_FAIL] stage={stage_prefix}_failed episode_id={episode_id} "
            f"duration_ms={dur_ms} error={exc_type}: {exc_msg}\n{tb_text}",
            file=sys.stderr,
            flush=True,
        )
        if progress_cb is not None:
            progress_cb(
                f"{stage_prefix}_failed",
                episode_id,
                {
                    "duration_ms": dur_ms,
                    "success": False,
                    "last_operation_entered": stage_prefix,
                    "failed_at_stage": f"{stage_prefix}_failed",
                    "exception_type": exc_type,
                    "error": f"{exc_type}: {exc_msg}",
                    "traceback": tb_text,
                },
            )
        raise
    finally:
        if timer is not None:
            timer.cancel()

    dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if progress_cb is not None:
        progress_cb(
            f"{stage_prefix}_complete",
            episode_id,
            {"duration_ms": dur_ms, "success": True, "last_operation_entered": stage_prefix},
        )
    return out


class IsaacLabEpisodeBackend:  # pragma: no cover - requires live Isaac Sim 5.1.0 / Isaac Lab v2.3.2
    """Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 trajectory execution backend.

    Initializes AppLauncher at most once per backend/process lifecycle and
    reuses the SimulationApp across episodes.
    """

    def __init__(
        self,
        *,
        enable_cameras: bool = False,
        progress_cb: Optional[Callable[[str, Optional[str], Optional[Dict[str, Any]]], None]] = None,
    ) -> None:
        self.enable_cameras = enable_cameras
        self._progress_cb = progress_cb
        self._app_launcher: Any = None
        self._simulation_app: Any = None
        self._sim: Any = None
        self._scene: Any = None
        self._last_scene_hash: Optional[str] = None
        self.app_init_count: int = 0
        self.app_close_count: int = 0
        self.stage_clear_count: int = 0
        self.last_shutdown_status: Optional[Dict[str, Any]] = None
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
            if self._progress_cb is not None:
                self._progress_cb("simulation_context_init", None, None)
            self._sim = SimulationContext(SimulationCfg(dt=scene_spec.physics_dt, device="cuda:0"))
            if self._progress_cb is not None:
                self._progress_cb("interactive_scene_init", None, None)
            stage = omni_usd.get_context().get_stage()
            if stage is not None and hasattr(stage, "GetPrimAtPath"):
                from probe1_3d.isaac_live_scene import ensure_hole_fixture_parent_prim

                ensure_hole_fixture_parent_prim(scene_spec, stage=stage, env_index=0)
            self._scene = InteractiveScene(build_scene_cfg_fn(scene_spec, num_envs=1))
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
        if not self.enable_cameras:
            import os

            os.environ["ENABLE_CAMERAS"] = "0"
            os.environ["XR"] = "0"
            os.environ["LIVESTREAM"] = "0"
        if self._progress_cb is not None:
            self._progress_cb("app_launcher_import", None, None)
        try:
            from isaaclab.app import AppLauncher  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                f"Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime unavailable (isaaclab.app): refusing to fabricate trajectories."
            ) from exc

        if self._progress_cb is not None:
            self._progress_cb("app_launcher_start", None, None)
        if not self.enable_cameras:
            try:
                self._app_launcher = AppLauncher(
                    headless=True,
                    enable_cameras=False,
                    experience="isaaclab.python.headless.kit",
                )
            except TypeError:
                self._app_launcher = AppLauncher(headless=True, enable_cameras=False)
        else:
            self._app_launcher = AppLauncher(headless=True, enable_cameras=self.enable_cameras)
        self._simulation_app = self._app_launcher.app
        self.app_init_count += 1
        if self._progress_cb is not None:
            self._progress_cb("kit_ready", None, None)

        import isaacsim  # noqa: F401  # type: ignore
        import isaaclab  # noqa: F401  # type: ignore

        if self._progress_cb is not None:
            self._progress_cb("simulator_imports_complete", None, None)

    def close(
        self,
        *,
        timeout_seconds: float = 15.0,
        force_exit_on_timeout: bool = False,
        exit_code: int = 1,
        exit_fn: Any = os._exit,
    ) -> Dict[str, Any]:
        if self._simulation_app is None:
            status = {
                "shutdown_duration_seconds": 0.0,
                "shutdown_timed_out": False,
                "shutdown_forced_exit": False,
                "shutdown_error": None,
            }
            self.last_shutdown_status = status
            return status

        import threading

        t0 = time.monotonic()
        close_errors: List[str] = []
        sim_obj = self._sim
        sim_app = self._simulation_app

        def _do_close() -> None:
            try:
                if sim_obj is not None and hasattr(sim_obj, "stop"):
                    sim_obj.stop()
            except Exception as stop_exc:
                close_errors.append(f"sim.stop(): {type(stop_exc).__name__}: {stop_exc}")
            try:
                sim_app.close()
            except (Exception, SystemExit) as close_exc:
                close_errors.append(f"simulation_app.close(): {type(close_exc).__name__}: {close_exc}")

        closer = threading.Thread(target=_do_close, name="isaac-sim-close", daemon=True)
        closer.start()
        closer.join(timeout=max(0.01, float(timeout_seconds)))
        elapsed = round(time.monotonic() - t0, 3)

        timed_out = closer.is_alive()
        if timed_out:
            close_errors.append(f"bounded shutdown (sim.stop/simulation_app.close) timed out after {float(timeout_seconds):.1f}s")
        err_str = "; ".join(close_errors) if close_errors else None
        status = {
            "shutdown_duration_seconds": elapsed,
            "shutdown_timed_out": timed_out,
            "shutdown_forced_exit": False,
            "shutdown_error": err_str,
        }
        self._simulation_app = None
        self._app_launcher = None
        self._sim = None
        self._scene = None
        self.app_close_count += 1
        self.last_shutdown_status = status

        if timed_out:
            print(f"[HOROS][SHUTDOWN_TIMEOUT] {err_str}", file=sys.stderr, flush=True)
            if self._progress_cb is not None:
                self._progress_cb("simulation_shutdown_timeout", None, dict(status))
            sys.stdout.flush()
            sys.stderr.flush()
            if force_exit_on_timeout:
                status["shutdown_forced_exit"] = True
                self.last_shutdown_status = status
                exit_fn(int(exit_code))
        elif err_str:
            print(f"[HOROS][SHUTDOWN_WARN] {err_str}", file=sys.stderr, flush=True)

        return status

    def run_episode(self, ep_spec: EpisodeCollectionSpec, scene_spec: Any) -> Dict[str, Any]:
        self.start()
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
            compute_peg_geometry_metrics,
            compute_peg_tip_pos_w,
            compute_peg_tip_velocity_w,
            validate_contact_and_wrench_outputs,
            validate_rgbd_sensor_output,
            verify_peg_hand_attachment,
        )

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
        franka = scene["robot"]
        peg = scene["peg"]
        if self._progress_cb is not None:
            self._progress_cb("simulation_reset", ep_spec.episode_id, None)
        sim.reset()
        def _run_op(
            stage_prefix: str,
            fn: Callable[[], Any],
            *,
            watchdog_seconds: Optional[float] = DEFAULT_OP_WATCHDOG_SECONDS,
        ) -> Any:
            return _run_tracked_op(
                self._progress_cb,
                stage_prefix,
                ep_spec.episode_id,
                fn,
                watchdog_seconds=watchdog_seconds,
            )

        if self._progress_cb is not None:
            self._progress_cb("franka_articulation_init", ep_spec.episode_id, None)
        if getattr(franka, "is_initialized", True) is False:
            raise RuntimeError("Franka articulation failed to initialize after sim.reset().")

        ee_body_idx = _run_op(
            "franka_body_lookup",
            lambda: resolve_body_index(franka, scene_spec.peg_attachment.hand_body_name),
        )

        def _validate_body_idx() -> int:
            bnames = getattr(franka, "body_names", None)
            if ee_body_idx < 0 or (bnames is not None and ee_body_idx >= len(bnames)):
                raise ValueError(f"Invalid resolved ee_body_idx={ee_body_idx}")
            return int(ee_body_idx)

        _run_op("franka_body_index_validation", _validate_body_idx)

        def _write_joint_state() -> None:
            q_start = FRANKA_HOME_Q_RAD + np.asarray(ep_spec.robot_start_q_offset_rad, dtype=np.float32)
            joint_pos_t = franka.data.joint_pos.clone()
            joint_pos_t[0, :7] = torch.tensor(q_start, device=joint_pos_t.device, dtype=joint_pos_t.dtype)
            franka.write_joint_state_to_sim(joint_pos_t, torch.zeros_like(franka.data.joint_vel))
            scene.write_data_to_sim()

        _run_op("joint_state_write", _write_joint_state)

        def _initial_step() -> None:
            sim.step(render=False)
            scene.update(dt=scene_spec.physics_dt)

        _run_op("initial_physics_step", _initial_step)

        def _write_peg_pose() -> None:
            ee_state_init = franka.data.body_state_w[0, ee_body_idx].detach().cpu().numpy().astype(np.float32)
            exp_peg_pos, exp_peg_quat = compute_expected_peg_pose_from_hand(
                ee_state_init[0:3], ee_state_init[3:7], scene_spec.peg_attachment
            )
            peg_pose_t = peg.data.root_state_w[:, :7].clone()
            peg_pose_t[0, 0:3] = torch.tensor(exp_peg_pos, device=peg_pose_t.device, dtype=peg_pose_t.dtype)
            peg_pose_t[0, 3:7] = torch.tensor(exp_peg_quat, device=peg_pose_t.device, dtype=peg_pose_t.dtype)
            peg.write_root_pose_to_sim(peg_pose_t)
            peg.write_root_velocity_to_sim(torch.zeros_like(peg.data.root_state_w[:, 7:13]))

        _run_op("peg_pose_write", _write_peg_pose)

        stage = omni.usd.get_context().get_stage()
        effective_cfg = _run_op(
            "physx_config_extract",
            lambda: extract_live_physx_effective_config(
                peg=peg,
                hole_center_xy=NOMINAL_HOLE_CENTER_XY,
                stage=stage,
            ),
        )

        controller = FrankaPegInHoleController(
            peg_radius_m=scene_spec.peg.radius_m,
            hole_radius_m=scene_spec.hole.hole_radius_m,
            tip_offset_local_m=(
                float(scene_spec.peg_attachment.offset_pos_m[0]),
                float(scene_spec.peg_attachment.offset_pos_m[1]),
                float(scene_spec.peg_attachment.offset_pos_m[2]) + 0.5 * float(scene_spec.peg.length_m),
            ),
        )
        _run_op("controller_reset", lambda: controller.reset(ep_spec.random_seed))
        hole_xyz = (NOMINAL_HOLE_CENTER_XY[0], NOMINAL_HOLE_CENTER_XY[1], scene_spec.hole.hole_depth_m)

        steps_raw: List[Dict[str, Any]] = []
        obj_hist: List[np.ndarray] = []
        peg_tip_hist: List[np.ndarray] = []
        geom_hist: List[Dict[str, Any]] = []
        ctrl_telemetry_hist: List[Dict[str, Any]] = []
        cf_hist: List[Optional[np.ndarray]] = []
        step_dt = 1.0 / float(ep_spec.control_hz)

        if self._progress_cb is not None:
            self._progress_cb("episode_init_complete", ep_spec.episode_id, {"success": True})
            self._progress_cb("episode_start", ep_spec.episode_id, {"num_steps": ep_spec.num_steps})

        for step_idx in range(ep_spec.num_steps):
            is_final_step = step_idx == ep_spec.num_steps - 1
            if self._progress_cb is not None and (
                step_idx == 0 or step_idx % 10 == 0 or is_final_step
            ):
                self._progress_cb(
                    "physics_stepping",
                    ep_spec.episode_id,
                    {"step": step_idx, "total_steps": ep_spec.num_steps},
                )

            def _read_step_state() -> Tuple[np.ndarray, ...]:
                q_c = franka.data.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
                dq_c = franka.data.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
                ee_st = franka.data.body_state_w[0, ee_body_idx].detach().cpu().numpy().astype(np.float32)
                o_pos = peg.data.root_pos_w[0].detach().cpu().numpy().astype(np.float32)
                o_quat = peg.data.root_quat_w[0].detach().cpu().numpy().astype(np.float32)
                o_lv = peg.data.root_lin_vel_w[0].detach().cpu().numpy().astype(np.float32)
                o_av = peg.data.root_ang_vel_w[0].detach().cpu().numpy().astype(np.float32)
                return q_c, dq_c, ee_st[0:3], ee_st[3:7], ee_st[7:10], o_pos, o_quat, o_lv, o_av

            q_curr, dq_curr, ee_pos, ee_quat, ee_vel, obj_pos, obj_quat, obj_lin_vel, obj_ang_vel = (
                _run_op("final_step_state_read", _read_step_state) if is_final_step else _read_step_state()
            )

            att_status = verify_peg_hand_attachment(
                ee_pos, ee_quat, obj_pos, obj_quat, scene_spec.peg_attachment
            )
            if not att_status["attached"]:
                raise RuntimeError(
                    f"Peg-to-hand attachment drifted beyond tolerance at step {step_idx}: {att_status}"
                )

            def _read_contact_sensor() -> Optional[np.ndarray]:
                cw = validate_contact_and_wrench_outputs(contact_sensor_obj=scene["peg_contact_sensor"])
                fw = cw.get("filtered_wall_contact") or {}
                if fw.get("passed") and fw.get("net_wall_force_n") is not None:
                    return np.asarray(fw["net_wall_force_n"], dtype=np.float32)
                return None

            contact_force = (
                _run_op("final_step_contact_sensor_read", _read_contact_sensor)
                if is_final_step
                else _read_contact_sensor()
            )

            peg_tip_step = compute_peg_tip_pos_w(obj_pos, obj_quat, peg_length_m=scene_spec.peg.length_m)
            peg_tip_vel_step = compute_peg_tip_velocity_w(
                obj_lin_vel, obj_ang_vel, obj_quat, peg_length_m=scene_spec.peg.length_m
            )

            def _update_controller() -> Any:
                s_res = controller.compute_safe_action(
                    step_idx=step_idx,
                    num_steps=ep_spec.num_steps,
                    q_curr=q_curr,
                    peg_tip_pos_m=peg_tip_step,
                    peg_tip_velocity_m_s=peg_tip_vel_step,
                    hole_center_xyz=hole_xyz,
                    contact_force_n=contact_force,
                    action_scale=ep_spec.action_scale_m_rad,
                    dt_s=step_dt,
                    contact_sensor_valid=(contact_force is not None),
                    peg_radius_m=scene_spec.peg.radius_m,
                    hole_radius_m=scene_spec.hole.hole_radius_m,
                )
                if s_res.rejected:
                    raise RuntimeError(f"Controller rejected step {step_idx}: {s_res.rejection_reason}")
                cmd_t = franka.data.joint_pos.clone()
                cmd_t[0, :7] = torch.tensor(s_res.q_target, device=cmd_t.device, dtype=cmd_t.dtype)
                franka.set_joint_position_target(cmd_t)
                return s_res

            step_res = _run_op("final_step_controller_update", _update_controller) if is_final_step else _update_controller()
            q_target = step_res.q_target

            def _do_sim_step() -> None:
                for _ in range(scene_spec.decimation):
                    scene.write_data_to_sim()
                    sim.step(render=self.enable_cameras)
                    scene.update(dt=scene_spec.physics_dt)

            if is_final_step:
                _run_op("final_step_sim_step", _do_sim_step)
            else:
                _do_sim_step()

            def _append_step_obs() -> None:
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
                peg_tip = peg_tip_step
                peg_tip_hist.append(peg_tip)
                geom_hist.append(
                    compute_peg_geometry_metrics(
                        ee_pos_w=ee_pos,
                        peg_pos_w=obj_pos,
                        peg_quat_wxyz=obj_quat,
                        hole_mouth_xyz=hole_xyz,
                        hole_depth_m=scene_spec.hole.hole_depth_m,
                        peg_length_m=scene_spec.peg.length_m,
                        contact_force_n=contact_force,
                    )
                )
                ctrl_telemetry_hist.append(
                    {
                        "controller_state": step_res.controller_state,
                        "descent_gate_active": step_res.descent_gate_active,
                        "descent_gate_reason": step_res.descent_gate_reason,
                        "insertion_allowed": step_res.insertion_allowed,
                        "radial_alignment_error_m": step_res.radial_alignment_error_m,
                        "coarse_alignment_threshold_m": step_res.coarse_alignment_threshold_m,
                        "fine_alignment_threshold_m": step_res.fine_alignment_threshold_m,
                        "available_radial_clearance_m": step_res.available_radial_clearance_m,
                        "commanded_cartesian_delta_m": list(step_res.commanded_cartesian_delta_m),
                        "peg_tip_velocity_m_s": list(step_res.peg_tip_velocity_m_s) if step_res.peg_tip_velocity_m_s is not None else None,
                        "xy_position_error_m": list(step_res.xy_position_error_m) if step_res.xy_position_error_m is not None else None,
                        "xy_velocity_command_m_s": list(step_res.xy_velocity_command_m_s),
                        "xy_acceleration_command_m_s2": list(step_res.xy_acceleration_command_m_s2),
                        "xy_speed_limit_m_s": step_res.xy_speed_limit_m_s,
                        "xy_acceleration_limit_m_s2": step_res.xy_acceleration_limit_m_s2,
                        "q_ref_lag_max_rad": step_res.q_ref_lag_max_rad,
                        "xy_damping_active": step_res.xy_damping_active,
                        "q_target": [round(float(v), 6) for v in step_res.q_target],
                        "q_current": list(step_res.q_current) if step_res.q_current is not None else None,
                        "q_target_minus_q_current": (
                            list(step_res.q_target_minus_q_current)
                            if step_res.q_target_minus_q_current is not None
                            else None
                        ),
                        "filtered_peg_tip_velocity_xy_m_s": (
                            list(step_res.filtered_peg_tip_velocity_xy_m_s)
                            if step_res.filtered_peg_tip_velocity_xy_m_s is not None
                            else None
                        ),
                        "desired_xy_velocity_m_s": (
                            list(step_res.desired_xy_velocity_m_s)
                            if step_res.desired_xy_velocity_m_s is not None
                            else None
                        ),
                        "prev_commanded_xy_velocity_m_s": (
                            list(step_res.prev_commanded_xy_velocity_m_s)
                            if step_res.prev_commanded_xy_velocity_m_s is not None
                            else None
                        ),
                        "dz_hover_m": step_res.dz_hover_m,
                        "joint_acc_clipped": step_res.joint_acc_clipped,
                        "q_ref_before_decay": (
                            list(step_res.q_ref_before_decay)
                            if step_res.q_ref_before_decay is not None
                            else None
                        ),
                        "q_ref_after_decay": (
                            list(step_res.q_ref_after_decay)
                            if step_res.q_ref_after_decay is not None
                            else None
                        ),
                        "q_ref_decay_active": step_res.q_ref_decay_active,
                        "q_ref_decay_factor_applied": step_res.q_ref_decay_factor_applied,
                        "q_ref_decay_reason": step_res.q_ref_decay_reason,
                        "clip_reasons": list(step_res.clip_reasons),
                        "step_idx": int(step_idx),
                        "telemetry_source": "measured_live_controller_step",
                    }
                )
                cf_hist.append(contact_force)

            if is_final_step:
                _run_op("final_step_observation_append", _append_step_obs)
            else:
                _append_step_obs()

        success, term_reason, fail_cat, rec_outcome = _run_op(
            "evaluate_episode_outcome",
            lambda: evaluate_episode_outcome(
                obj_pos_history=obj_hist,
                hole_center_xyz=hole_xyz,
                hole_depth_m=scene_spec.hole.hole_depth_m,
                clearance_m=scene_spec.hole.hole_radius_m - scene_spec.peg.radius_m,
                contact_forces=cf_hist,
                peg_tip_pos_history=peg_tip_hist,
            ),
        )
        max_insertion_depth_m = max(
            (float(g["insertion_depth_m"]) for g in geom_hist),
            default=0.0,
        )
        final_geom = dict(geom_hist[-1]) if geom_hist else {}
        final_tel = dict(ctrl_telemetry_hist[-1]) if ctrl_telemetry_hist else {}
        geometry_summary = {
            **final_geom,
            "max_insertion_depth_m": round(max_insertion_depth_m, 6),
            "controller_states_visited": sorted({str(t["controller_state"]) for t in ctrl_telemetry_hist}),
            "insertion_allowed_steps": sum(1 for t in ctrl_telemetry_hist if t["insertion_allowed"]),
            "final_controller_telemetry": final_tel,
        }
        sim_ver = f"isaacsim={getattr(isaacsim, '__version__', 'unknown')};isaaclab={getattr(isaaclab, '__version__', 'unknown')}"
        return {
            "simulation_version": sim_ver,
            "effective_config": effective_cfg,
            "steps": steps_raw,
            "success": success,
            "termination_reason": term_reason,
            "failure_category": fail_cat,
            "recovery_outcome": rec_outcome,
            "geometry_summary": geometry_summary,
            "controller_telemetry_history": ctrl_telemetry_hist,
        }


def bundle_to_hdf5_payload(
    bundle: Experiment01EpisodeBundle,
    *,
    group_id: str,
    stratum: str = "train",
) -> MultimodalEpisodePayload:
    """Convert an Experiment01EpisodeBundle into a 20 Hz MultimodalEpisodePayload for HDF5.

    When steps are recorded at 100 Hz (0.01s), performs causal 5:1 temporal aggregation:
    - Each 20 Hz observation is sampled at the END of its 5-step control window (0.05s).
    - All 5 100 Hz control actions are preserved in `control_subactions` (N_obs, 5, A).
    - Any incomplete trailing control steps (< 5) are preserved explicitly in
      `trailing_control_actions_100hz` and `trailing_timestamps_100hz` with metadata.
    """
    if not bundle.steps:
        raise ValueError(f"Cannot serialize empty episode {bundle.episode_id!r} to HDF5.")

    step_control_hz = int(bundle.steps[0].control_hz)
    dt_first = (
        float(bundle.steps[1].timestamp_s - bundle.steps[0].timestamp_s)
        if len(bundle.steps) >= 2
        else (1.0 / max(1, step_control_hz))
    )
    is_100hz = abs(dt_first - 0.01) <= 1e-4

    if is_100hz:
        substeps_per_obs = 5
        n_total = len(bundle.steps)
        n_obs = n_total // substeps_per_obs
        n_rem = n_total % substeps_per_obs
        if n_obs == 0:
            raise ValueError(
                f"Episode {bundle.episode_id!r} has only {n_total} control steps at 100 Hz; "
                f"need at least {substeps_per_obs} steps for 1 observation frame at 20 Hz."
            )
        end_indices = [w * substeps_per_obs + (substeps_per_obs - 1) for w in range(n_obs)]
        obs_steps = [bundle.steps[i] for i in end_indices]
        subactions = np.stack(
            [
                np.stack([s.action_values for s in bundle.steps[w * substeps_per_obs : (w + 1) * substeps_per_obs]], axis=0)
                for w in range(n_obs)
            ],
            axis=0,
        ).astype(np.float32)
        agg_meta: Dict[str, Any] = {
            "control_hz": 100,
            "observation_hz": 20,
            "substeps_per_obs": substeps_per_obs,
            "aggregation_policy": "causal_window_end_5_to_1",
            "temporal_alignment": "end_of_5_step_control_window",
            "incomplete_final_window": bool(n_rem > 0),
            "num_trailing_control_steps": int(n_rem),
        }
    else:
        n_rem = 0
        obs_steps = list(bundle.steps)
        actions_all = np.stack([s.action_values for s in obs_steps], axis=0).astype(np.float32)
        subactions = actions_all[:, None, :]
        agg_meta = {
            "control_hz": step_control_hz,
            "observation_hz": 20,
            "substeps_per_obs": 1,
            "aggregation_policy": "passthrough_1_to_1",
            "temporal_alignment": "step_aligned",
            "incomplete_final_window": False,
            "num_trailing_control_steps": 0,
        }

    timestamps = np.array([s.timestamp_s for s in obs_steps], dtype=np.float64)
    q = np.stack([s.joint_positions_rad for s in obs_steps], axis=0).astype(np.float32)
    dq = np.stack([s.joint_velocities_rad_s for s in obs_steps], axis=0).astype(np.float32)
    ee_pos = np.stack([s.ee_pos_m for s in obs_steps], axis=0).astype(np.float32)
    ee_quat = np.stack([s.ee_quat_wxyz for s in obs_steps], axis=0).astype(np.float32)
    ee_vel = np.stack([s.ee_vel_m_s for s in obs_steps], axis=0).astype(np.float32)
    actions = np.stack([s.action_values for s in obs_steps], axis=0).astype(np.float32)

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
    if is_100hz and n_rem > 0:
        trailing = bundle.steps[-n_rem:]
        observables["trailing_control_actions_100hz"] = np.stack(
            [s.action_values for s in trailing], axis=0
        ).astype(np.float32)
        observables["trailing_timestamps_100hz"] = np.array(
            [s.timestamp_s for s in trailing], dtype=np.float64
        )

    privileged_targets: Dict[str, np.ndarray] = {
        "obj_pos_m": np.stack([s.obj_pos_m for s in obs_steps], axis=0).astype(np.float32),
        "obj_quat_wxyz": np.stack([s.obj_quat_wxyz for s in obs_steps], axis=0).astype(np.float32),
        "obj_lin_vel_m_s": np.stack([s.obj_lin_vel_m_s for s in obs_steps], axis=0).astype(np.float32),
        "obj_ang_vel_rad_s": np.stack([s.obj_ang_vel_rad_s for s in obs_steps], axis=0).astype(np.float32),
        "operational_mode": np.array([s.operational_mode for s in obs_steps], dtype=np.int32),
    }
    if all(s.contact_net_force_n is not None for s in bundle.steps):
        privileged_targets["contact_net_force_n"] = np.stack(
            [s.contact_net_force_n for s in obs_steps if s.contact_net_force_n is not None],
            axis=0,
        ).astype(np.float32)
        if is_100hz:
            privileged_targets["contact_events"] = np.array(
                [
                    1
                    if any(
                        float(np.linalg.norm(s.contact_net_force_n)) > 0.0
                        for s in bundle.steps[w * 5 : (w + 1) * 5]
                        if s.contact_net_force_n is not None
                    )
                    else 0
                    for w in range(len(obs_steps))
                ],
                dtype=np.int64,
            )

    return MultimodalEpisodePayload(
        episode_id=bundle.episode_id,
        group_id=group_id,
        seed=bundle.random_seed,
        task="peg_in_hole",
        stratum=stratum,
        asset_revision=FRANKA_PINNED_COMMIT,
        simulator_version=bundle.simulation_version,
        camera_calibration={"cameras_enabled": False, **agg_meta},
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
    progress_cb: Optional[Callable[[str, Optional[str], Optional[Dict[str, Any]]], None]] = None,
) -> Dict[str, Any]:
    """Fail-closed live Isaac Sim trajectory collector (never fabricates trajectories)."""
    if not execute_live or not nvidia_eula_accepted:
        raise PermissionError(
            "Live trajectory collection blocked: requires explicit execute_live=True and nvidia_eula_accepted=True."
        )
    if sim_backend is None:
        sim_backend = IsaacLabEpisodeBackend(enable_cameras=enable_cameras, progress_cb=progress_cb)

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

    sim_failed = False
    shutdown_status: Optional[Dict[str, Any]] = None
    try:
        if hasattr(sim_backend, "start"):
            sim_backend.start()  # type: ignore[attr-defined]
        for ep_spec in specs:
            scene_spec = episode_spec_to_scene_spec(ep_spec, enable_cameras=enable_cameras)
            h5_path = episodes_dir / f"{ep_spec.episode_id}.h5"
            try:
                raw = sim_backend.run_episode(ep_spec, scene_spec)
                ver = _run_tracked_op(
                    progress_cb,
                    "verify_effective_config",
                    ep_spec.episode_id,
                    lambda: verify_effective_simulator_config(ep_spec.physical_context, raw["effective_config"]),
                )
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

                def _serialize_hdf5() -> Any:
                    payload = bundle_to_hdf5_payload(bundle, group_id=ep_spec.environment_config_hash())
                    return save_episode_hdf5(h5_path, payload)

                rec = _run_tracked_op(
                    progress_cb,
                    "hdf5_serialization",
                    ep_spec.episode_id,
                    _serialize_hdf5,
                )
                geom_summary = raw.get("geometry_summary") or {}
                tel_hist = raw.get("controller_telemetry_history")
                tel_path: Optional[Path] = None
                if isinstance(tel_hist, list) and tel_hist:
                    tel_path = episodes_dir / f"{ep_spec.episode_id}_telemetry.json"
                    tmp_tel = tel_path.with_suffix(".json.tmp")
                    tmp_tel.write_text(
                        json.dumps(
                            {
                                "episode_id": ep_spec.episode_id,
                                "num_control_steps": len(tel_hist),
                                "telemetry_source": "measured_live_controller_step",
                                "frames": tel_hist,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    os.replace(tmp_tel, tel_path)
                manifest_records.append(
                    {
                        **asdict(rec),
                        "hdf5_path": str(h5_path),
                        "telemetry_path": str(tel_path) if tel_path is not None else None,
                        "num_control_steps": len(bundle.steps),
                        "episode_duration_s": round(float(bundle.steps[-1].timestamp_s), 6),
                        "control_hz": int(bundle.steps[0].control_hz),
                        "success": bundle.success,
                        "termination_reason": bundle.termination_reason,
                        "episode_outcome": classify_episode_outcome(bundle),
                        "geometry_summary": geom_summary,
                    }
                )
            except Exception:
                sim_failed = True
                if h5_path.exists():
                    h5_path.unlink()
                raise
    except Exception:
        sim_failed = True
        raise
    finally:
        if progress_cb is not None and not sim_failed:
            progress_cb("simulation_shutdown", None, None)
        if hasattr(sim_backend, "close"):
            try:
                if isinstance(sim_backend, IsaacLabEpisodeBackend):
                    shutdown_status = sim_backend.close(
                        force_exit_on_timeout=sim_failed,
                        exit_code=1,
                    )
                else:
                    ret = sim_backend.close()  # type: ignore[attr-defined]
                    if isinstance(ret, dict):
                        shutdown_status = ret
            except Exception as close_exc:
                tb_close = traceback.format_exc()
                print(
                    f"[HOROS][SHUTDOWN_ERROR] error={type(close_exc).__name__}: {close_exc}\n{tb_close}",
                    file=sys.stderr,
                    flush=True,
                )
                shutdown_status = {
                    "shutdown_timed_out": False,
                    "shutdown_forced_exit": False,
                    "shutdown_error": f"{type(close_exc).__name__}: {close_exc}",
                }
                if not sim_failed:
                    raise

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
    quality_report = _run_tracked_op(
        progress_cb,
        "episode_validation",
        None,
        lambda: validate_exp01_dataset_quality(bundles, splits),
    )

    manifest_path = out_dir / "collection_manifest.json"
    manifest_sidecar = out_dir / "collection_manifest.manifest.json"

    def _create_manifest() -> None:
        manifest_obj = {
            "schema_version": EXP01_SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "num_episodes": len(bundles),
            "quality_report": asdict(quality_report),
            "config_verifications": config_verifications,
            "episodes": manifest_records,
        }
        tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
        with tmp_manifest.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest_obj, indent=2, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_manifest, manifest_path)
        write_detached_sha256_manifest(
            report_path=manifest_path,
            manifest_path=manifest_sidecar,
        )

    _run_tracked_op(
        progress_cb,
        "manifest_creation",
        None,
        _create_manifest,
    )
    if progress_cb is not None:
        progress_cb("artifact_persistence", None, {"manifest_path": str(manifest_path)})

    return {
        "episodes": bundles,
        "episode_manifest_records": manifest_records,
        "quality_report": quality_report,
        "splits": splits,
        "manifest_path": str(manifest_path),
        "manifest_sidecar_path": str(manifest_sidecar),
        "config_verifications": config_verifications,
        "shutdown_status": shutdown_status,
    }
