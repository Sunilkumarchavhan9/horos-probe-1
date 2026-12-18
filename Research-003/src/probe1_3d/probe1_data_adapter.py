"""Canonical Phase 0.4.9 Data Adapter, Action Contract, Timestamp Integrity, and Split Audit.

Resolves the 34D vs 37D state representation explicitly:
Canonical physical state is 37D (`CANONICAL_STATE_FEATURES_37D`):
  0..7   joint_positions_rad (7, rad)
  7..14  joint_velocities_rad_s (7, rad/s)
  14..17 ee_pos_m (3, m, env world frame)
  17..21 ee_quat_wxyz (4, unitless, normalized w>=0 hemisphere)
  21..24 ee_vel_m_s (3, m/s)
  24..27 obj_pos_m (3, m, env world frame)
  27..31 obj_quat_wxyz (4, unitless, normalized w>=0 hemisphere)
  31..34 obj_lin_vel_m_s (3, m/s)
  34..37 obj_ang_vel_rad_s (3, rad/s)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from probe1_3d.experiment01_protocol import Experiment01StepRecord, PhysicalContextSpec
from probe1_3d.world_model_interface import WorldModelInput

CANONICAL_STATE_DIM = 37
CANONICAL_ACTION_DIM = 7
CANONICAL_CONTEXT_DIM = 8

CANONICAL_STATE_FEATURES_37D: Tuple[str, ...] = (
    *(f"joint_pos_rad_{i}" for i in range(7)),
    *(f"joint_vel_rad_s_{i}" for i in range(7)),
    "ee_pos_x_m", "ee_pos_y_m", "ee_pos_z_m",
    "ee_quat_w", "ee_quat_x", "ee_quat_y", "ee_quat_z",
    "ee_vel_x_m_s", "ee_vel_y_m_s", "ee_vel_z_m_s",
    "obj_pos_x_m", "obj_pos_y_m", "obj_pos_z_m",
    "obj_quat_w", "obj_quat_x", "obj_quat_y", "obj_quat_z",
    "obj_lin_vel_x_m_s", "obj_lin_vel_y_m_s", "obj_lin_vel_z_m_s",
    "obj_ang_vel_x_rad_s", "obj_ang_vel_y_rad_s", "obj_ang_vel_z_rad_s",
)

STATE_SLICES_37D: Dict[str, slice] = {
    "joint_positions_rad": slice(0, 7),
    "joint_velocities_rad_s": slice(7, 14),
    "ee_pos_m": slice(14, 17),
    "ee_quat_wxyz": slice(17, 21),
    "ee_vel_m_s": slice(21, 24),
    "obj_pos_m": slice(24, 27),
    "obj_quat_wxyz": slice(27, 31),
    "obj_lin_vel_m_s": slice(31, 34),
    "obj_ang_vel_rad_s": slice(34, 37),
}


@dataclass(frozen=True)
class ActionContractSpec:
    """Explicit action semantics, coordinate frame, units, and control-rate contract."""

    action_representation: str
    action_dim: int
    units: str
    coordinate_frame: str
    control_hz: int = 100
    observation_hz: int = 20


SUPPORTED_ACTION_CONTRACTS: Dict[str, ActionContractSpec] = {
    "ee_delta_pose_world_m_rad_per_10ms": ActionContractSpec(
        action_representation="ee_delta_pose_world_m_rad_per_10ms",
        action_dim=6,
        units="(dx_m, dy_m, dz_m, droll_rad, dpitch_rad, dyaw_rad) per 10ms step (or 7D with gripper)",
        coordinate_frame="env_world_frame",
        control_hz=100,
        observation_hz=20,
    ),
    "ee_delta_pose_world_m_rad": ActionContractSpec(
        action_representation="ee_delta_pose_world_m_rad",
        action_dim=7,
        units="(dx_m, dy_m, dz_m, droll_rad, dpitch_rad, dyaw_rad, gripper_cmd)",
        coordinate_frame="env_world_frame",
        control_hz=100,
        observation_hz=20,
    ),
    "joint_pos_target_rad": ActionContractSpec(
        action_representation="joint_pos_target_rad",
        action_dim=7,
        units="rad (panda_joint1..7)",
        coordinate_frame="robot_joint_space",
        control_hz=100,
        observation_hz=20,
    ),
}


def validate_action_contract(
    action_representation: str,
    actions: np.ndarray,
    *,
    control_hz: int = 100,
    observation_hz: int = 20,
    expected_action_representation: Optional[str] = None,
) -> ActionContractSpec:
    """Validate action representation, dimensions, finiteness, and control/observation ratio."""
    if action_representation not in SUPPORTED_ACTION_CONTRACTS:
        raise ValueError(
            f"Unsupported action_representation {action_representation!r}; "
            f"expected one of {tuple(SUPPORTED_ACTION_CONTRACTS.keys())}."
        )
    if expected_action_representation is not None and action_representation != expected_action_representation:
        raise ValueError(
            f"Incompatible action representation {action_representation!r} != expected "
            f"{expected_action_representation!r}; never silently combine action types."
        )
    spec = SUPPORTED_ACTION_CONTRACTS[action_representation]
    arr = np.asarray(actions, dtype=np.float32)
    allowed_dims = (6, 7) if action_representation == "ee_delta_pose_world_m_rad_per_10ms" else (spec.action_dim,)
    if arr.ndim != 2 or arr.shape[1] not in allowed_dims:
        raise ValueError(f"Actions must have shape (T, {allowed_dims}), got {arr.shape}.")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("Actions contain non-finite values.")
    if int(control_hz) != spec.control_hz or int(observation_hz) != spec.observation_hz:
        raise ValueError(
            f"Control/observation rate mismatch ({control_hz}/{observation_hz} Hz) != "
            f"contract ({spec.control_hz}/{spec.observation_hz} Hz)."
        )
    return spec


def validate_episode_timestamps(
    timestamps_s: np.ndarray,
    *,
    observation_hz: int = 20,
    dt_tol_s: float = 1e-4,
) -> None:
    """Validate finite, strictly monotonic, uniformly sampled observation timestamps."""
    ts = np.asarray(timestamps_s, dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] < 2:
        raise ValueError(f"timestamps_s must be 1D with length >= 2, got {ts.shape}.")
    if not bool(np.isfinite(ts).all()):
        raise ValueError("timestamps_s contains non-finite values.")
    diffs = np.diff(ts)
    if bool((diffs <= 0.0).any()):
        raise ValueError("timestamps_s must be strictly monotonic (duplicate or reversed timestamp detected).")
    expected_dt = 1.0 / float(observation_hz)
    max_dev = float(np.max(np.abs(diffs - expected_dt)))
    if max_dev > dt_tol_s:
        raise ValueError(
            f"Timestamp misalignment/delay detected: max |dt - {expected_dt:.6f}| = {max_dev:.6f}s > {dt_tol_s:.6f}s."
        )


def normalize_quat_wxyz(quat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize wxyz quaternion(s) to unit norm with canonical w >= 0 hemisphere."""
    q = np.asarray(quat, dtype=np.float32).copy()
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4, got {q.shape}.")
    if not bool(np.isfinite(q).all()):
        raise ValueError("Quaternion contains non-finite values.")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if bool((norms < eps).any()):
        raise ValueError("Zero-norm quaternion encountered.")
    q = q / norms
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0).astype(np.float32)
    return q * sign


def context_spec_to_vector(ctx: PhysicalContextSpec) -> np.ndarray:
    """Encode PhysicalContextSpec into canonical 8D float32 conditioning vector."""
    return np.array(
        [
            ctx.object_mass_kg,
            ctx.static_friction,
            ctx.dynamic_friction,
            ctx.peg_radius_m,
            ctx.peg_length_m,
            ctx.hole_radius_m,
            ctx.initial_alignment_offset_m[0],
            ctx.initial_alignment_offset_m[1],
        ],
        dtype=np.float32,
    )


def step_record_to_state_37d(step: Experiment01StepRecord) -> np.ndarray:
    """Pack an Experiment01StepRecord into the canonical 37D state vector."""
    ee_q = normalize_quat_wxyz(step.ee_quat_wxyz)
    obj_q = normalize_quat_wxyz(step.obj_quat_wxyz)
    vec = np.concatenate(
        [
            np.asarray(step.joint_positions_rad, dtype=np.float32).reshape(7),
            np.asarray(step.joint_velocities_rad_s, dtype=np.float32).reshape(7),
            np.asarray(step.ee_pos_m, dtype=np.float32).reshape(3),
            ee_q.reshape(4),
            np.asarray(step.ee_vel_m_s, dtype=np.float32).reshape(3),
            np.asarray(step.obj_pos_m, dtype=np.float32).reshape(3),
            obj_q.reshape(4),
            np.asarray(step.obj_lin_vel_m_s, dtype=np.float32).reshape(3),
            np.asarray(step.obj_ang_vel_rad_s, dtype=np.float32).reshape(3),
        ],
        axis=0,
    )
    if vec.shape != (CANONICAL_STATE_DIM,) or not bool(np.isfinite(vec).all()):
        raise ValueError(f"Invalid 37D state vector shape={vec.shape}.")
    return vec


@dataclass(frozen=True)
class Probe1EpisodeData:
    """In-memory canonical episode representation with explicit availability & provenance."""

    episode_id: str
    config_id: str
    timestamps_s: np.ndarray            # (T,)
    states_37d: np.ndarray              # (T, 37)
    state_feature_mask: np.ndarray      # (T, 37) float32: 1.0=measured, 0.0=UNAVAILABLE
    actions: np.ndarray                 # (T, action_dim)
    action_representation: str
    context: np.ndarray                 # (8,)
    context_available: bool
    context_provenance: str
    task_stages: np.ndarray             # (T,) int64 (operational_mode 0..4; NOT contact ground truth)
    trajectory_sha256: str
    contact_events: Optional[np.ndarray] = None
    failure_labels: Optional[np.ndarray] = None
    recovery_labels: Optional[np.ndarray] = None
    label_availability: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Probe1WindowDataset:
    """Causal multi-horizon training/evaluation windows with explicit per-channel and label masks."""

    inputs: WorldModelInput
    target_states: np.ndarray           # (N, H, 37)
    target_modes: np.ndarray            # (N, H) int64 (masked out when mode_mask == 0)
    target_failures: np.ndarray         # (N, H) float32 (masked out when failure_mask == 0)
    state_mask: np.ndarray              # (N, H, 37) float32
    obs_feature_mask: np.ndarray        # (N, k, 37) float32
    mode_mask: np.ndarray               # (N, H) float32
    failure_mask: np.ndarray            # (N, H) float32
    action_representation: str
    dataset_sha256: str
    episode_ids: Tuple[str, ...]
    config_ids: Tuple[str, ...]


def _compute_trajectory_sha256(states_37d: np.ndarray, actions: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(states_37d, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(actions, dtype=np.float32).tobytes())
    return h.hexdigest()


def _extract_subactions(sub: np.ndarray, subaction_mode: str) -> np.ndarray:
    if sub.ndim == 2:
        return sub
    if sub.ndim != 3:
        raise ValueError(f"control_subactions must be 2D or 3D, got {sub.shape}.")
    if subaction_mode == "first":
        return sub[:, 0, :]
    if subaction_mode == "last":
        return sub[:, -1, :]
    if subaction_mode == "mean":
        return sub.mean(axis=1)
    if subaction_mode == "sum":
        return sub.sum(axis=1)
    raise ValueError(f"Unsupported subaction_mode={subaction_mode!r}; expected first|last|mean|sum.")


def load_hdf5_episode_for_probe1(
    path: Path | str,
    *,
    context_spec: Optional[PhysicalContextSpec] = None,
    expected_action_representation: Optional[str] = None,
    subaction_mode: str = "first",
    require_object_velocities: bool = True,
    require_context: bool = False,
) -> Probe1EpisodeData:
    """Load an HDF5 episode with strict action, timestamp, context, and missing-data validation."""
    p = Path(path)
    with h5py.File(p, "r") as f:
        obs = f["observables"]
        priv = f["privileged_targets"]
        episode_id = str(f.attrs["episode_id"])
        config_id = str(f.attrs.get("config_id", f.attrs.get("group_id", episode_id)))
        action_repr = str(f.attrs.get("action_representation", ""))
        control_hz = int(f.attrs.get("control_hz", 100))
        observation_hz = int(f.attrs.get("observation_hz", 20))

        ts = np.asarray(obs["timestamps_s"], dtype=np.float64)
        validate_episode_timestamps(ts, observation_hz=observation_hz)

        q_key = "joint_positions_rad" if "joint_positions_rad" in obs else "joint_pos_rad"
        dq_key = "joint_velocities_rad_s" if "joint_velocities_rad_s" in obs else "joint_vel_rad_s"
        obj_pos_key = "obj_pos_m" if "obj_pos_m" in priv else "object_pos_m"
        obj_quat_key = "obj_quat_wxyz" if "obj_quat_wxyz" in priv else "object_quat_wxyz"
        obj_vel_key = "obj_lin_vel_m_s" if "obj_lin_vel_m_s" in priv else "object_lin_vel_m_s"
        obj_ang_key = "obj_ang_vel_rad_s" if "obj_ang_vel_rad_s" in priv else "object_ang_vel_rad_s"

        q = np.asarray(obs[q_key], dtype=np.float32)
        dq = np.asarray(obs[dq_key], dtype=np.float32)
        ee_pos = np.asarray(obs["ee_pos_m"], dtype=np.float32)
        ee_quat = normalize_quat_wxyz(np.asarray(obs["ee_quat_wxyz"], dtype=np.float32))
        ee_vel = np.asarray(obs["ee_vel_m_s"], dtype=np.float32)
        obj_pos = np.asarray(priv[obj_pos_key], dtype=np.float32)
        obj_quat = normalize_quat_wxyz(np.asarray(priv[obj_quat_key], dtype=np.float32))

        t_len = ts.shape[0]
        state_feature_mask = np.ones((t_len, CANONICAL_STATE_DIM), dtype=np.float32)

        if obj_vel_key in priv:
            obj_vel = np.asarray(priv[obj_vel_key], dtype=np.float32)
            lin_vel_avail = True
        elif require_object_velocities:
            raise ValueError(f"Episode {episode_id!r} missing required 'object_lin_vel_m_s' / 'obj_lin_vel_m_s'.")
        else:
            obj_vel = np.zeros_like(obj_pos)
            state_feature_mask[:, STATE_SLICES_37D["obj_lin_vel_m_s"]] = 0.0
            lin_vel_avail = False

        if obj_ang_key in priv:
            obj_ang = np.asarray(priv[obj_ang_key], dtype=np.float32)
            ang_vel_avail = True
        elif require_object_velocities:
            raise ValueError(f"Episode {episode_id!r} missing required 'object_ang_vel_rad_s' / 'obj_ang_vel_rad_s'.")
        else:
            obj_ang = np.zeros_like(obj_pos)
            state_feature_mask[:, STATE_SLICES_37D["obj_ang_vel_rad_s"]] = 0.0
            ang_vel_avail = False

        states_37d = np.concatenate([q, dq, ee_pos, ee_quat, ee_vel, obj_pos, obj_quat, obj_vel, obj_ang], axis=-1)
        if states_37d.shape != (t_len, CANONICAL_STATE_DIM) or not bool(np.isfinite(states_37d).all()):
            raise ValueError(f"Expected finite ({t_len}, 37) state, got {states_37d.shape}.")

        if "action_values" in obs:
            actions = np.asarray(obs["action_values"], dtype=np.float32)
        elif "actions" in obs:
            actions = np.asarray(obs["actions"], dtype=np.float32)
        elif "control_subactions" in obs:
            sub = np.asarray(obs["control_subactions"], dtype=np.float32)
            actions = _extract_subactions(sub, subaction_mode)
        else:
            raise KeyError("HDF5 observables missing 'action_values', 'actions', or 'control_subactions'.")

        validate_action_contract(
            action_repr,
            actions,
            control_hz=control_hz,
            observation_hz=observation_hz,
            expected_action_representation=expected_action_representation,
        )

        # Resolve physical context without silent fabrication
        resolved_ctx = context_spec
        ctx_prov = "caller_PhysicalContextSpec" if context_spec is not None else "UNAVAILABLE"
        if resolved_ctx is None and "physical_context_json" in f.attrs:
            raw_ctx = json.loads(str(f.attrs["physical_context_json"]))
            resolved_ctx = PhysicalContextSpec(
                object_mass_kg=float(raw_ctx["object_mass_kg"]),
                static_friction=float(raw_ctx["static_friction"]),
                dynamic_friction=float(raw_ctx["dynamic_friction"]),
                peg_radius_m=float(raw_ctx["peg_radius_m"]),
                peg_length_m=float(raw_ctx["peg_length_m"]),
                hole_radius_m=float(raw_ctx["hole_radius_m"]),
                initial_alignment_offset_m=tuple(float(x) for x in raw_ctx["initial_alignment_offset_m"]),
            )
            ctx_prov = "hdf5_physical_context_json"

        if resolved_ctx is not None:
            ctx_vec = context_spec_to_vector(resolved_ctx)
            ctx_avail = True
        elif require_context:
            raise ValueError(f"Episode {episode_id!r} missing required PhysicalContextSpec.")
        else:
            ctx_vec = np.zeros((CANONICAL_CONTEXT_DIM,), dtype=np.float32)
            ctx_avail = False

        task_stages = (
            np.asarray(obs["operational_mode"], dtype=np.int64)
            if "operational_mode" in obs
            else (
                np.asarray(priv["operational_mode"], dtype=np.int64)
                if "operational_mode" in priv
                else np.zeros((t_len,), dtype=np.int64)
            )
        )
        contact_events = np.asarray(priv["contact_events"], dtype=np.int64) if "contact_events" in priv else None
        failure_labels = np.asarray(priv["failure_labels"], dtype=np.float32) if "failure_labels" in priv else None

        avail = {
            "states_37d": "AVAILABLE",
            "object_lin_vel_m_s": "AVAILABLE" if lin_vel_avail else "NOT_AVAILABLE",
            "object_ang_vel_rad_s": "AVAILABLE" if ang_vel_avail else "NOT_AVAILABLE",
            "physical_context": "AVAILABLE" if ctx_avail else "NOT_AVAILABLE",
            "task_stages": "AVAILABLE" if ("operational_mode" in obs or "operational_mode" in priv) else "NOT_AVAILABLE",
            "contact_events": "AVAILABLE" if contact_events is not None else "NOT_AVAILABLE",
            "failure_labels": "AVAILABLE" if failure_labels is not None else "NOT_AVAILABLE",
            "recovery_labels": "NOT_IMPLEMENTED",
        }
        return Probe1EpisodeData(
            episode_id=episode_id,
            config_id=config_id,
            timestamps_s=ts,
            states_37d=states_37d,
            state_feature_mask=state_feature_mask,
            actions=actions,
            action_representation=action_repr,
            context=ctx_vec,
            context_available=ctx_avail,
            context_provenance=ctx_prov,
            task_stages=task_stages,
            trajectory_sha256=_compute_trajectory_sha256(states_37d, actions),
            contact_events=contact_events,
            failure_labels=failure_labels,
            recovery_labels=None,
            label_availability=avail,
        )


def build_causal_training_windows(
    episodes: Sequence[Probe1EpisodeData],
    *,
    history_len: int,
    horizon: int,
    use_verified_contact_labels: bool = True,
) -> Probe1WindowDataset:
    """Build strictly causal sliding windows, enforcing uniform action representation and masks."""
    if history_len <= 0 or horizon <= 0:
        raise ValueError("history_len and horizon must be >= 1.")
    if not episodes:
        raise ValueError("Cannot build windows from empty episode sequence.")

    action_reprs = {ep.action_representation for ep in episodes}
    if len(action_reprs) != 1:
        raise ValueError(f"Mixed action representations across episodes: {sorted(action_reprs)}")
    action_repr = next(iter(action_reprs))

    obs_list: List[np.ndarray] = []
    obs_mask_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    ctx_list: List[np.ndarray] = []
    ot_list: List[np.ndarray] = []
    at_list: List[np.ndarray] = []
    tgt_state_list: List[np.ndarray] = []
    tgt_mask_list: List[np.ndarray] = []
    tgt_mode_list: List[np.ndarray] = []
    tgt_fail_list: List[np.ndarray] = []
    mode_mask_list: List[np.ndarray] = []
    fail_mask_list: List[np.ndarray] = []
    ep_ids: List[str] = []
    cfg_ids: List[str] = []

    for ep in episodes:
        t_len = ep.states_37d.shape[0]
        if t_len < history_len + horizon:
            continue
        for t in range(history_len - 1, t_len - horizon):
            obs_win = ep.states_37d[t - history_len + 1 : t + 1]
            obs_m_win = ep.state_feature_mask[t - history_len + 1 : t + 1]
            act_win = ep.actions[t : t + horizon]
            ot_win = ep.timestamps_s[t - history_len + 1 : t + 1]
            at_win = ep.timestamps_s[t : t + horizon]
            if float(ot_win[-1]) > float(at_win[0]):
                raise ValueError(f"Causal alignment violated in {ep.episode_id} at t={t}.")

            obs_list.append(obs_win)
            obs_mask_list.append(obs_m_win)
            act_list.append(act_win)
            ctx_list.append(ep.context)
            ot_list.append(ot_win)
            at_list.append(at_win)
            tgt_state_list.append(ep.states_37d[t + 1 : t + 1 + horizon])
            tgt_mask_list.append(ep.state_feature_mask[t + 1 : t + 1 + horizon])

            if use_verified_contact_labels and ep.contact_events is not None:
                tgt_mode_list.append(ep.contact_events[t + 1 : t + 1 + horizon])
                mode_mask_list.append(np.ones((horizon,), dtype=np.float32))
            else:
                tgt_mode_list.append(np.zeros((horizon,), dtype=np.int64))
                mode_mask_list.append(np.zeros((horizon,), dtype=np.float32))

            if ep.failure_labels is not None:
                tgt_fail_list.append(ep.failure_labels[t + 1 : t + 1 + horizon])
                fail_mask_list.append(np.ones((horizon,), dtype=np.float32))
            else:
                tgt_fail_list.append(np.zeros((horizon,), dtype=np.float32))
                fail_mask_list.append(np.zeros((horizon,), dtype=np.float32))

            ep_ids.append(ep.episode_id)
            cfg_ids.append(ep.config_id)

    if not obs_list:
        raise ValueError("No valid causal windows produced for the requested history_len/horizon.")

    ds_sha = hashlib.sha256(
        "|".join(sorted({ep.trajectory_sha256 for ep in episodes})).encode("utf-8")
    ).hexdigest()
    w_in = WorldModelInput(
        obs_history=np.stack(obs_list, axis=0).astype(np.float32),
        actions=np.stack(act_list, axis=0).astype(np.float32),
        context=np.stack(ctx_list, axis=0).astype(np.float32),
        obs_timestamps_s=np.stack(ot_list, axis=0),
        action_timestamps_s=np.stack(at_list, axis=0),
    )
    return Probe1WindowDataset(
        inputs=w_in,
        target_states=np.stack(tgt_state_list, axis=0).astype(np.float32),
        target_modes=np.stack(tgt_mode_list, axis=0).astype(np.int64),
        target_failures=np.stack(tgt_fail_list, axis=0).astype(np.float32),
        state_mask=np.stack(tgt_mask_list, axis=0).astype(np.float32),
        obs_feature_mask=np.stack(obs_mask_list, axis=0).astype(np.float32),
        mode_mask=np.stack(mode_mask_list, axis=0).astype(np.float32),
        failure_mask=np.stack(fail_mask_list, axis=0).astype(np.float32),
        action_representation=action_repr,
        dataset_sha256=ds_sha,
        episode_ids=tuple(ep_ids),
        config_ids=tuple(cfg_ids),
    )


def audit_dataset_splits(
    splits: Mapping[str, Sequence[Probe1EpisodeData]],
    *,
    require_full_60_configs: bool = False,
) -> Dict[str, Any]:
    """Audit splits for episode_id, config_id, and duplicate trajectory leakage."""
    ep_sets: Dict[str, set[str]] = {}
    cfg_sets: Dict[str, set[str]] = {}
    traj_sets: Dict[str, set[str]] = {}
    seen_eps: set[str] = set()
    seen_trajs: set[str] = set()
    duplicate_episodes: List[str] = []
    duplicate_trajectories: List[str] = []

    for split_name in ("train", "val", "test"):
        eps = splits.get(split_name, ())
        ep_sets[split_name] = set()
        cfg_sets[split_name] = set()
        traj_sets[split_name] = set()
        for ep in eps:
            if ep.episode_id in seen_eps:
                duplicate_episodes.append(ep.episode_id)
            seen_eps.add(ep.episode_id)
            if ep.trajectory_sha256 in seen_trajs:
                duplicate_trajectories.append(ep.episode_id)
            seen_trajs.add(ep.trajectory_sha256)
            ep_sets[split_name].add(ep.episode_id)
            cfg_sets[split_name].add(ep.config_id)
            traj_sets[split_name].add(ep.trajectory_sha256)

    cfg_overlap = (
        (cfg_sets["train"] & cfg_sets["val"])
        | (cfg_sets["train"] & cfg_sets["test"])
        | (cfg_sets["val"] & cfg_sets["test"])
    )
    ep_overlap = (
        (ep_sets["train"] & ep_sets["val"])
        | (ep_sets["train"] & ep_sets["test"])
        | (ep_sets["val"] & ep_sets["test"])
    )
    counts = {
        s: {"unique_configs": len(cfg_sets[s]), "episodes": len(splits.get(s, ()))}
        for s in ("train", "val", "test")
    }
    if cfg_overlap:
        raise ValueError(f"Configuration leakage across splits: {sorted(cfg_overlap)}")
    if ep_overlap or duplicate_episodes:
        raise ValueError(f"Duplicate/overlapping episode_ids detected: {sorted(ep_overlap | set(duplicate_episodes))}")
    if duplicate_trajectories:
        raise ValueError(f"Duplicate trajectory payloads detected for episodes: {duplicate_trajectories}")
    if require_full_60_configs:
        if (counts["train"]["unique_configs"], counts["val"]["unique_configs"], counts["test"]["unique_configs"]) != (40, 10, 10):
            raise ValueError(f"Expected 40/10/10 unique configs, got {counts}.")
    return {"valid": True, "counts": counts}


def split_episodes_by_config(
    episodes: Sequence[Probe1EpisodeData],
    *,
    seed: int = 3402026,
    train_frac: float = 40.0 / 60.0,
    val_frac: float = 10.0 / 60.0,
    require_full_60_configs: bool = False,
) -> Dict[str, List[Probe1EpisodeData]]:
    """Configuration-independent split with zero config_id, episode_id, or duplicate-trajectory leakage."""
    by_cfg: Dict[str, List[Probe1EpisodeData]] = {}
    for ep in episodes:
        by_cfg.setdefault(ep.config_id, []).append(ep)
    cfg_ids = sorted(
        by_cfg.keys(),
        key=lambda cid: hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).hexdigest(),
    )
    n_cfg = len(cfg_ids)
    if n_cfg < 3:
        raise ValueError(f"Need at least 3 distinct config_ids for train/val/test split, got {n_cfg}.")
    n_train = 40 if (require_full_60_configs and n_cfg == 60) else max(1, int(round(n_cfg * train_frac)))
    n_val = 10 if (require_full_60_configs and n_cfg == 60) else max(1, int(round(n_cfg * val_frac)))
    if n_train + n_val >= n_cfg:
        n_train = max(1, n_cfg - 2)
        n_val = 1

    train_cfgs = set(cfg_ids[:n_train])
    val_cfgs = set(cfg_ids[n_train : n_train + n_val])
    test_cfgs = set(cfg_ids[n_train + n_val :])
    splits = {
        "train": [ep for cid in train_cfgs for ep in by_cfg[cid]],
        "val": [ep for cid in val_cfgs for ep in by_cfg[cid]],
        "test": [ep for cid in test_cfgs for ep in by_cfg[cid]],
    }
    audit_dataset_splits(splits, require_full_60_configs=require_full_60_configs)
    return splits
