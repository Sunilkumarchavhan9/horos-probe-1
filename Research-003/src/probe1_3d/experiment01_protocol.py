"""Experiment 01 Canonical Data Contract, Leakage-Free Splits, and Physical Evaluation Metrics.

Advances HOROS PROBE-1 from qualification infrastructure to action-conditioned
world-model evaluation on Franka peg-in-hole physical dynamics.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from probe1_3d.world_model_interface import WorldModelPrediction

EXP01_SCHEMA_VERSION = "probe1_exp01_v0.1"


def _check_finite_arr(name: str, arr: Any, shape: Tuple[int, ...]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape != shape:
        raise ValueError(f"{name} expected shape {shape}, got {a.shape}.")
    if not bool(np.isfinite(a).all()):
        raise ValueError(f"{name} must contain only finite values.")
    return a


@dataclass(frozen=True)
class PhysicalContextSpec:
    """Explicit physical parameters & coordinate context for an Experiment 01 episode."""

    object_mass_kg: float                  # kg, > 0
    static_friction: float                 # unitless, >= dynamic_friction >= 0
    dynamic_friction: float                # unitless, >= 0
    peg_radius_m: float                    # m, > 0
    peg_length_m: float                    # m, > 0
    hole_radius_m: float                   # m, > peg_radius_m
    initial_alignment_offset_m: Tuple[float, float]  # (dx, dy) m in hole frame
    gravity_m_s2: float = 9.81             # m/s^2 downward

    def __post_init__(self) -> None:
        if not math.isfinite(self.object_mass_kg) or self.object_mass_kg <= 0.0:
            raise ValueError("object_mass_kg must be finite and > 0.")
        if self.dynamic_friction < 0.0 or self.static_friction < self.dynamic_friction:
            raise ValueError("Require 0 <= dynamic_friction <= static_friction.")
        if self.hole_radius_m <= self.peg_radius_m:
            raise ValueError("hole_radius_m must exceed peg_radius_m.")
        if not all(math.isfinite(x) for x in self.initial_alignment_offset_m):
            raise ValueError("initial_alignment_offset_m must be finite.")

    def config_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class Experiment01StepRecord:
    """Canonical step record with explicit units, frames, and sensor availability."""

    timestep: int
    timestamp_s: float                     # s, episode clock
    joint_positions_rad: np.ndarray        # (7,) rad, Franka panda_joint1..7
    joint_velocities_rad_s: np.ndarray     # (7,) rad/s
    ee_pos_m: np.ndarray                   # (3,) m, env world frame
    ee_quat_wxyz: np.ndarray               # (4,) unitless, env world frame
    ee_vel_m_s: np.ndarray                 # (3,) m/s, env world frame
    obj_pos_m: np.ndarray                  # (3,) m, env world frame
    obj_quat_wxyz: np.ndarray              # (4,) unitless, env world frame
    obj_lin_vel_m_s: np.ndarray            # (3,) m/s, env world frame
    obj_ang_vel_rad_s: np.ndarray          # (3,) rad/s, env world frame
    action_type: str                       # e.g. "ee_delta_pose_world_m_rad" or "joint_pos_target_rad"
    action_values: np.ndarray              # (action_dim,)
    action_duration_s: float               # s
    control_hz: int                        # Hz
    task_stage: str                        # approach | alignment | contact | insertion | recovery | terminal
    operational_mode: int                  # 0..4
    joint_efforts_nm: Optional[np.ndarray] = None
    contact_net_force_n: Optional[np.ndarray] = None  # (3,) N, world frame
    wrench_6d: Optional[np.ndarray] = None            # UNAVAILABLE until wired
    tactile_forces: Optional[np.ndarray] = None       # UNAVAILABLE until wired
    sensor_availability: Dict[str, str] = field(
        default_factory=lambda: {
            "joint_efforts_nm": "UNAVAILABLE",
            "contact_net_force_n": "UNAVAILABLE",
            "wrench_6d": "NOT_IMPLEMENTED",
            "tactile_forces": "NOT_IMPLEMENTED",
            "rgb": "UNAVAILABLE",
            "depth": "UNAVAILABLE",
        }
    )

    def __post_init__(self) -> None:
        if self.timestep < 0 or not math.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("Invalid timestep or timestamp_s.")
        if self.action_duration_s <= 0.0 or self.control_hz <= 0:
            raise ValueError("action_duration_s and control_hz must be positive.")
        _check_finite_arr("joint_positions_rad", self.joint_positions_rad, (7,))
        _check_finite_arr("joint_velocities_rad_s", self.joint_velocities_rad_s, (7,))
        _check_finite_arr("ee_pos_m", self.ee_pos_m, (3,))
        _check_finite_arr("ee_quat_wxyz", self.ee_quat_wxyz, (4,))
        _check_finite_arr("ee_vel_m_s", self.ee_vel_m_s, (3,))
        _check_finite_arr("obj_pos_m", self.obj_pos_m, (3,))
        _check_finite_arr("obj_quat_wxyz", self.obj_quat_wxyz, (4,))
        _check_finite_arr("obj_lin_vel_m_s", self.obj_lin_vel_m_s, (3,))
        _check_finite_arr("obj_ang_vel_rad_s", self.obj_ang_vel_rad_s, (3,))
        act = np.asarray(self.action_values, dtype=np.float32)
        if act.ndim != 1 or not bool(np.isfinite(act).all()):
            raise ValueError("action_values must be 1D finite.")
        if self.contact_net_force_n is not None:
            _check_finite_arr("contact_net_force_n", self.contact_net_force_n, (3,))
        if self.wrench_6d is not None:
            _check_finite_arr("wrench_6d", self.wrench_6d, (6,))
        if self.tactile_forces is not None:
            _check_finite_arr("tactile_forces", self.tactile_forces, (64, 3))


@dataclass(frozen=True)
class TrajectoryWindowRef:
    """Reference to one causal (obs_history -> future_target) window for leakage checks."""

    window_id: str
    episode_id: str
    trajectory_id: str
    environment_config_hash: str
    obs_start_step: int
    obs_end_step: int
    pred_start_step: int
    pred_end_step: int

    def __post_init__(self) -> None:
        if self.obs_start_step > self.obs_end_step:
            raise ValueError("obs_start_step cannot exceed obs_end_step.")
        if self.obs_end_step >= self.pred_start_step:
            raise ValueError(
                f"Future-label leakage in window {self.window_id!r}: "
                f"obs_end_step={self.obs_end_step} >= pred_start_step={self.pred_start_step}."
            )
        if self.pred_start_step > self.pred_end_step:
            raise ValueError("pred_start_step cannot exceed pred_end_step.")


def validate_no_split_or_temporal_leakage(
    splits: Dict[str, Sequence[TrajectoryWindowRef]],
) -> None:
    """Enforce zero episode, trajectory, physical-config, duplicate, or adjacent-window leakage."""
    seen_window_ids: Set[str] = set()
    seen_keys: Set[Tuple[str, int]] = set()
    split_episodes: Dict[str, Set[str]] = {}
    split_trajs: Dict[str, Set[str]] = {}
    split_configs: Dict[str, Set[str]] = {}

    for split_name, windows in splits.items():
        eps: Set[str] = set()
        trajs: Set[str] = set()
        cfgs: Set[str] = set()
        for w in windows:
            if w.window_id in seen_window_ids:
                raise ValueError(f"Duplicate window_id detected: {w.window_id!r}.")
            seen_window_ids.add(w.window_id)
            key = (w.trajectory_id, w.obs_start_step)
            if key in seen_keys:
                raise ValueError(f"Duplicate sample (trajectory_id, obs_start_step): {key}.")
            seen_keys.add(key)
            eps.add(w.episode_id)
            trajs.add(w.trajectory_id)
            cfgs.add(w.environment_config_hash)
        split_episodes[split_name] = eps
        split_trajs[split_name] = trajs
        split_configs[split_name] = cfgs

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            ep_overlap = split_episodes[s1] & split_episodes[s2]
            if ep_overlap:
                raise ValueError(f"Episode leakage between {s1} and {s2}: {sorted(ep_overlap)}")
            tr_overlap = split_trajs[s1] & split_trajs[s2]
            if tr_overlap:
                raise ValueError(f"Trajectory leakage between {s1} and {s2}: {sorted(tr_overlap)}")
            cfg_overlap = split_configs[s1] & split_configs[s2]
            if cfg_overlap:
                raise ValueError(f"Physical configuration leakage between {s1} and {s2}: {sorted(cfg_overlap)}")


def build_leakage_free_exp01_splits(
    windows: Sequence[TrajectoryWindowRef],
    *,
    held_out_test_configs: Set[str],
    val_configs: Set[str],
) -> Dict[str, List[TrajectoryWindowRef]]:
    """Assign windows to train/val/test strictly grouped by held-out physical configuration."""
    if held_out_test_configs & val_configs:
        raise ValueError("held_out_test_configs and val_configs must be disjoint.")
    splits: Dict[str, List[TrajectoryWindowRef]] = {"train": [], "val": [], "test": []}
    for w in windows:
        if w.environment_config_hash in held_out_test_configs:
            splits["test"].append(w)
        elif w.environment_config_hash in val_configs:
            splits["val"].append(w)
        else:
            splits["train"].append(w)
    validate_no_split_or_temporal_leakage(splits)
    return splits


def evaluate_world_model_predictions(
    prediction: WorldModelPrediction,
    target_states: np.ndarray,
    *,
    target_forces: Optional[np.ndarray] = None,
    target_modes: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate multi-horizon physical prediction error, uncertainty, and availability."""
    tgt = np.asarray(target_states, dtype=np.float64)
    pred = np.asarray(prediction.predicted_states, dtype=np.float64)
    std = np.asarray(prediction.state_uncertainty_std, dtype=np.float64)
    if tgt.shape != pred.shape or not bool(np.isfinite(tgt).all()):
        raise ValueError(f"Invalid target_states shape {tgt.shape} vs pred {pred.shape}.")

    sq_err = (pred - tgt) ** 2
    abs_err = np.abs(pred - tgt)
    h = tgt.shape[1]
    per_horizon_mse = [float(sq_err[:, idx, :].mean()) for idx in range(h)]

    # Gaussian NLL: 0.5 * (log(2*pi*var) + (err^2 / var))
    var = np.maximum(std ** 2, 1e-8)
    nll = float((0.5 * (np.log(2.0 * np.pi * var) + (sq_err / var))).mean())
    z_rms = float(np.sqrt((sq_err / var).mean()))

    metrics: Dict[str, Any] = {
        "model_name": prediction.model_name,
        "horizon": h,
        "overall_state_mse": float(sq_err.mean()),
        "overall_state_mae": float(abs_err.mean()),
        "horizon_1_mse": per_horizon_mse[0],
        "horizon_final_mse": per_horizon_mse[-1],
        "per_horizon_mse": per_horizon_mse,
        "mean_predictive_std": float(std.mean()),
        "gaussian_nll": nll,
        "normalized_z_rms": z_rms,
    }

    if target_forces is not None and prediction.predicted_forces is not None:
        tf = np.asarray(target_forces, dtype=np.float64)
        pf = np.asarray(prediction.predicted_forces, dtype=np.float64)
        metrics["force_prediction_mse"] = float(((pf - tf) ** 2).mean())
    else:
        metrics["force_prediction_mse"] = "NOT_IMPLEMENTED_OR_UNAVAILABLE"

    if target_modes is not None and prediction.predicted_modes is not None:
        tm = np.asarray(target_modes, dtype=np.int64)
        pm = np.argmax(prediction.predicted_modes, axis=-1)
        metrics["mode_classification_accuracy"] = float((pm == tm).mean())
    else:
        metrics["mode_classification_accuracy"] = "UNAVAILABLE"

    return metrics


@dataclass(frozen=True)
class Experiment01Manifest:
    """Reproducibility manifest for every Experiment 01 training or evaluation run."""

    experiment_id: str
    model_name: str
    dataset_version: str
    dataset_manifest_sha256: str
    split_counts: Dict[str, int]
    random_seed: int
    software_versions: Dict[str, str]
    training_params: Dict[str, Any]
    evaluation_params: Dict[str, Any]
    checkpoint_ref: Optional[str] = None
    limitations: Tuple[str, ...] = (
        "wrench_6d and tactile_sensor remain NOT_IMPLEMENTED until wired in live runtime.",
        "Acceptance thresholds marked TBD until initial live trajectories are collected.",
    )
    schema_version: str = EXP01_SCHEMA_VERSION
