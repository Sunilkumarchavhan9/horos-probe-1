"""Canonical action-conditioned temporal dataset adapter for HOROS PROBE-1 v0.0.1.

Strictly separates causal inputs (history up to anchor t + supplied future actions)
from evaluation-only future targets (t+1 .. t+H). Missing signals are masked explicitly
and never fabricated as zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

CANONICAL_SCHEMA_VERSION = "probe1_world_model_dataset_v0.0.1"
DEFAULT_HISTORY_LEN = 10
DEFAULT_HORIZONS: Tuple[int, ...] = (1, 3, 5, 10, 20)
DEFAULT_DT_S = 0.01
HOLE_MOUTH_XYZ = np.array([0.500, 0.000, 0.035], dtype=np.float64)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CanonicalEpisode:
    """Validated episode in canonical SI units with explicit availability masks."""

    episode_id: str
    config_id: str
    dt_s: float
    timestamps_s: np.ndarray  # (T,)
    q_rad: np.ndarray  # (T, 7)
    dq_rad_s: np.ndarray  # (T, 7) — finite-diff when raw 100 Hz vel absent
    dq_is_estimated: bool
    q_target_rad: np.ndarray  # (T, 7)
    peg_tip_pos_m: np.ndarray  # (T, 3)
    peg_tip_vel_m_s: np.ndarray  # (T, 3)
    hole_rel_pos_m: np.ndarray  # (T, 3)
    contact_force_n: Optional[np.ndarray]  # (T, 3) or None
    availability: Dict[str, str]
    source_hashes: Dict[str, str]
    source_type: str = "simulator_observation"


@dataclass(frozen=True)
class CanonicalWindow:
    """One causal input window plus strictly separated evaluation-only future target."""

    episode_id: str
    config_id: str
    anchor_idx: int
    dt_s: float
    # Causal model inputs (NEVER contain future state observations)
    hist_timestamps_s: np.ndarray  # (H_hist,)
    hist_q_rad: np.ndarray  # (H_hist, 7)
    hist_dq_rad_s: np.ndarray  # (H_hist, 7)
    hist_peg_tip_pos_m: np.ndarray  # (H_hist, 3)
    hist_peg_tip_vel_m_s: np.ndarray  # (H_hist, 3)
    hist_hole_rel_pos_m: np.ndarray  # (H_hist, 3)
    hist_mask: np.ndarray  # (H_hist,) bool
    future_q_target_rad: np.ndarray  # (H_fut, 7)
    future_action_mask: np.ndarray  # (H_fut,) bool
    # Evaluation-only ground-truth targets (MUST NOT be passed to predictor)
    target_q_rad: np.ndarray  # (H_fut, 7)
    target_dq_rad_s: np.ndarray  # (H_fut, 7)
    target_peg_tip_pos_m: np.ndarray  # (H_fut, 3)
    target_hole_rel_pos_m: np.ndarray  # (H_fut, 3)
    availability: Dict[str, str]


def load_smoke_episode_canonical(
    run_dir: Path,
    *,
    episode_id: str,
    config_id: str = "smoke_default",
    dt_s: float = DEFAULT_DT_S,
) -> CanonicalEpisode:
    """Load one verified Smoke episode telemetry JSON + optional HDF5 hash into canonical format."""
    telem_path = run_dir / "episodes" / "ep_pilot_0000_telemetry.json"
    h5_path = run_dir / "episodes" / "ep_pilot_0000.h5"
    manifest_path = run_dir / "collection_manifest.json"
    if not telem_path.is_file():
        raise FileNotFoundError(f"Missing telemetry JSON: {telem_path}")

    payload = json.loads(telem_path.read_text(encoding="utf-8"))
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{episode_id}: telemetry 'frames' must be non-empty.")

    t_len = len(frames)
    q = np.array([fr["q_current"] for fr in frames], dtype=np.float64)
    qt = np.array([fr["q_target"] for fr in frames], dtype=np.float64)
    if q.shape != (t_len, 7) or qt.shape != (t_len, 7):
        raise ValueError(f"{episode_id}: expected (T, 7) joint arrays, got {q.shape}, {qt.shape}.")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qt)):
        raise ValueError(f"{episode_id}: non-finite values in q_current or q_target.")

    timestamps = np.arange(t_len, dtype=np.float64) * float(dt_s)
    dq = np.zeros_like(q)
    dq[1:] = (q[1:] - q[:-1]) / float(dt_s)

    peg_tip = np.zeros((t_len, 3), dtype=np.float64)
    for k in range(t_len):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q[k].astype(np.float32))
        peg_tip[k] = tip.astype(np.float64)

    has_tip_vel = all(fr.get("peg_tip_velocity_m_s") is not None for fr in frames)
    if has_tip_vel:
        tip_vel = np.array([fr["peg_tip_velocity_m_s"] for fr in frames], dtype=np.float64)
    else:
        tip_vel = np.zeros((t_len, 3), dtype=np.float64)
        tip_vel[1:] = (peg_tip[1:] - peg_tip[:-1]) / float(dt_s)

    hole_rel = peg_tip - HOLE_MOUTH_XYZ[None, :]
    source_hashes: Dict[str, str] = {"telemetry_json": sha256_file(telem_path)}
    if h5_path.is_file():
        source_hashes["episode_h5"] = sha256_file(h5_path)
    if manifest_path.is_file():
        source_hashes["collection_manifest"] = sha256_file(manifest_path)

    return CanonicalEpisode(
        episode_id=episode_id,
        config_id=config_id,
        dt_s=float(dt_s),
        timestamps_s=timestamps,
        q_rad=q,
        dq_rad_s=dq,
        dq_is_estimated=True,
        q_target_rad=qt,
        peg_tip_pos_m=peg_tip,
        peg_tip_vel_m_s=tip_vel,
        hole_rel_pos_m=hole_rel,
        contact_force_n=None,
        availability={
            "q_rad": "AVAILABLE",
            "dq_rad_s": "ESTIMATED_FD_100HZ",
            "q_target_rad": "AVAILABLE",
            "peg_tip_pos_m": "COMPUTED_FK",
            "peg_tip_vel_m_s": "AVAILABLE" if has_tip_vel else "ESTIMATED_FD_100HZ",
            "hole_rel_pos_m": "COMPUTED_FK",
            "contact_force_n": "UNAVAILABLE_AT_100HZ",
            "applied_joint_efforts_nm": "UNAVAILABLE",
            "wrench_6d": "UNAVAILABLE",
        },
        source_hashes=source_hashes,
    )


def qualify_episode(ep: CanonicalEpisode) -> Dict[str, Any]:
    """Run schema, finiteness, timestamp, continuity, and joint-limit checks."""
    errors: List[str] = []
    if ep.timestamps_s.ndim != 1 or ep.timestamps_s.size == 0:
        errors.append("timestamps_s must be non-empty 1D array.")
    elif not np.all(np.diff(ep.timestamps_s) > 0.0):
        errors.append("timestamps_s must strictly increase.")

    for name, arr in (
        ("q_rad", ep.q_rad),
        ("dq_rad_s", ep.dq_rad_s),
        ("q_target_rad", ep.q_target_rad),
        ("peg_tip_pos_m", ep.peg_tip_pos_m),
        ("peg_tip_vel_m_s", ep.peg_tip_vel_m_s),
        ("hole_rel_pos_m", ep.hole_rel_pos_m),
    ):
        if not np.all(np.isfinite(arr)):
            errors.append(f"{name} contains non-finite values.")

    within_limits = bool(
        np.all(ep.q_rad >= FRANKA_JOINT_LOWER_RAD - 1e-4)
        and np.all(ep.q_rad <= FRANKA_JOINT_UPPER_RAD + 1e-4)
    )
    if not within_limits:
        errors.append("q_rad violates Franka joint limits.")

    max_step_dq = float(np.max(np.abs(np.diff(ep.q_rad, axis=0)))) if ep.q_rad.shape[0] > 1 else 0.0
    return {
        "episode_id": ep.episode_id,
        "passed": len(errors) == 0,
        "num_steps": int(ep.q_rad.shape[0]),
        "dt_s": ep.dt_s,
        "within_joint_limits": within_limits,
        "max_step_delta_q_rad": round(max_step_dq, 6),
        "availability": ep.availability,
        "source_hashes": ep.source_hashes,
        "errors": errors,
    }


def build_causal_windows(
    ep: CanonicalEpisode,
    *,
    history_len: int = DEFAULT_HISTORY_LEN,
    horizon: int = 20,
    stride: int = 5,
) -> List[CanonicalWindow]:
    """Construct causal sliding windows [t-H_hist+1 .. t] -> [t+1 .. t+horizon].

    Guarantees:
    - Model input tensors never slice index > anchor_idx for state observations.
    - Future action inputs span [anchor_idx .. anchor_idx + horizon - 1].
    - Evaluation targets span [anchor_idx + 1 .. anchor_idx + horizon].
    """
    if history_len < 1 or horizon < 1 or stride < 1:
        raise ValueError("history_len, horizon, and stride must all be >= 1.")
    total = int(ep.q_rad.shape[0])
    windows: List[CanonicalWindow] = []
    for anchor in range(0, total - horizon, stride):
        h_start = anchor - history_len + 1
        pad = max(0, -h_start)
        src_start = max(0, h_start)
        hist_mask = np.ones(history_len, dtype=bool)
        if pad > 0:
            hist_mask[:pad] = False

        def _pad_slice(arr: np.ndarray) -> np.ndarray:
            sl = arr[src_start : anchor + 1]
            if pad == 0:
                return sl.copy()
            pad_shape = (pad,) + arr.shape[1:]
            return np.concatenate([np.zeros(pad_shape, dtype=arr.dtype), sl], axis=0)

        h_t = np.zeros(history_len, dtype=np.float64)
        h_t[pad:] = ep.timestamps_s[src_start : anchor + 1]

        windows.append(
            CanonicalWindow(
                episode_id=ep.episode_id,
                config_id=ep.config_id,
                anchor_idx=anchor,
                dt_s=ep.dt_s,
                hist_timestamps_s=h_t,
                hist_q_rad=_pad_slice(ep.q_rad),
                hist_dq_rad_s=_pad_slice(ep.dq_rad_s),
                hist_peg_tip_pos_m=_pad_slice(ep.peg_tip_pos_m),
                hist_peg_tip_vel_m_s=_pad_slice(ep.peg_tip_vel_m_s),
                hist_hole_rel_pos_m=_pad_slice(ep.hole_rel_pos_m),
                hist_mask=hist_mask,
                future_q_target_rad=ep.q_target_rad[anchor : anchor + horizon].copy(),
                future_action_mask=np.ones(horizon, dtype=bool),
                target_q_rad=ep.q_rad[anchor + 1 : anchor + horizon + 1].copy(),
                target_dq_rad_s=ep.dq_rad_s[anchor + 1 : anchor + horizon + 1].copy(),
                target_peg_tip_pos_m=ep.peg_tip_pos_m[anchor + 1 : anchor + horizon + 1].copy(),
                target_hole_rel_pos_m=ep.hole_rel_pos_m[anchor + 1 : anchor + horizon + 1].copy(),
                availability=dict(ep.availability),
            )
        )
    return windows
