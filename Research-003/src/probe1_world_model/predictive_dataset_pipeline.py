"""HOROS PROBE-1 — Phase 2 Real Dataset-to-Window, Training & Evaluation Pipeline.

Implements:
- Read-only loading of real verified Isaac Sim episodes (both ``p16_nominal_approach_*.json``
  and ``ep_pilot_0000_telemetry.json`` schemas) into ``probe1_unified_embodied_v1.0`` records
  with SHA-256 provenance manifests.
- Strict causal windowing and episode-level disjoint train/val/test split auditing.
- Fit-on-train-only ``StateNormalizer`` (zero validation/test leakage).
- Heteroscedastic Gaussian NLL training, validation, checkpointing (with SHA-256), and
  held-out evaluation vs ``persistence`` and ``constant_velocity`` baselines across horizons
  ``(1, 3, 5, 10, 20)`` including empirical 1-sigma / 2-sigma uncertainty calibration.
- Fail-closed governance gates: training and checkpoint persistence are blocked unless
  ``training_permitted == 1``, ``execution_authorized == 1`` (and ``persistence_enabled == 1``
  for checkpoint writes).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from probe1_world_model.franka_hctt_world_model import (
    FrankaHCTTWorldModel,
    load_franka_hctt_checkpoint,
    save_franka_hctt_checkpoint,
)
from probe1_world_model.franka_task_contract import (
    FRANKA_HISTORY_HORIZON,
    FRANKA_MAX_FUTURE_HORIZON,
    FRANKA_PREDICTION_HORIZONS,
)
from probe1_world_model.unified_embodied_contract import (
    UNIFIED_CONTRACT_VERSION,
    UNIFIED_COORDINATE_FRAME,
    UNIFIED_UNITS,
    WALL_FILTER_NAMES,
    EmbodimentSpec,
    UnifiedEpisodeRecord,
    adapt_franka_step_to_unified,
)
from probe1_world_model.unified_hctt_bridge import (
    UnifiedCausalWindow,
    adapt_windows_to_franka_hctt_batch,
    audit_episode_split_isolation,
    build_unified_causal_windows,
    evaluate_multistep_predictions,
    predict_constant_velocity_baseline,
    predict_persistence_baseline,
)

FRANKA_7DOF_EMBODIMENT = EmbodimentSpec(
    embodiment_id="franka_panda_7dof",
    dof=7,
    joint_names=tuple(f"panda_joint{i + 1}" for i in range(7)),
    end_effector_frame="panda_hand",
)

# Normal-distribution reference coverage probabilities
GAUSSIAN_1SIGMA_REF = 0.6826894921370859
GAUSSIAN_2SIGMA_REF = 0.9544997361036416


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_training_authorized(config: Mapping[str, Any]) -> None:
    """Fail closed for offline model training ONLY.

    Strictly separates permissions:
    - ``training_permitted == 1``: permits model training updates.
    - ``offline_training_authorized == 1``: authorizes local offline training only.
    - ``execution_authorized == 0``: MUST remain disabled so offline training can never
      authorize physical robot motion or live simulator execution.
    """
    if int(config.get("execution_authorized", 0)) != 0:
        raise PermissionError(
            "Offline training forbids execution_authorized != 0: "
            "physical robot and live simulator execution must remain unauthorized."
        )
    if int(config.get("training_permitted", 0)) != 1:
        raise PermissionError("Training blocked: training_permitted != 1.")
    if int(config.get("offline_training_authorized", 0)) != 1:
        raise PermissionError("Training blocked: offline_training_authorized != 1.")


def assert_persistence_authorized(config: Mapping[str, Any]) -> None:
    """Fail closed unless explicit owner persistence flag is enabled."""
    if int(config.get("persistence_enabled", 0)) != 1:
        raise PermissionError("Checkpoint persistence blocked: persistence_enabled != 1.")


def verify_reproducibility_preconditions(
    *,
    config_path: Path,
    expected_config_sha256: str,
    manifest: Mapping[str, Any],
    expected_manifest_sha256: str,
    expected_num_episodes: int,
    split_windows: Mapping[str, Sequence[Any]],
    expected_split_counts: Mapping[str, int],
    model_arch: Mapping[str, Any],
    expected_param_count: int,
    output_dir: Path,
) -> Dict[str, Any]:
    """Fail closed before creating any output directory if any pinned invariant differs."""
    actual_cfg_sha = _sha256_file(config_path)
    if actual_cfg_sha.lower() != expected_config_sha256.lower():
        raise ValueError(
            f"Config SHA-256 mismatch: expected {expected_config_sha256}, got {actual_cfg_sha}."
        )
    actual_manifest_sha = str(manifest.get("manifest_sha256", ""))
    if actual_manifest_sha.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            f"Dataset manifest SHA-256 mismatch: expected {expected_manifest_sha256}, got {actual_manifest_sha}."
        )
    actual_num_eps = int(manifest.get("num_episodes", -1))
    if actual_num_eps != expected_num_episodes:
        raise ValueError(
            f"Episode count mismatch: expected {expected_num_episodes}, got {actual_num_eps}."
        )
    for split_name, expected_count in expected_split_counts.items():
        actual_count = len(split_windows.get(split_name, ()))
        if actual_count != int(expected_count):
            raise ValueError(
                f"Split {split_name!r} window count mismatch: expected {expected_count}, got {actual_count}."
            )
    probe_model = FrankaHCTTWorldModel(
        d_model=int(model_arch.get("d_model", 256)),
        num_layers=int(model_arch.get("num_layers", 4)),
        num_heads=int(model_arch.get("num_heads", 4)),
        d_head=int(model_arch.get("d_head", 64)),
        ffn_mult=int(model_arch.get("ffn_mult", 4)),
        dropout=float(model_arch.get("dropout", 0.0)),
    )
    actual_params = sum(p.numel() for p in probe_model.parameters())
    if actual_params != expected_param_count:
        raise ValueError(
            f"Model parameter count mismatch: expected {expected_param_count}, got {actual_params}."
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}"
        )
    return {
        "config_sha256": actual_cfg_sha,
        "manifest_sha256": actual_manifest_sha,
        "num_episodes": actual_num_eps,
        "split_counts": {k: len(split_windows.get(k, ())) for k in expected_split_counts},
        "param_count": actual_params,
        "output_dir_absent": True,
    }


def load_real_episode_to_unified(
    json_path: Path,
    *,
    episode_id: Optional[str] = None,
    default_dt_s: float = 0.01,
) -> Tuple[UnifiedEpisodeRecord, Dict[str, Any]]:
    """Load one verified Isaac Sim episode JSON into ``probe1_unified_embodied_v1.0``.

    Supports:
    - ``p16_nominal_approach_*.json`` (``telemetry_frames`` list, native ``dq_rad_s`` & ``timestamp_ns``)
    - ``ep_pilot_0000_telemetry.json`` (``frames`` list, finite-diff ``dq`` at ``default_dt_s``)

    Never fabricates missing ``friction_forces_w`` or ``wrench_6d``.
    """
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Episode file not found: {path}")

    raw_bytes = path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))

    steps = []
    if isinstance(payload.get("telemetry_frames"), list) and payload["telemetry_frames"]:
        schema_kind = "p16_telemetry_frames"
        ep_id = episode_id or str(payload.get("episode_id") or path.stem)
        dt_s = float(payload.get("physics_dt_s", 0.002)) * float(payload.get("decimation", 5))
        tf = payload["telemetry_frames"]
        cf_nonzero = 0
        wrench_present = 0
        for fr in tf:
            cf = fr.get("contact_force_n")
            if cf is not None and any(abs(float(x)) > 1e-6 for x in cf):
                cf_nonzero += 1
            if fr.get("wrench_6d") is not None:
                wrench_present += 1
            step_dict: Dict[str, Any] = {
                "control_step_idx": int(fr["control_step_idx"]),
                "timestamp_ns": int(fr["timestamp_ns"]),
                "control_dt_s": dt_s,
                "q_rad": fr["q_rad"],
                "dq_rad_s": fr["dq_rad_s"],
                "q_target_rad": fr["q_target_rad"],
                "peg_tip_position_m": fr.get("peg_tip_position_m"),
                "peg_tip_velocity_m_s": fr.get("peg_tip_velocity_m_s"),
                "hole_relative_position_m": fr.get("hole_relative_position_m"),
            }
            # Preserve per-filter vectors only when actually present; never fabricate
            if fr.get("per_filter_vectors_n") is not None:
                step_dict["per_filter_vectors_n"] = fr["per_filter_vectors_n"]
            if fr.get("per_filter_friction_vectors_n") is not None:
                step_dict["per_filter_friction_vectors_n"] = fr["per_filter_friction_vectors_n"]
            steps.append(adapt_franka_step_to_unified(step_dict))
        dq_estimated = False
        aggregate_contact_nonzero = cf_nonzero
        wrench_6d_present_frames = wrench_present
    elif isinstance(payload.get("frames"), list) and payload["frames"]:
        schema_kind = "smoke_frames"
        ep_id = episode_id or f"{path.parent.parent.name}_{payload.get('episode_id', path.stem)}"
        dt_s = float(default_dt_s)
        frames = payload["frames"]
        q_arr = np.asarray([fr["q_current"] for fr in frames], dtype=np.float64)
        dq_arr = np.zeros_like(q_arr)
        dq_arr[1:] = (q_arr[1:] - q_arr[:-1]) / dt_s
        for idx, fr in enumerate(frames):
            step_idx = int(fr.get("step_idx", idx))
            step_dict = {
                "control_step_idx": step_idx,
                "timestamp_ns": (step_idx + 1) * int(round(dt_s * 1e9)),
                "control_dt_s": dt_s,
                "q_rad": fr["q_current"],
                "dq_rad_s": dq_arr[idx].tolist(),
                "q_target_rad": fr["q_target"],
                "peg_tip_velocity_m_s": fr.get("peg_tip_velocity_m_s"),
            }
            steps.append(adapt_franka_step_to_unified(step_dict))
        dq_estimated = True
        aggregate_contact_nonzero = 0
        wrench_6d_present_frames = 0
    else:
        raise ValueError(f"Unsupported episode JSON schema in {path}")

    record = UnifiedEpisodeRecord(
        contract_version=UNIFIED_CONTRACT_VERSION,
        episode_id=ep_id,
        embodiment=FRANKA_7DOF_EMBODIMENT,
        units=dict(UNIFIED_UNITS),
        coordinate_frame=UNIFIED_COORDINATE_FRAME,
        filter_names=WALL_FILTER_NAMES,
        observable_steps=tuple(steps),
    )
    dts = [
        (steps[i].timestamp_ns - steps[i - 1].timestamp_ns) * 1e-9
        for i in range(1, len(steps))
    ]
    dt_min_s = float(min(dts)) if dts else dt_s
    dt_max_s = float(max(dts)) if dts else dt_s
    uniform_dt = bool(dts and (dt_max_s - dt_min_s) <= 1e-6)
    dq_source = "finite_difference_derived" if dq_estimated else "native_simulator"
    meta: Dict[str, Any] = {
        "episode_id": ep_id,
        "source_path": str(path),
        "source_sha256": file_sha256,
        "file_size_bytes": len(raw_bytes),
        "schema_kind": schema_kind,
        "source_type": "simulator_generated",
        "num_steps": len(steps),
        "dt_s": dt_s,
        "dt_min_s": dt_min_s,
        "dt_max_s": dt_max_s,
        "uniform_dt": uniform_dt,
        "dq_is_estimated": dq_estimated,
        "dq_source": dq_source,
        "dq_unit": "rad/s",
        "aggregate_contact_nonzero_frames": aggregate_contact_nonzero,
        "per_filter_normal_available": bool(any(s.masks.contact_normal_force_w for s in steps)),
        "per_filter_friction_available": bool(any(s.masks.contact_friction_force_w for s in steps)),
        "wrench_6d_present_frames": wrench_6d_present_frames,
    }
    return record, meta


def validate_velocity_contract(
    episode_metas: Sequence[Mapping[str, Any]],
    *,
    require_native_dq: bool = False,
    allow_mixed_sources: bool = False,
    expected_dq_unit: str = "rad/s",
) -> Dict[str, Any]:
    """Validate velocity provenance, units, and timestamp consistency across episodes."""
    if not episode_metas:
        raise ValueError("episode_metas must be non-empty.")
    sources = set()
    issues: List[str] = []
    for meta in episode_metas:
        eid = str(meta.get("episode_id", "<unknown>"))
        unit = meta.get("dq_unit")
        if unit != expected_dq_unit:
            raise ValueError(f"{eid}: dq_unit mismatch (expected {expected_dq_unit!r}, got {unit!r}).")
        src = meta.get("dq_source")
        if src not in ("native_simulator", "finite_difference_derived"):
            raise ValueError(f"{eid}: missing or unknown dq_source {src!r}.")
        if float(meta.get("dt_min_s", 0.0)) <= 0.0:
            raise ValueError(f"{eid}: invalid non-positive timestamp interval dt_min_s={meta.get('dt_min_s')!r}.")
        if require_native_dq and src != "native_simulator":
            issues.append(f"{eid}: requires native_simulator dq, got {src}")
        sources.add(src)
    if not allow_mixed_sources and len(sources) > 1:
        raise ValueError(f"Mixed velocity sources rejected: {sorted(sources)}. Do not silently mix native and finite-diff dq.")
    if issues:
        raise ValueError("Velocity contract violation(s): " + "; ".join(issues))
    return {"sources": sorted(sources), "dq_unit": expected_dq_unit, "allow_mixed_sources": allow_mixed_sources, "valid": True}


def classify_dataset_eligibility(
    records: Sequence[UnifiedEpisodeRecord],
    episode_metas: Sequence[Mapping[str, Any]],
    *,
    near_duplicate_q_rmse_threshold: float = 0.05,
    require_native_dq: bool = False,
) -> Dict[str, Any]:
    """Audit episode diversity, near-duplicates, velocity provenance, and eligibility."""
    if len(records) != len(episode_metas):
        raise ValueError("records and episode_metas must have equal length.")
    meta_by_id = {str(m["episode_id"]): m for m in episode_metas}
    q_map: Dict[str, np.ndarray] = {}
    per_episode: List[Dict[str, Any]] = []
    for rec in records:
        m = meta_by_id[rec.episode_id]
        q = np.asarray([s.joint_pos_rad for s in rec.observable_steps], dtype=np.float64)
        dq = np.asarray([s.joint_vel_rad_s for s in rec.observable_steps], dtype=np.float64)
        dt = float(m["dt_s"])
        ddq = np.diff(dq, axis=0) / dt if len(dq) > 1 else np.zeros((1, 7), dtype=np.float64)
        q_map[rec.episode_id] = q
        dq_src = str(m["dq_source"])
        cf_nz = int(m.get("aggregate_contact_nonzero_frames", 0))
        if require_native_dq and dq_src != "native_simulator":
            status = "INELIGIBLE_DERIVED_DQ"
            reason = "Finite-differenced dq incompatible with native_simulator requirement."
        elif dq_src != "native_simulator":
            status = "ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ"
            reason = "Uses finite-differenced dq; do not mix with native_simulator dq episodes."
        elif cf_nz > 0 and not m.get("per_filter_friction_available", False):
            status = "ELIGIBLE_NATIVE_DQ_NO_FRICTION"
            reason = "Native dq present; aggregate contact present but per-filter friction/wrench_6d masked False."
        else:
            status = "ELIGIBLE_PRIMARY"
            reason = "Native dq with valid timestamps."
        per_episode.append({
            "episode_id": rec.episode_id,
            "source_type": m.get("source_type", "simulator_generated"),
            "dq_source": dq_src,
            "uniform_dt": bool(m.get("uniform_dt", True)),
            "num_steps": int(m["num_steps"]),
            "q_min": float(q.min()),
            "q_max": float(q.max()),
            "dq_abs_max": float(np.abs(dq).max()),
            "ddq_abs_max": float(np.abs(ddq).max()),
            "contact_nonzero_frames": cf_nz,
            "per_filter_friction_available": bool(m.get("per_filter_friction_available", False)),
            "wrench_6d_present_frames": int(m.get("wrench_6d_present_frames", 0)),
            "eligibility": status,
            "reason": reason,
        })

    near_duplicates: List[Dict[str, Any]] = []
    ids = [r.episode_id for r in records]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            qi, qj = q_map[ids[i]], q_map[ids[j]]
            if qi.shape == qj.shape:
                rmse = float(np.sqrt(np.mean((qi - qj) ** 2)))
                if rmse < near_duplicate_q_rmse_threshold:
                    near_duplicates.append({
                        "episode_a": ids[i],
                        "episode_b": ids[j],
                        "q_rmse_rad": rmse,
                    })
    return {
        "independent_episode_count": len(records),
        "near_duplicate_q_rmse_threshold_rad": near_duplicate_q_rmse_threshold,
        "near_duplicates": near_duplicates,
        "per_episode": per_episode,
        "sources_present": sorted({str(m["dq_source"]) for m in episode_metas}),
    }


def compute_const_vel_prior(
    hist_states: torch.Tensor,
    dt_s: float,
    future_horizon: int,
) -> torch.Tensor:
    """Strictly causal constant-velocity rollout anchor from last history state (B, H_fut, 14)."""
    if hist_states.ndim != 3 or hist_states.shape[-1] != 14:
        raise ValueError(f"hist_states must have shape (B, H, 14), got {tuple(hist_states.shape)}.")
    if future_horizon < 1:
        raise ValueError(f"future_horizon must be >= 1, got {future_horizon}.")
    q0 = hist_states[:, -1, :7]
    dq0 = hist_states[:, -1, 7:14]
    steps = torch.arange(1, future_horizon + 1, dtype=hist_states.dtype, device=hist_states.device).view(1, future_horizon, 1)
    q_prior = q0.unsqueeze(1) + dq0.unsqueeze(1) * (steps * float(dt_s))
    dq_prior = dq0.unsqueeze(1).expand(-1, future_horizon, -1)
    return torch.cat([q_prior, dq_prior], dim=-1)


def apply_prediction_mode(
    pred_raw_si: torch.Tensor,
    hist_states: torch.Tensor,
    *,
    prediction_mode: str = "direct",
    dt_s: float = 0.01,
) -> torch.Tensor:
    """Apply ``direct`` or ``residual_const_vel`` prediction formulation in SI units."""
    if prediction_mode == "direct":
        return pred_raw_si
    if prediction_mode == "residual_const_vel":
        prior = compute_const_vel_prior(hist_states, dt_s=dt_s, future_horizon=pred_raw_si.shape[1])
        return prior + pred_raw_si
    raise ValueError(f"Unsupported prediction_mode: {prediction_mode!r}. Expected 'direct' or 'residual_const_vel'.")


def weighted_gaussian_nll_loss(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
    *,
    horizon_weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Diagonal Gaussian NLL with optional positive per-horizon weights."""
    logvar = torch.clamp(pred_logvar, min=-10.0, max=6.0)
    elem = 0.5 * (logvar + ((target - pred_mean) ** 2) * torch.exp(-logvar) + math.log(2.0 * math.pi))
    if horizon_weights is None:
        return torch.mean(elem)
    if len(horizon_weights) != pred_mean.shape[1]:
        raise ValueError(f"horizon_weights length {len(horizon_weights)} != horizon {pred_mean.shape[1]}.")
    w = torch.as_tensor(horizon_weights, dtype=pred_mean.dtype, device=pred_mean.device)
    if not bool((w > 0).all().item()):
        raise ValueError("All horizon_weights must be strictly positive.")
    w = w / w.sum()
    per_h = elem.mean(dim=(0, 2))
    return torch.sum(w * per_h)


@dataclass
class EarlyStoppingTracker:
    """Stateful validation-NLL early stopping and best-epoch tracker (no I/O)."""

    patience: int
    min_delta: float = 0.0
    best_value: float = float("inf")
    best_epoch: int = -1
    bad_epochs: int = 0
    should_stop: bool = False

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}.")
        if self.min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {self.min_delta}.")

    def update(self, epoch: int, value: float) -> bool:
        """Record one epoch's validation loss; returns True iff this epoch is a new best."""
        if not math.isfinite(value):
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
            return False
        if value < (self.best_value - self.min_delta):
            self.best_value = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return False


def build_dataset_manifest(
    episode_paths: Sequence[Path],
    *,
    history_horizon: int = FRANKA_HISTORY_HORIZON,
    future_horizon: int = FRANKA_MAX_FUTURE_HORIZON,
    episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[UnifiedEpisodeRecord], Dict[str, Any]]:
    """Load multiple verified episodes and produce a SHA-256 dataset manifest."""
    if episode_ids is not None and len(episode_ids) != len(episode_paths):
        raise ValueError("episode_ids length must match episode_paths length.")
    records: List[UnifiedEpisodeRecord] = []
    entries: List[Dict[str, Any]] = []
    total_steps = 0
    total_windows = 0

    for i, path in enumerate(episode_paths):
        ep_id = episode_ids[i] if episode_ids is not None else None
        rec, meta = load_real_episode_to_unified(path, episode_id=ep_id)
        n_win = max(0, len(rec.observable_steps) - history_horizon - future_horizon + 1)
        meta["num_causal_windows"] = n_win
        records.append(rec)
        entries.append(meta)
        total_steps += len(rec.observable_steps)
        total_windows += n_win

    manifest_hash = hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest: Dict[str, Any] = {
        "schema_version": "probe1_phase2_dataset_manifest_v1.0",
        "contract_version": UNIFIED_CONTRACT_VERSION,
        "history_horizon": history_horizon,
        "future_horizon": future_horizon,
        "num_episodes": len(entries),
        "total_control_steps": total_steps,
        "total_causal_windows": total_windows,
        "manifest_sha256": manifest_hash,
        "episodes": entries,
    }
    return records, manifest


def split_episodes_to_windows(
    records: Sequence[UnifiedEpisodeRecord],
    *,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
    history_horizon: int = FRANKA_HISTORY_HORIZON,
    future_horizon: int = FRANKA_MAX_FUTURE_HORIZON,
    episode_metas: Optional[Sequence[Mapping[str, Any]]] = None,
    enforce_velocity_contract: bool = False,
    require_native_dq: bool = False,
    allow_mixed_sources: bool = False,
    near_duplicate_q_rmse_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Build strictly disjoint episode-level train/val/test causal window splits.

    When ``enforce_velocity_contract=True``, requires ``episode_metas`` and enforces
    velocity provenance consistency (preventing silent mixing of native and derived
    ``dq``), eligibility classification, and optional cross-split near-duplicate checks
    before constructing any training windows.
    """
    audit = audit_episode_split_isolation(train_ids, val_ids, test_ids)
    if not audit["split_clean"]:
        raise ValueError(f"Episode split leakage detected: {audit['overlaps']}")

    by_id: Dict[str, UnifiedEpisodeRecord] = {}
    for rec in records:
        if rec.episode_id in by_id:
            raise ValueError(f"Duplicate episode_id in records: {rec.episode_id!r}")
        by_id[rec.episode_id] = rec

    selected_ids = list(train_ids) + list(val_ids) + list(test_ids)
    for eid in selected_ids:
        if eid not in by_id:
            raise KeyError(f"Split references missing episode_id {eid!r}")

    velocity_contract: Optional[Dict[str, Any]] = None
    eligibility: Optional[Dict[str, Any]] = None
    if enforce_velocity_contract:
        if episode_metas is None:
            raise ValueError("episode_metas is required when enforce_velocity_contract=True.")
        meta_by_id = {str(m["episode_id"]): m for m in episode_metas}
        missing_meta = [eid for eid in selected_ids if eid not in meta_by_id]
        if missing_meta:
            raise ValueError(f"Missing episode metadata for: {missing_meta}")
        selected_records = [by_id[eid] for eid in selected_ids]
        selected_metas = [meta_by_id[eid] for eid in selected_ids]
        velocity_contract = validate_velocity_contract(
            selected_metas,
            require_native_dq=require_native_dq,
            allow_mixed_sources=allow_mixed_sources,
        )
        dup_thresh = 0.05 if near_duplicate_q_rmse_threshold is None else float(near_duplicate_q_rmse_threshold)
        eligibility = classify_dataset_eligibility(
            selected_records,
            selected_metas,
            near_duplicate_q_rmse_threshold=dup_thresh,
            require_native_dq=require_native_dq,
        )
        if near_duplicate_q_rmse_threshold is not None:
            split_of = {eid: "train" for eid in train_ids}
            split_of.update({eid: "val" for eid in val_ids})
            split_of.update({eid: "test" for eid in test_ids})
            cross_dups = [
                d for d in eligibility["near_duplicates"]
                if split_of.get(d["episode_a"]) != split_of.get(d["episode_b"])
            ]
            if cross_dups:
                raise ValueError(f"Cross-split near-duplicate leakage detected: {cross_dups}")

    splits: Dict[str, List[UnifiedCausalWindow]] = {}
    for split_name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        wins: List[UnifiedCausalWindow] = []
        for eid in ids:
            wins.extend(
                build_unified_causal_windows(
                    by_id[eid],
                    history_horizon=history_horizon,
                    future_horizon=future_horizon,
                )
            )
        splits[split_name] = wins

    result: Dict[str, Any] = {"splits": splits, "audit": audit}
    if velocity_contract is not None:
        result["velocity_contract"] = velocity_contract
    if eligibility is not None:
        result["eligibility"] = eligibility
    return result


@dataclass(frozen=True)
class StateNormalizer:
    """Z-score normalizer fit strictly on training-split states."""

    mean: np.ndarray  # (14,) float32
    std: np.ndarray   # (14,) float32

    @classmethod
    def fit_on_train(cls, hist_states: torch.Tensor, eps: float = 1e-6) -> "StateNormalizer":
        flat = hist_states.detach().cpu().numpy().reshape(-1, hist_states.shape[-1]).astype(np.float64)
        mean = flat.mean(axis=0)
        std = np.maximum(flat.std(axis=0), eps)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def normalize(self, states: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=states.dtype, device=states.device)
        std = torch.as_tensor(self.std, dtype=states.dtype, device=states.device)
        return (states - mean) / std

    def denormalize(self, states_norm: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=states_norm.dtype, device=states_norm.device)
        std = torch.as_tensor(self.std, dtype=states_norm.dtype, device=states_norm.device)
        return states_norm * std + mean

    def denormalize_logvar(self, logvar_norm: torch.Tensor) -> torch.Tensor:
        std = torch.as_tensor(self.std, dtype=logvar_norm.dtype, device=logvar_norm.device)
        return logvar_norm + 2.0 * torch.log(std)

    def to_dict(self) -> Dict[str, List[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StateNormalizer":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


def gaussian_nll_loss(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Mean heteroscedastic diagonal Gaussian NLL in SI or normalized units."""
    logvar = torch.clamp(pred_logvar, min=-10.0, max=6.0)
    inv_var = torch.exp(-logvar)
    return 0.5 * torch.mean(logvar + ((target - pred_mean) ** 2) * inv_var + math.log(2.0 * math.pi))


def compute_calibration_metrics(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
    *,
    horizons: Sequence[int] = FRANKA_PREDICTION_HORIZONS,
) -> Dict[str, Any]:
    """Compute per-horizon RMSE, Gaussian NLL, and empirical 1-sigma / 2-sigma coverage."""
    if pred_mean.shape != target.shape or pred_logvar.shape != target.shape:
        raise ValueError("pred_mean, pred_logvar, and target must share identical shapes.")
    h_max = pred_mean.shape[1]
    std = torch.exp(0.5 * torch.clamp(pred_logvar, min=-10.0, max=6.0))
    abs_err = torch.abs(target - pred_mean)

    per_horizon: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        if h > h_max:
            continue
        idx = h - 1
        pm = pred_mean[:, idx, :]
        plv = pred_logvar[:, idx, :]
        tg = target[:, idx, :]
        sd = std[:, idx, :]
        ae = abs_err[:, idx, :]

        cov_1 = float((ae <= sd).float().mean().item())
        cov_2 = float((ae <= 2.0 * sd).float().mean().item())
        nll = float(gaussian_nll_loss(pm, plv, tg).item())
        q_rmse = float(torch.sqrt(torch.mean((pm[:, :7] - tg[:, :7]) ** 2)).item())
        dq_rmse = float(torch.sqrt(torch.mean((pm[:, 7:14] - tg[:, 7:14]) ** 2)).item())
        per_horizon[f"h{h}"] = {
            "q_rmse_rad": q_rmse,
            "dq_rmse_rad_s": dq_rmse,
            "gaussian_nll": nll,
            "mean_std": float(sd.mean().item()),
            "coverage_1sigma": cov_1,
            "coverage_1sigma_gap": cov_1 - GAUSSIAN_1SIGMA_REF,
            "coverage_2sigma": cov_2,
            "coverage_2sigma_gap": cov_2 - GAUSSIAN_2SIGMA_REF,
        }
    return {
        "horizons_evaluated": list(per_horizon.keys()),
        "gaussian_1sigma_ref": GAUSSIAN_1SIGMA_REF,
        "gaussian_2sigma_ref": GAUSSIAN_2SIGMA_REF,
        "per_horizon": per_horizon,
    }


def _evaluate_model_and_baselines(
    model: FrankaHCTTWorldModel,
    batch: Mapping[str, Any],
    normalizer: StateNormalizer,
    *,
    dt_s: float,
    horizons: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    h_states = batch["hist_states"].to(device)
    h_mask = batch["hist_mask"].to(device)
    f_actions = batch["future_actions"].to(device)
    f_mask = batch["future_action_mask"].to(device)
    h_prev = batch["hist_prev_actions"].to(device)
    h_wmask = batch["hist_wrench_mask"].to(device)
    t_states = batch["target_states"].to(device)

    with torch.no_grad():
        out = model.forward(
            normalizer.normalize(h_states),
            h_mask,
            f_actions,
            f_mask,
            hist_prev_actions=h_prev,
            hist_wrenches=None,
            hist_wrench_mask=h_wmask,
        )
        pred_si = normalizer.denormalize(out["pred_next_states"])
        logvar_si = normalizer.denormalize_logvar(out["pred_state_logvar"])

    pers = predict_persistence_baseline(h_states, f_actions.shape[1])
    cvel = predict_constant_velocity_baseline(h_states, dt_s=dt_s, future_horizon=f_actions.shape[1])

    return {
        "hctt_state_metrics": evaluate_multistep_predictions(pred_si, t_states, horizons=horizons),
        "hctt_calibration": compute_calibration_metrics(pred_si, logvar_si, t_states, horizons=horizons),
        "baseline_persistence": evaluate_multistep_predictions(pers, t_states, horizons=horizons),
        "baseline_constant_velocity": evaluate_multistep_predictions(cvel, t_states, horizons=horizons),
        "wrench_6d_used": bool(out["optional_signal_availability"]["hist_wrenches"]),
    }


def train_franka_hctt_predictive(
    train_windows: Sequence[UnifiedCausalWindow],
    val_windows: Sequence[UnifiedCausalWindow],
    test_windows: Sequence[UnifiedCausalWindow],
    config: Mapping[str, Any],
    *,
    checkpoint_path: Optional[Path] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Reproducible seeded training, validation, checkpointing, and held-out evaluation.

    Strictly fail-closed: requires ``training_permitted == 1``,
    ``offline_training_authorized == 1``, and ``execution_authorized == 0``.
    Checkpoint writes additionally require ``persistence_enabled == 1``.
    """
    assert_training_authorized(config)
    if checkpoint_path is not None:
        assert_persistence_authorized(config)

    seed = int(config.get("seed", 3402026))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    train_batch = adapt_windows_to_franka_hctt_batch(train_windows, device="cpu")
    val_batch = adapt_windows_to_franka_hctt_batch(val_windows, device="cpu")
    test_batch = adapt_windows_to_franka_hctt_batch(test_windows, device="cpu")

    # Fit normalizer strictly on training split only
    normalizer = StateNormalizer.fit_on_train(train_batch["hist_states"])

    arch = config.get("model_arch", {})
    model = FrankaHCTTWorldModel(
        d_model=int(arch.get("d_model", 256)),
        num_layers=int(arch.get("num_layers", 4)),
        num_heads=int(arch.get("num_heads", 4)),
        d_head=int(arch.get("d_head", 64)),
        ffn_mult=int(arch.get("ffn_mult", 4)),
        dropout=float(arch.get("dropout", 0.0)),
    ).to(dev)

    epochs = int(config.get("epochs", 20))
    batch_size = int(config.get("batch_size", 32))
    lr = float(config.get("learning_rate", 3e-4))
    weight_decay = float(config.get("weight_decay", 1e-4))
    grad_clip = float(config.get("grad_clip_norm", 1.0))
    dt_s = float(config.get("dt_s", 0.01))
    horizons = tuple(int(h) for h in config.get("prediction_horizons", FRANKA_PREDICTION_HORIZONS))
    prediction_mode = str(config.get("prediction_mode", "direct"))
    horizon_weights = config.get("horizon_weights")
    es_patience = config.get("early_stopping_patience")
    es_min_delta = float(config.get("early_stopping_min_delta", 0.0))
    tracker = EarlyStoppingTracker(patience=int(es_patience), min_delta=es_min_delta) if es_patience is not None else None

    ds = TensorDataset(
        normalizer.normalize(train_batch["hist_states"]),
        train_batch["hist_mask"],
        train_batch["future_actions"],
        train_batch["future_action_mask"],
        train_batch["hist_prev_actions"],
        train_batch["hist_wrench_mask"],
        normalizer.normalize(train_batch["target_states"]),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_nll = float("inf")
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = -1
    history: List[Dict[str, float]] = []

    val_h_norm = normalizer.normalize(val_batch["hist_states"]).to(dev)
    val_t_norm = normalizer.normalize(val_batch["target_states"]).to(dev)
    val_h_mask = val_batch["hist_mask"].to(dev)
    val_f_act = val_batch["future_actions"].to(dev)
    val_f_mask = val_batch["future_action_mask"].to(dev)
    val_h_prev = val_batch["hist_prev_actions"].to(dev)
    val_h_wmask = val_batch["hist_wrench_mask"].to(dev)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for h_s, h_m, f_a, f_m, h_p, h_wm, t_s in loader:
            optimizer.zero_grad(set_to_none=True)
            out = model.forward(
                h_s.to(dev),
                h_m.to(dev),
                f_a.to(dev),
                f_m.to(dev),
                hist_prev_actions=h_p.to(dev),
                hist_wrenches=None,
                hist_wrench_mask=h_wm.to(dev),
            )
            pred_t = out["pred_next_states"]
            if prediction_mode == "residual_const_vel":
                h_si = normalizer.denormalize(h_s.to(dev))
                pred_si = apply_prediction_mode(normalizer.denormalize(pred_t), h_si, prediction_mode=prediction_mode, dt_s=dt_s)
                pred_t = normalizer.normalize(pred_si)
            loss = weighted_gaussian_nll_loss(pred_t, out["pred_state_logvar"], t_s.to(dev), horizon_weights=horizon_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            v_out = model.forward(
                val_h_norm,
                val_h_mask,
                val_f_act,
                val_f_mask,
                hist_prev_actions=val_h_prev,
                hist_wrenches=None,
                hist_wrench_mask=val_h_wmask,
            )
            v_pred_t = v_out["pred_next_states"]
            if prediction_mode == "residual_const_vel":
                v_pred_si = apply_prediction_mode(normalizer.denormalize(v_pred_t), val_batch["hist_states"].to(dev), prediction_mode=prediction_mode, dt_s=dt_s)
                v_pred_t = normalizer.normalize(v_pred_si)
            val_nll = float(weighted_gaussian_nll_loss(v_pred_t, v_out["pred_state_logvar"], val_t_norm, horizon_weights=horizon_weights).item())

        train_nll = train_loss_sum / max(1, n_batches)
        history.append({"epoch": float(epoch), "train_nll_norm": train_nll, "val_nll_norm": val_nll})
        is_best = tracker.update(epoch, val_nll) if tracker is not None else (val_nll < best_val_nll)
        if is_best:
            best_val_nll = val_nll
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if tracker is not None and tracker.should_stop:
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    ckpt_info: Optional[Dict[str, Any]] = None
    if checkpoint_path is not None:
        saved = save_franka_hctt_checkpoint(
            checkpoint_path,
            model,
            normalizer_state=normalizer.to_dict(),
            metadata={
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_nll_norm": best_val_nll,
                "contract_version": UNIFIED_CONTRACT_VERSION,
            },
        )
        ckpt_info = {"path": str(saved), "sha256": _sha256_file(saved)}

    val_eval = _evaluate_model_and_baselines(model, val_batch, normalizer, dt_s=dt_s, horizons=horizons, device=dev)
    test_eval = _evaluate_model_and_baselines(model, test_batch, normalizer, dt_s=dt_s, horizons=horizons, device=dev)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_nll_norm": best_val_nll,
        "history": history,
        "param_count": sum(p.numel() for p in model.parameters()),
        "checkpoint": ckpt_info,
        "val_evaluation": val_eval,
        "test_evaluation": test_eval,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    eval_windows: Sequence[UnifiedCausalWindow],
    *,
    dt_s: float = 0.01,
    horizons: Sequence[int] = FRANKA_PREDICTION_HORIZONS,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load a saved checkpoint with its train-fit normalizer and evaluate against baselines."""
    dev = torch.device(device)
    model, payload = load_franka_hctt_checkpoint(checkpoint_path, device=dev)
    norm_state = payload.get("normalizer_state")
    if norm_state is None:
        raise ValueError("Checkpoint is missing required normalizer_state.")
    normalizer = StateNormalizer.from_dict(norm_state)
    batch = adapt_windows_to_franka_hctt_batch(eval_windows, device="cpu")
    return _evaluate_model_and_baselines(model, batch, normalizer, dt_s=dt_s, horizons=horizons, device=dev)
