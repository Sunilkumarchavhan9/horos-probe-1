"""Separate privileged target ingestion for HCTT-N (P63.2 / P63.2.1).

Joins model-visible HCTT-N episodes to privileged supervision strictly by opaque sample_id:
- Verifies manifests and SHA-256 provenance against actual target-file contents.
- Rejects compromised holdouts fail-closed.
- Supports per-contact target arrays ONLY when genuine per-contact labels exist.
- Never broadcasts global 1D contact modes into per-contact labels.
- Validates discrete labels and boolean masks before dtype conversion.
- Preserves available per-head supervision in mixed batches without fabricating zero truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .contracts import (
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_STATUS,
    CompromisedHoldoutError,
    ContractViolationError,
    HoldoutIneligibleError,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
)
from .hcttn_dataset import HCTTN_MAX_CONTACTS


def _validate_integral_labels(arr: Any, name: str, min_val: int, max_val: int) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == bool:
        if max_val > 1:
            raise ContractViolationError(f"Target '{name}' cannot be boolean for range [{min_val}, {max_val}].")
        return raw.astype(np.int64)
    if not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)):
        raise ContractViolationError(f"Target '{name}' must have numeric dtype, got {raw.dtype}.")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            raise ContractViolationError(f"Non-finite values in discrete target '{name}'.")
        if not np.all(raw == np.floor(raw)):
            raise ContractViolationError(f"Discrete target '{name}' contains non-integral values.")
    out = raw.astype(np.int64)
    if np.any((out < min_val) | (out > max_val)):
        raise ContractViolationError(f"Target '{name}' contains values outside [{min_val}, {max_val}].")
    return out


def _validate_mask_values(arr: Any, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == bool:
        return raw
    if np.issubdtype(raw.dtype, np.floating) and not np.all(np.isfinite(raw)):
        raise ContractViolationError(f"Non-finite values in mask '{name}'.")
    if not np.all((raw == 0) | (raw == 1)):
        raise ContractViolationError(f"Mask '{name}' must contain only boolean or {{0, 1}} values.")
    return raw.astype(bool)


def _validate_optional_float_array(arr: Any, expected_shape: Tuple[int, ...], name: str) -> Optional[np.ndarray]:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=np.float64)
    if out.shape != expected_shape:
        raise ContractViolationError(f"Target '{name}' expected shape {expected_shape}, got {out.shape}.")
    return out


@dataclass(frozen=True)
class HCTTNEpisodeTargets:
    """Verified supervised targets for one HCTT-N episode (strictly separate from model inputs)."""

    sample_id: str
    provenance_hash: str
    seed: Optional[int] = None
    episode_length: Optional[int] = None
    # Per-step / per-contact genuine targets (None when absent; never fabricated)
    contact_forces: Optional[np.ndarray] = None                # (T, 5, 3)
    contact_modes: Optional[np.ndarray] = None                 # (T, 5), int64 in 0..4
    time_to_slip: Optional[np.ndarray] = None                  # (T, 5)
    time_to_slip_identifiable_mask: Optional[np.ndarray] = None  # (T, 5) bool
    contact_loss_prob: Optional[np.ndarray] = None             # (T, 5) binary 0/1
    dynamic_mass: Optional[np.ndarray] = None                  # (T,)
    dynamic_mass_qualified_mask: Optional[np.ndarray] = None   # (T,) bool
    friction_estimates: Optional[np.ndarray] = None            # (T, 5)
    friction_identifiable_mask: Optional[np.ndarray] = None    # (T, 5) bool
    compliance_estimates: Optional[np.ndarray] = None          # (T, 5)
    compliance_identifiable_mask: Optional[np.ndarray] = None  # (T, 5) bool
    stability_margin: Optional[np.ndarray] = None              # (T, 1)
    recovery_feasibility: Optional[np.ndarray] = None          # (T,) int64 in 0..3
    trust_score_failure: Optional[np.ndarray] = None           # (T,) binary 0/1

    def __post_init__(self) -> None:
        lengths: Set[int] = set()
        if self.episode_length is not None:
            if int(self.episode_length) <= 0:
                raise ContractViolationError(f"episode_length must be positive, got {self.episode_length}.")
            lengths.add(int(self.episode_length))

        for name in (
            "contact_forces",
            "contact_modes",
            "time_to_slip",
            "time_to_slip_identifiable_mask",
            "contact_loss_prob",
            "dynamic_mass",
            "dynamic_mass_qualified_mask",
            "friction_estimates",
            "friction_identifiable_mask",
            "compliance_estimates",
            "compliance_identifiable_mask",
            "stability_margin",
            "recovery_feasibility",
            "trust_score_failure",
        ):
            val = getattr(self, name)
            if val is not None:
                arr = np.asarray(val)
                if arr.ndim == 0 or arr.shape[0] <= 0:
                    raise ContractViolationError(f"Target '{name}' must have positive leading length T.")
                lengths.add(int(arr.shape[0]))

        if len(lengths) > 1:
            raise ContractViolationError(
                f"Inconsistent target array lengths for sample_id='{self.sample_id}': {sorted(lengths)}."
            )
        inferred_T = next(iter(lengths)) if lengths else None
        if self.episode_length is None and inferred_T is not None:
            object.__setattr__(self, "episode_length", inferred_T)

        if self.contact_modes is not None:
            cm = _validate_integral_labels(self.contact_modes, "contact_modes", 0, 4)
            if cm.ndim != 2 or cm.shape[1] != HCTTN_MAX_CONTACTS:
                raise ContractViolationError(
                    f"contact_modes must be genuinely per-contact (T, {HCTTN_MAX_CONTACTS}), got {cm.shape}; "
                    "refusing to broadcast global modes."
                )
            object.__setattr__(self, "contact_modes", cm)
        if self.recovery_feasibility is not None:
            rf = _validate_integral_labels(self.recovery_feasibility, "recovery_feasibility", 0, 3)
            if rf.ndim != 1:
                raise ContractViolationError(f"recovery_feasibility must be 1D (T,), got {rf.shape}.")
            object.__setattr__(self, "recovery_feasibility", rf)
        if self.contact_loss_prob is not None:
            cl = _validate_integral_labels(self.contact_loss_prob, "contact_loss_prob", 0, 1)
            if cl.ndim != 2 or cl.shape[1] != HCTTN_MAX_CONTACTS:
                raise ContractViolationError(f"contact_loss_prob must have shape (T, {HCTTN_MAX_CONTACTS}), got {cl.shape}.")
            object.__setattr__(self, "contact_loss_prob", cl)
        if self.trust_score_failure is not None:
            tf = _validate_integral_labels(self.trust_score_failure, "trust_score_failure", 0, 1)
            if tf.ndim != 1:
                raise ContractViolationError(f"trust_score_failure must be 1D (T,), got {tf.shape}.")
            object.__setattr__(self, "trust_score_failure", tf)

        for mask_name in (
            "time_to_slip_identifiable_mask",
            "dynamic_mass_qualified_mask",
            "friction_identifiable_mask",
            "compliance_identifiable_mask",
        ):
            m_val = getattr(self, mask_name)
            if m_val is not None:
                object.__setattr__(self, mask_name, _validate_mask_values(m_val, mask_name))


class HCTTNAuditTargetLoader:
    """Fail-closed HCTT-N target loader keeping privileged supervision separate from inference."""

    def __init__(
        self,
        records: Optional[Sequence[HCTTNEpisodeTargets]] = None,
        manifest_path: Optional[Path | str] = None,
        audit_dir: Optional[Path | str] = None,
    ):
        self.targets_by_sample_id: Dict[str, HCTTNEpisodeTargets] = {}
        self.seen_seeds: Set[int] = set()
        self.manifest_verified: bool = False

        if manifest_path is not None:
            m_path = Path(manifest_path)
            if is_compromised_holdout_path(m_path):
                raise HoldoutIneligibleError(
                    f"Manifest '{m_path}' belongs to quarantined '{COMPROMISED_HOLDOUT_ID}' ({COMPROMISED_HOLDOUT_STATUS})."
                )
            if not m_path.is_file():
                raise ContractViolationError(f"Target manifest missing: {m_path}")
            self._load_from_manifest(m_path, Path(audit_dir) if audit_dir is not None else m_path.parent)

        if records is not None:
            # In-memory fixtures remain explicitly unverified unless loaded from a verified manifest
            for rec in records:
                self._register_record(rec)

    def _register_record(self, rec: HCTTNEpisodeTargets) -> None:
        if is_compromised_holdout_sample_id(rec.sample_id):
            raise CompromisedHoldoutError(
                f"Sample ID '{rec.sample_id}' belongs to quarantined '{COMPROMISED_HOLDOUT_ID}'."
            )
        if not rec.provenance_hash:
            raise ContractViolationError(f"Missing provenance_hash for sample_id='{rec.sample_id}'.")
        if rec.sample_id in self.targets_by_sample_id:
            raise ContractViolationError(f"Duplicate target record for sample_id='{rec.sample_id}'.")
        if rec.seed is not None:
            if rec.seed in self.seen_seeds:
                raise ContractViolationError(f"Duplicate seed {rec.seed} across target records.")
            self.seen_seeds.add(int(rec.seed))
        self.targets_by_sample_id[rec.sample_id] = rec

    def _load_from_manifest(self, manifest_path: Path, audit_dir: Path) -> None:
        if is_compromised_holdout_path(audit_dir):
            raise HoldoutIneligibleError(
                f"Audit directory '{audit_dir}' belongs to quarantined '{COMPROMISED_HOLDOUT_ID}'."
            )
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ContractViolationError("HCTT-N target manifest must be a non-empty JSON list of records.")

        all_files_verified = True
        for entry in entries:
            sid = str(entry.get("sample_id", "")).strip()
            if not sid:
                raise ContractViolationError("Manifest entry missing sample_id.")
            if is_compromised_holdout_sample_id(sid):
                raise CompromisedHoldoutError(f"Manifest contains quarantined sample_id '{sid}'.")
            prov = str(entry.get("provenance_hash", "")).strip()
            if not prov:
                raise ContractViolationError(f"Manifest entry for '{sid}' missing provenance_hash.")
            rel_file = entry.get("target_file")
            if rel_file is None:
                raise ContractViolationError(f"Manifest entry for '{sid}' missing target_file for provenance verification.")

            t_path = audit_dir / str(rel_file)
            if is_compromised_holdout_path(t_path):
                raise HoldoutIneligibleError(f"Target file '{t_path}' is quarantined.")
            if not t_path.is_file():
                raise ContractViolationError(f"Target file missing: {t_path}")

            raw_bytes = t_path.read_bytes()
            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if prov != actual_sha256:
                raise ContractViolationError(
                    f"Provenance hash mismatch for '{sid}': manifest={prov}, actual={actual_sha256}."
                )

            raw_payload = json.loads(raw_bytes.decode("utf-8"))

            if "contact_modes" in raw_payload and raw_payload["contact_modes"] is not None:
                cm_raw = np.asarray(raw_payload["contact_modes"])
                if cm_raw.ndim != 2 or cm_raw.shape[1] != HCTTN_MAX_CONTACTS:
                    raise ContractViolationError(
                        f"contact_modes must be genuinely per-contact (T, {HCTTN_MAX_CONTACTS}), got {cm_raw.shape}; "
                        "refusing to broadcast global modes."
                    )

            T = int(entry["episode_length"]) if "episode_length" in entry else None
            if T is None and "contact_forces" in raw_payload:
                T = len(raw_payload["contact_forces"])
            if T is None and "dynamic_mass" in raw_payload:
                T = len(raw_payload["dynamic_mass"])
            if T is None or T <= 0:
                raise ContractViolationError(f"Cannot determine positive episode_length for target '{sid}'.")

            rec = HCTTNEpisodeTargets(
                sample_id=sid,
                provenance_hash=prov,
                seed=int(entry["seed"]) if "seed" in entry and entry["seed"] is not None else None,
                episode_length=T,
                contact_forces=_validate_optional_float_array(raw_payload.get("contact_forces"), (T, HCTTN_MAX_CONTACTS, 3), "contact_forces"),
                contact_modes=_validate_integral_labels(raw_payload["contact_modes"], "contact_modes", 0, 4) if raw_payload.get("contact_modes") is not None else None,
                time_to_slip=_validate_optional_float_array(raw_payload.get("time_to_slip"), (T, HCTTN_MAX_CONTACTS), "time_to_slip"),
                time_to_slip_identifiable_mask=_validate_mask_values(raw_payload["time_to_slip_identifiable_mask"], "time_to_slip_identifiable_mask") if raw_payload.get("time_to_slip_identifiable_mask") is not None else None,
                contact_loss_prob=_validate_integral_labels(raw_payload["contact_loss_prob"], "contact_loss_prob", 0, 1) if raw_payload.get("contact_loss_prob") is not None else None,
                dynamic_mass=_validate_optional_float_array(raw_payload.get("dynamic_mass"), (T,), "dynamic_mass"),
                dynamic_mass_qualified_mask=_validate_mask_values(raw_payload["dynamic_mass_qualified_mask"], "dynamic_mass_qualified_mask") if raw_payload.get("dynamic_mass_qualified_mask") is not None else None,
                friction_estimates=_validate_optional_float_array(raw_payload.get("friction_estimates"), (T, HCTTN_MAX_CONTACTS), "friction_estimates"),
                friction_identifiable_mask=_validate_mask_values(raw_payload["friction_identifiable_mask"], "friction_identifiable_mask") if raw_payload.get("friction_identifiable_mask") is not None else None,
                compliance_estimates=_validate_optional_float_array(raw_payload.get("compliance_estimates"), (T, HCTTN_MAX_CONTACTS), "compliance_estimates"),
                compliance_identifiable_mask=_validate_mask_values(raw_payload["compliance_identifiable_mask"], "compliance_identifiable_mask") if raw_payload.get("compliance_identifiable_mask") is not None else None,
                stability_margin=_validate_optional_float_array(raw_payload.get("stability_margin"), (T, 1), "stability_margin"),
                recovery_feasibility=_validate_integral_labels(raw_payload["recovery_feasibility"], "recovery_feasibility", 0, 3) if raw_payload.get("recovery_feasibility") is not None else None,
                trust_score_failure=_validate_integral_labels(raw_payload["trust_score_failure"], "trust_score_failure", 0, 1) if raw_payload.get("trust_score_failure") is not None else None,
            )
            self._register_record(rec)
        self.manifest_verified = all_files_verified

    def extract_batch_targets(
        self,
        sample_ids: Sequence[str],
        anchor_steps: Sequence[int],
        base_targets: Mapping[str, Any],
        future_horizon: int = 20,
    ) -> Dict[str, Any]:
        """Joins model-visible window targets with privileged per-contact/sysid targets by sample_id."""
        if len(sample_ids) != len(anchor_steps):
            raise ContractViolationError(
                f"sample_ids ({len(sample_ids)}) and anchor_steps ({len(anchor_steps)}) must have equal length."
            )
        out: Dict[str, Any] = dict(base_targets)
        B = len(sample_ids)
        if B == 0:
            return out

        recs: List[HCTTNEpisodeTargets] = []
        for sid, t in zip(sample_ids, anchor_steps):
            if sid not in self.targets_by_sample_id:
                raise ContractViolationError(f"Missing target record for sample_id='{sid}'.")
            rec = self.targets_by_sample_id[sid]
            if rec.episode_length is not None and (t < 0 or t >= rec.episode_length):
                raise ContractViolationError(
                    f"Anchor step {t} out of bounds for target record '{sid}' (episode_length={rec.episode_length})."
                )
            recs.append(rec)

        # Future per-contact sequences: preserve available supervision in mixed batches using NaN / -1
        if any(r.contact_forces is not None for r in recs):
            cf = np.full((B, future_horizon, HCTTN_MAX_CONTACTS, 3), np.nan, dtype=np.float64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                if r.contact_forces is not None:
                    n_fut = min(future_horizon, len(r.contact_forces) - t)
                    cf[i, :n_fut] = r.contact_forces[t : t + n_fut]
            out["contact_forces"] = cf

        if any(r.contact_modes is not None for r in recs):
            cm = np.full((B, future_horizon, HCTTN_MAX_CONTACTS), -1, dtype=np.int64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                if r.contact_modes is not None:
                    n_fut = min(future_horizon, len(r.contact_modes) - t)
                    cm[i, :n_fut] = r.contact_modes[t : t + n_fut]
            out["contact_mode_probs"] = cm

        def _stack_ref_float(attr: str, tail_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
            if not any(getattr(r, attr) is not None for r in recs):
                return None
            out_arr = np.full((B,) + tail_shape, np.nan, dtype=np.float64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                arr = getattr(r, attr)
                if arr is not None:
                    out_arr[i] = np.asarray(arr[t], dtype=np.float64)
            return out_arr

        def _stack_ref_int(attr: str, tail_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
            if not any(getattr(r, attr) is not None for r in recs):
                return None
            out_arr = np.full((B,) + tail_shape, -1, dtype=np.int64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                arr = getattr(r, attr)
                if arr is not None:
                    out_arr[i] = np.asarray(arr[t], dtype=np.int64)
            return out_arr

        def _stack_ref_mask(attr: str, tail_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
            if not any(getattr(r, attr) is not None for r in recs):
                return None
            out_arr = np.zeros((B,) + tail_shape, dtype=bool)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                arr = getattr(r, attr)
                if arr is not None:
                    out_arr[i] = np.asarray(arr[t], dtype=bool)
            return out_arr

        for key, tail in (
            ("time_to_slip", (HCTTN_MAX_CONTACTS,)),
            ("contact_loss_prob", (HCTTN_MAX_CONTACTS,)),
            ("dynamic_mass", ()),
            ("friction_estimates", (HCTTN_MAX_CONTACTS,)),
            ("compliance_estimates", (HCTTN_MAX_CONTACTS,)),
            ("stability_margin", (1,)),
            ("trust_score_failure", ()),
        ):
            val = _stack_ref_float(key, tail)
            if val is not None:
                out[key] = val

        val_rf = _stack_ref_int("recovery_feasibility", ())
        if val_rf is not None:
            out["recovery_feasibility"] = val_rf

        for mask_key, tail in (
            ("time_to_slip_identifiable_mask", (HCTTN_MAX_CONTACTS,)),
            ("dynamic_mass_qualified_mask", ()),
            ("friction_identifiable_mask", (HCTTN_MAX_CONTACTS,)),
            ("compliance_identifiable_mask", (HCTTN_MAX_CONTACTS,)),
        ):
            m_val = _stack_ref_mask(mask_key, tail)
            if m_val is not None:
                out[mask_key] = m_val

        return out
