"""Separate privileged target ingestion for HCTT-N (P63.2).

Joins model-visible HCTT-N episodes to privileged supervision strictly by opaque sample_id:
- Verifies manifests and provenance, rejecting compromised holdouts fail-closed.
- Supports per-contact target arrays ONLY when genuine per-contact labels exist.
- Never broadcasts global 1D contact modes into per-contact labels.
- Preserves explicit identifiability and qualification masks.
- Never exposes seeds, privileged parameters, or audit metadata to model inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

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


@dataclass(frozen=True)
class HCTTNEpisodeTargets:
    """Verified supervised targets for one HCTT-N episode (strictly separate from model inputs)."""

    sample_id: str
    provenance_hash: str
    seed: Optional[int] = None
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


def _validate_optional_array(
    arr: Any,
    expected_shape: Tuple[int, ...],
    name: str,
    dtype: Any = np.float64,
) -> Optional[np.ndarray]:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=dtype)
    if out.shape != expected_shape:
        raise ContractViolationError(f"Target '{name}' expected shape {expected_shape}, got {out.shape}.")
    return out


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
        if not isinstance(entries, list):
            raise ContractViolationError("HCTT-N target manifest must be a JSON list of records.")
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
            raw_payload: Dict[str, Any] = {}
            if rel_file is not None:
                t_path = audit_dir / str(rel_file)
                if is_compromised_holdout_path(t_path):
                    raise HoldoutIneligibleError(f"Target file '{t_path}' is quarantined.")
                if not t_path.is_file():
                    raise ContractViolationError(f"Target file missing: {t_path}")
                raw_payload = json.loads(t_path.read_text(encoding="utf-8"))

            # Reject global 1D modes masquerading as per-contact modes (never broadcast!)
            if "contact_modes" in raw_payload:
                cm = np.asarray(raw_payload["contact_modes"])
                if cm.ndim != 2 or cm.shape[1] != HCTTN_MAX_CONTACTS:
                    raise ContractViolationError(
                        f"contact_modes must be genuinely per-contact (T, {HCTTN_MAX_CONTACTS}), got {cm.shape}; "
                        "refusing to broadcast global modes."
                    )

            T = int(entry["episode_length"]) if "episode_length" in entry else None
            if T is None and "contact_forces" in raw_payload:
                T = len(raw_payload["contact_forces"])
            if T is None and "dynamic_mass" in raw_payload:
                T = len(raw_payload["dynamic_mass"])
            if T is None:
                raise ContractViolationError(f"Cannot determine episode_length for target '{sid}'.")

            rec = HCTTNEpisodeTargets(
                sample_id=sid,
                provenance_hash=prov,
                seed=int(entry["seed"]) if "seed" in entry and entry["seed"] is not None else None,
                contact_forces=_validate_optional_array(raw_payload.get("contact_forces"), (T, HCTTN_MAX_CONTACTS, 3), "contact_forces"),
                contact_modes=_validate_optional_array(raw_payload.get("contact_modes"), (T, HCTTN_MAX_CONTACTS), "contact_modes", dtype=np.int64),
                time_to_slip=_validate_optional_array(raw_payload.get("time_to_slip"), (T, HCTTN_MAX_CONTACTS), "time_to_slip"),
                time_to_slip_identifiable_mask=_validate_optional_array(raw_payload.get("time_to_slip_identifiable_mask"), (T, HCTTN_MAX_CONTACTS), "time_to_slip_identifiable_mask", dtype=bool),
                contact_loss_prob=_validate_optional_array(raw_payload.get("contact_loss_prob"), (T, HCTTN_MAX_CONTACTS), "contact_loss_prob"),
                dynamic_mass=_validate_optional_array(raw_payload.get("dynamic_mass"), (T,), "dynamic_mass"),
                dynamic_mass_qualified_mask=_validate_optional_array(raw_payload.get("dynamic_mass_qualified_mask"), (T,), "dynamic_mass_qualified_mask", dtype=bool),
                friction_estimates=_validate_optional_array(raw_payload.get("friction_estimates"), (T, HCTTN_MAX_CONTACTS), "friction_estimates"),
                friction_identifiable_mask=_validate_optional_array(raw_payload.get("friction_identifiable_mask"), (T, HCTTN_MAX_CONTACTS), "friction_identifiable_mask", dtype=bool),
                compliance_estimates=_validate_optional_array(raw_payload.get("compliance_estimates"), (T, HCTTN_MAX_CONTACTS), "compliance_estimates"),
                compliance_identifiable_mask=_validate_optional_array(raw_payload.get("compliance_identifiable_mask"), (T, HCTTN_MAX_CONTACTS), "compliance_identifiable_mask", dtype=bool),
                stability_margin=_validate_optional_array(raw_payload.get("stability_margin"), (T, 1), "stability_margin"),
                recovery_feasibility=_validate_optional_array(raw_payload.get("recovery_feasibility"), (T,), "recovery_feasibility", dtype=np.int64),
                trust_score_failure=_validate_optional_array(raw_payload.get("trust_score_failure"), (T,), "trust_score_failure", dtype=np.int64),
            )
            self._register_record(rec)
        self.manifest_verified = True

    def extract_batch_targets(
        self,
        sample_ids: Sequence[str],
        anchor_steps: Sequence[int],
        base_targets: Mapping[str, Any],
        future_horizon: int = 20,
    ) -> Dict[str, Any]:
        """Joins model-visible window targets with privileged per-contact/sysid targets by sample_id."""
        out: Dict[str, Any] = dict(base_targets)
        B = len(sample_ids)
        if B == 0:
            return out

        recs: List[HCTTNEpisodeTargets] = []
        for sid in sample_ids:
            if sid not in self.targets_by_sample_id:
                raise ContractViolationError(f"Missing target record for sample_id='{sid}'.")
            recs.append(self.targets_by_sample_id[sid])

        # Future per-contact sequences (B, H_fut, 5, ...)
        if all(r.contact_forces is not None for r in recs):
            cf = np.zeros((B, future_horizon, HCTTN_MAX_CONTACTS, 3), dtype=np.float64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                n_fut = min(future_horizon, len(r.contact_forces) - t)
                cf[i, :n_fut] = r.contact_forces[t : t + n_fut]
            out["contact_forces"] = cf

        if all(r.contact_modes is not None for r in recs):
            cm = np.full((B, future_horizon, HCTTN_MAX_CONTACTS), -1, dtype=np.int64)
            for i, (r, t) in enumerate(zip(recs, anchor_steps)):
                n_fut = min(future_horizon, len(r.contact_modes) - t)
                cm[i, :n_fut] = r.contact_modes[t : t + n_fut]
            out["contact_mode_probs"] = cm

        # Reference-step scalar / per-contact targets (at anchor_step t)
        def _stack_ref(attr: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
            if not all(getattr(r, attr) is not None for r in recs):
                return None
            return np.stack([np.asarray(getattr(r, attr)[t], dtype=dtype) for r, t in zip(recs, anchor_steps)], axis=0)

        for key, dtype in (
            ("time_to_slip", np.float64),
            ("time_to_slip_identifiable_mask", bool),
            ("contact_loss_prob", np.int64),
            ("dynamic_mass", np.float64),
            ("dynamic_mass_qualified_mask", bool),
            ("friction_estimates", np.float64),
            ("friction_identifiable_mask", bool),
            ("compliance_estimates", np.float64),
            ("compliance_identifiable_mask", bool),
            ("stability_margin", np.float64),
            ("recovery_feasibility", np.int64),
            ("trust_score_failure", np.int64),
        ):
            val = _stack_ref(key, dtype=dtype)
            if val is not None:
                out[key] = val

        return out
