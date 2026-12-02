"""HCTT-N benchmark execution pipeline and dataset compatibility auditor (P63.2 / P63.2.1).

Connects HCTTNDataset, HCTTNAuditTargetLoader, and HCTTNReadOnlyEvaluator:
- Checks quarantine paths and file SHA-256 content BEFORE opening any archive.
- Propagates CompromisedHoldoutError / HoldoutIneligibleError as fatal errors.
- Audits dataset directories without inferring target availability from contact tokens.
- Reports seed overlap as NOT_CHECKED when seed data is absent.
- Enforces strict unpadded history windows, verified split disjointness, and
  checkpoint-to-model weight binding for real benchmark runs.
- Materializes windows in bounded batches and aggregates sufficient statistics across ALL batches.
- Recursively validates nested report schemas before writing.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
import torch

from .contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_STATUS,
    CompromisedHoldoutError,
    ContractViolationError,
    HoldoutIneligibleError,
    is_compromised_holdout_file_content,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
    verify_redacted_benchmark_output,
)
from .evaluator import _compute_auroc, _compute_r2, _safe_corr
from .hctt_n import HCTTNWorldModel
from .hctt_n_evaluator import (
    HCTTNReadOnlyEvaluator,
    HCTTN_HEAD_NAMES,
    _to_numpy,
    _validate_predictions_dict,
)
from .hcttn_dataset import (
    ActionSchemaMismatchError,
    HCTTNBatchCollator,
    HCTTNDataset,
    load_hcttn_episode,
)
from .hcttn_target_loader import HCTTNAuditTargetLoader
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED

_FORBIDDEN_NESTED_KEYS: tuple[str, ...] = (
    "step_mu_true",
    "step_mass_kg",
    "raw_trajectories",
    "per_episode_targets",
    "per_episode_errors",
    "episode_seeds",
    "private_identifiers",
    "privileged",
    "sample_ids",
    "anchor_steps",
)


def _validate_nested_report(obj: Any, path: str = "root") -> None:
    """Recursively validates that a benchmark report contains only redacted aggregate values."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            for tok in _FORBIDDEN_NESTED_KEYS:
                if tok in k_low:
                    raise ContractViolationError(
                        f"Redacted report contains forbidden nested key '{path}.{k}'."
                    )
            if k_low == "seeds":
                raise ContractViolationError(
                    f"Redacted report contains forbidden nested key '{path}.{k}'."
                )
            _validate_nested_report(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _validate_nested_report(item, f"{path}[{idx}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ContractViolationError(f"Non-finite float in report at '{path}': {obj}.")
    elif obj is None or isinstance(obj, (bool, int, str)):
        return
    else:
        raise ContractViolationError(
            f"Unsupported non-aggregate type '{type(obj).__name__}' in report at '{path}'."
        )


def _verify_model_matches_checkpoint(model: HCTTNWorldModel, checkpoint_path: Path) -> str:
    """Verifies that `model`'s weights match the supplied checkpoint file and returns its SHA-256."""
    if not checkpoint_path.is_file():
        raise ContractViolationError(f"Checkpoint not found: {checkpoint_path}")
    ckpt_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(loaded, Mapping):
        if "model_state_dict" in loaded and isinstance(loaded["model_state_dict"], Mapping):
            ckpt_sd = loaded["model_state_dict"]
        elif "state_dict" in loaded and isinstance(loaded["state_dict"], Mapping):
            ckpt_sd = loaded["state_dict"]
        else:
            ckpt_sd = loaded
    else:
        raise ContractViolationError("Checkpoint payload must be a state_dict mapping.")

    model_sd = model.state_dict()
    if set(model_sd.keys()) != set(ckpt_sd.keys()):
        raise ContractViolationError(
            "Checkpoint state_dict keys do not match HCTTNWorldModel parameters/buffers."
        )
    for k, m_tensor in model_sd.items():
        c_tensor = ckpt_sd[k]
        if not isinstance(c_tensor, torch.Tensor):
            raise ContractViolationError(f"Checkpoint entry '{k}' is not a torch.Tensor.")
        if m_tensor.shape != c_tensor.shape or not torch.equal(m_tensor.detach().cpu(), c_tensor.detach().cpu()):
            raise ContractViolationError(
                f"Model weights do not match supplied checkpoint '{checkpoint_path.name}' at key '{k}'."
            )
    return ckpt_sha256


class HCTTNBenchmarkRunner:
    """Orchestrates HCTT-N dataset auditing, validation, and read-only benchmark execution."""

    def __init__(self, evaluator: Optional[HCTTNReadOnlyEvaluator] = None):
        self.evaluator = evaluator or HCTTNReadOnlyEvaluator()

    def audit_dataset(
        self,
        dataset_roots: Sequence[Path | str],
        split_manifest_path: Optional[Path | str] = None,
        target_loader: Optional[HCTTNAuditTargetLoader] = None,
    ) -> Dict[str, Any]:
        """Audits approved non-holdout partitions for HCTT-N schema and manifest readiness."""
        roots = [Path(r) for r in dataset_roots]
        if not roots:
            raise ContractViolationError("At least one dataset root must be supplied to audit_dataset().")

        for r in roots:
            if is_compromised_holdout_path(r):
                raise CompromisedHoldoutError(
                    f"Dataset root '{r}' belongs to quarantined '{COMPROMISED_HOLDOUT_ID}' ({COMPROMISED_HOLDOUT_STATUS})."
                )

        episodes_discovered = 0
        episodes_accepted = 0
        episodes_rejected = 0
        rejection_reasons: Counter[str] = Counter()
        action_dims_found: Counter[str] = Counter()
        state_dims_found: Counter[str] = Counter()
        contact_tokens_available_count = 0
        topology_counts: Counter[str] = Counter()
        seen_sample_ids: Set[str] = set()
        duplicate_sample_ids = 0
        per_root_summary: List[Dict[str, Any]] = []

        for root in roots:
            npz_dir = root / "training" if (root / "training").is_dir() else root
            if not npz_dir.is_dir():
                raise ContractViolationError(f"Dataset directory not found: {npz_dir}")
            npz_files = sorted(npz_dir.glob("*.npz"))
            root_discovered = len(npz_files)
            root_accepted = 0
            root_rejected = 0
            root_reasons: Counter[str] = Counter()

            for npz_path in npz_files:
                # Quarantine path and content SHA-256 checks MUST occur before any np.load open
                if is_compromised_holdout_path(npz_path):
                    raise CompromisedHoldoutError(f"Quarantined archive path encountered: {npz_path}")
                if is_compromised_holdout_file_content(npz_path):
                    raise CompromisedHoldoutError(f"Quarantined archive content SHA-256 encountered: {npz_path}")

                episodes_discovered += 1
                try:
                    with np.load(npz_path, allow_pickle=False) as d:
                        files = set(d.files)
                        sid = str(d["sample_id"].item()) if "sample_id" in files and d["sample_id"].ndim == 0 else npz_path.stem
                        if is_compromised_holdout_sample_id(sid):
                            raise CompromisedHoldoutError(f"Quarantined sample_id encountered: {sid}")
                        if sid in seen_sample_ids:
                            duplicate_sample_ids += 1
                        seen_sample_ids.add(sid)

                        if "actions" in files:
                            act_arr = d["actions"]
                            action_dims_found[str(act_arr.shape[-1] if act_arr.ndim >= 2 else "invalid")] += 1
                        if "states" in files:
                            st_arr = d["states"]
                            state_dims_found[str(st_arr.shape[-1] if st_arr.ndim >= 2 else "invalid")] += 1
                        if "contact_tokens" in files:
                            contact_tokens_available_count += 1
                        has_bad_action = (
                            "actions" in files and d["actions"].ndim == 2 and d["actions"].shape[1] != 12
                        )
                except (CompromisedHoldoutError, HoldoutIneligibleError):
                    raise
                except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                    episodes_rejected += 1
                    root_rejected += 1
                    rejection_reasons["ARCHIVE_READ_ERROR"] += 1
                    root_reasons["ARCHIVE_READ_ERROR"] += 1
                    continue

                try:
                    rec = load_hcttn_episode(npz_path)
                    episodes_accepted += 1
                    root_accepted += 1
                    n_act = int(np.sum(rec.contact_mask[-1]))
                    topology_counts[f"N={n_act}"] += 1
                except (CompromisedHoldoutError, HoldoutIneligibleError):
                    raise
                except ActionSchemaMismatchError:
                    episodes_rejected += 1
                    root_rejected += 1
                    reason = "ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS" if "contact_tokens" not in files else "ACTION_SCHEMA_MISMATCH"
                    rejection_reasons[reason] += 1
                    root_reasons[reason] += 1
                except ContractViolationError as exc:
                    episodes_rejected += 1
                    root_rejected += 1
                    msg = str(exc)
                    if "CONTACT_TOKEN_SCHEMA_MISMATCH" in msg or "contact_tokens" in msg:
                        reason = (
                            "ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS"
                            if has_bad_action
                            else "MISSING_OR_INVALID_CONTACT_TOKENS"
                        )
                    elif "STATE_SCHEMA_MISMATCH" in msg:
                        reason = "STATE_SCHEMA_MISMATCH"
                    else:
                        reason = "CONTRACT_VIOLATION"
                    rejection_reasons[reason] += 1
                    root_reasons[reason] += 1

            per_root_summary.append(
                {
                    "root": str(root.as_posix()),
                    "episodes_discovered": root_discovered,
                    "episodes_accepted": root_accepted,
                    "episodes_rejected": root_rejected,
                    "rejection_reasons": dict(root_reasons),
                }
            )

        manifest_integrity: Dict[str, Any] = {"checked": False, "status": "NOT_PROVIDED"}
        split_overlap: Dict[str, Any] = {
            "checked": False,
            "overlap_count": None,
            "seed_overlap_status": "NOT_CHECKED",
            "seed_overlap_count": None,
        }
        if split_manifest_path is not None:
            sm_path = Path(split_manifest_path)
            if is_compromised_holdout_path(sm_path):
                raise CompromisedHoldoutError(f"Quarantined manifest path: {sm_path}")
            if not sm_path.is_file():
                raise ContractViolationError(f"Split manifest not found: {sm_path}")
            sm_data = json.loads(sm_path.read_text(encoding="utf-8"))
            manifest_integrity = {
                "checked": True,
                "path": str(sm_path.as_posix()),
                "sha256": hashlib.sha256(sm_path.read_bytes()).hexdigest(),
                "status": "VALID_JSON",
            }
            splits_obj = sm_data.get("splits", {})
            split_id_sets: Dict[str, Set[str]] = {}
            split_seed_sets: Dict[str, Set[int]] = {}
            for split_name in ("train", "val", "calib", "test"):
                entries = splits_obj.get(split_name)
                if isinstance(entries, dict):
                    if "sample_ids" in entries:
                        split_id_sets[split_name] = {str(s) for s in entries["sample_ids"]}
                    if "seeds" in entries and entries["seeds"]:
                        split_seed_sets[split_name] = {int(s) for s in entries["seeds"]}
                elif isinstance(entries, list) and entries and isinstance(entries[0], dict):
                    split_id_sets[split_name] = {str(e["sample_id"]) for e in entries if "sample_id" in e}
                    seeds = {int(e["seed"]) for e in entries if "seed" in e and e["seed"] is not None}
                    if seeds:
                        split_seed_sets[split_name] = seeds
                elif isinstance(entries, list):
                    split_id_sets[split_name] = {str(e) for e in entries}

            overlap_count = 0
            names = list(split_id_sets.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    overlap_count += len(split_id_sets[names[i]].intersection(split_id_sets[names[j]]))

            if len(split_seed_sets) >= 2:
                seed_overlap_count = 0
                s_names = list(split_seed_sets.keys())
                for i in range(len(s_names)):
                    for j in range(i + 1, len(s_names)):
                        seed_overlap_count += len(split_seed_sets[s_names[i]].intersection(split_seed_sets[s_names[j]]))
                seed_overlap_status = "CHECKED"
                seed_overlap_val: Optional[int] = seed_overlap_count
            else:
                seed_overlap_status = "NOT_CHECKED"
                seed_overlap_val = None

            split_overlap = {
                "checked": True,
                "overlap_count": overlap_count,
                "seed_overlap_status": seed_overlap_status,
                "seed_overlap_count": seed_overlap_val,
                "partitions": {k: len(v) for k, v in split_id_sets.items()},
                "scope_note": "Split and seed checks cover manifest-indexed episodes only.",
            }

        # Never infer target availability from model-visible contact tokens
        if target_loader is None:
            target_avail: Dict[str, Any] = {
                "status": "NOT_CHECKED",
                "per_contact_targets_available": None,
                "note": "No HCTTNAuditTargetLoader inspected; target availability not inferred from contact tokens.",
            }
        else:
            has_pc = any(
                (r.contact_forces is not None or r.contact_modes is not None or r.friction_estimates is not None)
                for r in target_loader.targets_by_sample_id.values()
            )
            target_avail = {
                "status": "CHECKED",
                "per_contact_targets_available": bool(has_pc),
                "manifest_verified": bool(target_loader.manifest_verified),
            }

        return {
            "audit_version": "P63.2.1",
            "episodes_discovered": episodes_discovered,
            "episodes_accepted": episodes_accepted,
            "episodes_rejected": episodes_rejected,
            "duplicate_sample_ids": duplicate_sample_ids,
            "hcttn_compatible": episodes_accepted > 0 and episodes_rejected == 0,
            "action_dims_found": dict(action_dims_found),
            "state_dims_found": dict(state_dims_found),
            "contact_tokens_available_count": contact_tokens_available_count,
            "topology_coverage": dict(topology_counts),
            "target_availability": target_avail,
            "rejection_reasons": dict(rejection_reasons),
            "manifest_integrity": manifest_integrity,
            "split_overlap": split_overlap,
            "per_root": per_root_summary,
        }

    def validate_dataset(
        self,
        dataset: HCTTNDataset,
        target_loader: Optional[HCTTNAuditTargetLoader] = None,
        split_sample_ids: Optional[Mapping[str, Set[str]]] = None,
        eval_split_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verifies episode/seed disjointness, quarantine compliance, target lengths, and HCTT-N contracts."""
        if len(dataset.episodes) == 0 or len(dataset) == 0:
            raise ContractViolationError("HCTT-N dataset contains zero valid episodes/windows.")

        if split_sample_ids is not None:
            names = list(split_sample_ids.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    inter = set(split_sample_ids[names[i]]).intersection(set(split_sample_ids[names[j]]))
                    if inter:
                        raise ContractViolationError(
                            f"Split overlap detected between '{names[i]}' and '{names[j]}': {sorted(inter)[:5]}"
                        )
            if eval_split_name is not None:
                if eval_split_name not in split_sample_ids:
                    raise ContractViolationError(f"Evaluation split '{eval_split_name}' missing from split_sample_ids.")
                ds_ids = {ep.sample_id for ep in dataset.episodes}
                expected_ids = set(split_sample_ids[eval_split_name])
                if ds_ids != expected_ids:
                    raise ContractViolationError(
                        f"Evaluated dataset IDs do not match split '{eval_split_name}'."
                    )

        for ep in dataset.episodes:
            if is_compromised_holdout_sample_id(ep.sample_id):
                raise CompromisedHoldoutError(f"Quarantined sample_id '{ep.sample_id}' in dataset.")
            if target_loader is not None:
                if ep.sample_id not in target_loader.targets_by_sample_id:
                    raise ContractViolationError(f"Missing target record for episode '{ep.sample_id}'.")
                t_rec = target_loader.targets_by_sample_id[ep.sample_id]
                if t_rec.episode_length is not None and t_rec.episode_length != ep.episode_length:
                    raise ContractViolationError(
                        f"Target episode_length ({t_rec.episode_length}) != episode length ({ep.episode_length}) "
                        f"for sample_id='{ep.sample_id}'."
                    )

        return {
            "status": "VALIDATED",
            "episode_count": len(dataset.episodes),
            "window_count": len(dataset),
            "target_loader_verified": target_loader is not None,
        }

    def run_read_only_benchmark(
        self,
        dataset: HCTTNDataset,
        model: Optional[HCTTNWorldModel] = None,
        checkpoint_path: Optional[Path | str] = None,
        target_loader: Optional[HCTTNAuditTargetLoader] = None,
        split_sample_ids: Optional[Mapping[str, Set[str]]] = None,
        eval_split_name: str = "test",
        batch_size: int = 16,
        allow_synthetic_verification: bool = False,
    ) -> Dict[str, Any]:
        """Executes deterministic read-only HCTT-N benchmark evaluation."""
        if batch_size <= 0:
            raise ContractViolationError(f"batch_size must be positive, got {batch_size}.")
        if dataset.window_mode != "strict_unpadded":
            raise ContractViolationError(
                "Benchmark execution requires window_mode='strict_unpadded' so left-padded history rows never reach the model."
            )
        if model is None:
            raise ContractViolationError("HCTTNWorldModel instance must be supplied.")

        if not allow_synthetic_verification:
            if checkpoint_path is None:
                raise ContractViolationError(
                    "No eligible trained HCTT-N checkpoint provided; refusing real benchmark execution on untrained weights."
                )
            if split_sample_ids is None:
                raise ContractViolationError(
                    "Real benchmark execution requires verified split_sample_ids binding dataset episodes to an evaluation partition."
                )
            if target_loader is not None and not target_loader.manifest_verified:
                raise ContractViolationError(
                    "Real benchmark execution requires a provenance-verified target manifest."
                )
            self.validate_dataset(
                dataset,
                target_loader=target_loader,
                split_sample_ids=split_sample_ids,
                eval_split_name=eval_split_name,
            )
            ckpt_sha256 = _verify_model_matches_checkpoint(model, Path(checkpoint_path))
        else:
            self.validate_dataset(dataset, target_loader=target_loader, split_sample_ids=split_sample_ids)
            ckpt_sha256 = (
                _verify_model_matches_checkpoint(model, Path(checkpoint_path))
                if checkpoint_path is not None
                else "SYNTHETIC_VERIFICATION_ONLY_UNTRAINED"
            )

        collator = HCTTNBatchCollator()
        horizons = tuple(self.evaluator.horizons)

        # Sufficient-statistics accumulators across ALL batches (never last-batch only)
        agg_topology: Counter[str] = Counter()
        mh_sq_sum: Dict[str, Dict[int, float]] = {
            "delta_state": {h: 0.0 for h in horizons},
            "net_wrench": {h: 0.0 for h in horizons},
        }
        mh_cnt: Dict[str, Dict[int, int]] = {
            "delta_state": {h: 0 for h in horizons},
            "net_wrench": {h: 0 for h in horizons},
        }
        cf_sq_sum = 0.0
        cf_cnt = 0

        # Mode classification sufficient statistics (5 classes, 10 ECE bins)
        cm_tp = np.zeros(5, dtype=np.int64)
        cm_fp = np.zeros(5, dtype=np.int64)
        cm_fn = np.zeros(5, dtype=np.int64)
        cm_sup = np.zeros(5, dtype=np.int64)
        cm_brier_sum = 0.0
        cm_cnt = 0
        cm_bin_cnt = np.zeros(10, dtype=np.int64)
        cm_bin_acc = np.zeros(10, dtype=np.float64)
        cm_bin_conf = np.zeros(10, dtype=np.float64)

        # Scalar MAE / R2 / AUROC accumulators
        tts_abs_sum, tts_cnt, tts_seen = 0.0, 0, False
        stab_abs_sum, stab_cnt = 0.0, 0
        cl_preds: List[np.ndarray] = []
        cl_tgts: List[np.ndarray] = []
        cl_brier_sum, cl_cnt = 0.0, 0
        mass_preds: List[np.ndarray] = []
        mass_tgts: List[np.ndarray] = []
        mass_seen = False
        fric_preds: List[np.ndarray] = []
        fric_tgts: List[np.ndarray] = []
        fric_seen = False
        comp_preds: List[np.ndarray] = []
        comp_tgts: List[np.ndarray] = []
        comp_seen = False
        trust_preds: List[np.ndarray] = []
        trust_tgts: List[np.ndarray] = []
        trust_brier_sum, trust_cnt = 0.0, 0

        rf_tp = np.zeros(4, dtype=np.int64)
        rf_fp = np.zeros(4, dtype=np.int64)
        rf_fn = np.zeros(4, dtype=np.int64)
        rf_sup = np.zeros(4, dtype=np.int64)
        rf_correct, rf_cnt, rf_brier_sum = 0, 0, 0.0
        rf_bin_cnt = np.zeros(10, dtype=np.int64)
        rf_bin_acc = np.zeros(10, dtype=np.float64)
        rf_bin_conf = np.zeros(10, dtype=np.float64)

        # Bounded batch materialization
        total_windows = len(dataset)
        for start in range(0, total_windows, batch_size):
            end = min(start + batch_size, total_windows)
            chunk = [dataset[i] for i in range(start, end)]
            collated = collator(chunk)

            if not np.all(collated["hist_mask"]):
                raise ContractViolationError(
                    "Batch contains left-padded/invalid history rows (hist_mask == False)."
                )

            targets = collated["targets"]
            if target_loader is not None:
                targets = target_loader.extract_batch_targets(
                    sample_ids=collated["sample_ids"],
                    anchor_steps=collated["anchor_steps"],
                    base_targets=targets,
                    future_horizon=dataset.future_horizon,
                )

            # Evaluate batch via read-only evaluator (enforces eval()+inference_mode()+zero weight mutation)
            rep = self.evaluator.evaluate_model(
                model=model,
                inputs=collated["inputs"],
                targets=targets,
                future_valid_mask=collated["future_valid_mask"],
                future_contact_mask=collated["future_contact_mask"],
                hist_mask=collated["hist_mask"],
            )
            for k, v in rep["batch_summary"]["contact_topology_counts"].items():
                agg_topology[k] += int(v)

            # Run inference tensors once more under inference_mode to accumulate exact sufficient statistics
            model.eval()
            with torch.inference_mode():
                raw_preds = model(
                    hist_states=collated["inputs"]["hist_states"],
                    hist_actions=collated["inputs"]["hist_actions"],
                    hist_contact_tokens=collated["inputs"]["hist_contact_tokens"],
                    contact_mask=collated["inputs"]["contact_mask"],
                    future_actions=collated["inputs"]["future_actions"],
                    probing_path1_features=collated["inputs"].get("probing_path1_features"),
                    probing_path2_features=collated["inputs"].get("probing_path2_features"),
                )
            preds = _validate_predictions_dict(raw_preds)
            fut_mask = np.asarray(collated["future_valid_mask"], dtype=bool)
            ref_mask = _to_numpy(collated["inputs"]["contact_mask"])[:, -1, :].astype(bool)
            fut_cmask = np.asarray(collated["future_contact_mask"], dtype=bool)

            for head in ("delta_state", "net_wrench"):
                tgt = np.asarray(targets[head], dtype=np.float64)
                valid_steps = fut_mask & np.all(np.isfinite(tgt), axis=-1)
                for h in horizons:
                    if h <= preds[head].shape[1]:
                        sub = valid_steps[:, :h]
                        c = int(np.sum(sub))
                        if c > 0:
                            sq = np.mean((preds[head][:, :h, :] - tgt[:, :h, :]) ** 2, axis=-1)
                            mh_sq_sum[head][h] += float(np.sum(sq[sub]))
                            mh_cnt[head][h] += c

            if targets.get("contact_forces") is not None:
                tgt_cf = np.asarray(targets["contact_forces"], dtype=np.float64)
                v_cf = fut_cmask & fut_mask[:, :, None] & np.all(np.isfinite(tgt_cf), axis=-1)
                c = int(np.sum(v_cf))
                if c > 0:
                    sq = np.mean((preds["contact_forces"] - tgt_cf) ** 2, axis=-1)
                    cf_sq_sum += float(np.sum(sq[v_cf]))
                    cf_cnt += c

            if targets.get("contact_mode_probs") is not None:
                tgt_cm = np.asarray(targets["contact_mode_probs"])
                v_cm = fut_cmask & fut_mask[:, :, None] & np.isfinite(tgt_cm) & (tgt_cm >= 0) & (tgt_cm < 5)
                if np.any(v_cm):
                    p_flat = preds["contact_mode_probs"][v_cm]
                    p_flat = p_flat / np.maximum(np.sum(p_flat, axis=-1, keepdims=True), 1e-12)
                    y_t = tgt_cm[v_cm].astype(np.int64)
                    y_p = np.argmax(p_flat, axis=-1)
                    cm_cnt += len(y_t)
                    one_hot = np.eye(5, dtype=np.float64)[y_t]
                    cm_brier_sum += float(np.sum((p_flat - one_hot) ** 2))
                    for m in range(5):
                        cm_tp[m] += int(np.sum((y_t == m) & (y_p == m)))
                        cm_fp[m] += int(np.sum((y_t != m) & (y_p == m)))
                        cm_fn[m] += int(np.sum((y_t == m) & (y_p != m)))
                        cm_sup[m] += int(np.sum(y_t == m))
                    confs = np.max(p_flat, axis=-1)
                    accs = (y_p == y_t).astype(np.float64)
                    edges = np.linspace(0.0, 1.0, 11)
                    for b_i in range(10):
                        in_b = (confs > edges[b_i]) & (confs <= edges[b_i + 1]) if b_i > 0 else (confs >= edges[b_i]) & (confs <= edges[b_i + 1])
                        if np.any(in_b):
                            cm_bin_cnt[b_i] += int(np.sum(in_b))
                            cm_bin_acc[b_i] += float(np.sum(accs[in_b]))
                            cm_bin_conf[b_i] += float(np.sum(confs[in_b]))

            if targets.get("time_to_slip") is not None:
                tts_seen = True
                t_tts = np.asarray(targets["time_to_slip"], dtype=np.float64)
                v_tts = ref_mask & np.isfinite(t_tts)
                if targets.get("time_to_slip_identifiable_mask") is not None:
                    v_tts = v_tts & np.asarray(targets["time_to_slip_identifiable_mask"], dtype=bool)
                if np.any(v_tts):
                    tts_abs_sum += float(np.sum(np.abs(preds["time_to_slip"][v_tts] - t_tts[v_tts])))
                    tts_cnt += int(np.sum(v_tts))

            if targets.get("stability_margin") is not None:
                t_st = np.asarray(targets["stability_margin"], dtype=np.float64)
                v_st = np.isfinite(t_st)
                if np.any(v_st):
                    stab_abs_sum += float(np.sum(np.abs(preds["stability_margin"][v_st] - t_st[v_st])))
                    stab_cnt += int(np.sum(v_st))

            if targets.get("contact_loss_prob") is not None:
                t_cl = np.asarray(targets["contact_loss_prob"], dtype=np.float64)
                v_cl = ref_mask & np.isfinite(t_cl)
                if np.any(v_cl):
                    p_cl = np.clip(preds["contact_loss_prob"][v_cl], 0.0, 1.0)
                    y_cl = t_cl[v_cl].astype(np.int64)
                    cl_preds.append(p_cl)
                    cl_tgts.append(y_cl)
                    cl_brier_sum += float(np.sum((p_cl - y_cl) ** 2))
                    cl_cnt += len(y_cl)

            if targets.get("dynamic_mass") is not None:
                mass_seen = True
            if targets.get("dynamic_mass") is not None and targets.get("dynamic_mass_qualified_mask") is not None:
                t_m = np.asarray(targets["dynamic_mass"], dtype=np.float64).reshape(-1)
                q_m = np.asarray(targets["dynamic_mass_qualified_mask"], dtype=bool).reshape(-1)
                v_m = q_m & np.isfinite(t_m)
                if np.any(v_m):
                    mass_preds.append(preds["dynamic_mass"][v_m, 0])
                    mass_tgts.append(t_m[v_m])

            if targets.get("friction_estimates") is not None:
                fric_seen = True
                t_fr = np.asarray(targets["friction_estimates"], dtype=np.float64)
                v_fr = ref_mask & np.isfinite(t_fr)
                if targets.get("friction_identifiable_mask") is not None:
                    v_fr = v_fr & np.asarray(targets["friction_identifiable_mask"], dtype=bool)
                if np.any(v_fr):
                    fric_preds.append(preds["friction_estimates"][v_fr, 0])
                    fric_tgts.append(t_fr[v_fr])

            if targets.get("compliance_estimates") is not None:
                comp_seen = True
                t_co = np.asarray(targets["compliance_estimates"], dtype=np.float64)
                v_co = ref_mask & np.isfinite(t_co)
                if targets.get("compliance_identifiable_mask") is not None:
                    v_co = v_co & np.asarray(targets["compliance_identifiable_mask"], dtype=bool)
                if np.any(v_co):
                    comp_preds.append(preds["compliance_estimates"][v_co])
                    comp_tgts.append(t_co[v_co])

            if targets.get("recovery_feasibility") is not None:
                t_rf = np.asarray(targets["recovery_feasibility"]).reshape(-1)
                v_rf = np.isfinite(t_rf) & (t_rf >= 0) & (t_rf < 4)
                if np.any(v_rf):
                    raw_rf = preds["recovery_feasibility"][v_rf]
                    if np.any(raw_rf < 0.0) or not np.allclose(np.sum(raw_rf, axis=-1), 1.0, atol=1e-3):
                        sh = raw_rf - np.max(raw_rf, axis=-1, keepdims=True)
                        ex = np.exp(sh)
                        p_rf = ex / np.sum(ex, axis=-1, keepdims=True)
                    else:
                        p_rf = raw_rf
                    y_t = t_rf[v_rf].astype(np.int64)
                    y_p = np.argmax(p_rf, axis=-1)
                    rf_cnt += len(y_t)
                    rf_correct += int(np.sum(y_t == y_p))
                    rf_brier_sum += float(np.sum((p_rf - np.eye(4, dtype=np.float64)[y_t]) ** 2))
                    for c_i in range(4):
                        rf_tp[c_i] += int(np.sum((y_t == c_i) & (y_p == c_i)))
                        rf_fp[c_i] += int(np.sum((y_t != c_i) & (y_p == c_i)))
                        rf_fn[c_i] += int(np.sum((y_t == c_i) & (y_p != c_i)))
                        rf_sup[c_i] += int(np.sum(y_t == c_i))
                    confs = np.max(p_rf, axis=-1)
                    accs = (y_p == y_t).astype(np.float64)
                    edges = np.linspace(0.0, 1.0, 11)
                    for b_i in range(10):
                        in_b = (confs > edges[b_i]) & (confs <= edges[b_i + 1]) if b_i > 0 else (confs >= edges[b_i]) & (confs <= edges[b_i + 1])
                        if np.any(in_b):
                            rf_bin_cnt[b_i] += int(np.sum(in_b))
                            rf_bin_acc[b_i] += float(np.sum(accs[in_b]))
                            rf_bin_conf[b_i] += float(np.sum(confs[in_b]))

            if targets.get("trust_score_failure") is not None:
                t_tr = np.asarray(targets["trust_score_failure"], dtype=np.float64).reshape(-1)
                v_tr = np.isfinite(t_tr)
                if np.any(v_tr):
                    f_score = 1.0 - np.clip(preds["trust_score"][v_tr, 0], 0.0, 1.0)
                    y_tr = t_tr[v_tr].astype(np.int64)
                    trust_preds.append(f_score)
                    trust_tgts.append(y_tr)
                    trust_brier_sum += float(np.sum((f_score - y_tr) ** 2))
                    trust_cnt += len(y_tr)

        # Finalize full-dataset sufficient-statistics metrics
        def _finalize_mh(head: str) -> Dict[str, Any]:
            h_dict: Dict[str, Any] = {}
            tot = sum(mh_cnt[head].values())
            for h in horizons:
                c = mh_cnt[head][h]
                if c == 0:
                    h_dict[f"H={h}"] = {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
                else:
                    mse = mh_sq_sum[head][h] / float(c)
                    h_dict[f"H={h}"] = {"status": "EVALUATED", "sample_count": c, "mse": round(mse, 6), "rmse": round(math.sqrt(mse), 6)}
            return {"status": "EVALUATED" if tot > 0 else "NOT_AVAILABLE", "sample_count": mh_cnt[head][horizons[-1]] if horizons else 0, "horizons": h_dict}

        if cm_cnt > 0:
            all_f1s = [(2.0 * cm_tp[m] / (2 * cm_tp[m] + cm_fp[m] + cm_fn[m])) if (2 * cm_tp[m] + cm_fp[m] + cm_fn[m]) > 0 else 0.0 for m in range(5)]
            pres_f1s = [all_f1s[m] for m in range(5) if cm_sup[m] > 0]
            cm_ece = sum(abs(cm_bin_acc[b] - cm_bin_conf[b]) for b in range(10) if cm_bin_cnt[b] > 0) / float(cm_cnt)
            cm_summary: Dict[str, Any] = {
                "status": "EVALUATED",
                "sample_count": cm_cnt,
                "macro_f1_all_5": round(float(np.mean(all_f1s)), 4),
                "macro_f1_present_modes": round(float(np.mean(pres_f1s)), 4) if pres_f1s else 0.0,
                "ece": round(cm_ece, 4),
                "brier_score": round(cm_brier_sum / float(cm_cnt), 4),
            }
        else:
            cm_summary = {"status": "NOT_AVAILABLE", "sample_count": 0, "macro_f1_all_5": None, "macro_f1_present_modes": None, "ece": None, "brier_score": None}

        if rf_cnt > 0:
            rf_f1s = [(2.0 * rf_tp[c] / (2 * rf_tp[c] + rf_fp[c] + rf_fn[c])) if (2 * rf_tp[c] + rf_fp[c] + rf_fn[c]) > 0 else 0.0 for c in range(4) if rf_sup[c] > 0]
            rf_ece = sum(abs(rf_bin_acc[b] - rf_bin_conf[b]) for b in range(10) if rf_bin_cnt[b] > 0) / float(rf_cnt)
            rf_summary: Dict[str, Any] = {
                "status": "EVALUATED",
                "sample_count": rf_cnt,
                "accuracy": round(rf_correct / float(rf_cnt), 6),
                "macro_f1": round(float(np.mean(rf_f1s)), 6) if rf_f1s else 0.0,
                "ece": round(rf_ece, 4),
                "brier_score": round(rf_brier_sum / float(rf_cnt), 4),
            }
        else:
            rf_summary = {"status": "NOT_AVAILABLE", "sample_count": 0, "accuracy": None, "macro_f1": None, "ece": None, "brier_score": None}

        m_p = np.concatenate(mass_preds) if mass_preds else np.array([], dtype=np.float64)
        m_t = np.concatenate(mass_tgts) if mass_tgts else np.array([], dtype=np.float64)
        fr_p = np.concatenate(fric_preds) if fric_preds else np.array([], dtype=np.float64)
        fr_t = np.concatenate(fric_tgts) if fric_tgts else np.array([], dtype=np.float64)
        co_p = np.concatenate(comp_preds) if comp_preds else np.array([], dtype=np.float64)
        co_t = np.concatenate(comp_tgts) if comp_tgts else np.array([], dtype=np.float64)

        head_summary: Dict[str, Any] = {
            "delta_state": _finalize_mh("delta_state"),
            "net_wrench": _finalize_mh("net_wrench"),
            "contact_forces": (
                {"status": "EVALUATED", "sample_count": cf_cnt, "mse": round(cf_sq_sum / float(cf_cnt), 6), "rmse": round(math.sqrt(cf_sq_sum / float(cf_cnt)), 6)}
                if cf_cnt > 0
                else {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
            ),
            "contact_mode_probs": cm_summary,
            "time_to_slip": (
                {"status": "EVALUATED", "sample_count": tts_cnt, "mae": round(tts_abs_sum / float(tts_cnt), 6)}
                if tts_cnt > 0
                else {"status": "UNIDENTIFIABLE" if tts_seen else "NOT_AVAILABLE", "sample_count": 0, "mae": None}
            ),
            "contact_loss_prob": (
                {"status": "EVALUATED", "sample_count": cl_cnt, "auroc": _compute_auroc(np.concatenate(cl_preds), np.concatenate(cl_tgts)), "brier_score": round(cl_brier_sum / float(cl_cnt), 6)}
                if cl_cnt > 0
                else {"status": "NOT_AVAILABLE", "sample_count": 0, "auroc": None, "brier_score": None}
            ),
            "dynamic_mass": (
                {"status": "EVALUATED", "sample_count": len(m_t), "r2": _compute_r2(m_t, m_p), "mae": round(float(np.mean(np.abs(m_p - m_t))), 6), **_safe_corr(m_t, m_p)}
                if len(m_t) > 0
                else {"status": "UNIDENTIFIABLE" if mass_seen else "NOT_AVAILABLE", "sample_count": 0, "r2": None, "mae": None}
            ),
            "friction_estimates": (
                {"status": "EVALUATED", "sample_count": len(fr_t), "r2": _compute_r2(fr_t, fr_p), "mae": round(float(np.mean(np.abs(fr_p - fr_t))), 6), **_safe_corr(fr_t, fr_p)}
                if len(fr_t) > 0
                else {"status": "UNIDENTIFIABLE" if fric_seen else "NOT_AVAILABLE", "sample_count": 0, "r2": None, "mae": None}
            ),
            "compliance_estimates": (
                {"status": "EVALUATED", "sample_count": len(co_t), "mae": round(float(np.mean(np.abs(co_p - co_t))), 6), "r2": _compute_r2(co_t, co_p)}
                if len(co_t) > 0
                else {"status": "UNIDENTIFIABLE" if comp_seen else "NOT_AVAILABLE", "sample_count": 0, "mae": None, "r2": None}
            ),
            "stability_margin": (
                {"status": "EVALUATED", "sample_count": stab_cnt, "mae": round(stab_abs_sum / float(stab_cnt), 6)}
                if stab_cnt > 0
                else {"status": "NOT_AVAILABLE", "sample_count": 0, "mae": None}
            ),
            "recovery_feasibility": rf_summary,
            "trust_score": (
                {"status": "EVALUATED", "sample_count": trust_cnt, "failure_auroc": _compute_auroc(np.concatenate(trust_preds), np.concatenate(trust_tgts)), "brier_score": round(trust_brier_sum / float(trust_cnt), 6)}
                if trust_cnt > 0
                else {"status": "NOT_AVAILABLE", "sample_count": 0, "failure_auroc": None, "brier_score": None}
            ),
            "inertia": {
                "status": "UNSUPPORTED",
                "sample_count": 0,
                "reason": "HCTTNWorldModel has no independent inertia prediction head.",
            },
        }

        canonical_manifest = {
            "benchmark": "P63.2_HCTTN_READ_ONLY",
            "window_mode": dataset.window_mode,
            "history_horizon": dataset.history_horizon,
            "future_horizon": dataset.future_horizon,
            "horizons": list(horizons),
            "episodes": sorted(
                [{"sample_id": ep.sample_id, "task": ep.task, "length": ep.episode_length} for ep in dataset.episodes],
                key=lambda x: x["sample_id"],
            ),
            "evaluated_windows": [
                {"sample_id": w.sample_id, "anchor_step": w.anchor_step}
                for w in sorted(dataset.windows, key=lambda x: (x.sample_id, x.anchor_step))
            ],
            "window_count": total_windows,
        }
        manifest_sha256 = hashlib.sha256(
            json.dumps(canonical_manifest, sort_keys=True).encode("utf-8")
        ).hexdigest()

        report: Dict[str, Any] = {
            "benchmark_id": "P63.2_HCTTN_BENCHMARK",
            "mode": "SYNTHETIC_SOFTWARE_VERIFICATION" if allow_synthetic_verification else "TRAINED_CHECKPOINT_EVALUATION",
            "manifest_sha256": manifest_sha256,
            "checkpoint_sha256": ckpt_sha256,
            "episode_count": len(dataset.episodes),
            "window_count": total_windows,
            "topology_counts": dict(sorted(agg_topology.items())),
            "head_metrics": head_summary,
            "baseline_comparisons": {
                "B1_B4": {
                    "status": "INCOMPATIBLE_SCHEMA",
                    "reason": "Frozen B1-B4 baselines operate on legacy 15D/23D + 5D/6D interfaces, not 12D/21D HCTT-N.",
                }
            },
            "benchmark_targets": dict(BENCHMARK_ACCEPTANCE_TARGETS),
            "governance": {
                "TRAINING_PERMITTED": int(TRAINING_PERMITTED),
                "EXECUTION_AUTHORIZED": int(EXECUTION_AUTHORIZED),
                "NEW_HOLDOUT_GENERATION": "NOT_AUTHORIZED",
                "FINAL_HOLDOUT_EVALUATION": "BLOCKED",
            },
        }
        verify_redacted_benchmark_output(report)
        _validate_nested_report(report)
        return report

    def generate_benchmark_report(
        self,
        report: Mapping[str, Any],
        output_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Validates full nested redaction on a benchmark report and optionally writes it to disk."""
        rep = dict(report)
        verify_redacted_benchmark_output(rep)
        _validate_nested_report(rep)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
        return rep
