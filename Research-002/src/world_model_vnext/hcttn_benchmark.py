"""HCTT-N benchmark execution pipeline and dataset compatibility auditor (P63.2).

Connects HCTTNDataset, HCTTNAuditTargetLoader, and HCTTNReadOnlyEvaluator:
- Rejects compromised or unauthorized holdout sources fail-closed.
- Audits dataset directories for canonical 23D/12D/6D/21D HCTT-N schema compatibility
  without faking compatibility with legacy 5D/6D archives.
- Verifies episode & seed disjointness.
- Refuses real benchmark execution when data schema is incomplete or no eligible trained
  checkpoint exists (never producing scientific metrics from untrained random weights).
- Generates deterministic canonical manifests (SHA-256) and redacted aggregate reports.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np

from .contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_STATUS,
    CompromisedHoldoutError,
    ContractViolationError,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
    verify_redacted_benchmark_output,
)
from .hctt_n import HCTTNWorldModel
from .hctt_n_evaluator import HCTTNReadOnlyEvaluator, HCTTN_HEAD_NAMES
from .hcttn_dataset import (
    ActionSchemaMismatchError,
    HCTTNBatchCollator,
    HCTTNDataset,
    load_hcttn_episode,
)
from .hcttn_target_loader import HCTTNAuditTargetLoader
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED


class HCTTNBenchmarkRunner:
    """Orchestrates HCTT-N dataset auditing, validation, and read-only benchmark execution."""

    def __init__(self, evaluator: Optional[HCTTNReadOnlyEvaluator] = None):
        self.evaluator = evaluator or HCTTNReadOnlyEvaluator()

    def audit_dataset(
        self,
        dataset_roots: Sequence[Path | str],
        split_manifest_path: Optional[Path | str] = None,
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
                if is_compromised_holdout_path(npz_path):
                    raise CompromisedHoldoutError(f"Quarantined archive encountered: {npz_path}")
                episodes_discovered += 1
                with np.load(npz_path, allow_pickle=False) as d:
                    files = set(d.files)
                    sid = str(d["sample_id"].item()) if "sample_id" in files else npz_path.stem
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

                    # Attempt strict HCTT-N validation without faking compatibility
                    try:
                        rec = load_hcttn_episode(npz_path)
                        episodes_accepted += 1
                        root_accepted += 1
                        n_act = int(np.sum(rec.contact_mask[-1]))
                        topology_counts[f"N={n_act}"] += 1
                    except ActionSchemaMismatchError:
                        episodes_rejected += 1
                        root_rejected += 1
                        reason = "ACTION_SCHEMA_MISMATCH"
                        if "contact_tokens" not in files:
                            reason = "ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS"
                        rejection_reasons[reason] += 1
                        root_reasons[reason] += 1
                    except ContractViolationError as exc:
                        episodes_rejected += 1
                        root_rejected += 1
                        msg = str(exc)
                        has_bad_action = (
                            "actions" in files and d["actions"].ndim == 2 and d["actions"].shape[1] != 12
                        )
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
        split_overlap: Dict[str, Any] = {"checked": False, "overlap_count": 0}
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
                    if "seeds" in entries:
                        split_seed_sets[split_name] = {int(s) for s in entries["seeds"]}
                elif isinstance(entries, list) and entries and isinstance(entries[0], dict):
                    split_id_sets[split_name] = {str(e.get("sample_id")) for e in entries}
                elif isinstance(entries, list):
                    split_id_sets[split_name] = {str(e) for e in entries}
            overlap_count = 0
            names = list(split_id_sets.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    overlap_count += len(split_id_sets[names[i]].intersection(split_id_sets[names[j]]))
            seed_overlap_count = 0
            s_names = list(split_seed_sets.keys())
            for i in range(len(s_names)):
                for j in range(i + 1, len(s_names)):
                    seed_overlap_count += len(split_seed_sets[s_names[i]].intersection(split_seed_sets[s_names[j]]))
            split_overlap = {
                "checked": True,
                "overlap_count": overlap_count,
                "seed_overlap_count": seed_overlap_count,
                "partitions": {k: len(v) for k, v in split_id_sets.items()},
            }

        audit_report = {
            "audit_version": "P63.2",
            "episodes_discovered": episodes_discovered,
            "episodes_accepted": episodes_accepted,
            "episodes_rejected": episodes_rejected,
            "duplicate_sample_ids": duplicate_sample_ids,
            "hcttn_compatible": episodes_accepted > 0 and episodes_rejected == 0,
            "action_dims_found": dict(action_dims_found),
            "state_dims_found": dict(state_dims_found),
            "contact_tokens_available_count": contact_tokens_available_count,
            "topology_coverage": dict(topology_counts),
            "target_availability": {
                "per_contact_targets_available": False if contact_tokens_available_count == 0 else True,
                "note": "Legacy Stage 3 / Stage 3.5 archives contain global 1D modes and 5D/6D actions only.",
            },
            "rejection_reasons": dict(rejection_reasons),
            "manifest_integrity": manifest_integrity,
            "split_overlap": split_overlap,
            "per_root": per_root_summary,
        }
        return audit_report

    def validate_dataset(
        self,
        dataset: HCTTNDataset,
        target_loader: Optional[HCTTNAuditTargetLoader] = None,
        split_sample_ids: Optional[Mapping[str, Set[str]]] = None,
    ) -> Dict[str, Any]:
        """Verifies episode/seed disjointness, quarantine compliance, and HCTT-N contracts."""
        if len(dataset.episodes) == 0 or len(dataset) == 0:
            raise ContractViolationError("HCTT-N dataset contains zero valid episodes/windows.")

        if split_sample_ids is not None:
            names = list(split_sample_ids.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    inter = split_sample_ids[names[i]].intersection(split_sample_ids[names[j]])
                    if inter:
                        raise ContractViolationError(
                            f"Split overlap detected between '{names[i]}' and '{names[j]}': {sorted(inter)[:5]}"
                        )

        for ep in dataset.episodes:
            if is_compromised_holdout_sample_id(ep.sample_id):
                raise CompromisedHoldoutError(f"Quarantined sample_id '{ep.sample_id}' in dataset.")
            if target_loader is not None and ep.sample_id not in target_loader.targets_by_sample_id:
                raise ContractViolationError(f"Missing target record for episode '{ep.sample_id}'.")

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
        batch_size: int = 16,
        allow_synthetic_verification: bool = False,
    ) -> Dict[str, Any]:
        """Executes deterministic read-only HCTT-N benchmark evaluation."""
        self.validate_dataset(dataset, target_loader=target_loader)

        if checkpoint_path is None and not allow_synthetic_verification:
            raise ContractViolationError(
                "No eligible trained HCTT-N checkpoint provided; refusing real benchmark execution on untrained weights."
            )
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_file():
                raise ContractViolationError(f"Checkpoint not found: {ckpt}")
            ckpt_sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        else:
            ckpt_sha256 = "SYNTHETIC_VERIFICATION_ONLY_UNTRAINED"

        if model is None:
            raise ContractViolationError("HCTTNWorldModel instance must be supplied.")

        collator = HCTTNBatchCollator()
        all_samples = [dataset[i] for i in range(len(dataset))]
        batch_reports: List[Dict[str, Any]] = []

        for start in range(0, len(all_samples), batch_size):
            chunk = all_samples[start : start + batch_size]
            collated = collator(chunk)
            targets = collated["targets"]
            if target_loader is not None:
                targets = target_loader.extract_batch_targets(
                    sample_ids=collated["sample_ids"],
                    anchor_steps=collated["anchor_steps"],
                    base_targets=targets,
                    future_horizon=dataset.future_horizon,
                )
            rep = self.evaluator.evaluate_model(
                model=model,
                inputs=collated["inputs"],
                targets=targets,
                future_valid_mask=collated["future_valid_mask"],
                future_contact_mask=collated["future_contact_mask"],
            )
            batch_reports.append(rep)

        # Aggregate topology counts & head summaries across batches
        agg_topology: Counter[str] = Counter()
        for rep in batch_reports:
            for k, v in rep["batch_summary"]["contact_topology_counts"].items():
                agg_topology[k] += int(v)

        canonical_manifest = {
            "benchmark": "P63.2_HCTTN_READ_ONLY",
            "episodes": sorted(
                [{"sample_id": ep.sample_id, "task": ep.task, "length": ep.episode_length} for ep in dataset.episodes],
                key=lambda x: x["sample_id"],
            ),
            "window_count": len(dataset),
        }
        manifest_sha256 = hashlib.sha256(
            json.dumps(canonical_manifest, sort_keys=True).encode("utf-8")
        ).hexdigest()

        # Summarize head evaluation status & sample counts across batches
        head_summary: Dict[str, Any] = {}
        for head in list(HCTTN_HEAD_NAMES) + ["inertia"]:
            statuses = [r["head_metrics"][head]["status"] for r in batch_reports]
            total_samples = sum(int(r["head_metrics"][head]["sample_count"]) for r in batch_reports)
            if "UNSUPPORTED" in statuses:
                status = "UNSUPPORTED"
            elif "EVALUATED" in statuses:
                status = "EVALUATED"
            elif "UNIDENTIFIABLE" in statuses:
                status = "UNIDENTIFIABLE"
            else:
                status = "NOT_AVAILABLE"
            head_summary[head] = {
                "status": status,
                "sample_count": total_samples,
                "last_batch_metrics": batch_reports[-1]["head_metrics"][head],
            }

        report: Dict[str, Any] = {
            "benchmark_id": "P63.2_HCTTN_BENCHMARK",
            "mode": "SYNTHETIC_SOFTWARE_VERIFICATION" if allow_synthetic_verification else "TRAINED_CHECKPOINT_EVALUATION",
            "manifest_sha256": manifest_sha256,
            "checkpoint_sha256": ckpt_sha256,
            "episode_count": len(dataset.episodes),
            "window_count": len(dataset),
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
        return report

    def generate_benchmark_report(
        self,
        report: Mapping[str, Any],
        output_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Validates redaction on a benchmark report and optionally writes it to disk."""
        rep = dict(report)
        verify_redacted_benchmark_output(rep)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
        return rep
