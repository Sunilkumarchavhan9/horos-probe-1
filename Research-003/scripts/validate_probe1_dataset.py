#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.9 Fail-Closed Dataset Integrity Validation CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest  # noqa: E402
from probe1_3d.probe1_data_adapter import (  # noqa: E402
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.scientific_qualification import evaluate_scientific_dataset_qualification  # noqa: E402


def validate_dataset_directory(
    dataset_dir: Path,
    *,
    expected_action_representation: Optional[str] = None,
    require_object_velocities: bool = True,
    require_context: bool = False,
    require_full_60_configs: bool = False,
    manifest_path: Optional[Path] = None,
    require_manifest: bool = False,
) -> Dict[str, Any]:
    """Validate HDF5 dataset directory for action, timestamp, context, manifest, and split integrity."""
    errors: List[str] = []
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return {"valid": False, "status": "BLOCKED", "errors": [f"Dataset directory missing: {dataset_dir}"], "counts": {}}

    files = sorted(dataset_dir.glob("*.h5")) + sorted(dataset_dir.glob("*.hdf5"))
    if not files:
        return {"valid": False, "status": "BLOCKED", "errors": [f"No HDF5 files found in {dataset_dir}"], "counts": {}}

    episodes = []
    for fp in files:
        try:
            episodes.append(
                load_hdf5_episode_for_probe1(
                    fp,
                    expected_action_representation=expected_action_representation,
                    require_object_velocities=require_object_velocities,
                    require_context=require_context,
                )
            )
        except Exception as exc:
            errors.append(f"{fp.name}: {exc}")

    # Optional/required collection_manifest.json + SHA-256 + outcome + provenance gate
    resolved_manifest = manifest_path
    if resolved_manifest is None:
        for cand in (dataset_dir / "collection_manifest.json", dataset_dir.parent / "collection_manifest.json"):
            if cand.exists():
                resolved_manifest = cand
                break

    manifest_audit: Dict[str, Any] = {"checked": False}
    if require_manifest and (resolved_manifest is None or not resolved_manifest.exists()):
        errors.append("collection_manifest.json is required but missing.")
    elif resolved_manifest is not None and resolved_manifest.exists():
        manifest_audit["checked"] = True
        manifest_audit["manifest_path"] = str(resolved_manifest)
        sidecar = resolved_manifest.with_name(f"{resolved_manifest.stem}.manifest.json")
        if sidecar.exists():
            sha_res = verify_report_against_detached_manifest(
                report_path=resolved_manifest, manifest_path=sidecar
            )
            ok_sha = sha_res.status == "PASS"
            manifest_audit["sha256_verified"] = ok_sha
            if not ok_sha:
                errors.append(f"manifest_sha256: {sha_res.failure_reason or sha_res.actual_observation}")
        try:
            m_obj = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            q_passed = bool((m_obj.get("quality_report") or {}).get("passed"))
            manifest_audit["quality_passed"] = q_passed
            if not q_passed:
                errors.append("manifest_quality_report: quality_report.passed is False.")
            ep_recs = m_obj.get("episodes") or []
            missing_outcomes = [
                r.get("episode_id", idx)
                for idx, r in enumerate(ep_recs)
                if not r.get("termination_reason") or not r.get("episode_outcome")
            ]
            if missing_outcomes:
                errors.append(f"manifest_outcomes: missing outcome/termination labels for {missing_outcomes}")
            cfg_vers = m_obj.get("config_verifications") or []
            unverified_cfgs = [v.get("episode_id") for v in cfg_vers if not v.get("verified")]
            if unverified_cfgs:
                errors.append(f"manifest_provenance: unverified physical context for {unverified_cfgs}")
            manifest_audit["provenance_verified"] = len(cfg_vers) > 0 and not unverified_cfgs
        except Exception as exc:
            errors.append(f"manifest_parse: {exc}")

    split_report: Dict[str, Any] = {}
    if not errors and episodes:
        try:
            splits = split_episodes_by_config(episodes, require_full_60_configs=require_full_60_configs)
            split_report = {
                s: {
                    "episodes": len(v),
                    "unique_configs": len({ep.config_id for ep in v}),
                }
                for s, v in splits.items()
            }
        except Exception as exc:
            errors.append(f"split_audit: {exc}")

    label_summary = {
        "contact_labels_available": any(ep.label_availability.get("contact_labels") == "AVAILABLE" for ep in episodes),
        "risk_labels_available": any(ep.label_availability.get("risk_labels") == "AVAILABLE" for ep in episodes),
        "quaternions_normalized": len(errors) == 0 and len(episodes) > 0,
    }

    valid = len(errors) == 0
    return {
        "valid": valid,
        "status": "VALID" if valid else "BLOCKED",
        "num_files": len(files),
        "num_episodes_loaded": len(episodes),
        "splits": split_report,
        "label_availability": label_summary,
        "manifest_audit": manifest_audit,
        "errors": errors,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Dataset Integrity Validator")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--expected-action", default=None)
    parser.add_argument("--allow-missing-velocities", action="store_true")
    parser.add_argument("--require-context", action="store_true")
    parser.add_argument("--require-full-60-configs", action="store_true")
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--require-manifest", action="store_true")
    parser.add_argument("--scientific-report", action="store_true")
    parser.add_argument("--require-scientific-qualification", action="store_true")
    args = parser.parse_args(argv)

    res = validate_dataset_directory(
        args.dataset_dir,
        expected_action_representation=args.expected_action,
        require_object_velocities=not args.allow_missing_velocities,
        require_context=args.require_context,
        require_full_60_configs=args.require_full_60_configs,
        manifest_path=args.manifest_path,
        require_manifest=args.require_manifest,
    )
    ok = bool(res["valid"])
    if args.scientific_report or args.require_scientific_qualification:
        sci = evaluate_scientific_dataset_qualification(
            args.dataset_dir,
            manifest_path=args.manifest_path,
        )
        res["scientific_qualification"] = sci
        if args.require_scientific_qualification and not sci.get("scientifically_qualified"):
            ok = False
    print(json.dumps(res, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
