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

from probe1_3d.probe1_data_adapter import (  # noqa: E402
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)


def validate_dataset_directory(
    dataset_dir: Path,
    *,
    expected_action_representation: Optional[str] = None,
    require_object_velocities: bool = True,
    require_context: bool = False,
    require_full_60_configs: bool = False,
) -> Dict[str, Any]:
    """Validate HDF5 dataset directory for action, timestamp, context, and split integrity."""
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

    valid = len(errors) == 0
    return {
        "valid": valid,
        "status": "VALID" if valid else "BLOCKED",
        "num_files": len(files),
        "num_episodes_loaded": len(episodes),
        "splits": split_report,
        "errors": errors,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Dataset Integrity Validator")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--expected-action", default=None)
    parser.add_argument("--allow-missing-velocities", action="store_true")
    parser.add_argument("--require-context", action="store_true")
    parser.add_argument("--require-full-60-configs", action="store_true")
    args = parser.parse_args(argv)

    res = validate_dataset_directory(
        args.dataset_dir,
        expected_action_representation=args.expected_action,
        require_object_velocities=not args.allow_missing_velocities,
        require_context=args.require_context,
        require_full_60_configs=args.require_full_60_configs,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
