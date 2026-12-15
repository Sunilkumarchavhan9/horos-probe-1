#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.8 Fail-Closed Training Readiness Preflight."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.probe1_data_adapter import (  # noqa: E402
    CANONICAL_STATE_DIM,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402


def evaluate_training_readiness(
    *,
    dataset_dir: Path,
    model_cfg: Probe1ModelConfig,
    require_gpu: bool = False,
) -> Dict[str, Any]:
    """Fail-closed check of dataset integrity, splits, dimensions, labels, and device readiness."""
    blockers: List[str] = []
    warnings: List[str] = []

    if not dataset_dir.exists() or not dataset_dir.is_dir():
        blockers.append(f"Dataset directory missing: {dataset_dir}")
        hdf5_files: List[Path] = []
    else:
        hdf5_files = sorted(dataset_dir.glob("*.h5")) + sorted(dataset_dir.glob("*.hdf5"))
        if not hdf5_files:
            blockers.append(f"No HDF5 episodes found in {dataset_dir}.")

    episodes = []
    for fp in hdf5_files:
        try:
            episodes.append(load_hdf5_episode_for_probe1(fp))
        except Exception as exc:
            blockers.append(f"Failed loading {fp.name}: {exc}")

    split_summary: Dict[str, int] = {}
    if episodes:
        try:
            splits = split_episodes_by_config(episodes)
            split_summary = {k: len(v) for k, v in splits.items()}
            cfg_sets = {k: {ep.config_id for ep in v} for k, v in splits.items()}
            if (cfg_sets["train"] & cfg_sets["val"]) or (cfg_sets["train"] & cfg_sets["test"]) or (cfg_sets["val"] & cfg_sets["test"]):
                blockers.append("Configuration leakage detected across train/val/test splits.")
        except Exception as exc:
            blockers.append(f"Split validation failed: {exc}")

    if model_cfg.state_dim != CANONICAL_STATE_DIM:
        warnings.append(f"model_cfg.state_dim={model_cfg.state_dim} != canonical {CANONICAL_STATE_DIM}.")

    torch_ok = False
    cuda_ok = False
    try:
        import torch  # type: ignore

        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        blockers.append("PyTorch is not installed in current Python environment.")

    if require_gpu and not cuda_ok:
        blockers.append("CUDA GPU required (--require-gpu) but torch.cuda.is_available() is False.")

    est_param_mb = round((model_cfg.hidden_dim * model_cfg.hidden_dim * 8 * 4) / (1024 * 1024), 3)
    ready = len(blockers) == 0
    return {
        "ready": ready,
        "status": "READY_FOR_TRAINING" if ready else "BLOCKED",
        "dataset_dir": str(dataset_dir),
        "num_episodes": len(episodes),
        "split_counts": split_summary,
        "torch_available": torch_ok,
        "cuda_available": cuda_ok,
        "estimated_model_mb": est_param_mb,
        "model_config": model_cfg.to_dict(),
        "blocking_reasons": blockers,
        "warnings": warnings,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.4.8 Training Readiness Preflight")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=("residual_mlp", "gru", "transformer"), default="gru")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args(argv)

    cfg = Probe1ModelConfig(architecture=args.architecture, obs_dim=CANONICAL_STATE_DIM, state_dim=CANONICAL_STATE_DIM)
    res = evaluate_training_readiness(dataset_dir=args.dataset_dir, model_cfg=cfg, require_gpu=args.require_gpu)
    print(json.dumps(res, indent=2))
    return 0 if res["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
