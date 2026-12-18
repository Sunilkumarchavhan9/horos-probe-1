#!/usr/bin/env python3
"""HOROS PROBE-1 — Standalone Evaluation Entrypoint for EXP-001 World Models.

Evaluates a trained Probe1PyTorchWorldModel checkpoint against Persistence and
SimpleLinearDynamicsBaseline across strictly separate train, val, and test splits.
"""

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
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.probe1_evaluation import (  # noqa: E402
    SimpleLinearDynamicsBaseline,
    evaluate_split_against_baselines,
    load_probe1_checkpoint,
)


def run_evaluation(
    *,
    dataset_dir: Path,
    checkpoint_path: Path,
    output_path: Path,
    device: str = "cpu",
    horizons: tuple[int, ...] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Load validated HDF5 episodes + checkpoint and evaluate train/val/test separately."""
    h5_files = sorted(dataset_dir.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5 episode files found in {dataset_dir}.")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model, normalizer, ckpt = load_probe1_checkpoint(checkpoint_path, device=device)
    episodes = [load_hdf5_episode_for_probe1(p) for p in h5_files]
    splits = split_episodes_by_config(episodes)

    m_cfg = model.config
    train_ds = build_causal_training_windows(
        splits["train"], history_len=m_cfg.history_len, horizon=m_cfg.horizon
    )
    val_ds = build_causal_training_windows(
        splits["val"], history_len=m_cfg.history_len, horizon=m_cfg.horizon
    )
    test_ds = build_causal_training_windows(
        splits["test"], history_len=m_cfg.history_len, horizon=m_cfg.horizon
    )

    linear_baseline = (
        SimpleLinearDynamicsBaseline().fit(train_ds) if train_ds.inputs.obs_history.shape[0] > 0 else None
    )

    report: Dict[str, Any] = {
        "experiment_id": "PROBE-1-EXP-001",
        "checkpoint_path": str(checkpoint_path),
        "dataset_dir": str(dataset_dir),
        "num_h5_files": len(h5_files),
        "model_config": ckpt.get("config") or ckpt.get("model_config"),
        "splits": {
            "train": evaluate_split_against_baselines(
                split_name="train",
                dataset=train_ds,
                model=model,
                normalizer=normalizer,
                linear_baseline=linear_baseline,
                device=device,
                horizons=horizons,
            ),
            "validation": evaluate_split_against_baselines(
                split_name="val",
                dataset=val_ds,
                model=model,
                normalizer=normalizer,
                linear_baseline=linear_baseline,
                device=device,
                horizons=horizons,
            ),
            "test": evaluate_split_against_baselines(
                split_name="test",
                dataset=test_ds,
                model=model,
                normalizer=normalizer,
                linear_baseline=linear_baseline,
                device=device,
                horizons=horizons,
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 World-Model Evaluation")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation_report.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    report = run_evaluation(
        dataset_dir=args.dataset_dir,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        device=args.device,
    )
    print(json.dumps({"status": "EVALUATION_COMPLETE", "output": str(args.output), "num_h5_files": report["num_h5_files"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
