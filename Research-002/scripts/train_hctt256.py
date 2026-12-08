"""Reproducible CLI launcher for HCTT-256 first world model training.

Supports `--preflight-only` for read-only verification under `TRAINING_PERMITTED=0`.
Actual training refuses to run unless human authorization has unlocked
`TRAINING_PERMITTED=1` and `EXECUTION_AUTHORIZED=1`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-002" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_vnext.contracts import ContractViolationError  # noqa: E402
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 HCTT-256 Training Launcher")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_training_config.json",
        help="Path to pinned HCTTTrainingConfig JSON.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training from (same experiment).",
    )
    parser.add_argument(
        "--initialize-from",
        type=Path,
        default=None,
        help="Optional SHA-256 verified parent checkpoint path for weights-only initialization.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("auto", "cpu", "cuda"),
        help="Override compute device.",
    )
    parser.add_argument(
        "--auth-artifact",
        type=Path,
        default=None,
        help="Path to human-approved scoped offline training authorization JSON.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run read-only dataset, fingerprint, and no-grad forward verification without gradient updates.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = HCTTTrainingConfig.from_json(args.config)
    if args.device is not None:
        cfg = HCTTTrainingConfig(**{**cfg.to_dict(), "device": args.device})

    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    if args.preflight_only:
        if args.resume is not None:
            raise ContractViolationError("--resume cannot be combined with --preflight-only")
        summary = trainer.preflight_verify(initialize_from=args.initialize_from)
        print(json.dumps(summary, indent=2))
        return 0

    report = trainer.train(
        resume_from=args.resume,
        initialize_from=args.initialize_from,
        auth_artifact_path=args.auth_artifact,
        entry_point="Research-002/scripts/train_hctt256.py",
    )
    print(json.dumps({"experiment_id": report["experiment_id"], "best_val_loss": report["best_val_loss"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
