"""Reproducible CLI launcher for HCTT-256 first world model training.

Supports `--preflight-only` for read-only verification under `TRAINING_PERMITTED=0`.
Actual training refuses to run unless human authorization has unlocked
`TRAINING_PERMITTED=1` and `EXECUTION_AUTHORIZED=1`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Alias for --resume: SHA-256 verified source last.pt checkpoint path for resume.",
    )
    parser.add_argument(
        "--source-best-checkpoint",
        type=Path,
        default=None,
        help="Optional SHA-256 verified source best.pt checkpoint path for resume preservation.",
    )
    parser.add_argument(
        "--original-auth-artifact",
        type=Path,
        default=None,
        help="Required in Experiment 2 (v2) resume mode: consumed original authorization JSON path.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Isolated output directory override (permitted only in resume mode).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Isolated checkpoint directory override (permitted only in resume mode).",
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
    resume_ckpt = args.resume_checkpoint if args.resume_checkpoint is not None else args.resume
    if args.resume is not None and args.resume_checkpoint is not None and args.resume != args.resume_checkpoint:
        raise ContractViolationError("--resume and --resume-checkpoint specify different paths")
    if (args.output_dir is not None or args.checkpoint_dir is not None) and resume_ckpt is None:
        raise ContractViolationError("--output-dir and --checkpoint-dir overrides are only permitted in resume mode")

    overrides = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.checkpoint_dir is not None:
        overrides["checkpoint_dir"] = args.checkpoint_dir
    if overrides:
        cfg = replace(cfg, **overrides)

    if not args.preflight_only and cfg.objective_version == "v2" and resume_ckpt is not None:
        if args.original_auth_artifact is None:
            raise ContractViolationError("--original-auth-artifact is required in Experiment 2 (v2) resume mode")
        if not args.original_auth_artifact.is_file():
            raise ContractViolationError(
                f"--original-auth-artifact file does not exist or is unreadable: {args.original_auth_artifact}"
            )
        try:
            args.original_auth_artifact.read_bytes()
        except OSError as exc:
            raise ContractViolationError(
                f"--original-auth-artifact cannot be read: {args.original_auth_artifact}"
            ) from exc

    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    if args.preflight_only:
        if resume_ckpt is not None:
            raise ContractViolationError("--resume cannot be combined with --preflight-only")
        summary = trainer.preflight_verify(initialize_from=args.initialize_from)
        print(json.dumps(summary, indent=2))
        return 0

    report = trainer.train(
        resume_from=resume_ckpt,
        initialize_from=args.initialize_from,
        auth_artifact_path=args.auth_artifact,
        entry_point="Research-002/scripts/train_hctt256.py",
        source_best_checkpoint=args.source_best_checkpoint,
        original_auth_artifact_path=args.original_auth_artifact,
    )
    print(json.dumps({"experiment_id": report["experiment_id"], "best_val_loss": report["best_val_loss"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
