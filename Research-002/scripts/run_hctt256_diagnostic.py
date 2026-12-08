"""Read-only CLI runner for HCTT-256 first-run scientific diagnostic & error analysis."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-002" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_vnext.diagnostic_analysis import run_frozen_checkpoint_diagnostic  # noqa: E402


def main() -> int:
    diag_dir = REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    report = run_frozen_checkpoint_diagnostic(
        best_ckpt_path=REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "checkpoints" / "v1" / "best.pt",
        last_ckpt_path=REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "checkpoints" / "v1" / "last.pt",
        production_root=REPO_ROOT / "Research-002" / "experiments" / "stage3_production",
        split_manifest_path=REPO_ROOT / "Research-002" / "experiments" / "stage3_production" / "stage34_episode_split_manifest.json",
        phase34_checkpoint_root=REPO_ROOT / "Research-002" / "checkpoints" / "phase3_4",
        train_config_path=REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_training_config.json",
    )

    (diag_dir / "hctt256_first_run_diagnostic.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (diag_dir / "hctt256_checkpoint_manifest.json").write_text(
        json.dumps(report["artifact_manifest"], indent=2), encoding="utf-8"
    )
    print("DIAGNOSTIC_COMPLETE:", diag_dir / "hctt256_first_run_diagnostic.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
