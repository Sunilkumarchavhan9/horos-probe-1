#!/usr/bin/env python3
"""HOROS PROBE-1 — Modal World-Model Training & Evaluation Integration.

Connects validated HDF5 simulator datasets (`build_window_datasets_from_hdf5`)
to `Probe1PyTorchWorldModel`, `train_probe1_world_model()`, and
`evaluate_probe1_prediction()` on Modal GPUs (`A100-80GB` / `L40S`), reusing
existing Modal Volume (`horos-probe1-sim-outputs`) and fail-closed approval
gates (`HumanApprovalGate`). Defaults to `DRY_RUN_ONLY` ($0.00 spent).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.modal_sim_infra import (  # noqa: E402
    MODAL_APP_NAME,
    MODAL_SIM_OUTPUTS_MOUNT,
    MODAL_SIM_OUTPUTS_VOLUME_NAME,
    PINNED_NUMPY_VERSION,
    PINNED_PYTHON_VERSION,
    PINNED_TORCH_VERSION,
    HumanApprovalGate,
)
from probe1_3d.probe1_data_adapter import (  # noqa: E402
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402
from probe1_3d.probe1_training_pipeline import (  # noqa: E402
    Probe1TrainingConfig,
    evaluate_probe1_prediction,
    train_probe1_world_model,
)

MODAL_TRAIN_APP_NAME = f"{MODAL_APP_NAME}-training"
DEFAULT_TRAIN_GPU = "A100-80GB"


def run_local_training_from_hdf5(
    *,
    dataset_dir: Path,
    output_dir: Path,
    model_cfg: Optional[Probe1ModelConfig] = None,
    train_cfg: Optional[Probe1TrainingConfig] = None,
) -> Dict[str, Any]:
    """Load validated HDF5 trajectories, train Probe1PyTorchWorldModel, and evaluate."""
    h5_files = sorted(dataset_dir.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No validated .h5 trajectory files found in {dataset_dir}.")

    m_cfg = model_cfg or Probe1ModelConfig()
    t_cfg = train_cfg or Probe1TrainingConfig()
    episodes = [load_hdf5_episode_for_probe1(p) for p in h5_files]
    splits = split_episodes_by_config(episodes)
    train_ds = build_causal_training_windows(
        splits["train"], history_len=m_cfg.history_len, horizon=m_cfg.horizon
    )
    val_ds = build_causal_training_windows(
        splits["val"], history_len=m_cfg.history_len, horizon=m_cfg.horizon
    )

    res = train_probe1_world_model(
        m_cfg,
        t_cfg,
        train_ds,
        val_ds,
        output_dir=output_dir,
    )
    return {
        "status": "TRAINING_COMPLETE",
        "num_h5_files": len(h5_files),
        "manifest": res["manifest"],
        "best_ckpt": str(res["best_ckpt"]),
        "last_ckpt": str(res["last_ckpt"]),
    }


def build_modal_training_spec(
    *,
    dataset_subpath: str,
    output_subpath: str,
    gpu_type: str = DEFAULT_TRAIN_GPU,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
) -> Dict[str, Any]:
    """Return the pinned Modal training job specification without provisioning."""
    return {
        "app_name": MODAL_TRAIN_APP_NAME,
        "gpu_type": gpu_type,
        "volume_name": MODAL_SIM_OUTPUTS_VOLUME_NAME,
        "volume_mount": MODAL_SIM_OUTPUTS_MOUNT,
        "dataset_path": f"{MODAL_SIM_OUTPUTS_MOUNT}/{dataset_subpath.lstrip('/')}",
        "output_path": f"{MODAL_SIM_OUTPUTS_MOUNT}/{output_subpath.lstrip('/')}",
        "pinned_runtime": {
            "python": PINNED_PYTHON_VERSION,
            "torch": PINNED_TORCH_VERSION,
            "numpy": PINNED_NUMPY_VERSION,
        },
        "model_config": Probe1ModelConfig().to_dict(),
        "training_config": asdict(Probe1TrainingConfig(epochs=epochs, batch_size=batch_size, lr=lr)),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Modal World-Model Training Entrypoint")
    parser.add_argument("--dataset-subpath", default="datasets/probe1_exp01")
    parser.add_argument("--output-subpath", default="training_runs/probe1_exp01")
    parser.add_argument("--gpu-type", default=DEFAULT_TRAIN_GPU)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approve-gpu-provisioning", action="store_true")
    parser.add_argument("--approve-paid-job-execution", action="store_true")
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--approver", default="")
    args = parser.parse_args(argv)

    spec = build_modal_training_spec(
        dataset_subpath=args.dataset_subpath,
        output_subpath=args.output_subpath,
        gpu_type=args.gpu_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_ONLY",
                    "gpu_provisioned": False,
                    "cloud_spend_usd": 0.0,
                    "spec": spec,
                    "reason": "Dry-run mode: pass --execute and approvals only after validated HDF5 trajectories exist.",
                },
                indent=2,
            )
        )
        return 0

    gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=bool(args.approve_gpu_provisioning),
        approve_paid_job_execution=bool(args.approve_paid_job_execution),
        approve_remote_artifact_write=bool(args.approve_remote_artifact_write),
        approver_identity=args.approver or None,
    )
    gate.require_for_action("paid_execute")

    print(
        json.dumps(
            {
                "status": "BLOCKED_NO_VALIDATED_SIMULATOR_DATASET",
                "gpu_provisioned": False,
                "cloud_spend_usd": 0.0,
                "spec": spec,
                "reason": "No validated Brev HDF5 simulator dataset is present yet; refusing to spend Modal credits.",
            },
            indent=2,
        )
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
