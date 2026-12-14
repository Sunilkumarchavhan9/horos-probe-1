#!/usr/bin/env python3
"""HOROS PROBE-1 — Modal Simulation Application Entry Point (NVIDIA L40S).

Defaults to --dry-run (zero remote image builds, zero GPU provisioning, zero spend).
Live Modal execution requires explicit human approval flags and NVIDIA EULA acceptance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.modal_sim_infra import (  # noqa: E402
    MODAL_APP_NAME,
    MODAL_GPU_TYPE,
    MODAL_KIT_CACHE_MOUNT,
    MODAL_KIT_CACHE_VOLUME_NAME,
    MODAL_MEMORY_MIB,
    MODAL_NGC_SECRET_NAME,
    MODAL_SIM_OUTPUTS_MOUNT,
    MODAL_SIM_OUTPUTS_VOLUME_NAME,
    MODAL_SMOKE_TEST_REPORT_DIR,
    MODAL_TIMEOUT_SECONDS,
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    build_runtime_gpu_attestation,
    plan_or_validate_modal_job,
    redact_secrets,
)

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover - CPU CI without modal installed
    modal = None


if modal is not None:  # pragma: no cover - requires Modal runtime
    app = modal.App(MODAL_APP_NAME)
    sim_outputs_volume = modal.Volume.from_name(
        MODAL_SIM_OUTPUTS_VOLUME_NAME, create_if_missing=True
    )
    kit_cache_volume = modal.Volume.from_name(
        MODAL_KIT_CACHE_VOLUME_NAME, create_if_missing=True
    )
    ngc_secret = modal.Secret.from_name(MODAL_NGC_SECRET_NAME)
    sim_image = modal.Image.from_dockerfile(
        str(REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"),
        add_python="3.11",
    )

    @app.function(
        image=sim_image,
        gpu=MODAL_GPU_TYPE,
        memory=MODAL_MEMORY_MIB,
        timeout=MODAL_TIMEOUT_SECONDS,
        volumes={
            MODAL_SIM_OUTPUTS_MOUNT: sim_outputs_volume,
            MODAL_KIT_CACHE_MOUNT: kit_cache_volume,
        },
        secrets=[ngc_secret],
    )
    def run_probe1_smoke_test_remote(
        *,
        job_id: str,
        isaaclab_repo: str = "/opt/IsaacLab",
        output_dir: str = MODAL_SMOKE_TEST_REPORT_DIR,
        accept_nvidia_eula: bool = False,
        approve_remote_image_build: bool = False,
        approve_gpu_provisioning: bool = False,
        approve_paid_job_execution: bool = False,
        approve_remote_artifact_write: bool = False,
        approver_identity: str = "",
    ) -> Dict[str, Any]:
        """Execute Phase 0.3B smoke test on Modal L40S only after explicit approval."""
        import os
        import subprocess

        gate = HumanApprovalGate(
            nvidia_eula_accepted=accept_nvidia_eula,
            approve_remote_image_build=approve_remote_image_build,
            approve_gpu_provisioning=approve_gpu_provisioning,
            approve_paid_job_execution=approve_paid_job_execution,
            approve_remote_artifact_write=approve_remote_artifact_write,
            approver_identity=approver_identity,
        )
        for action in ("gpu_provision", "paid_execute", "remote_write"):
            gate.require_for_action(action)

        os.environ["ACCEPT_EULA"] = "Y"
        os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

        cmd = [
            sys.executable,
            "Research-003/scripts/run_phase03b_smoke_test.py",
            "--isaaclab-repo",
            isaaclab_repo,
            "--output-dir",
            output_dir,
            "--accept-nvidia-eula",
            "--execute",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        sim_outputs_volume.commit()
        kit_cache_volume.commit()

        attestation = build_runtime_gpu_attestation(
            gpu_name=MODAL_GPU_TYPE,
            gpu_vram_mib=None,
            nvidia_driver_version=None,
            cuda_available=True,
            vulkan_icd_present=Path("/usr/share/vulkan/icd.d").exists(),
            headless_rgbd_verified=(proc.returncode == 0),
        )
        return redact_secrets(
            {
                "job_id": job_id,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "attestation": attestation,
            }
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Modal Simulation CLI")
    parser.add_argument("--job-id", default="phase03b-smoke-dry-run")
    parser.add_argument(
        "--job-kind",
        choices=("smoke_test", "physics_pass", "rgbd_replay"),
        default="smoke_test",
    )
    parser.add_argument("--execute", action="store_true", help="Disable dry-run and dispatch live Modal job.")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    parser.add_argument("--approve-remote-image-build", action="store_true")
    parser.add_argument("--approve-gpu-provisioning", action="store_true")
    parser.add_argument("--approve-paid-job-execution", action="store_true")
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--approver", default="")
    args = parser.parse_args(argv)

    infra_cfg = ModalSimInfraConfig(dry_run=not args.execute)
    gate = HumanApprovalGate(
        nvidia_eula_accepted=args.accept_nvidia_eula,
        approve_remote_image_build=args.approve_remote_image_build,
        approve_gpu_provisioning=args.approve_gpu_provisioning,
        approve_paid_job_execution=args.approve_paid_job_execution,
        approve_remote_artifact_write=args.approve_remote_artifact_write,
        approver_identity=args.approver or None,
    )
    job_cfg = ModalJobConfig(
        job_id=args.job_id,
        job_kind=args.job_kind,
        dry_run=not args.execute,
        approval=gate,
    )

    try:
        plan = plan_or_validate_modal_job(job_cfg, infra_cfg)
    except (PermissionError, ValueError) as exc:
        print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
        return 1

    if plan.get("dry_run", True):
        print(json.dumps(plan, indent=2))
        return 0

    if modal is None:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "Modal Python SDK is not installed in this environment.",
                },
                indent=2,
            )
        )
        return 1

    with app.run():  # pragma: no cover - requires live Modal account
        result = run_probe1_smoke_test_remote.remote(
            job_id=job_cfg.job_id,
            isaaclab_repo=job_cfg.isaaclab_repo,
            output_dir=job_cfg.output_dir,
            accept_nvidia_eula=gate.nvidia_eula_accepted,
            approve_remote_image_build=gate.approve_remote_image_build,
            approve_gpu_provisioning=gate.approve_gpu_provisioning,
            approve_paid_job_execution=gate.approve_paid_job_execution,
            approve_remote_artifact_write=gate.approve_remote_artifact_write,
            approver_identity=gate.approver_identity or "",
        )
    print(json.dumps(redact_secrets(result), indent=2))
    return 0 if result.get("returncode") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
