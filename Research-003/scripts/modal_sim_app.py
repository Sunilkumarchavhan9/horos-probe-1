#!/usr/bin/env python3
"""HOROS PROBE-1 — Modal Simulation Application Entry Point (NVIDIA L40S).

Defaults to --dry-run (zero remote image builds, zero GPU provisioning, zero spend).
Live Modal execution requires explicit human approval flags and NVIDIA EULA acceptance.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = (
    _SCRIPT_PATH.parents[2]
    if len(_SCRIPT_PATH.parents) > 2
    else Path("/workspace/horos-probe-1")
)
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
    NvidiaEulaAcceptanceRecord,
    apply_nvidia_eula_env_after_validation,
    build_runtime_gpu_attestation,
    plan_or_validate_modal_job,
    redact_secrets,
)
from probe1_3d.phase03g_qualification import persist_and_verify_modal_artifacts  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover - CPU CI without modal installed
    modal = None


def _build_validated_image_build_args(gate: HumanApprovalGate) -> Dict[str, str]:
    """Return EULA build_args only after validating image_build and EULA acceptance."""
    gate.require_for_action("image_build")
    gate.require_valid_eula_record()
    return {"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"}


def run_probe1_smoke_test_remote_fn(
    *,
    job_id: str,
    job_kind: str = "smoke_test",
    isaaclab_repo: str = "/opt/IsaacLab",
    output_dir: str = MODAL_SMOKE_TEST_REPORT_DIR,
    max_duration_seconds: int = 900,
    accept_nvidia_eula: bool = False,
    approve_remote_image_build: bool = False,
    approve_gpu_provisioning: bool = False,
    approve_paid_job_execution: bool = False,
    approve_remote_artifact_write: bool = False,
    approver_identity: str = "",
    eula_accepted_at: str = "",
    eula_version: str = "NVIDIA-Isaac-Sim-5.1.0-EULA",
    eula_source: str = "cli_explicit_flag",
) -> Dict[str, Any]:  # pragma: no cover - executes inside Modal container
    """Module-scope Modal worker entrypoint (registered with serialized=False)."""
    sim_outputs_vol = modal.Volume.from_name(MODAL_SIM_OUTPUTS_VOLUME_NAME) if modal is not None else None
    kit_cache_vol = modal.Volume.from_name(MODAL_KIT_CACHE_VOLUME_NAME) if modal is not None else None
    return _execute_remote_worker(
        job_id=job_id,
        job_kind=job_kind,
        isaaclab_repo=isaaclab_repo,
        output_dir=output_dir,
        max_duration_seconds=max_duration_seconds,
        accept_nvidia_eula=accept_nvidia_eula,
        approve_remote_image_build=approve_remote_image_build,
        approve_gpu_provisioning=approve_gpu_provisioning,
        approve_paid_job_execution=approve_paid_job_execution,
        approve_remote_artifact_write=approve_remote_artifact_write,
        approver_identity=approver_identity,
        eula_accepted_at=eula_accepted_at,
        eula_version=eula_version,
        eula_source=eula_source,
        sim_outputs_volume=sim_outputs_vol,
        kit_cache_volume=kit_cache_vol,
    )


def _create_modal_app_and_worker(
    *,
    eula_build_args: Optional[Dict[str, str]] = None,
) -> Tuple[Any, Any]:  # pragma: no cover - requires Modal runtime
    sim_outputs_volume = modal.Volume.from_name(
        MODAL_SIM_OUTPUTS_VOLUME_NAME, create_if_missing=True
    )
    kit_cache_volume = modal.Volume.from_name(
        MODAL_KIT_CACHE_VOLUME_NAME, create_if_missing=True
    )
    ngc_secret = (
        modal.Secret.from_name(
            MODAL_NGC_SECRET_NAME,
            required_keys=["NGC_API_KEY"],
        )
        if os.environ.get("HOROS_USE_NGC_RUNTIME_SECRET") == "1"
        else None
    )
    dockerfile_str = str(REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23")
    if eula_build_args:
        sig_params = inspect.signature(modal.Image.from_dockerfile).parameters
        supports_build_args = "build_args" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
        if not supports_build_args:
            raise RuntimeError(
                "Modal SDK modal.Image.from_dockerfile lacks build_args support required for gated EULA acceptance."
            )
        base_image = modal.Image.from_dockerfile(dockerfile_str, build_args=eula_build_args)
    else:
        base_image = modal.Image.from_dockerfile(dockerfile_str)
    sim_image = (
        base_image
        .env(
            {
                "PYTHONPATH": "/workspace/horos-probe-1/Research-003/src",
                "XDG_CACHE_HOME": f"{MODAL_KIT_CACHE_MOUNT}/xdg_cache",
                "OMNI_CACHE_DIR": f"{MODAL_KIT_CACHE_MOUNT}/omni_cache",
            }
        )
        .add_local_dir(
            str(REPO_ROOT / "Research-003"),
            remote_path="/workspace/horos-probe-1/Research-003",
            ignore=["**/__pycache__", "**/*.pyc", ".pytest_cache"],
        )
    )
    local_app = modal.App(MODAL_APP_NAME)
    registered_worker = local_app.function(
        image=sim_image,
        gpu=MODAL_GPU_TYPE,
        memory=MODAL_MEMORY_MIB,
        timeout=MODAL_TIMEOUT_SECONDS,
        serialized=False,
        volumes={
            MODAL_SIM_OUTPUTS_MOUNT: sim_outputs_volume,
            MODAL_KIT_CACHE_MOUNT: kit_cache_volume,
        },
        secrets=[ngc_secret] if ngc_secret is not None else [],
    )(run_probe1_smoke_test_remote_fn)

    return local_app, registered_worker


def _execute_remote_worker(
    *,
    job_id: str,
    job_kind: str,
    isaaclab_repo: str,
    output_dir: str,
    max_duration_seconds: int,
    accept_nvidia_eula: bool,
    approve_remote_image_build: bool,
    approve_gpu_provisioning: bool,
    approve_paid_job_execution: bool,
    approve_remote_artifact_write: bool,
    approver_identity: str,
    eula_accepted_at: str,
    eula_version: str,
    eula_source: str,
    sim_outputs_volume: Any,
    kit_cache_volume: Any,
) -> Dict[str, Any]:
        """Execute Phase 0.3B/0.3F/0.3G qualification on Modal L40S only after explicit approval."""
        import subprocess

        eula_record = (
            NvidiaEulaAcceptanceRecord(
                accepted=accept_nvidia_eula,
                approver_identity=approver_identity or None,
                accepted_at_utc=eula_accepted_at or None,
                eula_version=eula_version,
                acceptance_source=eula_source,
            )
            if accept_nvidia_eula or eula_accepted_at
            else None
        )
        gate = HumanApprovalGate(
            nvidia_eula_accepted=accept_nvidia_eula,
            approve_remote_image_build=approve_remote_image_build,
            approve_gpu_provisioning=approve_gpu_provisioning,
            approve_paid_job_execution=approve_paid_job_execution,
            approve_remote_artifact_write=approve_remote_artifact_write,
            approver_identity=approver_identity,
            eula_record=eula_record,
        )
        gate.require_all_live_approvals()
        if job_kind in ("phase03g_qualification", "phase043_smoke_collection", "phase043_pilot_collection"):
            apply_nvidia_eula_env_after_validation(gate)
        else:
            os.environ["ACCEPT_EULA"] = "Y"
            os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

        if job_kind == "phase03g_qualification":
            cmd = [
                sys.executable,
                "Research-003/scripts/run_phase03g_qualification.py",
                "--supervised",
                "--job-id",
                job_id,
                "--isaaclab-repo",
                isaaclab_repo,
                "--output-dir",
                output_dir,
                "--execute",
                "--accept-nvidia-eula",
                "--approve-remote-image-build",
                "--approve-gpu-provisioning",
                "--approve-paid-job-execution",
                "--approve-remote-artifact-write",
                "--approver",
                approver_identity,
                "--eula-accepted-at",
                eula_accepted_at,
                "--eula-version",
                eula_version,
                "--eula-source",
                eula_source,
            ]
            report_filename = "phase03g_qualification_report.json"
        elif job_kind in ("phase043_smoke_collection", "phase043_pilot_collection"):
            collection_mode = "smoke" if job_kind == "phase043_smoke_collection" else "pilot"
            cmd = [
                sys.executable,
                "Research-003/scripts/run_phase043_collection.py",
                "--mode",
                collection_mode,
                "--output-dir",
                output_dir,
                "--execute",
                "--accept-nvidia-eula",
                "--approve-remote-image-build",
                "--approve-gpu-provisioning",
                "--approve-paid-job-execution",
                "--approve-remote-artifact-write",
                "--approver",
                approver_identity,
                "--eula-accepted-at",
                eula_accepted_at,
                "--eula-version",
                eula_version,
                "--eula-source",
                eula_source,
            ]
            report_filename = "collection_manifest.json"
        elif job_kind == "phase03f_qualification":
            cmd = [
                sys.executable,
                "Research-003/scripts/run_phase03f_qualification.py",
                "--isaaclab-repo",
                isaaclab_repo,
                "--output-dir",
                output_dir,
                "--execute",
                "--accept-nvidia-eula",
                "--approve-remote-image-build",
                "--approve-gpu-provisioning",
                "--approve-paid-job-execution",
                "--approve-remote-artifact-write",
                "--approver",
                approver_identity,
            ]
            report_filename = "phase03f_qualification_report.json"
        else:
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
            report_filename = "phase03b_smoke_test_report.json"

        run_cwd = (
            str(REPO_ROOT)
            if (REPO_ROOT / "Research-003").exists()
            else ("/workspace/horos-probe-1" if Path("/workspace/horos-probe-1").exists() else None)
        )
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=run_cwd,
                capture_output=True,
                text=True,
                timeout=max_duration_seconds,
                check=False,
            )
            returncode = proc.returncode
            stdout_text = proc.stdout
            stderr_text = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr_text = f"Subprocess timed out after {max_duration_seconds}s: {exc}"

        if job_kind in ("phase03g_qualification", "phase043_smoke_collection", "phase043_pilot_collection"):
            manifest_name = (
                "phase03g_qualification_report.manifest.json"
                if job_kind == "phase03g_qualification"
                else "collection_manifest.manifest.json"
            )
            persistence = persist_and_verify_modal_artifacts(
                output_dir=Path(output_dir),
                report_filename=report_filename,
                manifest_filename=manifest_name,
                commit_fn=lambda: (sim_outputs_volume.commit(), kit_cache_volume.commit()),
            )
            if persistence["verification_status"] != "PASS":
                returncode = 1
        else:
            sim_outputs_volume.commit()
            kit_cache_volume.commit()
            persistence = None

        # Attest observed runtime facts; never infer CUDA/Vulkan/RGB-D success
        # merely from the Modal GPU request or process exit code.
        gpu_name = None
        gpu_vram_mib = None
        driver_version = None
        cuda_available = False
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                props = torch.cuda.get_device_properties(0)
                gpu_name = torch.cuda.get_device_name(0)
                gpu_vram_mib = int(props.total_memory // (1024 * 1024))
        except Exception:
            pass
        try:
            gpu_line = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).splitlines()[0]
            gpu_parts = [part.strip() for part in gpu_line.split(",")]
            if len(gpu_parts) >= 3:
                gpu_name = gpu_name or gpu_parts[0]
                gpu_vram_mib = gpu_vram_mib or int(float(gpu_parts[1]))
                driver_version = gpu_parts[2]
        except Exception:
            pass

        report_payload: Dict[str, Any] = {}
        try:
            report_payload = json.loads(
                (Path(output_dir) / report_filename).read_text(encoding="utf-8")
            )
        except Exception:
            pass
        if (
            job_kind == "phase03g_qualification"
            and persistence is not None
            and report_payload.get("job_id") != job_id
        ):
            persistence["verification_status"] = "FAIL"
            persistence["persisted"] = False
            persistence["reason"] = (
                f"Stale or mismatched report job_id {report_payload.get('job_id')!r} != expected {job_id!r}."
            )
            returncode = 1
        report_checks = report_payload.get("checks", {})
        headless_rgbd_verified = (
            report_payload.get("status") == "SMOKE_TEST_PASSED"
            and bool(report_checks.get("G_wrist_rgbd", {}).get("passed"))
            and bool(report_checks.get("H_workspace_rgbd", {}).get("passed"))
        )
        attestation = report_payload.get("attestation") or build_runtime_gpu_attestation(
            gpu_name=gpu_name,
            gpu_vram_mib=gpu_vram_mib,
            nvidia_driver_version=driver_version,
            cuda_available=cuda_available,
            vulkan_icd_present=(
                Path("/usr/share/vulkan/icd.d").exists()
                or Path("/etc/vulkan/icd.d").exists()
            ),
            headless_rgbd_verified=headless_rgbd_verified,
        )
        return redact_secrets(
            {
                "job_id": job_id,
                "job_kind": job_kind,
                "returncode": returncode,
                "timed_out": timed_out,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "report_path": str(Path(output_dir) / report_filename),
                "artifact_persistence": persistence,
                "attestation": attestation,
            }
        )


app: Any = None
run_probe1_smoke_test_remote: Any = None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Modal Simulation CLI")
    parser.add_argument("--job-id", default="phase03b-smoke-dry-run")
    parser.add_argument(
        "--job-kind",
        choices=(
            "smoke_test",
            "phase03f_qualification",
            "phase03g_qualification",
            "phase043_smoke_collection",
            "phase043_pilot_collection",
            "physics_pass",
            "rgbd_replay",
        ),
        default="smoke_test",
    )
    parser.add_argument("--max-duration-seconds", type=int, default=900)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    parser.add_argument("--execute", action="store_true", help="Disable dry-run and dispatch live Modal job.")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    parser.add_argument("--approve-remote-image-build", action="store_true")
    parser.add_argument("--approve-gpu-provisioning", action="store_true")
    parser.add_argument("--approve-paid-job-execution", action="store_true")
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--approver", default="")
    parser.add_argument("--eula-accepted-at", default="")
    parser.add_argument("--eula-version", default="NVIDIA-Isaac-Sim-5.1.0-EULA")
    parser.add_argument("--eula-source", default="cli_explicit_flag")
    args = parser.parse_args(argv)

    infra_cfg = ModalSimInfraConfig(dry_run=not args.execute)
    eula_record = (
        NvidiaEulaAcceptanceRecord(
            accepted=args.accept_nvidia_eula,
            approver_identity=args.approver or None,
            accepted_at_utc=args.eula_accepted_at or None,
            eula_version=args.eula_version,
            acceptance_source=args.eula_source,
        )
        if args.accept_nvidia_eula or args.eula_accepted_at
        else None
    )
    gate = HumanApprovalGate(
        nvidia_eula_accepted=args.accept_nvidia_eula,
        approve_remote_image_build=args.approve_remote_image_build,
        approve_gpu_provisioning=args.approve_gpu_provisioning,
        approve_paid_job_execution=args.approve_paid_job_execution,
        approve_remote_artifact_write=args.approve_remote_artifact_write,
        approver_identity=args.approver or None,
        eula_record=eula_record,
    )
    try:
        job_cfg = ModalJobConfig(
            job_id=args.job_id,
            job_kind=args.job_kind,
            dry_run=not args.execute,
            max_duration_seconds=args.max_duration_seconds,
            max_spend_usd=args.max_spend_usd,
            approval=gate,
        )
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

    gate.require_all_live_approvals()
    gate.require_for_action("image_build")
    eula_build_args: Optional[Dict[str, str]] = None
    if job_cfg.job_kind in (
        "phase03g_qualification",
        "phase043_smoke_collection",
        "phase043_pilot_collection",
    ):
        try:
            eula_build_args = _build_validated_image_build_args(gate)
        except PermissionError as exc:
            print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
            return 1

    if app is not None and run_probe1_smoke_test_remote is not None:
        live_app, live_worker = app, run_probe1_smoke_test_remote
    else:
        live_app, live_worker = _create_modal_app_and_worker(eula_build_args=eula_build_args)
    with live_app.run():  # pragma: no cover - requires live Modal account
        result = live_worker.remote(
            job_id=job_cfg.job_id,
            job_kind=job_cfg.job_kind,
            isaaclab_repo=job_cfg.isaaclab_repo,
            output_dir=job_cfg.output_dir,
            max_duration_seconds=job_cfg.max_duration_seconds,
            accept_nvidia_eula=gate.nvidia_eula_accepted,
            approve_remote_image_build=gate.approve_remote_image_build,
            approve_gpu_provisioning=gate.approve_gpu_provisioning,
            approve_paid_job_execution=gate.approve_paid_job_execution,
            approve_remote_artifact_write=gate.approve_remote_artifact_write,
            approver_identity=gate.approver_identity or "",
            eula_accepted_at=args.eula_accepted_at,
            eula_version=args.eula_version,
            eula_source=args.eula_source,
        )
    print(json.dumps(redact_secrets(result), indent=2))
    return 0 if result.get("returncode") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
