#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.13 Single Controlled Stage A-C Brev Orchestrator.

Wraps the ENTIRE Stage A-C R580 physics-only lifecycle under
`StageACBudgetAndDeadlineGuard` ($5.00 USD ceiling, 75-minute wall-clock
deadline started BEFORE provisioning) and `cleanup_brev_instance_idempotent`:
  1. Provisioning (`brev create`)
  2. Boot & initial SSH
  3. R580 driver inspection / narrow APT install
  4. Warm reboot
  5. SSH recovery & post-reboot driver verification
  6. Docker/containerd NVMe setup & host-only preflight
  7. Isaac Lab container build (`Dockerfile.isaaclab23`)
  8. GPU & Vulkan validation inside container
  9. Physics-only simulation (`run_phase03g_qualification.py --physics-only`)
 10. Artifact collection (`brev copy`) & SHA-256 manifest verification
 11. Instance deletion (`brev delete`) & final verification (`brev ls`)

Defaults to dry-run (`DRY_RUN_ONLY`, $0.00 spent, zero GPU provisioning).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
)
from probe1_3d.phase03g_qualification import validate_physics_only_qualification_report  # noqa: E402
from probe1_3d.phase0410_budget_guard import (  # noqa: E402
    AUTHORIZATION_STATUS,
    CleanupOutcome,
    PROPOSED_MAX_SPEND_USD,
    PROPOSED_MAX_WALL_CLOCK_MINUTES,
    PreexistingInstanceError,
    StageACBudgetAndDeadlineGuard,
    StageACBudgetConfig,
    cleanup_brev_instance_idempotent,
    execute_stage_ac_with_guards,
    run_command_with_deadline,
)

STAGE_AC_LIFECYCLE_STEPS: Tuple[str, ...] = (
    "provision_and_boot",
    "r580_driver_install",
    "warm_reboot_and_ssh_recovery",
    "host_preflight_and_docker_nvme",
    "isaaclab_container_build",
    "gpu_and_vulkan_validation",
    "physics_only_simulation",
    "artifact_collection_and_sha256",
    "instance_deletion_and_verification",
)


def _wsl_brev_cmd(brev_cmd: str, *, use_wsl: bool = True) -> list[str]:
    if use_wsl:
        return ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-c", brev_cmd]
    return ["bash", "-c", brev_cmd]


def orchestrate_brev_stage_ac(
    *,
    config: StageACBudgetConfig,
    gate: HumanApprovalGate,
    instance_name: str,
    job_id: str,
    local_artifact_dir: Path,
    eula_accepted_at: str,
    eula_source: str,
    approver: str,
    use_wsl: bool = True,
    brev_bin: str = "/home/sunil_kumar/.local/bin/brev",
    popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    run_fn: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = lambda c: subprocess.run(
        list(c), capture_output=True, text=True, timeout=30, check=False
    ),
    clock_fn: Callable[[], float] = time.monotonic,
) -> Dict[str, Any]:
    """Execute the full 13-step Stage A-C Brev lifecycle under budget/deadline/cleanup guards."""
    gate.require_all_live_approvals()
    eula = gate.require_valid_eula_record()
    config.validate_pricing()

    def _run_guarded(
        guard: StageACBudgetAndDeadlineGuard,
        step_name: str,
        remote_or_brev_cmd: str,
        *,
        step_timeout_seconds: float,
        min_required_seconds: float,
        estimated_step_duration_seconds: float,
    ) -> subprocess.CompletedProcess[str]:
        return run_command_with_deadline(
            _wsl_brev_cmd(remote_or_brev_cmd, use_wsl=use_wsl),
            guard,
            step_name=step_name,
            step_timeout_seconds=step_timeout_seconds,
            min_required_seconds=min_required_seconds,
            estimated_step_duration_seconds=estimated_step_duration_seconds,
            popen_factory=popen_factory,
        )

    def _provision_and_boot(guard: StageACBudgetAndDeadlineGuard) -> Dict[str, Any]:
        pre_ls = run_fn(_wsl_brev_cmd(f"{brev_bin} ls </dev/null", use_wsl=use_wsl))
        if pre_ls.returncode != 0:
            raise PreexistingInstanceError(
                f"Pre-provisioning brev ls failed (rc={pre_ls.returncode}); refusing to provision."
            )
        if any(instance_name in line.split() for line in (pre_ls.stdout or "").splitlines()):
            raise PreexistingInstanceError(
                f"Instance name {instance_name!r} already exists in Brev inventory; refusing to overwrite or delete it."
            )

        create_res = _run_guarded(
            guard,
            "provision_instance",
            f"{brev_bin} create {instance_name} --type {config.target_instance_type} --min-disk {config.min_disk_gb} --rebootable </dev/null",
            step_timeout_seconds=600.0,
            min_required_seconds=60.0,
            estimated_step_duration_seconds=420.0,
        )
        if create_res.returncode != 0:
            raise RuntimeError(f"brev create failed (rc={create_res.returncode}): {create_res.stderr}")
        ls_res = _run_guarded(
            guard,
            "verify_instance_and_ssh",
            f"{brev_bin} ls </dev/null && {brev_bin} exec {instance_name} 'echo SSH_READY' </dev/null",
            step_timeout_seconds=180.0,
            min_required_seconds=30.0,
            estimated_step_duration_seconds=60.0,
        )
        if ls_res.returncode != 0 or "SSH_READY" not in (ls_res.stdout or ""):
            raise RuntimeError(f"Instance SSH verification failed (rc={ls_res.returncode}): {ls_res.stderr}")
        return {"instance_name": instance_name, "instance_id": instance_name, "ssh_ready": True}

    def _r580_driver_install(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        script = (
            "set -e; "
            "DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' '); "
            "if [[ \"$DRV\" == 580.* ]]; then echo \"DRIVER_OK:$DRV\"; exit 0; fi; "
            "sudo systemctl stop docker.socket docker containerd || true; "
            "sudo apt-get purge -y 'nvidia-driver-*' 'nvidia-dkms-*' 'nvidia-kernel-common-*' "
            "'nvidia-kernel-source-*' 'nvidia-utils-*' 'libnvidia-gl-*' 'libnvidia-compute-*' "
            "'libnvidia-decode-*' 'libnvidia-encode-*' 'libnvidia-cfg1-*' 'xserver-xorg-video-nvidia-*'; "
            "sudo apt-get autoremove -y; sudo add-apt-repository -y restricted multiverse; sudo apt-get update; "
            "sudo apt-get install -y nvidia-driver-580-server-open nvidia-container-toolkit; "
            "sudo apt-mark hold nvidia-driver-580-server-open nvidia-dkms-580-server-open nvidia-utils-580-server; "
            "sudo nvidia-ctk runtime configure --runtime=docker --set-as-default; echo 'REBOOT_REQUIRED'"
        )
        res = _run_guarded(
            guard,
            "r580_driver_install",
            f"{brev_bin} exec {inst} {json.dumps(script)} </dev/null",
            step_timeout_seconds=480.0,
            min_required_seconds=60.0,
            estimated_step_duration_seconds=360.0,
        )
        if res.returncode != 0:
            return {"status": "FAIL", "reason": f"R580 install failed: {res.stderr}"}
        return {"status": "PASS", "reboot_required": "REBOOT_REQUIRED" in (res.stdout or "")}

    def _warm_reboot_and_recover(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        _run_guarded(
            guard,
            "warm_reboot",
            f"{brev_bin} exec {inst} 'sudo reboot' </dev/null || true",
            step_timeout_seconds=60.0,
            min_required_seconds=30.0,
            estimated_step_duration_seconds=30.0,
        )
        verify = _run_guarded(
            guard,
            "ssh_recovery_and_driver_verify",
            f"for i in $(seq 1 30); do {brev_bin} refresh </dev/null >/dev/null 2>&1; {brev_bin} exec {inst} 'nvidia-smi --query-gpu=driver_version,name --format=csv,noheader && lsmod | grep -w nvidia' </dev/null && exit 0; sleep 5; done; exit 1",
            step_timeout_seconds=240.0,
            min_required_seconds=30.0,
            estimated_step_duration_seconds=120.0,
        )
        if verify.returncode != 0:
            return {"status": "FAIL", "reason": f"Post-reboot SSH/driver verification failed: {verify.stderr}"}
        return {"status": "PASS", "stdout": (verify.stdout or "").strip()}

    def _host_preflight_and_nvme(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        cmd = (
            "set -e; "
            "sudo systemctl stop docker.socket docker containerd || true; "
            "sudo mkdir -p /opt/dlami/nvme/docker /opt/dlami/nvme/containerd; "
            "if [ ! -L /var/lib/containerd ]; then "
            "  if [ -d /var/lib/containerd ]; then sudo rsync -a /var/lib/containerd/ /opt/dlami/nvme/containerd/ || true; sudo rm -rf /var/lib/containerd; fi; "
            "  sudo ln -s /opt/dlami/nvme/containerd /var/lib/containerd; "
            "fi; "
            "sudo python3 -c 'import json; p=\"/etc/docker/daemon.json\"; d=json.load(open(p)); d[\"data-root\"]=\"/opt/dlami/nvme/docker\"; json.dump(d, open(p,\"w\"), indent=4)'; "
            "sudo systemctl start containerd docker.socket docker; "
            "mkdir -p /home/ubuntu/workspace/horos_artifacts /home/ubuntu/workspace/horos_kit_cache /home/ubuntu/workspace/horos_nv_cache; "
            "if [ ! -d /home/ubuntu/workspace/horos-probe-1/.git ]; then "
            "  git clone https://github.com/Sunilkumarchavhan9/horos-probe-1.git /home/ubuntu/workspace/horos-probe-1; "
            "fi; "
            "cd /home/ubuntu/workspace/horos-probe-1 && git fetch origin && git checkout main && git pull --ff-only origin main; "
            "PY_BIN=python3; "
            "if ! python3 -c 'import numpy' >/dev/null 2>&1; then "
            "  python3 -m venv /tmp/preflight_venv && /tmp/preflight_venv/bin/pip install -q numpy==1.26.4; "
            "  PY_BIN=/tmp/preflight_venv/bin/python; "
            "fi; "
            "PYTHONPATH=Research-003/src $PY_BIN Research-003/scripts/brev_runtime_preflight.py "
            "--host-only --skip-vulkan --persistent-dir /home/ubuntu/workspace/horos_artifacts "
            "--output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json"
        )
        res = _run_guarded(
            guard,
            "host_preflight_and_docker_nvme",
            f"{brev_bin} exec {inst} {json.dumps(cmd)} </dev/null",
            step_timeout_seconds=180.0,
            min_required_seconds=30.0,
            estimated_step_duration_seconds=90.0,
        )
        if res.returncode != 0:
            return {"status": "FAIL", "reason": f"Host preflight failed: {res.stderr}"}
        return {"status": "PASS"}

    def _build_container(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        cmd = (
            "set -e; cd /home/ubuntu/workspace/horos-probe-1 && "
            "docker build --progress=plain -f Research-003/docker/Dockerfile.isaaclab23 "
            "--build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES "
            "-t horos-probe1-isaaclab23:r580 ."
        )
        res = _run_guarded(
            guard,
            "isaaclab_container_build",
            f"{brev_bin} exec {inst} {json.dumps(cmd)} </dev/null",
            step_timeout_seconds=2100.0,
            min_required_seconds=300.0,
            estimated_step_duration_seconds=1500.0,
        )
        if res.returncode != 0:
            return {"status": "FAIL", "reason": f"Docker build failed: {res.stderr}"}
        return {"status": "PASS"}

    def _vulkan_and_container_preflight(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        cmd = (
            "set -e; docker run --rm --gpus all --ipc=host "
            "-e PYTHONPATH=/workspace/horos-probe-1/Research-003/src "
            "-v /home/ubuntu/workspace/horos-probe-1:/workspace/horos-probe-1 "
            "-v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs "
            "horos-probe1-isaaclab23:r580 bash -c "
            "'vulkaninfo --summary && python Research-003/scripts/brev_runtime_preflight.py "
            "--no-docker --isaaclab-repo /opt/IsaacLab --persistent-dir /vol/sim_outputs "
            "--output-path /vol/sim_outputs/brev_container_preflight.json'"
        )
        res = _run_guarded(
            guard,
            "gpu_and_vulkan_validation",
            f"{brev_bin} exec {inst} {json.dumps(cmd)} </dev/null",
            step_timeout_seconds=180.0,
            min_required_seconds=30.0,
            estimated_step_duration_seconds=45.0,
        )
        if res.returncode != 0:
            return {"status": "FAIL", "reason": f"Vulkan/container preflight failed: {res.stderr}"}
        return {"status": "PASS"}

    def _run_physics_only(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        cmd = (
            "docker run --rm --gpus all --ipc=host "
            "-e PYTHONPATH=/workspace/horos-probe-1/Research-003/src "
            "-e XDG_CACHE_HOME=/vol/kit_cache/xdg_cache -e OMNI_CACHE_DIR=/vol/kit_cache/omni_cache "
            "-v /home/ubuntu/workspace/horos-probe-1:/workspace/horos-probe-1 "
            "-v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs "
            "-v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache "
            "-v /home/ubuntu/workspace/horos_nv_cache:/root/.nv/ComputeCache "
            "horos-probe1-isaaclab23:r580 python Research-003/scripts/run_phase03g_qualification.py "
            f"--supervised --physics-only --provider nvidia_brev --job-id {job_id} "
            "--isaaclab-repo /opt/IsaacLab --output-dir /vol/sim_outputs/smoke_test_reports "
            f"--execute --accept-nvidia-eula --eula-accepted-at {json.dumps(eula.accepted_at_utc or eula_accepted_at)} "
            f"--eula-source {json.dumps(eula.acceptance_source or eula_source)} "
            "--approve-remote-image-build --approve-gpu-provisioning "
            f"--approve-paid-job-execution --approve-remote-artifact-write --approver {json.dumps(approver)}"
        )
        res = _run_guarded(
            guard,
            "physics_only_simulation",
            f"{brev_bin} exec {inst} {json.dumps(cmd)} </dev/null",
            step_timeout_seconds=600.0,
            min_required_seconds=60.0,
            estimated_step_duration_seconds=180.0,
        )
        if res.returncode != 0:
            return {
                "status": "FAIL",
                "runner_returncode": res.returncode,
                "reason": f"Physics-only runner exited with code {res.returncode}: {res.stderr}",
            }
        return {"status": "PASS", "runner_returncode": res.returncode}

    def _collect_and_verify_artifacts(guard: StageACBudgetAndDeadlineGuard, inst: str) -> Dict[str, Any]:
        local_artifact_dir.mkdir(parents=True, exist_ok=True)
        res = _run_guarded(
            guard,
            "artifact_collection_and_sha256",
            f"{brev_bin} copy {inst}:/home/ubuntu/workspace/horos_artifacts {json.dumps(str(local_artifact_dir))} </dev/null",
            step_timeout_seconds=180.0,
            min_required_seconds=15.0,
            estimated_step_duration_seconds=60.0,
        )
        if res.returncode != 0:
            return {"status": "FAIL", "reason": f"brev copy failed: {res.stderr}"}
        rep = local_artifact_dir / "smoke_test_reports" / "phase03g_qualification_report.json"
        man = local_artifact_dir / "smoke_test_reports" / "phase03g_qualification_report.manifest.json"
        valid, msg, parsed = validate_physics_only_qualification_report(
            rep,
            man,
            expected_job_id=job_id,
            expected_started_after_utc=guard.started_utc,
        )
        if not valid:
            return {"status": "FAIL", "reason": f"Physics-only qualification validation failed: {msg}"}
        return {
            "status": "PASS",
            "validation": msg,
            "physics_only_status": parsed.get("physics_only_status") if parsed else None,
            "overall_status": parsed.get("overall_status") if parsed else None,
        }

    def _cleanup(inst_name: Optional[str], inst_id: Optional[str], prior: Optional[CleanupOutcome]) -> CleanupOutcome:
        return cleanup_brev_instance_idempotent(
            inst_name,
            instance_id=inst_id,
            prior_outcome=prior,
            run_fn=lambda c: run_fn(_wsl_brev_cmd(f"{brev_bin} {' '.join(c[1:])} </dev/null", use_wsl=use_wsl)),
            brev_bin=brev_bin,
        )

    return execute_stage_ac_with_guards(
        config=config,
        authorized=True,
        eula_accepted=True,
        provision_fn=_provision_and_boot,
        planned_instance_name=instance_name,
        stage_steps=[
            ("r580_driver_install", 60.0, 360.0, _r580_driver_install),
            ("warm_reboot_and_ssh_recovery", 30.0, 120.0, _warm_reboot_and_recover),
            ("host_preflight_and_docker_nvme", 30.0, 90.0, _host_preflight_and_nvme),
            ("isaaclab_container_build", 300.0, 1500.0, _build_container),
            ("gpu_and_vulkan_validation", 30.0, 45.0, _vulkan_and_container_preflight),
            ("physics_only_simulation", 60.0, 180.0, _run_physics_only),
            ("artifact_collection_and_sha256", 15.0, 60.0, _collect_and_verify_artifacts),
        ],
        cleanup_fn=_cleanup,
        clock_fn=clock_fn,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Brev R580 Physics-Only Guarded Runner")
    parser.add_argument("--instance-name", default="horos-probe1-r580-phys")
    parser.add_argument("--job-id", default="phase03g-r580-phys-01")
    parser.add_argument("--hourly-rate-usd", type=float, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=PROPOSED_MAX_SPEND_USD)
    parser.add_argument("--max-wall-clock-minutes", type=int, default=PROPOSED_MAX_WALL_CLOCK_MINUTES)
    parser.add_argument("--local-artifact-dir", type=Path, default=Path("./scratch/brev_r580_phys_artifacts"))
    parser.add_argument("--execute", action="store_true")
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

    cfg = StageACBudgetConfig(
        max_spend_usd=args.max_spend_usd,
        max_wall_clock_seconds=args.max_wall_clock_minutes * 60,
        hourly_rate_usd=args.hourly_rate_usd,
    )

    eula_record = (
        NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity=args.approver or None,
            accepted_at_utc=args.eula_accepted_at or None,
            eula_version=args.eula_version,
            acceptance_source=args.eula_source,
        )
        if args.accept_nvidia_eula
        else None
    )
    gate = HumanApprovalGate(
        nvidia_eula_accepted=bool(args.accept_nvidia_eula),
        approve_remote_image_build=bool(args.approve_remote_image_build),
        approve_gpu_provisioning=bool(args.approve_gpu_provisioning),
        approve_paid_job_execution=bool(args.approve_paid_job_execution),
        approve_remote_artifact_write=bool(args.approve_remote_artifact_write),
        approver_identity=args.approver or None,
        eula_record=eula_record,
    )

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_ONLY",
                    "authorization_status": AUTHORIZATION_STATUS,
                    "gpu_provisioned": False,
                    "cloud_spend_usd": 0.0,
                    "lifecycle_steps": list(STAGE_AC_LIFECYCLE_STEPS),
                    "config": asdict(cfg),
                    "reason": "Dry-run mode: pass --execute, verified --hourly-rate-usd, and all 5 human approvals.",
                },
                indent=2,
            )
        )
        return 0

    try:
        gate.require_all_live_approvals()
        gate.require_valid_eula_record()
        cfg.validate_pricing()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "BLOCKED_BY_APPROVAL",
                    "authorization_status": AUTHORIZATION_STATUS,
                    "gpu_provisioned": False,
                    "cloud_spend_usd": 0.0,
                    "reason": str(exc),
                },
                indent=2,
            )
        )
        return 1

    result = orchestrate_brev_stage_ac(
        config=cfg,
        gate=gate,
        instance_name=args.instance_name,
        job_id=args.job_id,
        local_artifact_dir=args.local_artifact_dir,
        eula_accepted_at=args.eula_accepted_at,
        eula_source=args.eula_source,
        approver=args.approver,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("overall_status") == "PHYSICS_ONLY_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
