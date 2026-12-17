#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.3G Dedicated Controlled Live Runtime Qualification Runner.

Collects all 11 genuine runtime observations, feeds them into
`evaluate_eleven_point_runtime_evidence()`, writes `phase03g_qualification_report.json`,
and verifies persisted artifact SHA-256 integrity.

Defaults to dry-run (`NOT_VERIFIED` / `BLOCKED_BY_APPROVAL`). Never falls back to
Phase 0.3F or fabricates hardware/simulator evidence.
"""

from __future__ import annotations

import argparse
import ctypes.util
import json
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.isaac_live_scene import (  # noqa: E402
    LivePegInHoleSceneSpec,
    build_isaac_lab_interactive_scene_cfg,
    validate_contact_and_wrench_outputs,
    validate_rgbd_sensor_output,
)
from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
    apply_nvidia_eula_env_after_validation,
    redact_secrets,
)
from probe1_3d.phase03f_qualification import (  # noqa: E402
    probe_vulkan_and_rtx_runtime,
    validate_franka_joint_motion,
    validate_physics_behavior,
)
from probe1_3d.phase03g_qualification import (  # noqa: E402
    evaluate_eleven_point_runtime_evidence,
    evaluate_physics_only_status,
    verify_report_against_detached_manifest,
    write_detached_sha256_manifest,
)
from probe1_3d.runtime_preflight import evaluate_runtime_compatibility  # noqa: E402


def _aggregate_eleven_checks(checks: Dict[str, Any]) -> str:
    statuses = [c.status for c in checks.values()]
    if any(s == "BLOCKED_BY_APPROVAL" for s in statuses):
        return "BLOCKED_BY_APPROVAL"
    if any(s == "FAIL" for s in statuses):
        return "FAIL"
    if any(s in ("NOT_VERIFIED", "NOT_IMPLEMENTED") for s in statuses):
        return "NOT_VERIFIED"
    if checks and all(s == "PASS" for s in statuses):
        return "PASS"
    return "NOT_VERIFIED"


def _query_nvidia_smi() -> Dict[str, Optional[str]]:
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0] if len(parts) >= 1 else None,
            "driver_version": parts[1] if len(parts) >= 2 else None,
        }
    except Exception:
        return {"gpu_name": None, "driver_version": None}


def _archive_existing_report(output_dir: Path, report_path: Path, manifest_path: Path) -> Optional[str]:
    """Preserve any prior qualification report/manifest in archive/ so stale files are never reused."""
    if not report_path.exists() and not manifest_path.exists():
        return None
    archive_dir = output_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    prev_job_id = "prior"
    if report_path.exists():
        try:
            prev = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("job_id"):
                prev_job_id = str(prev["job_id"]).replace("/", "_")
        except Exception:
            pass
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if report_path.exists():
        shutil.move(str(report_path), str(archive_dir / f"{prev_job_id}_{stamp}_{report_path.name}"))
    if manifest_path.exists():
        shutil.move(str(manifest_path), str(archive_dir / f"{prev_job_id}_{stamp}_{manifest_path.name}"))
    return str(archive_dir)


def _probe_container_graphics_environment(expected_gpu_name: Optional[str]) -> Dict[str, Any]:
    """Inspect Vulkan ICD manifests, NVIDIA device nodes, libXt availability, and vulkaninfo."""
    icd_dirs = (Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d"))
    icd_files = [str(p) for d in icd_dirs if d.is_dir() for p in sorted(d.glob("*.json"))]
    nvidia_devs = sorted(str(p) for p in Path("/dev").glob("nvidia*")) if Path("/dev").is_dir() else []
    libxt_path = ctypes.util.find_library("Xt") or next(
        (p for p in ("/lib/x86_64-linux-gnu/libXt.so.6", "/usr/lib/x86_64-linux-gnu/libXt.so.6") if Path(p).exists()),
        None,
    )
    vulkan_probe = probe_vulkan_and_rtx_runtime(
        expected_gpu_name=expected_gpu_name,
        rtx_rendering_verified=None,
        evidence_location="pre_applauncher_probe",
    )
    return {
        "vulkan_icd_files": icd_files,
        "nvidia_device_nodes": nvidia_devs,
        "libxt_available": libxt_path is not None,
        "libxt_path": libxt_path,
        "vulkan_probe_status": vulkan_probe.status,
        "vulkan_probe_metadata": vulkan_probe.runtime_metadata,
        "vulkan_probe_failure": vulkan_probe.failure_reason,
    }


def build_isaaclab_kit_args(*, allow_driver_bypass: bool = False) -> str:
    """Return Kit CLI args for AppLauncher; never bypass driver verification by default."""
    if allow_driver_bypass:
        return "--/rtx/verifyDriverVersion/enabled=false"
    return ""


def _launch_isaaclab_app(
    *,
    enable_cameras: bool = True,
    allow_driver_bypass: bool = False,
) -> Any:  # pragma: no cover - requires live Isaac Sim 5.1.0
    from isaaclab.app import AppLauncher  # type: ignore

    kit_args = build_isaaclab_kit_args(allow_driver_bypass=allow_driver_bypass)
    if kit_args:
        try:
            app_launcher = AppLauncher(headless=True, enable_cameras=enable_cameras, kit_args=kit_args)
        except TypeError:
            app_launcher = AppLauncher(headless=True, enable_cameras=enable_cameras)
    else:
        app_launcher = AppLauncher(headless=True, enable_cameras=enable_cameras)
    return app_launcher.app


def _collect_live_observations(
    output_dir: Path,
    *,
    physics_only: bool = False,
    allow_driver_bypass: bool = False,
) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim 5.1.0
    """Execute live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 50-step qualification and return observations."""
    smi = _query_nvidia_smi()
    graphics_env = _probe_container_graphics_environment(smi["gpu_name"])
    obs: Dict[str, Any] = {
        "gpu_name": smi["gpu_name"],
        "driver_version": smi["driver_version"],
        "cuda_available": None,
        "vulkan_initialized": bool(graphics_env["vulkan_probe_metadata"].get("vulkan_initialized")),
        "rtx_rendering_verified": None,
        "isaacsim_version": None,
        "isaaclab_version": None,
        "franka_initialized": None,
        "physics_stepped": None,
        "gravity_drop_m": None,
        "contact_force_finite": None,
        "rgbd_frames_valid": None,
        "physics_only": physics_only,
        "failure_reason": None,
        "shutdown_error": None,
        "measurements": {"container_graphics_env": graphics_env},
    }

    simulation_app: Any = None
    try:
        if allow_driver_bypass:
            simulation_app = (
                _launch_isaaclab_app(enable_cameras=False, allow_driver_bypass=True)
                if physics_only
                else _launch_isaaclab_app(allow_driver_bypass=True)
            )
        else:
            simulation_app = _launch_isaaclab_app(enable_cameras=False) if physics_only else _launch_isaaclab_app()

        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        obs["cuda_available"] = cuda_ok
        if cuda_ok and not obs["gpu_name"]:
            obs["gpu_name"] = torch.cuda.get_device_name(0)
        obs["isaacsim_version"] = getattr(isaacsim, "__version__", None)
        obs["isaaclab_version"] = getattr(isaaclab, "__version__", None)

        spec = LivePegInHoleSceneSpec(enable_cameras=not physics_only)
        sim = SimulationContext(SimulationCfg(dt=spec.physics_dt, device="cuda:0"))
        scene = InteractiveScene(build_isaac_lab_interactive_scene_cfg(spec, num_envs=1))
        sim.reset()

        peg_pos_init = scene["peg"].data.root_pos_w[0].detach().cpu().numpy()
        peg_vel_init = scene["peg"].data.root_lin_vel_w[0].detach().cpu().numpy()

        franka = scene["robot"]
        q_init = franka.data.joint_pos[0].detach().cpu().numpy()
        q_cmd = q_init.copy()
        q_cmd[0] += 0.05
        target_t = franka.data.joint_pos.clone()
        target_t[0, 0] = float(q_cmd[0])
        franka.set_joint_position_target(target_t)

        for _ in range(50):
            scene.write_data_to_sim()
            sim.step(render=not physics_only)
            scene.update(dt=spec.physics_dt)
        obs["physics_stepped"] = True

        q_meas = franka.data.joint_pos[0].detach().cpu().numpy()
        dq_meas = franka.data.joint_vel[0].detach().cpu().numpy()
        franka_res = validate_franka_joint_motion(
            joint_names=tuple(franka.joint_names),
            q_initial=q_init,
            q_commanded=q_cmd,
            q_measured=q_meas,
            dq_measured=dq_meas,
        )
        obs["franka_initialized"] = bool(getattr(franka, "is_initialized", False)) and (
            franka_res.status == "PASS"
        )

        peg_pos_final = scene["peg"].data.root_pos_w[0].detach().cpu().numpy()
        peg_vel_final = scene["peg"].data.root_lin_vel_w[0].detach().cpu().numpy()
        rigid_ok = (
            bool(getattr(scene["table"], "is_initialized", False))
            and bool(getattr(scene["peg"], "is_initialized", False))
            and all(bool(getattr(scene[f"hole_{w}"], "is_initialized", False)) for w in spec.hole.wall_cuboids())
        )
        phys_res = validate_physics_behavior(
            rigid_bodies_initialized=rigid_ok,
            pos_initial=peg_pos_init,
            vel_initial=peg_vel_init,
            pos_final=peg_pos_final,
            vel_final=peg_vel_final,
            evidence_location=str(output_dir / "phase03g_qualification_report.json"),
        )
        obs["gravity_drop_m"] = phys_res.runtime_metadata.get("gravity_drop_m")

        cw = validate_contact_and_wrench_outputs(contact_sensor_obj=scene["peg_contact_sensor"])
        obs["contact_force_finite"] = bool(cw["contact_sensor"].get("passed"))

        if physics_only:
            obs["rgbd_frames_valid"] = None
            obs["rtx_rendering_verified"] = None
            w_cam: Dict[str, Any] = {"skipped": True, "reason": "physics_only=True"}
            ws_cam: Dict[str, Any] = {"skipped": True, "reason": "physics_only=True"}
            vulkan_res = probe_vulkan_and_rtx_runtime(
                expected_gpu_name=obs["gpu_name"],
                rtx_rendering_verified=None,
                evidence_location=str(output_dir / "phase03g_qualification_report.json"),
            )
        else:
            w_cam = validate_rgbd_sensor_output(scene["wrist_rgbd"], expected_height=180, expected_width=320)
            ws_cam = validate_rgbd_sensor_output(scene["workspace_rgbd"], expected_height=180, expected_width=320)
            cam_ok = bool(w_cam.get("passed")) and bool(ws_cam.get("passed"))
            obs["rgbd_frames_valid"] = cam_ok
            obs["rtx_rendering_verified"] = cam_ok

            vulkan_res = probe_vulkan_and_rtx_runtime(
                expected_gpu_name=obs["gpu_name"],
                rtx_rendering_verified=cam_ok,
                evidence_location=str(output_dir / "phase03g_qualification_report.json"),
            )
        obs["vulkan_initialized"] = bool(vulkan_res.runtime_metadata.get("vulkan_initialized"))
        obs["measurements"].update(
            {
                "franka": franka_res.runtime_metadata,
                "physics": phys_res.runtime_metadata,
                "contact_and_wrench": cw,
                "wrist_rgbd": w_cam,
                "workspace_rgbd": ws_cam,
                "vulkan": vulkan_res.runtime_metadata,
            }
        )
    except (Exception, SystemExit) as exc:
        obs["failure_reason"] = f"{type(exc).__name__}: {exc}"
        if obs["rtx_rendering_verified"] is None:
            obs["rtx_rendering_verified"] = False
        if obs["physics_stepped"] is None:
            obs["physics_stepped"] = False
        if obs["franka_initialized"] is None:
            obs["franka_initialized"] = False
        if obs["rgbd_frames_valid"] is None:
            obs["rgbd_frames_valid"] = False
    finally:
        if simulation_app is not None:
            try:
                simulation_app.close()
            except (Exception, SystemExit) as close_exc:
                obs["shutdown_error"] = f"{type(close_exc).__name__}: {close_exc}"
    return obs


def _format_signal_name(returncode: int) -> Optional[str]:
    if returncode < 0:
        try:
            return signal.Signals(-returncode).name
        except ValueError:
            return f"SIG{-returncode}"
    return None


def _run_supervised_worker(
    *,
    args: argparse.Namespace,
    argv: Optional[list[str]],
    preflight: Dict[str, Any],
    validated_eula: NvidiaEulaAcceptanceRecord,
    report_path: Path,
    manifest_path: Path,
) -> int:
    """Run live qualification in a child process so native C++ crashes still produce a verified FAIL report."""
    started_at_utc = datetime.now(timezone.utc).isoformat()
    meta_path = args.output_dir / "phase03g_execution_metadata.json"
    meta_path.write_text(
        json.dumps(
            redact_secrets(
                {
                    "phase": "0.3G",
                    "job_id": args.job_id,
                    "started_at_utc": started_at_utc,
                    "isaaclab_repo": str(args.isaaclab_repo),
                    "physics_only": bool(args.physics_only),
                    "preflight": preflight,
                }
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    stdout_log = args.output_dir / f"{args.job_id}_child.stdout.log"
    stderr_log = args.output_dir / f"{args.job_id}_child.stderr.log"
    child_args = list(argv) if argv is not None else list(sys.argv[1:])
    if "--worker-child" not in child_args:
        child_args.append("--worker-child")
    cmd = [sys.executable, str(Path(__file__).resolve()), *child_args]

    with stdout_log.open("w", encoding="utf-8") as out_fh, stderr_log.open("w", encoding="utf-8") as err_fh:
        proc = subprocess.Popen(cmd, stdout=out_fh, stderr=err_fh, text=True)
        returncode = proc.wait()

    sig_name = _format_signal_name(returncode)
    child_report_valid = False
    child_overall = "FAIL"
    if report_path.exists() and manifest_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            art = verify_report_against_detached_manifest(report_path, manifest_path)
            if isinstance(rep, dict) and rep.get("job_id") == args.job_id and art.status == "PASS":
                child_report_valid = True
                child_overall = str(rep.get("overall_status", "FAIL"))
        except Exception:
            child_report_valid = False

    if child_report_valid:
        return 0 if (returncode == 0 and child_overall == "PASS") else 1

    stdout_tail = stdout_log.read_text(encoding="utf-8", errors="replace")[-4000:] if stdout_log.exists() else ""
    stderr_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:] if stderr_log.exists() else ""
    smi = _query_nvidia_smi()
    checks = evaluate_eleven_point_runtime_evidence(
        gpu_name=smi["gpu_name"],
        driver_version=smi["driver_version"],
        cuda_available=None,
        vulkan_initialized=None,
        rtx_rendering_verified=None,
        isaacsim_version=None,
        isaaclab_version=None,
        franka_initialized=None,
        physics_stepped=None,
        gravity_drop_m=None,
        contact_force_finite=None,
        rgbd_frames_valid=None,
        evidence_location=str(report_path),
    )
    runtime_checks = {k: v for k, v in checks.items() if k != "11_artifact_persistence_and_integrity"}
    crash_reason = (
        f"Qualification worker terminated abnormally before writing a valid report "
        f"(returncode={returncode}, signal={sig_name})."
    )
    fail_payload = redact_secrets(
        {
            "phase": "0.3G",
            "job_id": args.job_id,
            "overall_status": "FAIL",
            "reason": crash_reason,
            "started_at_utc": started_at_utc,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "eula_acceptance": asdict(validated_eula),
            "child_process": {
                "returncode": returncode,
                "signal": sig_name,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
            "checks": {k: asdict(v) for k, v in runtime_checks.items()},
            "detached_manifest_path": str(manifest_path),
        }
    )
    report_path.write_text(json.dumps(fail_payload, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(report_path, manifest_path)
    art_check = verify_report_against_detached_manifest(report_path, manifest_path)
    print(
        json.dumps(
            {
                "overall_status": "FAIL",
                "reason": crash_reason,
                "report_path": str(report_path),
                "manifest_path": str(manifest_path),
                "artifact_integrity": asdict(art_check),
            },
            indent=2,
        )
    )
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.3G Qualification")
    parser.add_argument("--job-id", default="phase03g-local")
    parser.add_argument("--isaaclab-repo", type=Path, default=Path("/opt/IsaacLab"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_3g_qualification",
    )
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
    parser.add_argument("--physics-only", action="store_true")
    parser.add_argument("--physics-only-report", type=Path, default=None)
    parser.add_argument("--approve-operation-a", action="store_true")
    parser.add_argument("--provider", default="modal")
    parser.add_argument("--allow-unverified-driver-bypass", action="store_true")
    parser.add_argument("--supervised", action="store_true")
    parser.add_argument("--worker-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "phase03g_qualification_report.json"
    manifest_path = args.output_dir / "phase03g_qualification_report.manifest.json"
    _archive_existing_report(args.output_dir, report_path, manifest_path)

    preflight = evaluate_runtime_compatibility(isaaclab_repo_path=args.isaaclab_repo)
    approval_error: Optional[str] = None
    if not args.execute:
        approval_error = "Dry-run mode (pass --execute and all 5 human approvals to run live)."
    else:
        try:
            gate.require_all_live_approvals()
            gate.require_valid_eula_record()
        except (PermissionError, ValueError) as exc:
            approval_error = str(exc)

    if approval_error is None and args.execute and not args.physics_only and args.physics_only_report is not None:
        from probe1_3d.phase048_r580_validation import should_proceed_to_operation_a

        phys_rep = (
            json.loads(args.physics_only_report.read_text(encoding="utf-8"))
            if args.physics_only_report.exists()
            else None
        )
        ok_op_a, gate_reason = should_proceed_to_operation_a(
            phys_rep,
            full_qual_authorized=bool(args.approve_operation_a),
            report_path=args.physics_only_report,
        )
        if not ok_op_a:
            approval_error = gate_reason

    if approval_error is not None or preflight.get("status") != "READY_FOR_SMOKE_TEST":
        checks = evaluate_eleven_point_runtime_evidence(
            gpu_name=None,
            driver_version=None,
            cuda_available=None,
            vulkan_initialized=None,
            rtx_rendering_verified=None,
            isaacsim_version=None,
            isaaclab_version=None,
            franka_initialized=None,
            physics_stepped=None,
            gravity_drop_m=None,
            contact_force_finite=None,
            rgbd_frames_valid=None,
            evidence_location=str(report_path),
        )
        overall = "BLOCKED_BY_APPROVAL" if approval_error else "NOT_VERIFIED"
        payload = redact_secrets(
            {
                "phase": "0.3G",
                "job_id": args.job_id,
                "overall_status": overall,
                "reason": approval_error or f"Host failed runtime_preflight: {preflight.get('blocking_reasons', [])}",
                "task_trajectories_recorded": 0,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "checks": {k: asdict(v) for k, v in checks.items()},
                "preflight": preflight,
            }
        )
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        write_detached_sha256_manifest(report_path, manifest_path)
        print(json.dumps(payload, indent=2))
        return 0 if not args.execute else 1

    validated_eula = apply_nvidia_eula_env_after_validation(gate)

    if args.supervised and not args.worker_child:
        return _run_supervised_worker(
            args=args,
            argv=argv,
            preflight=preflight,
            validated_eula=validated_eula,
            report_path=report_path,
            manifest_path=manifest_path,
        )

    if args.allow_unverified_driver_bypass:
        obs = (
            _collect_live_observations(args.output_dir, physics_only=True, allow_driver_bypass=True)
            if args.physics_only
            else _collect_live_observations(args.output_dir, allow_driver_bypass=True)
        )
    else:
        obs = (
            _collect_live_observations(args.output_dir, physics_only=True)
            if args.physics_only
            else _collect_live_observations(args.output_dir)
        )
    # Checks 01..10 are evaluated from live observations; check 11 is verified via
    # the detached sidecar manifest WITHOUT modifying report_path after writing.
    if args.provider != "modal":
        checks = evaluate_eleven_point_runtime_evidence(
            gpu_name=obs["gpu_name"],
            driver_version=obs["driver_version"],
            cuda_available=obs["cuda_available"],
            vulkan_initialized=obs["vulkan_initialized"],
            rtx_rendering_verified=obs["rtx_rendering_verified"],
            isaacsim_version=obs["isaacsim_version"],
            isaaclab_version=obs["isaaclab_version"],
            franka_initialized=obs["franka_initialized"],
            physics_stepped=obs["physics_stepped"],
            gravity_drop_m=obs["gravity_drop_m"],
            contact_force_finite=obs["contact_force_finite"],
            rgbd_frames_valid=obs["rgbd_frames_valid"],
            evidence_location=str(report_path),
            provider=args.provider,
        )
    else:
        checks = evaluate_eleven_point_runtime_evidence(
            gpu_name=obs["gpu_name"],
            driver_version=obs["driver_version"],
            cuda_available=obs["cuda_available"],
            vulkan_initialized=obs["vulkan_initialized"],
            rtx_rendering_verified=obs["rtx_rendering_verified"],
            isaacsim_version=obs["isaacsim_version"],
            isaaclab_version=obs["isaaclab_version"],
            franka_initialized=obs["franka_initialized"],
            physics_stepped=obs["physics_stepped"],
            gravity_drop_m=obs["gravity_drop_m"],
            contact_force_finite=obs["contact_force_finite"],
            rgbd_frames_valid=obs["rgbd_frames_valid"],
            evidence_location=str(report_path),
        )
    runtime_checks = {k: v for k, v in checks.items() if k != "11_artifact_persistence_and_integrity"}
    runtime_status = "FAIL" if obs.get("failure_reason") else _aggregate_eleven_checks(runtime_checks)
    physics_only_status: Optional[str] = None
    if args.physics_only:
        physics_only_status, phys_reason = evaluate_physics_only_status(
            runtime_checks,
            failure_reason=obs.get("failure_reason"),
            shutdown_error=obs.get("shutdown_error"),
        )
        if physics_only_status != "PASS" and not obs.get("failure_reason"):
            obs["physics_only_failure_reason"] = phys_reason

    final_payload = redact_secrets(
        {
            "phase": "0.3G",
            "job_id": args.job_id,
            "execution_mode": "physics_only" if args.physics_only else "full_eleven_point",
            "physics_only_status": physics_only_status,
            "overall_status": runtime_status,
            "reason": obs.get("failure_reason"),
            "shutdown_error": obs.get("shutdown_error"),
            "task_trajectories_recorded": 0,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "eula_acceptance": asdict(validated_eula),
            "observed_versions": {
                "isaacsim_version": obs["isaacsim_version"],
                "isaaclab_version": obs["isaaclab_version"],
                "gpu_name": obs["gpu_name"],
                "driver_version": obs["driver_version"],
            },
            "measurements": obs["measurements"],
            "checks": {k: asdict(v) for k, v in runtime_checks.items()},
            "detached_manifest_path": str(manifest_path),
        }
    )
    # Write finalized report ONCE, then create and verify detached sidecar manifest.
    report_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(report_path, manifest_path)
    art_check = verify_report_against_detached_manifest(report_path, manifest_path)
    if args.physics_only:
        overall = (
            runtime_status
            if (art_check.status == "PASS" and physics_only_status == "PASS" and not obs.get("failure_reason"))
            else "FAIL"
        )
        ok_exit = art_check.status == "PASS" and physics_only_status == "PASS" and not obs.get("failure_reason")
    else:
        overall = runtime_status if (art_check.status == "PASS" and not obs.get("failure_reason")) else "FAIL"
        ok_exit = overall == "PASS"
    print(
        json.dumps(
            {
                "overall_status": overall,
                "physics_only_status": physics_only_status,
                "report_path": str(report_path),
                "manifest_path": str(manifest_path),
                "artifact_integrity": asdict(art_check),
            },
            indent=2,
        )
    )
    return 0 if ok_exit else 1


if __name__ == "__main__":
    raise SystemExit(main())
