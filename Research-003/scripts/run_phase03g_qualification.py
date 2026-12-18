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
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.isaac_live_scene import (  # noqa: E402
    LivePegInHoleSceneSpec,
    build_isaac_lab_interactive_scene_cfg,
    ensure_hole_fixture_parent_prim,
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
    detect_isaacsim_version,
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


PINNED_PHYSICS_ONLY_EXPERIENCE = "isaaclab.python.headless.kit"


DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 15.0


def bounded_simulation_app_shutdown(
    simulation_app: Any,
    *,
    obs: Dict[str, Any],
    timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    on_before_forced_exit: Optional[Any] = None,
    exit_fn: Any = os._exit,
    exit_code_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Close SimulationApp with a bounded timeout so gVisor/Kit close hangs do not burn the 720s budget."""
    t0 = time.monotonic()
    close_errors: list[str] = []

    def _do_close() -> None:
        try:
            simulation_app.close()
        except (Exception, SystemExit) as exc:
            close_errors.append(f"{type(exc).__name__}: {exc}")

    closer = threading.Thread(target=_do_close, name="isaac-sim-close", daemon=True)
    closer.start()
    closer.join(timeout=max(0.01, float(timeout_seconds)))
    elapsed = round(time.monotonic() - t0, 3)
    obs["shutdown_duration_seconds"] = elapsed

    if closer.is_alive():
        obs["shutdown_timed_out"] = True
        obs["shutdown_forced_exit"] = True
        obs["shutdown_error"] = (
            f"simulation_app.close() timed out after {timeout_seconds:.1f}s; "
            "persisted report before controlled process exit."
        )
        if on_before_forced_exit is not None:
            try:
                on_before_forced_exit(obs)
            except Exception as persist_exc:
                print(
                    f"[HOROS][WARN] pre-forced-exit report persistence failed: {persist_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        sys.stdout.flush()
        sys.stderr.flush()
        code = int(exit_code_fn(obs)) if exit_code_fn is not None else (1 if obs.get("failure_reason") else 0)
        exit_fn(code)
    else:
        obs["shutdown_timed_out"] = False
        obs["shutdown_forced_exit"] = False
        if close_errors:
            obs["shutdown_error"] = "; ".join(close_errors)
    return obs


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write text to target_path using temp file + flush + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target_path)


def build_physics_only_launch_config(isaaclab_repo: Optional[Path] = None) -> Dict[str, Any]:
    """Return the pinned minimal headless Kit launch configuration for physics-only runs."""
    exp_path = PINNED_PHYSICS_ONLY_EXPERIENCE
    if isaaclab_repo is not None:
        candidate = Path(isaaclab_repo) / "apps" / PINNED_PHYSICS_ONLY_EXPERIENCE
        if candidate.exists():
            exp_path = str(candidate)
    return {
        "experience": PINNED_PHYSICS_ONLY_EXPERIENCE,
        "experience_path": exp_path,
        "headless": True,
        "enable_cameras": False,
        "env": {
            "ENABLE_CAMERAS": "0",
            "XR": "0",
            "LIVESTREAM": "0",
        },
        "verify_driver_version_preserved": True,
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
    experience: Optional[str] = None,
    env_overrides: Optional[Dict[str, str]] = None,
) -> Any:  # pragma: no cover - requires live Isaac Sim 5.1.0
    if env_overrides:
        for k, v in env_overrides.items():
            os.environ[str(k)] = str(v)
    if experience:
        print(f"[HOROS] Selected Kit experience: {experience}", flush=True)

    from isaaclab.app import AppLauncher  # type: ignore

    kit_args = build_isaaclab_kit_args(allow_driver_bypass=allow_driver_bypass)
    kwargs: Dict[str, Any] = {"headless": True, "enable_cameras": enable_cameras}
    if experience:
        kwargs["experience"] = experience
    if kit_args:
        kwargs["kit_args"] = kit_args
    try:
        app_launcher = AppLauncher(**kwargs)
    except TypeError:
        kwargs.pop("experience", None)
        try:
            app_launcher = AppLauncher(**kwargs)
        except TypeError:
            app_launcher = AppLauncher(headless=True, enable_cameras=enable_cameras)
    return app_launcher.app


def _collect_live_observations(
    output_dir: Path,
    *,
    physics_only: bool = False,
    allow_driver_bypass: bool = False,
    isaaclab_repo: Optional[Path] = None,
    on_before_close: Optional[Any] = None,
) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim 5.1.0
    """Execute live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 50-step qualification and return observations."""
    smi = _query_nvidia_smi()
    graphics_env = _probe_container_graphics_environment(smi["gpu_name"])
    launch_cfg = build_physics_only_launch_config(isaaclab_repo) if physics_only else None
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
        "failing_stage": None,
        "failure_type": None,
        "failure_reason": None,
        "failure_traceback": None,
        "shutdown_error": None,
        "shutdown_duration_seconds": None,
        "shutdown_timed_out": False,
        "shutdown_forced_exit": False,
        "measurements": {
            "container_graphics_env": graphics_env,
            "actual_driver_version": smi["driver_version"],
            "selected_experience": launch_cfg["experience"] if launch_cfg else None,
            "physics_only_launch_config": launch_cfg,
        },
    }

    simulation_app: Any = None
    current_stage = "kit_startup"
    try:
        if physics_only:
            assert launch_cfg is not None
            simulation_app = _launch_isaaclab_app(
                enable_cameras=False,
                allow_driver_bypass=False,
                experience=launch_cfg["experience_path"],
                env_overrides=launch_cfg["env"],
            )
        elif allow_driver_bypass:
            simulation_app = _launch_isaaclab_app(allow_driver_bypass=True)
        else:
            simulation_app = _launch_isaaclab_app()

        current_stage = "cuda_and_version_probe"
        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        obs["cuda_available"] = cuda_ok
        if cuda_ok and not obs["gpu_name"]:
            obs["gpu_name"] = torch.cuda.get_device_name(0)
        obs["isaacsim_version"] = detect_isaacsim_version(isaacsim)
        obs["isaaclab_version"] = getattr(isaaclab, "__version__", None)

        current_stage = "simulation_context_init"
        spec = LivePegInHoleSceneSpec(enable_cameras=not physics_only)
        sim = SimulationContext(SimulationCfg(dt=spec.physics_dt, device="cuda:0"))
        current_stage = "interactive_scene_init"
        ensure_hole_fixture_parent_prim(spec, env_index=0)
        scene = InteractiveScene(build_isaac_lab_interactive_scene_cfg(spec, num_envs=1))
        current_stage = "sim_reset"
        sim.reset()
        current_stage = "physics_stepping"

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
        tb_text = traceback.format_exc()
        obs["failing_stage"] = current_stage
        obs["failure_type"] = type(exc).__name__
        obs["failure_reason"] = f"[{current_stage}] {type(exc).__name__}: {exc}"
        obs["failure_traceback"] = tb_text
        print(f"[HOROS][FAIL] stage={current_stage}\n{tb_text}", file=sys.stderr, flush=True)
        if not physics_only and obs["rtx_rendering_verified"] is None:
            obs["rtx_rendering_verified"] = False
        if obs["physics_stepped"] is None:
            obs["physics_stepped"] = False
        if obs["franka_initialized"] is None:
            obs["franka_initialized"] = False
        if not physics_only and obs["rgbd_frames_valid"] is None:
            obs["rgbd_frames_valid"] = False
    finally:
        # Persist report + manifest BEFORE simulation_app.close() in case close() exits or hangs.
        if on_before_close is not None:
            try:
                on_before_close(obs)
            except Exception as persist_exc:
                print(
                    f"[HOROS][WARN] pre-close report persistence failed: {persist_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        if simulation_app is not None:
            def _forced_exit_code(cur_obs: Dict[str, Any]) -> int:
                if cur_obs.get("failure_reason"):
                    return 1
                if on_before_close is not None:
                    try:
                        res = on_before_close(cur_obs)
                        if isinstance(res, tuple) and len(res) >= 5:
                            return 0 if bool(res[4]) else 1
                    except Exception:
                        return 1
                return 0

            bounded_simulation_app_shutdown(
                simulation_app,
                obs=obs,
                timeout_seconds=DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
                on_before_forced_exit=on_before_close,
                exit_code_fn=_forced_exit_code,
            )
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
        if args.physics_only:
            return 0 if (returncode == 0 and rep.get("physics_only_status") == "PASS" and not rep.get("reason")) else 1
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
    parser.add_argument("--approve-existing-image-use", action="store_true")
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
        approve_existing_image_use=args.approve_existing_image_use,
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

    preflight_sig = inspect.signature(evaluate_runtime_compatibility).parameters
    if "physics_only" in preflight_sig:
        preflight = evaluate_runtime_compatibility(
            isaaclab_repo_path=args.isaaclab_repo,
            physics_only=bool(args.physics_only),
        )
    else:
        preflight = evaluate_runtime_compatibility(isaaclab_repo_path=args.isaaclab_repo)
    approval_error: Optional[str] = None
    if not args.execute:
        approval_error = "Dry-run mode (pass --execute and all 5 human approvals to run live)."
    else:
        try:
            if args.physics_only and args.approve_existing_image_use:
                gate.require_for_existing_image_execution()
            else:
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

    def _persist_obs_report(current_obs: Dict[str, Any]) -> Tuple[Dict[str, Any], Any, Optional[str], str, bool]:
        preflight_commit = (preflight.get("snapshot") or {}).get("isaaclab_git_commit")
        eval_sig = inspect.signature(evaluate_eleven_point_runtime_evidence).parameters
        commit_kw = {"isaaclab_git_commit": preflight_commit} if "isaaclab_git_commit" in eval_sig else {}
        if args.provider != "modal":
            checks_local = evaluate_eleven_point_runtime_evidence(
                gpu_name=current_obs["gpu_name"],
                driver_version=current_obs["driver_version"],
                cuda_available=current_obs["cuda_available"],
                vulkan_initialized=current_obs["vulkan_initialized"],
                rtx_rendering_verified=current_obs["rtx_rendering_verified"],
                isaacsim_version=current_obs["isaacsim_version"],
                isaaclab_version=current_obs["isaaclab_version"],
                franka_initialized=current_obs["franka_initialized"],
                physics_stepped=current_obs["physics_stepped"],
                gravity_drop_m=current_obs["gravity_drop_m"],
                contact_force_finite=current_obs["contact_force_finite"],
                rgbd_frames_valid=current_obs["rgbd_frames_valid"],
                evidence_location=str(report_path),
                provider=args.provider,
                **commit_kw,
            )
        else:
            checks_local = evaluate_eleven_point_runtime_evidence(
                gpu_name=current_obs["gpu_name"],
                driver_version=current_obs["driver_version"],
                cuda_available=current_obs["cuda_available"],
                vulkan_initialized=current_obs["vulkan_initialized"],
                rtx_rendering_verified=current_obs["rtx_rendering_verified"],
                isaacsim_version=current_obs["isaacsim_version"],
                isaaclab_version=current_obs["isaaclab_version"],
                franka_initialized=current_obs["franka_initialized"],
                physics_stepped=current_obs["physics_stepped"],
                gravity_drop_m=current_obs["gravity_drop_m"],
                contact_force_finite=current_obs["contact_force_finite"],
                rgbd_frames_valid=current_obs["rgbd_frames_valid"],
                evidence_location=str(report_path),
                **commit_kw,
            )
        runtime_checks_local = {
            k: v for k, v in checks_local.items() if k != "11_artifact_persistence_and_integrity"
        }
        runtime_status_local = (
            "FAIL" if current_obs.get("failure_reason") else _aggregate_eleven_checks(runtime_checks_local)
        )
        phys_status_local: Optional[str] = None
        if args.physics_only:
            phys_status_local, phys_reason = evaluate_physics_only_status(
                runtime_checks_local,
                failure_reason=current_obs.get("failure_reason"),
                shutdown_error=current_obs.get("shutdown_error"),
            )
            if phys_status_local != "PASS" and not current_obs.get("failure_reason"):
                current_obs["physics_only_failure_reason"] = phys_reason

        payload_local = redact_secrets(
            {
                "phase": "0.3G",
                "job_id": args.job_id,
                "execution_mode": "physics_only" if args.physics_only else "full_eleven_point",
                "physics_only_status": phys_status_local,
                "rtx_rendering_status": runtime_checks_local["04_rtx_rendering_capability"].status,
                "rgbd_status": runtime_checks_local["10_camera_rgbd_frames"].status,
                "overall_status": runtime_status_local,
                "failing_stage": current_obs.get("failing_stage"),
                "failure_type": current_obs.get("failure_type"),
                "reason": current_obs.get("failure_reason"),
                "failure_traceback": current_obs.get("failure_traceback"),
                "shutdown_error": current_obs.get("shutdown_error"),
                "shutdown_duration_seconds": current_obs.get("shutdown_duration_seconds"),
                "shutdown_timed_out": current_obs.get("shutdown_timed_out"),
                "shutdown_forced_exit": current_obs.get("shutdown_forced_exit"),
                "task_trajectories_recorded": 0,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "eula_acceptance": asdict(validated_eula),
                "driver_policy": {
                    "mode": preflight.get("driver_policy_mode"),
                    "actual_driver_version": current_obs["driver_version"] or preflight.get("actual_driver_version"),
                    "full_rendering_qualified": preflight.get("full_rendering_qualified"),
                    "warnings": preflight.get("warnings", []),
                },
                "observed_versions": {
                    "isaacsim_version": current_obs["isaacsim_version"],
                    "isaaclab_version": current_obs["isaaclab_version"],
                    "gpu_name": current_obs["gpu_name"],
                    "driver_version": current_obs["driver_version"],
                },
                "measurements": current_obs["measurements"],
                "checks": {k: asdict(v) for k, v in runtime_checks_local.items()},
                "detached_manifest_path": str(manifest_path),
            }
        )
        _atomic_write_text(report_path, json.dumps(payload_local, indent=2))
        write_detached_sha256_manifest(report_path, manifest_path)
        art_local = verify_report_against_detached_manifest(report_path, manifest_path)
        if args.physics_only:
            overall_local = (
                runtime_status_local
                if (art_local.status == "PASS" and phys_status_local == "PASS" and not current_obs.get("failure_reason"))
                else "FAIL"
            )
            ok_local = (
                art_local.status == "PASS"
                and phys_status_local == "PASS"
                and not current_obs.get("failure_reason")
            )
        else:
            overall_local = (
                runtime_status_local
                if (art_local.status == "PASS" and not current_obs.get("failure_reason"))
                else "FAIL"
            )
            ok_local = overall_local == "PASS"
        return payload_local, art_local, phys_status_local, overall_local, ok_local

    collect_sig = inspect.signature(_collect_live_observations).parameters
    collect_kwargs: Dict[str, Any] = {}
    if "isaaclab_repo" in collect_sig:
        collect_kwargs["isaaclab_repo"] = args.isaaclab_repo
    if "on_before_close" in collect_sig:
        collect_kwargs["on_before_close"] = _persist_obs_report
    if args.physics_only:
        obs = _collect_live_observations(args.output_dir, physics_only=True, **collect_kwargs)
    elif args.allow_unverified_driver_bypass:
        obs = _collect_live_observations(args.output_dir, allow_driver_bypass=True, **collect_kwargs)
    else:
        obs = _collect_live_observations(args.output_dir, **collect_kwargs)

    _, art_check, physics_only_status, overall, ok_exit = _persist_obs_report(obs)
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
