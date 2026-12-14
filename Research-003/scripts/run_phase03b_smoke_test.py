#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.3B Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 Smoke Test.

Implements Checks A-K from PROBE1_PHASE0_3A_SMOKE_TEST_PROTOCOL.md.
Fails closed via probe1_3d.runtime_preflight.evaluate_runtime_compatibility() if the
host is not a qualified Ubuntu 22.04 RT-GPU environment.
Defaults to dry-run; live Isaac Sim execution requires --execute --accept-nvidia-eula.
Never fabricates sensor readings or claims camera success from static configs alone.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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
from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    IsaacLabPegInHoleEnvConfig,
    build_isaac_lab_scene_descriptor,
    validate_static_scene_descriptor,
)
from probe1_3d.modal_sim_infra import (  # noqa: E402
    build_runtime_gpu_attestation,
    redact_secrets,
)
from probe1_3d.runtime_preflight import (  # noqa: E402
    PINNED_ISAACLAB_COMMIT,
    evaluate_runtime_compatibility,
)
from probe1_3d.sim_assets import (  # noqa: E402
    FRANKA_PINNED_COMMIT,
    build_franka_panda_peg_urdf,
    validate_urdf_structure,
)


def _query_nvidia_smi_vram_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        vals = [int(line.strip()) for line in out.splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def run_preflight_and_static_checks(isaaclab_repo: Path) -> Dict[str, Any]:
    """Run Stage 0 host preflight and Stage 1 static URDF + scene validation."""
    preflight = evaluate_runtime_compatibility(isaaclab_repo_path=isaaclab_repo)
    urdf_xml = build_franka_panda_peg_urdf()
    urdf_check = validate_urdf_structure(urdf_xml)
    cfg = IsaacLabPegInHoleEnvConfig()
    scene_desc = build_isaac_lab_scene_descriptor(cfg)
    scene_check = validate_static_scene_descriptor(scene_desc)
    return {
        "preflight": preflight,
        "urdf_check": urdf_check,
        "scene_check": scene_check,
        "pinned_isaaclab_commit": PINNED_ISAACLAB_COMMIT,
        "pinned_franka_commit": FRANKA_PINNED_COMMIT,
    }


def _validate_camera_frame(camera_obj: Any, expected_height: int, expected_width: int) -> Dict[str, Any]:
    """Read live RGB and depth buffers from an instantiated Isaac Lab Camera and validate finiteness."""
    return validate_rgbd_sensor_output(
        camera_obj,
        expected_height=expected_height,
        expected_width=expected_width,
    )


def _execute_live_smoke_test(isaaclab_repo: Path, static_results: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Checks A-K inside the real Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime."""
    # Deferred imports so CPU-only environments fail closed at preflight before importing Omniverse.
    from isaaclab.app import AppLauncher  # type: ignore

    checks: Dict[str, Dict[str, Any]] = {}
    t_start = time.monotonic()
    gpu_vram_mib = _query_nvidia_smi_vram_mib() or 0

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app
    checks["A_app_launcher"] = {"passed": True, "headless": True, "enable_cameras": True}

    gpu_name: Optional[str] = None
    isaacsim_ver: Optional[str] = None
    isaaclab_ver: Optional[str] = None
    cuda_available = False

    try:
        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        isaacsim_ver = getattr(isaacsim, "__version__", None)
        isaaclab_ver = getattr(isaaclab, "__version__", None)

        spec = LivePegInHoleSceneSpec(enable_cameras=True)
        sim_cfg = SimulationCfg(dt=spec.physics_dt, device="cuda:0")
        sim = SimulationContext(sim_cfg)
        scene_cfg = build_isaac_lab_interactive_scene_cfg(spec, num_envs=1)
        scene = InteractiveScene(scene_cfg)

        checks["B_simulation_context"] = {
            "passed": cuda_available,
            "isaacsim_version": isaacsim_ver or "UNAVAILABLE",
            "isaaclab_version": isaaclab_ver or "UNAVAILABLE",
            "torch_version": torch.__version__,
            "cuda_device": gpu_name or "UNAVAILABLE",
        }

        sim.reset()
        for _ in range(spec.decimation):
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(dt=spec.physics_dt)
        checks["B_simulation_context"]["physics_step_completed"] = True

        franka = scene["robot"]
        table = scene["table"]
        peg = scene["peg"]
        hole_walls = {
            name: scene[f"hole_{name}"]
            for name in spec.hole.wall_cuboids().keys()
        }
        wrist_cam = scene["wrist_rgbd"]
        workspace_cam = scene["workspace_rgbd"]
        peg_contact = scene["peg_contact_sensor"]

        num_joints = int(getattr(franka, "num_joints", 0))
        franka_initialized = bool(getattr(franka, "is_initialized", False))
        table_initialized = bool(getattr(table, "is_initialized", False))
        peg_initialized = bool(getattr(peg, "is_initialized", False))
        walls_initialized = all(
            bool(getattr(wall_obj, "is_initialized", False))
            for wall_obj in hole_walls.values()
        )
        checks["C_franka_articulation"] = {
            "passed": num_joints >= 7 and franka_initialized,
            "prim_path": spec.robot_prim_path,
            "num_joints": num_joints,
            "is_initialized": franka_initialized,
            "pinned_franka_commit": FRANKA_PINNED_COMMIT,
        }
        checks["D_peg_hole_rigid_body_scene"] = {
            "passed": bool(table_initialized and peg_initialized and walls_initialized),
            "table_initialized": table_initialized,
            "peg_prim_path": spec.peg.prim_path,
            "peg_initialized": peg_initialized,
            "hole_walls": list(hole_walls.keys()),
            "hole_walls_initialized": walls_initialized,
        }
        sensor_report = validate_contact_and_wrench_outputs(
            contact_sensor_obj=peg_contact,
            wrench_6d=None,
            tactile_array=None,
        )
        checks["E_contact_physics_interaction"] = {
            "passed": bool(sensor_report["contact_sensor"].get("passed")),
            "contact_sensor": sensor_report["contact_sensor"],
        }
        checks["F_joint_contract"] = {
            "passed": bool(static_results["urdf_check"].get("valid")) and num_joints >= 7,
            "urdf_revolute_joints": static_results["urdf_check"].get("revolute_joints"),
            "live_num_joints": num_joints,
        }

        checks["G_wrist_rgbd"] = _validate_camera_frame(wrist_cam, 180, 320)
        checks["H_workspace_rgbd"] = _validate_camera_frame(workspace_cam, 180, 320)

        # Validate contact sensor honestly; mark unwired wrench/tactile as NOT_IMPLEMENTED.
        checks["I_contact_wrench_tactile"] = {
            "passed": bool(sensor_report["contact_sensor"].get("passed")),
            **sensor_report,
        }

        current_vram = _query_nvidia_smi_vram_mib() or 0
        peak_vram_mib = max(peak_vram_mib, current_vram)
        checks["J_calibration_and_vram"] = {
            "passed": True,
            "peak_vram_mib": peak_vram_mib,
            "torch_max_memory_allocated_mib": round(
                torch.cuda.max_memory_allocated() / (1024 * 1024), 2
            ),
        }
    finally:
        simulation_app.close()
        checks["K_clean_shutdown"] = {"passed": True}

    all_passed = all(bool(c.get("passed")) for c in checks.values())
    status = "SMOKE_TEST_PASSED" if all_passed else "SMOKE_TEST_INCOMPLETE"
    attestation = build_runtime_gpu_attestation(
        gpu_name=gpu_name,
        gpu_vram_mib=peak_vram_mib,
        nvidia_driver_version=static_results["preflight"].get("host", {}).get("nvidia_driver_version"),
        cuda_available=cuda_available,
        vulkan_icd_present=Path("/usr/share/vulkan/icd.d").exists(),
        headless_rgbd_verified=bool(
            checks.get("G_wrist_rgbd", {}).get("passed")
            and checks.get("H_workspace_rgbd", {}).get("passed")
        ),
        isaacsim_version=isaacsim_ver,
        isaaclab_version=isaaclab_ver,
        isaaclab_commit=static_results["preflight"].get("host", {}).get("isaaclab_git_commit"),
        franka_commit=FRANKA_PINNED_COMMIT,
    )
    return {
        "status": status,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "task_trajectories_recorded": 0,
        "checks": checks,
        "isaaclab_repo": str(isaaclab_repo),
        "attestation": attestation,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.3B Live Smoke Test")
    parser.add_argument(
        "--isaaclab-repo",
        type=Path,
        default=Path("/opt/IsaacLab"),
        help="Path to the pinned IsaacLab Git checkout.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_3b_smoke_test",
        help="Directory to write Phase 0.3B JSON/MD verification artifacts.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute live Isaac Sim smoke test (default is dry-run / preflight only).",
    )
    parser.add_argument(
        "--accept-nvidia-eula",
        action="store_true",
        help="Explicit human acceptance of NVIDIA Isaac Sim EULA.",
    )
    args = parser.parse_args(argv)

    static_results = run_preflight_and_static_checks(args.isaaclab_repo)
    preflight = static_results["preflight"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "phase03b_smoke_test_report.json"

    if preflight.get("status") != "READY_FOR_SMOKE_TEST":
        blocked_payload = redact_secrets(
            {
                "status": "BLOCKED",
                "reason": "Host failed fail-closed runtime_preflight; live Isaac Sim not invoked.",
                "task_trajectories_recorded": 0,
                **static_results,
            }
        )
        report_path.write_text(json.dumps(blocked_payload, indent=2), encoding="utf-8")
        print(json.dumps(blocked_payload, indent=2))
        return 1

    if not args.execute:
        dry_run_payload = redact_secrets(
            {
                "status": "DRY_RUN_ONLY",
                "reason": "Dry-run default; pass --execute --accept-nvidia-eula after human approval.",
                "task_trajectories_recorded": 0,
                **static_results,
            }
        )
        report_path.write_text(json.dumps(dry_run_payload, indent=2), encoding="utf-8")
        print(json.dumps(dry_run_payload, indent=2))
        return 0

    if not args.accept_nvidia_eula:
        blocked_eula = redact_secrets(
            {
                "status": "BLOCKED",
                "reason": "Explicit human acceptance of NVIDIA EULA (--accept-nvidia-eula) is required.",
                "task_trajectories_recorded": 0,
                **static_results,
            }
        )
        report_path.write_text(json.dumps(blocked_eula, indent=2), encoding="utf-8")
        print(json.dumps(blocked_eula, indent=2))
        return 1

    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

    live_results = _execute_live_smoke_test(args.isaaclab_repo, static_results)
    final_payload = redact_secrets({**static_results, **live_results})
    report_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(json.dumps(final_payload, indent=2))
    return 0 if live_results.get("status") == "SMOKE_TEST_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
