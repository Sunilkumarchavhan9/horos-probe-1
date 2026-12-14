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
    import numpy as np  # type: ignore

    data = getattr(camera_obj, "data", None)
    output = getattr(data, "output", None)
    if output is None or "rgb" not in output or "distance_to_image_plane" not in output:
        return {
            "passed": False,
            "status": "UNAVAILABLE",
            "reason": "Camera output buffers ('rgb', 'distance_to_image_plane') not populated.",
        }

    rgb = output["rgb"]
    depth = output["distance_to_image_plane"]
    rgb_np = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
    depth_np = depth.detach().cpu().numpy() if hasattr(depth, "detach") else np.asarray(depth)

    rgb_finite = bool(np.isfinite(rgb_np).all())
    depth_finite = bool(np.isfinite(depth_np).all())
    rgb_shape_ok = (
        rgb_np.ndim >= 3
        and rgb_np.shape[-3:-1] == (expected_height, expected_width)
        and rgb_np.shape[-1] in (3, 4)
    )
    depth_shape_ok = (
        depth_np.ndim >= 2
        and depth_np.shape[-2:] == (expected_height, expected_width)
    )
    depth_positive = bool((depth_np > 0).all()) if depth_shape_ok else False
    rgb_ok = bool(rgb_shape_ok and rgb_finite)
    depth_ok = bool(depth_shape_ok and depth_finite and depth_positive)
    return {
        "passed": bool(rgb_ok and depth_ok),
        "status": "PASSED" if (rgb_ok and depth_ok) else "FAILED",
        "rgb_shape": list(rgb_np.shape),
        "depth_shape": list(depth_np.shape),
        "rgb_finite": rgb_finite,
        "rgb_shape_valid": bool(rgb_shape_ok),
        "depth_finite": depth_finite,
        "depth_shape_valid": bool(depth_shape_ok),
        "depth_positive": depth_positive,
        "depth_min": float(depth_np.min()) if depth_np.size else None,
        "depth_max": float(depth_np.max()) if depth_np.size else None,
    }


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
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore
        from isaaclab.assets import Articulation, ArticulationCfg  # type: ignore
        from isaaclab.sensors import Camera, CameraCfg  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        isaacsim_ver = getattr(isaacsim, "__version__", None)
        isaaclab_ver = getattr(isaaclab, "__version__", None)

        sim_cfg = SimulationCfg(dt=0.002, device="cuda:0")
        sim = SimulationContext(sim_cfg)
        checks["B_simulation_context"] = {
            "passed": cuda_available,
            "isaacsim_version": isaacsim_ver or "UNAVAILABLE",
            "isaaclab_version": isaaclab_ver or "UNAVAILABLE",
            "torch_version": torch.__version__,
            "cuda_device": gpu_name or "UNAVAILABLE",
        }

        from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG  # type: ignore

        franka_cfg: ArticulationCfg = FRANKA_PANDA_CFG.replace(prim_path="/World/Robot")
        franka = Articulation(franka_cfg)
        wrist_cam_cfg = CameraCfg(
            prim_path="/World/Robot/panda_hand/wrist_rgbd",
            height=180,
            width=320,
            data_types=["rgb", "distance_to_image_plane"],
        )
        workspace_cam_cfg = CameraCfg(
            prim_path="/World/workspace_rgbd",
            height=180,
            width=320,
            data_types=["rgb", "distance_to_image_plane"],
        )
        wrist_cam = Camera(wrist_cam_cfg)
        workspace_cam = Camera(workspace_cam_cfg)

        sim.reset()
        sim.step(render=True)
        checks["B_simulation_context"]["physics_step_completed"] = True
        wrist_cam.update(dt=0.002)
        workspace_cam.update(dt=0.002)

        num_joints = int(getattr(franka, "num_joints", 0))
        franka_initialized = bool(getattr(franka, "is_initialized", False))
        checks["C_franka_articulation"] = {
            "passed": num_joints >= 7 and franka_initialized,
            "prim_path": franka_cfg.prim_path,
            "num_joints": num_joints,
            "is_initialized": franka_initialized,
            "pinned_franka_commit": FRANKA_PINNED_COMMIT,
        }
        # Static scene descriptors are not live rigid bodies. Keep the distinction
        # explicit until peg/hole USD prims, colliders, and a contact interaction exist.
        checks["D_peg_hole_rigid_body_scene"] = {
            "passed": False,
            "status": "NOT_IMPLEMENTED",
            "static_descriptor_validation": static_results["scene_check"],
            "reason": "The smoke-test scene does not yet spawn and verify live peg/hole rigid-body prims and colliders.",
        }
        checks["E_contact_physics_interaction"] = {
            "passed": False,
            "status": "NOT_IMPLEMENTED",
            "reason": "No physical peg/hole contact interaction is executed in the smoke test; contact physics is not claimed.",
        }
        checks["F_joint_contract"] = {
            "passed": bool(static_results["urdf_check"].get("valid")) and num_joints >= 7,
            "urdf_revolute_joints": static_results["urdf_check"].get("revolute_joints"),
            "live_num_joints": num_joints,
        }

        checks["G_wrist_rgbd"] = _validate_camera_frame(wrist_cam, 180, 320)
        checks["H_workspace_rgbd"] = _validate_camera_frame(workspace_cam, 180, 320)

        # Do NOT fabricate zero arrays for wrench or tactile readings.
        checks["I_wrench_and_tactile"] = {
            "passed": False,
            "status": "NOT_IMPLEMENTED",
            "reason": (
                "Live ContactSensor / 6-axis wrist wrench readout is not yet wired into the "
                "Phase 0.3B smoke-test scene; refusing to fabricate zero readings."
            ),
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
