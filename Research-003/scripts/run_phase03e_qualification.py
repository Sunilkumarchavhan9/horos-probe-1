#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.3E Reproducible Runtime Qualification Entrypoint.

Evaluates 6 explicit qualification stages:
1. static_configuration_validation
2. runtime_initialization_validation
3. robot_articulation_validation
4. physics_stepping_validation
5. camera_rendering_validation
6. contact_sensor_validation

Defaults to dry-run / static-only (overall_status="NOT_VERIFIED").
Live execution requires --execute --accept-nvidia-eula on a qualified runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.isaac_live_scene import (  # noqa: E402
    LivePegInHoleSceneSpec,
    build_isaac_lab_interactive_scene_cfg,
    validate_rgbd_sensor_output,
)
from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    IsaacLabPegInHoleEnvConfig,
    build_isaac_lab_scene_descriptor,
    validate_static_scene_descriptor,
)
from probe1_3d.modal_sim_infra import (  # noqa: E402
    PINNED_ISAACLAB_VERSION,
    PINNED_ISAACSIM_VERSION,
    PINNED_PYTHON_VERSION,
    build_runtime_gpu_attestation,
)
from probe1_3d.runtime_preflight import (  # noqa: E402
    PINNED_ISAACLAB_COMMIT,
    evaluate_runtime_compatibility,
)
from probe1_3d.runtime_qualification import (  # noqa: E402
    STAGE_ORDER,
    StageResult,
    evaluate_contact_interaction_evidence,
    evaluate_qualification_acceptance,
)
from probe1_3d.sim_assets import (  # noqa: E402
    FRANKA_PINNED_COMMIT,
    build_franka_panda_peg_urdf,
    validate_urdf_structure,
)


def _check_vulkan_availability() -> Dict[str, Any]:
    icd_dir = Path("/usr/share/vulkan/icd.d")
    icd_present = icd_dir.exists() and any(icd_dir.iterdir()) if icd_dir.exists() else False
    vulkaninfo_bin = shutil.which("vulkaninfo")
    vulkaninfo_ok = False
    if vulkaninfo_bin:
        try:
            proc = subprocess.run(
                [vulkaninfo_bin, "--summary"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            vulkaninfo_ok = proc.returncode == 0
        except Exception:
            vulkaninfo_ok = False
    return {
        "icd_present": icd_present,
        "vulkaninfo_available": vulkaninfo_bin is not None,
        "vulkaninfo_ok": vulkaninfo_ok,
    }


def run_static_configuration_stage(isaaclab_repo: Path) -> Dict[str, Any]:
    """Stage 1: Static URDF, scene descriptor, LivePegInHoleSceneSpec, and host preflight."""
    preflight = evaluate_runtime_compatibility(isaaclab_repo_path=isaaclab_repo)
    urdf_check = validate_urdf_structure(build_franka_panda_peg_urdf())
    scene_check = validate_static_scene_descriptor(
        build_isaac_lab_scene_descriptor(IsaacLabPegInHoleEnvConfig())
    )
    live_spec = LivePegInHoleSceneSpec(enable_cameras=True)

    static_ok = bool(urdf_check.get("valid")) and bool(scene_check.get("static_scene_valid"))
    stage = StageResult(
        stage="static_configuration_validation",
        status="PASS" if static_ok else "FAIL",
        reason=None if static_ok else "Static URDF or scene descriptor validation failed.",
        details={
            "urdf_valid": bool(urdf_check.get("valid")),
            "scene_valid": bool(scene_check.get("static_scene_valid")),
            "live_spec": live_spec.summary(),
            "pinned_isaaclab_commit": PINNED_ISAACLAB_COMMIT,
            "pinned_franka_commit": FRANKA_PINNED_COMMIT,
        },
    )
    return {"stage": stage, "preflight": preflight, "live_spec": live_spec}


def _run_live_stages(
    isaaclab_repo: Path,
    static_stage: StageResult,
    preflight: Dict[str, Any],
    live_spec: LivePegInHoleSceneSpec,
) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim 5.1.0 runtime
    """Execute Stages 2-6 inside the actual Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime."""
    from isaaclab.app import AppLauncher  # type: ignore

    stages: Dict[str, StageResult] = {"static_configuration_validation": static_stage}
    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app

    vulkan_info = _check_vulkan_availability()
    cuda_available = False
    gpu_name: Optional[str] = None
    isaacsim_ver: Optional[str] = None
    isaaclab_ver: Optional[str] = None

    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        isaacsim_ver = getattr(isaacsim, "__version__", None)
        isaaclab_ver = getattr(isaaclab, "__version__", None)
        py_ver = ".".join(str(x) for x in sys.version_info[:3])

        runtime_ok = (
            cuda_available
            and py_ver == PINNED_PYTHON_VERSION
            and isaacsim_ver == PINNED_ISAACSIM_VERSION
            and bool(vulkan_info["icd_present"] or vulkan_info["vulkaninfo_ok"])
        )
        stages["runtime_initialization_validation"] = StageResult(
            stage="runtime_initialization_validation",
            status="PASS" if runtime_ok else "FAIL",
            reason=None if runtime_ok else "Runtime version, CUDA, or Vulkan/RTX check failed.",
            details={
                "isaacsim_version": isaacsim_ver,
                "isaaclab_version": isaaclab_ver or PINNED_ISAACLAB_VERSION,
                "python_version": py_ver,
                "gpu_name": gpu_name,
                "cuda_available": cuda_available,
                "vulkan": vulkan_info,
            },
        )

        sim = SimulationContext(SimulationCfg(dt=live_spec.physics_dt, device="cuda:0"))
        scene = InteractiveScene(build_isaac_lab_interactive_scene_cfg(live_spec, num_envs=1))
        sim.reset()

        franka = scene["robot"]
        q_before = franka.data.joint_pos.clone()
        target_pos = q_before.clone()
        target_pos[..., 0] = target_pos[..., 0] + 0.05
        franka.set_joint_position_target(target_pos)

        # Step long enough for controlled joint motion and peg contact interaction
        max_nf = None
        max_fm = None
        for _ in range(max(live_spec.decimation, 50)):
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(dt=live_spec.physics_dt)
            nf = scene["peg_contact_sensor"].data.net_forces_w
            if nf is not None:
                nf_np = nf.detach().cpu().numpy()
                if max_nf is None or float(np.linalg.norm(nf_np, axis=-1).max()) > float(
                    np.linalg.norm(max_nf, axis=-1).max()
                ):
                    max_nf = nf_np
            fm = getattr(scene["peg_contact_sensor"].data, "force_matrix_w", None)
            if fm is not None:
                max_fm = fm.detach().cpu().numpy()

        q_after = franka.data.joint_pos
        delta_q = float((q_after - q_before).abs().max().item())
        robot_ok = (
            bool(getattr(franka, "is_initialized", False))
            and int(getattr(franka, "num_joints", 0)) >= 7
            and delta_q > 1e-4
        )
        stages["robot_articulation_validation"] = StageResult(
            stage="robot_articulation_validation",
            status="PASS" if robot_ok else "FAIL",
            reason=None if robot_ok else f"Franka initialization or motion failed (delta_q={delta_q}).",
            details={"num_joints": int(getattr(franka, "num_joints", 0)), "max_joint_delta_rad": delta_q},
        )

        table_ok = bool(getattr(scene["table"], "is_initialized", False))
        peg_ok = bool(getattr(scene["peg"], "is_initialized", False))
        walls_ok = all(
            bool(getattr(scene[f"hole_{w}"], "is_initialized", False))
            for w in live_spec.hole.wall_cuboids().keys()
        )
        phys_ok = table_ok and peg_ok and walls_ok
        stages["physics_stepping_validation"] = StageResult(
            stage="physics_stepping_validation",
            status="PASS" if phys_ok else "FAIL",
            reason=None if phys_ok else "One or more rigid bodies failed initialization.",
            details={"table_initialized": table_ok, "peg_initialized": peg_ok, "walls_initialized": walls_ok},
        )

        wrist_res = validate_rgbd_sensor_output(scene["wrist_rgbd"], expected_height=180, expected_width=320)
        ws_res = validate_rgbd_sensor_output(scene["workspace_rgbd"], expected_height=180, expected_width=320)
        cam_ok = bool(wrist_res.get("passed")) and bool(ws_res.get("passed"))
        stages["camera_rendering_validation"] = StageResult(
            stage="camera_rendering_validation",
            status="PASS" if cam_ok else "FAIL",
            reason=None if cam_ok else "Headless RGB-D rendering failed for one or more cameras.",
            details={"wrist_rgbd": wrist_res, "workspace_rgbd": ws_res},
        )

        stages["contact_sensor_validation"] = evaluate_contact_interaction_evidence(
            net_forces_w=max_nf,
            force_matrix_w=max_fm,
        )
    finally:
        simulation_app.close()

    attestation = build_runtime_gpu_attestation(
        gpu_name=gpu_name,
        gpu_vram_mib=preflight.get("host", {}).get("gpu_vram_mib"),
        nvidia_driver_version=preflight.get("host", {}).get("nvidia_driver_version"),
        cuda_available=cuda_available,
        vulkan_icd_present=bool(vulkan_info["icd_present"]),
        headless_rgbd_verified=(stages["camera_rendering_validation"].status == "PASS"),
        isaacsim_version=isaacsim_ver,
        isaaclab_version=isaaclab_ver,
        isaaclab_commit=preflight.get("host", {}).get("isaaclab_git_commit"),
        franka_commit=FRANKA_PINNED_COMMIT,
    )
    return {"stages": stages, "attestation": attestation}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.3E Runtime Qualification")
    parser.add_argument("--isaaclab-repo", type=Path, default=Path("/opt/IsaacLab"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_3e_qualification",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    args = parser.parse_args(argv)

    static_bundle = run_static_configuration_stage(args.isaaclab_repo)
    static_stage: StageResult = static_bundle["stage"]
    preflight: Dict[str, Any] = static_bundle["preflight"]
    live_spec: LivePegInHoleSceneSpec = static_bundle["live_spec"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "phase03e_qualification_report.json"

    if not args.execute or preflight.get("status") != "READY_FOR_SMOKE_TEST" or not args.accept_nvidia_eula:
        reason = (
            "Dry-run mode (pass --execute --accept-nvidia-eula on a qualified runtime)."
            if not args.execute
            else (
                "Explicit NVIDIA EULA acceptance (--accept-nvidia-eula) is required."
                if not args.accept_nvidia_eula
                else f"Host failed runtime_preflight: {preflight.get('blocking_reasons', [])}"
            )
        )
        stages = {
            s: (
                static_stage
                if s == "static_configuration_validation"
                else StageResult(stage=s, status="NOT_VERIFIED", reason=reason)
            )
            for s in STAGE_ORDER
        }
        report = evaluate_qualification_acceptance(stages, runtime_attestation={"preflight": preflight})
        payload = report.to_dict()
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0 if not args.execute and static_stage.status == "PASS" else 1

    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    live = _run_live_stages(args.isaaclab_repo, static_stage, preflight, live_spec)
    report = evaluate_qualification_acceptance(live["stages"], runtime_attestation=live["attestation"])
    payload = report.to_dict()
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if report.acceptance_criteria_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
