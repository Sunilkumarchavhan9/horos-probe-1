#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.3F Live Runtime and Franka Control Qualification Entrypoint.

Defaults to dry-run / blocked-by-approval unless all required human approvals and
NVIDIA EULA acceptance are explicitly provided on a qualified Isaac Sim 5.1.0 / L40S host.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    PINNED_ISAACLAB_VERSION,
    PINNED_ISAACSIM_VERSION,
    PINNED_PYTHON_VERSION,
    HumanApprovalGate,
)
from probe1_3d.phase03f_qualification import (  # noqa: E402
    PegGraspPrepSpec,
    Phase03FCheckResult,
    evaluate_phase03f_report,
    probe_vulkan_and_rtx_runtime,
    validate_franka_joint_motion,
    validate_physics_behavior,
)
from probe1_3d.runtime_preflight import evaluate_runtime_compatibility  # noqa: E402


def _build_unapproved_checks(reason: str, evidence_path: str) -> List[Phase03FCheckResult]:
    """Build honest BLOCKED_BY_APPROVAL / NOT_IMPLEMENTED checks without running Isaac Sim."""
    grasp_spec = PegGraspPrepSpec()
    return [
        Phase03FCheckResult(
            check_name="runtime_initialization",
            status="BLOCKED_BY_APPROVAL",
            expected_behavior=f"Isaac Sim {PINNED_ISAACSIM_VERSION}, Isaac Lab {PINNED_ISAACLAB_VERSION}, Python {PINNED_PYTHON_VERSION}, CUDA + Vulkan/RTX.",
            actual_observation="Live runtime not launched.",
            evidence_location=evidence_path,
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="franka_articulation_control",
            status="BLOCKED_BY_APPROVAL",
            expected_behavior="Franka Panda initialized with observed joint motion >= 1e-4 rad.",
            actual_observation="Live articulation control not executed.",
            evidence_location=evidence_path,
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="peg_grasp_preparation",
            status="NOT_VERIFIED",
            expected_behavior="Gripper closure physics around peg validated in live simulator.",
            actual_observation=f"Static grasp prep validated ({grasp_spec.grasp_mode}); live closure unverified.",
            evidence_location=evidence_path,
            runtime_metadata={"kinematic_init_is_physical_grasp": grasp_spec.kinematic_init_is_physical_grasp},
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="physics_validation",
            status="BLOCKED_BY_APPROVAL",
            expected_behavior="Rigid-body stepping, gravity, friction, and numerical stability verified.",
            actual_observation="Physics stepping not executed.",
            evidence_location=evidence_path,
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="rgbd_camera_validation",
            status="BLOCKED_BY_APPROVAL",
            expected_behavior="workspace_rgbd and wrist_rgbd produce finite 320x180 RGB + positive depth.",
            actual_observation="Cameras configured statically; live frames not captured.",
            evidence_location=evidence_path,
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="contact_sensor_validation",
            status="BLOCKED_BY_APPROVAL",
            expected_behavior="ContactSensor initialized; peg-to-hole interaction deferred to Phase 0.3G.",
            actual_observation="ContactSensor not initialized in live runtime.",
            evidence_location=evidence_path,
            failure_reason=reason,
        ),
        Phase03FCheckResult(
            check_name="wrench_6d_and_tactile",
            status="NOT_IMPLEMENTED",
            expected_behavior="6-axis wrist wrench and 64-taxel tactile array attached when supported.",
            actual_observation="Explicitly NOT_IMPLEMENTED; zero fabricated readings.",
            evidence_location=evidence_path,
        ),
    ]


def _run_live_phase03f(
    output_dir: Path,
    preflight: Dict[str, Any],
) -> List[Phase03FCheckResult]:  # pragma: no cover - requires live Isaac Sim 5.1.0 runtime
    """Execute Phase 0.3F checks inside the actual Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime."""
    from isaaclab.app import AppLauncher  # type: ignore

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app
    results: List[Phase03FCheckResult] = []
    evidence_file = str(output_dir / "phase03f_qualification_report.json")

    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import isaacsim  # type: ignore
        import isaaclab  # type: ignore
        from isaaclab.scene import InteractiveScene  # type: ignore
        from isaaclab.sim import SimulationCfg, SimulationContext  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "UNAVAILABLE"

        spec = LivePegInHoleSceneSpec(enable_cameras=True)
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

        # Step 50 physics steps (0.10 s) so gravity produces measurable drop (~0.049 m)
        for _ in range(50):
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(dt=spec.physics_dt)

        q_meas = franka.data.joint_pos[0].detach().cpu().numpy()
        dq_meas = franka.data.joint_vel[0].detach().cpu().numpy()
        results.append(
            validate_franka_joint_motion(
                joint_names=tuple(franka.joint_names),
                q_initial=q_init,
                q_commanded=q_cmd,
                q_measured=q_meas,
                dq_measured=dq_meas,
            )
        )

        peg_pos_final = scene["peg"].data.root_pos_w[0].detach().cpu().numpy()
        peg_vel_final = scene["peg"].data.root_lin_vel_w[0].detach().cpu().numpy()
        rigid_ok = (
            bool(getattr(scene["table"], "is_initialized", False))
            and bool(getattr(scene["peg"], "is_initialized", False))
            and all(bool(getattr(scene[f"hole_{w}"], "is_initialized", False)) for w in spec.hole.wall_cuboids())
        )
        results.append(
            validate_physics_behavior(
                rigid_bodies_initialized=rigid_ok,
                pos_initial=peg_pos_init,
                vel_initial=peg_vel_init,
                pos_final=peg_pos_final,
                vel_final=peg_vel_final,
                evidence_location=evidence_file,
            )
        )

        w_cam = validate_rgbd_sensor_output(scene["wrist_rgbd"], expected_height=180, expected_width=320)
        ws_cam = validate_rgbd_sensor_output(scene["workspace_rgbd"], expected_height=180, expected_width=320)
        cam_ok = bool(w_cam.get("passed")) and bool(ws_cam.get("passed"))
        results.append(
            validate_vulkan_and_rtx_runtime(
                expected_gpu_name=gpu_name if cuda_ok else None,
                rtx_rendering_verified=cam_ok,
                evidence_location=evidence_file,
            )
        )
        results.append(
            Phase03FCheckResult(
                check_name="rgbd_camera_validation",
                status="PASS" if cam_ok else "FAIL",
                expected_behavior="Both cameras produce finite 320x180 RGB and positive depth.",
                actual_observation=f"wrist={w_cam.get('status')}, workspace={ws_cam.get('status')}",
                evidence_location=evidence_file,
                runtime_metadata={"wrist_rgbd": w_cam, "workspace_rgbd": ws_cam},
            )
        )

        cw = validate_contact_and_wrench_outputs(contact_sensor_obj=scene["peg_contact_sensor"])
        cs_ok = bool(cw["contact_sensor"].get("passed"))
        results.append(
            Phase03FCheckResult(
                check_name="contact_sensor_validation",
                status="PASS" if cs_ok else "FAIL",
                expected_behavior="ContactSensor initialized with finite net_forces_w.",
                actual_observation=f"contact_sensor={cw['contact_sensor']}",
                evidence_location=evidence_file,
            )
        )
        results.append(
            Phase03FCheckResult(
                check_name="wrench_6d_and_tactile",
                status="NOT_IMPLEMENTED",
                expected_behavior="6-axis wrist wrench and 64-taxel tactile array attached when supported.",
                actual_observation="Explicitly NOT_IMPLEMENTED.",
                evidence_location=evidence_file,
            )
        )
    finally:
        simulation_app.close()
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.3F Live Qualification")
    parser.add_argument("--isaaclab-repo", type=Path, default=Path("/opt/IsaacLab"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_3f_qualification",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    parser.add_argument("--approve-remote-image-build", action="store_true")
    parser.add_argument("--approve-gpu-provisioning", action="store_true")
    parser.add_argument("--approve-paid-job-execution", action="store_true")
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--approver", default="")
    args = parser.parse_args(argv)

    gate = HumanApprovalGate(
        nvidia_eula_accepted=args.accept_nvidia_eula,
        approve_remote_image_build=args.approve_remote_image_build,
        approve_gpu_provisioning=args.approve_gpu_provisioning,
        approve_paid_job_execution=args.approve_paid_job_execution,
        approve_remote_artifact_write=args.approve_remote_artifact_write,
        approver_identity=args.approver or None,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "phase03f_qualification_report.json"

    preflight = evaluate_runtime_compatibility(isaaclab_repo_path=args.isaaclab_repo)
    approval_error: Optional[str] = None
    if not args.execute:
        approval_error = "Execution disabled (dry-run default); explicit human approvals required."
    else:
        try:
            gate.require_for_action("paid_execute")
        except (PermissionError, ValueError) as exc:
            approval_error = str(exc)

    if approval_error is not None or preflight.get("status") != "READY_FOR_SMOKE_TEST":
        reason = approval_error or f"Host failed runtime_preflight: {preflight.get('blocking_reasons', [])}"
        checks = tuple(_build_unapproved_checks(reason, str(report_path)))
        report = evaluate_phase03f_report(checks, gate=gate)
        payload = report.to_dict()
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0 if not args.execute else 1

    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    checks = tuple(_run_live_phase03f(args.output_dir, preflight))
    report = evaluate_phase03f_report(checks, gate=gate)
    payload = report.to_dict()
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if report.overall_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
