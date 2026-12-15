"""Phase 0.4.5 Isaac Sim 11-stage startup/rendering diagnostic matrix and crash-signature helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class DiagnosticStageSpec:
    """Specification for one isolated Isaac Sim startup or rendering diagnostic stage."""

    stage_id: int
    name: str
    entry_point: str
    expected_evidence: str
    failure_signatures: Tuple[str, ...]
    cleanup_behavior: str
    can_run_without_gpu: bool
    requires_approved_gpu: bool


ELEVEN_STAGE_DIAGNOSTIC_MATRIX: Tuple[DiagnosticStageSpec, ...] = (
    DiagnosticStageSpec(
        stage_id=1,
        name="Python process startup and dependency imports",
        entry_point="python -c 'import torch, numpy, h5py, isaacsim, isaaclab'",
        expected_evidence="Exit 0, pinned versions printed (Python 3.11.11, torch 2.7.0, isaacsim 5.1.0.0).",
        failure_signatures=("ModuleNotFoundError", "ImportError", "libXt.so.6: cannot open shared object file"),
        cleanup_behavior="Standard Python interpreter exit.",
        can_run_without_gpu=True,
        requires_approved_gpu=False,
    ),
    DiagnosticStageSpec(
        stage_id=2,
        name="Isaac Sim Kit startup and clean shutdown",
        entry_point="AppLauncher(headless=True, enable_cameras=False)",
        expected_evidence="Kit boots without breakpad crash; SimulationApp.close() caught cleanly.",
        failure_signatures=("ERROR_INCOMPATIBLE_DRIVER", "SystemExit", "carb.crashreporter-breakpad.plugin"),
        cleanup_behavior="Out-of-process child isolation catches SystemExit and native signals.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=3,
        name="Empty USD stage creation",
        entry_point="omni.usd.get_context().new_stage()",
        expected_evidence="Valid pxr.Usd.Stage created in memory without Hydra renderer.",
        failure_signatures=("UsdContext", "omni.usd.libs", "libusd_usdBakeMtlx.so"),
        cleanup_behavior="Close stage context before SimulationApp shutdown.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=4,
        name="Empty Isaac Lab SimulationContext initialization",
        entry_point="SimulationContext(SimulationCfg(dt=0.002, device='cuda:0'))",
        expected_evidence="PhysX plugin initializes on cuda:0 with finite dt.",
        failure_signatures=("no suitable CUDA GPU was found", "omni.physx.plugin"),
        cleanup_behavior="sim.clear_instance() / child exit.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=5,
        name="Empty scene with physics stepping and rendering disabled",
        entry_point="sim.reset(); sim.step(render=False) x50",
        expected_evidence="50 physics steps complete with finite sim time and zero Hydra calls.",
        failure_signatures=("PhysX", "Segmentation fault", "CUDA"),
        cleanup_behavior="Child supervisor records exit code and log tails.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=6,
        name="Franka asset loading without rendering",
        entry_point="InteractiveScene(build_isaac_lab_interactive_scene_cfg(LivePegInHoleSceneSpec(enable_cameras=False)))",
        expected_evidence="Franka articulation + table + peg + 4-wall hole + ContactSensor initialized; gravity drop >= 1e-3 m.",
        failure_signatures=("FRANKA_PANDA_CFG", "is_initialized=False", "ContactSensor"),
        cleanup_behavior="Child supervisor records physics-only PASS/FAIL with RTX/RGB-D NOT_VERIFIED.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=7,
        name="RTX Hydra engine initialization",
        entry_point="AppLauncher(headless=True, enable_cameras=True) -> UsdManager::createHydraEngine",
        expected_evidence="omni.hydra.rtx + librtx.scenedb.plugin.so initialize without SIGSEGV.",
        failure_signatures=(
            "librtx.scenedb.plugin.so",
            "omni::usd::UsdManager::createHydraEngine",
            "rtx.neuraylib.plugin",
        ),
        cleanup_behavior="Breakpad dump + parent supervisor child_stderr capture + FAIL report.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=8,
        name="Headless RTX rendering without cameras",
        entry_point="sim.step(render=True) with empty stage",
        expected_evidence="Render step completes without Vulkan/Hydra fault.",
        failure_signatures=("GPU Foundation is not initialized", "libcarb.scenerenderer-rtx.plugin.so"),
        cleanup_behavior="Child supervisor persists stdout/stderr and exit code.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=9,
        name="Single RGB camera initialization",
        entry_point="CameraCfg(data_types=['rgb']) on wrist_rgbd",
        expected_evidence="Finite uint8/float32 RGB tensor shape (180, 320, 3).",
        failure_signatures=("omni.replicator.core", "validate_rgbd_sensor_output", "NaN/Inf"),
        cleanup_behavior="Detach sensor buffers on child exit.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=10,
        name="Single depth camera initialization",
        entry_point="CameraCfg(data_types=['distance_to_image_plane']) on wrist_rgbd",
        expected_evidence="Finite positive depth tensor shape (180, 320).",
        failure_signatures=("distance_to_image_plane", "non-finite depth"),
        cleanup_behavior="Detach sensor buffers on child exit.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
    DiagnosticStageSpec(
        stage_id=11,
        name="Complete two-camera RGB-D scene",
        entry_point="run_phase03g_qualification.py --supervised --execute",
        expected_evidence="All 11 qualification checks PASS + detached SHA-256 manifest verified.",
        failure_signatures=("NOT_VERIFIED", "FAIL", "Stale or mismatched report job_id"),
        cleanup_behavior="Archive prior report, commit Modal volumes, verify manifest post-commit.",
        can_run_without_gpu=False,
        requires_approved_gpu=True,
    ),
)


def classify_crash_signature(log_text: str) -> Dict[str, Any]:
    """Classify known Isaac Sim / Vulkan / RTX Hydra failure signatures from logs."""
    text = log_text or ""
    matched: List[str] = []
    if "librtx.scenedb.plugin.so" in text or "createHydraEngine" in text:
        matched.append("rtx_hydra_scenedb_crash")
    if "It appears that the \"nvidia\" kernel module is not loaded" in text:
        matched.append("missing_nvidia_kernel_module_warning")
    if "ERROR_INCOMPATIBLE_DRIVER" in text or "vkCreateInstance failed" in text:
        matched.append("vulkan_incompatible_driver")
    if "libXt.so.6" in text:
        matched.append("missing_libxt6")
    if "no suitable CUDA GPU was found" in text:
        matched.append("physx_no_cuda_gpu")
    return {
        "matched_signatures": matched,
        "has_rtx_hydra_crash": "rtx_hydra_scenedb_crash" in matched,
        "has_vulkan_error": "vulkan_incompatible_driver" in matched,
        "has_missing_libxt": "missing_libxt6" in matched,
    }


def audit_physics_only_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify that a physics-only report never marks RTX or RGB-D as PASS or overall PASS."""
    checks = report.get("checks", {})
    rtx_status = checks.get("04_rtx_rendering_capability", {}).get("status")
    rgbd_status = checks.get("10_camera_rgbd_frames", {}).get("status")
    overall = report.get("overall_status")
    errors: List[str] = []
    if rtx_status == "PASS":
        errors.append("04_rtx_rendering_capability must not be PASS in physics-only mode.")
    if rgbd_status == "PASS":
        errors.append("10_camera_rgbd_frames must not be PASS in physics-only mode.")
    if overall == "PASS":
        errors.append("overall_status must not be PASS when RTX/RGB-D checks are skipped.")
    return {
        "valid": len(errors) == 0,
        "overall_status": overall,
        "rtx_status": rtx_status,
        "rgbd_status": rgbd_status,
        "errors": errors,
    }


def export_diagnostic_matrix_summary() -> List[Dict[str, Any]]:
    """Serialize the 11-stage diagnostic matrix for reports and offline validation."""
    return [asdict(stage) for stage in ELEVEN_STAGE_DIAGNOSTIC_MATRIX]
