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
import time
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
    MODAL_DATASET_OUTPUT_DIR,
    MODAL_GPU_TYPE,
    MODAL_KIT_CACHE_MOUNT,
    MODAL_KIT_CACHE_VOLUME_NAME,
    MODAL_MEMORY_MIB,
    MODAL_NGC_SECRET_NAME,
    MODAL_SIM_OUTPUTS_MOUNT,
    MODAL_SIM_OUTPUTS_VOLUME_NAME,
    MODAL_SMOKE_TEST_REPORT_DIR,
    MODAL_TIMEOUT_SECONDS,
    PINNED_MODAL_IMAGE_ID,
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
    approve_existing_image_use: bool = False,
    approve_gpu_provisioning: bool = False,
    approve_paid_job_execution: bool = False,
    approve_remote_artifact_write: bool = False,
    approver_identity: str = "",
    eula_accepted_at: str = "",
    eula_version: str = "NVIDIA-Isaac-Sim-5.1.0-EULA",
    eula_source: str = "cli_explicit_flag",
    collection_subprocess_timeout_seconds: Optional[int] = None,
    episode_steps: Optional[int] = None,
    allow_forced_exit: bool = False,
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    episode_id: str = "p16_nominal_approach_00",
    controller_version: str = "probe1_controller_v1",
    arm_b_manifest_path: str = "",
    expected_arm_b_manifest_sha256: str = "",
    diagnostic_mode: bool = False,
    max_control_steps: Optional[int] = None,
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
        approve_existing_image_use=approve_existing_image_use,
        approve_gpu_provisioning=approve_gpu_provisioning,
        approve_paid_job_execution=approve_paid_job_execution,
        approve_remote_artifact_write=approve_remote_artifact_write,
        approver_identity=approver_identity,
        eula_accepted_at=eula_accepted_at,
        eula_version=eula_version,
        eula_source=eula_source,
        sim_outputs_volume=sim_outputs_vol,
        kit_cache_volume=kit_cache_vol,
        collection_subprocess_timeout_seconds=collection_subprocess_timeout_seconds,
        episode_steps=episode_steps,
        allow_forced_exit=allow_forced_exit,
        owner_authorized=owner_authorized,
        execution_authorized=execution_authorized,
        episode_id=episode_id,
        controller_version=controller_version,
        arm_b_manifest_path=arm_b_manifest_path,
        expected_arm_b_manifest_sha256=expected_arm_b_manifest_sha256,
        diagnostic_mode=diagnostic_mode,
        max_control_steps=max_control_steps,
    )


def _resolve_immutable_physics_image(pinned_image_id: Optional[str]) -> Tuple[Optional[Any], Optional[str]]:
    """Resolve an existing immutable Modal image via modal.Image.from_id; never fall back to from_dockerfile."""
    image_id = (pinned_image_id or "").strip()
    if not image_id:
        return (
            None,
            "BLOCKED_BY_IMAGE_REFERENCE: physics_pass requires an existing pinned Modal image ID "
            "(pass --pinned-image-id or set HOROS_PINNED_MODAL_IMAGE_ID). Refusing to fall back to "
            "modal.Image.from_dockerfile().",
        )
    if modal is None:
        return None, "BLOCKED_BY_IMAGE_REFERENCE: Modal Python SDK is not installed."
    try:
        base_image = modal.Image.from_id(image_id)
    except Exception as exc:
        return (
            None,
            f"BLOCKED_BY_IMAGE_REFERENCE: Failed to resolve pinned Modal image {image_id!r}: {exc}",
        )
    return base_image, None


def execute_modal_function_call(
    *,
    live_app: Any,
    live_worker: Any,
    spawn_kwargs: Dict[str, Any],
    max_duration_seconds: int,
    clock_fn: Any = time.monotonic,
) -> Dict[str, Any]:
    """Run live_worker.spawn inside live_app.run() and cancel via FunctionCall on deadline expiry."""
    deadline = clock_fn() + float(max_duration_seconds)
    job_id = str(spawn_kwargs.get("job_id", ""))
    job_kind = str(spawn_kwargs.get("job_kind", ""))
    with live_app.run():
        if not hasattr(live_worker, "spawn"):
            if job_kind == "physics_pass":
                raise RuntimeError(
                    "physics_pass requires Modal Function.spawn() for native FunctionCall cancellation."
                )
            return live_worker.remote(**spawn_kwargs)
        fc = live_worker.spawn(**spawn_kwargs)
        fc_id = getattr(fc, "object_id", None)
        remaining = max(0.0, deadline - clock_fn())
        try:
            result = fc.get(timeout=remaining)
            if isinstance(result, dict):
                result.setdefault("function_call_id", fc_id)
                result.setdefault("timed_out", False)
            return result
        except TimeoutError:
            elapsed = round(max(0.0, clock_fn() - (deadline - float(max_duration_seconds))), 3)
            cancellation_confirmed = False
            cancellation_error: Optional[str] = None
            try:
                fc.cancel(terminate_containers=True)
                cancellation_confirmed = True
            except Exception as exc:
                cancellation_error = str(exc)
            return {
                "job_id": job_id,
                "job_kind": job_kind,
                "function_call_id": fc_id,
                "returncode": 124,
                "timed_out": True,
                "elapsed_seconds": elapsed,
                "cancellation_requested": True,
                "terminate_containers_requested": True,
                "cancellation_confirmed": cancellation_confirmed,
                "cancellation_error": cancellation_error,
                "reason": f"Total lifecycle deadline exceeded after {max_duration_seconds}s.",
            }
        except Exception as exc:
            if "Timeout" in type(exc).__name__:
                elapsed = round(max(0.0, clock_fn() - (deadline - float(max_duration_seconds))), 3)
                cancellation_confirmed = False
                cancellation_error = None
                try:
                    fc.cancel(terminate_containers=True)
                    cancellation_confirmed = True
                except Exception as cancel_exc:
                    cancellation_error = str(cancel_exc)
                return {
                    "job_id": job_id,
                    "job_kind": job_kind,
                    "function_call_id": fc_id,
                    "returncode": 124,
                    "timed_out": True,
                    "elapsed_seconds": elapsed,
                    "cancellation_requested": True,
                    "terminate_containers_requested": True,
                    "cancellation_confirmed": cancellation_confirmed,
                    "cancellation_error": cancellation_error,
                    "reason": f"Total lifecycle deadline exceeded after {max_duration_seconds}s ({type(exc).__name__}).",
                }
            raise


def _create_modal_app_and_worker(
    *,
    eula_build_args: Optional[Dict[str, str]] = None,
    timeout_seconds: int = MODAL_TIMEOUT_SECONDS,
    job_kind: str = "smoke_test",
    pinned_image_id: Optional[str] = None,
) -> Tuple[Any, Any]:  # pragma: no cover - requires Modal runtime
    if modal is None:
        raise RuntimeError("Modal Python SDK is not installed.")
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
    if job_kind == "physics_pass" or (
        job_kind in ("phase043_smoke_collection", "phase043_pilot_collection") and pinned_image_id
    ):
        base_image, img_err = _resolve_immutable_physics_image(pinned_image_id)
        if img_err is not None or base_image is None:
            raise RuntimeError(img_err or "BLOCKED_BY_IMAGE_REFERENCE")
    else:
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
    fn_kwargs: Dict[str, Any] = {
        "image": sim_image,
        "gpu": MODAL_GPU_TYPE,
        "memory": MODAL_MEMORY_MIB,
        "timeout": timeout_seconds,
        "serialized": False,
        "volumes": {
            MODAL_SIM_OUTPUTS_MOUNT: sim_outputs_volume,
            MODAL_KIT_CACHE_MOUNT: kit_cache_volume,
        },
        "secrets": [ngc_secret] if ngc_secret is not None else [],
    }
    isolation_kwargs: Dict[str, Any] = {
        "min_containers": 0,
        "max_containers": 1,
        "buffer_containers": 0,
        "retries": 0,
        "single_use_containers": True,
        "startup_timeout": min(300, timeout_seconds),
    }
    fn_params = inspect.signature(local_app.function).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fn_params.values())
    # Modal >= 1.7.0 deprecates max_inputs in favor of single_use_containers=True.
    if not (accepts_var_kw or "single_use_containers" in fn_params):
        isolation_kwargs["max_inputs"] = 1
    for k, v in isolation_kwargs.items():
        if accepts_var_kw or k in fn_params:
            fn_kwargs[k] = v
    registered_worker = local_app.function(**fn_kwargs)(run_probe1_smoke_test_remote_fn)

    return local_app, registered_worker


def classify_phase23x_one_action_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
) -> Tuple[str, list[str]]:
    """Fail-closed parent classification for Phase 2.3X one-action repaired-scene reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return "BLOCKED", ["Inline one-action smoke report is missing, empty, or not a JSON object."]
    if report.get("kind") != "ONE_ACTION_REPAIRED_SMOKE_TEST":
        errors.append(f"Unexpected report kind: {report.get('kind')!r}.")
    for key in (
        "PRE_ACTION_SCENE_INTEGRITY_VERIFIED",
        "CONTROLLER_ACTION_COMPUTED",
        "CONTROLLER_ACTION_VALIDATED",
        "PHYSICS_SUBSTEPS_COMPLETED",
        "SAFETY_LIMITS_VERIFIED",
        "POST_ACTION_SCENE_INTEGRITY_VERIFIED",
        "ONE_ACTION_REPAIRED_VERIFIED",
    ):
        if report.get(key) is not True:
            errors.append(f"{key} is not True.")
    if report.get("controller_invocation_count") != 1:
        errors.append(f"controller_invocation_count must be 1, got {report.get('controller_invocation_count')!r}.")
    if report.get("physics_substeps_executed") != 5:
        errors.append(f"physics_substeps_executed must be 5, got {report.get('physics_substeps_executed')!r}.")
    if report.get("controller_rejected") is not False:
        errors.append("controller_rejected must be strictly False.")
    if report.get("live_episode_collected") is not False:
        errors.append("live_episode_collected must be strictly False.")
    if report.get("training_occurred") is not False:
        errors.append("training_occurred must be strictly False.")
    if report.get("persistent_volume_written") is not False:
        errors.append("persistent_volume_written must be strictly False.")
    status = report.get("status")
    allowed = (
        ("ONE_ACTION_QUALIFIED", "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT")
        if allow_forced_exit
        else ("ONE_ACTION_QUALIFIED",)
    )
    if status not in allowed:
        errors.append(f"Disallowed or incomplete one-action status: {status!r}.")
    shutdown_mode = report.get("shutdown_mode")
    shutdown_info = report.get("shutdown_info") if isinstance(report.get("shutdown_info"), dict) else {}
    if status == "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT":
        if shutdown_mode != "FORCED_EXIT":
            errors.append(f"Forced-exit status requires shutdown_mode='FORCED_EXIT', got {shutdown_mode!r}.")
        if shutdown_info.get("shutdown_ok") is True:
            errors.append("Forced-exit report must not claim shutdown_info.shutdown_ok=True.")
    elif status == "ONE_ACTION_QUALIFIED":
        if shutdown_mode != "GRACEFUL":
            errors.append(f"Graceful status requires shutdown_mode='GRACEFUL', got {shutdown_mode!r}.")
        if shutdown_info.get("shutdown_ok") is not True:
            errors.append("Graceful status requires shutdown_info.shutdown_ok=True.")
    return (str(status), []) if not errors else ("BLOCKED", errors)


def classify_phase23w_scene_integrity_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
) -> Tuple[str, list[str]]:
    """Fail-closed parent classification for Phase 2.3W scene-integrity smoke reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return "BLOCKED", ["Inline scene-integrity smoke report is missing, empty, or not a JSON object."]
    if report.get("kind") != "SCENE_INTEGRITY_SMOKE_TEST":
        errors.append(f"Unexpected report kind: {report.get('kind')!r}.")
    for key in (
        "FRANKA_SCENE_READY",
        "PEG_HAND_ATTACHMENT_VERIFIED",
        "HOLE_GEOMETRY_CONSISTENT",
        "PEG_TIP_GEOMETRY_VERIFIED",
        "INITIAL_STATE_CONTRACT_VERIFIED",
        "SCENE_INTEGRITY_VERIFIED",
    ):
        if report.get(key) is not True:
            errors.append(f"{key} is not True.")
    if report.get("controller_invocation_count") != 0:
        errors.append(f"controller_invocation_count must be 0, got {report.get('controller_invocation_count')!r}.")
    if report.get("physics_substeps_executed") != 5:
        errors.append(f"physics_substeps_executed must be 5, got {report.get('physics_substeps_executed')!r}.")
    if report.get("live_episode_collected") is not False:
        errors.append("live_episode_collected must be strictly False.")
    if report.get("training_occurred") is not False:
        errors.append("training_occurred must be strictly False.")
    if report.get("persistent_volume_written") is not False:
        errors.append("persistent_volume_written must be strictly False.")
    status = report.get("status")
    allowed = (
        ("SCENE_INTEGRITY_QUALIFIED", "SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT")
        if allow_forced_exit
        else ("SCENE_INTEGRITY_QUALIFIED",)
    )
    if status not in allowed:
        errors.append(f"Disallowed or incomplete scene-integrity status: {status!r}.")
    shutdown_mode = report.get("shutdown_mode")
    shutdown_info = report.get("shutdown_info") if isinstance(report.get("shutdown_info"), dict) else {}
    if status == "SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT":
        if shutdown_mode != "FORCED_EXIT":
            errors.append(f"Forced-exit status requires shutdown_mode='FORCED_EXIT', got {shutdown_mode!r}.")
        if shutdown_info.get("shutdown_ok") is True:
            errors.append("Forced-exit report must not claim shutdown_info.shutdown_ok=True.")
    elif status == "SCENE_INTEGRITY_QUALIFIED":
        if shutdown_mode != "GRACEFUL":
            errors.append(f"Graceful status requires shutdown_mode='GRACEFUL', got {shutdown_mode!r}.")
        if shutdown_info.get("shutdown_ok") is not True:
            errors.append("Graceful status requires shutdown_info.shutdown_ok=True.")
    return (str(status), []) if not errors else ("BLOCKED", errors)


def classify_phase23s_initial_state_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
) -> Tuple[str, list[str]]:
    """Fail-closed parent classification for Phase 2.3S initial-state smoke reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return "BLOCKED", ["Inline initial-state smoke report is missing, empty, or not a JSON object."]
    if report.get("kind") != "INITIAL_STATE_SMOKE_TEST":
        errors.append(f"Unexpected report kind: {report.get('kind')!r}.")
    if report.get("initial_state_applied") is not True:
        errors.append("initial_state_applied is not True.")
    if report.get("initial_state_readback_verified") is not True:
        errors.append("initial_state_readback_verified is not True.")
    if report.get("controller_invocation_count") != 0:
        errors.append(f"controller_invocation_count must be 0, got {report.get('controller_invocation_count')!r}.")
    if report.get("physics_substeps_executed") != 0:
        errors.append(f"physics_substeps_executed must be 0, got {report.get('physics_substeps_executed')!r}.")
    if report.get("live_episode_collected") is not False:
        errors.append("live_episode_collected must be strictly False.")
    if report.get("training_occurred") is not False:
        errors.append("training_occurred must be strictly False.")
    if report.get("persistent_volume_written") is not False:
        errors.append("persistent_volume_written must be strictly False.")
    if report.get("position_limits_verified") is not True:
        errors.append("position_limits_verified is not True.")
    if report.get("velocity_limits_verified") is not True:
        errors.append("velocity_limits_verified is not True.")
    status = report.get("status")
    allowed = ("INITIAL_STATE_QUALIFIED", "INITIAL_STATE_QUALIFIED_WITH_FORCED_EXIT") if allow_forced_exit else ("INITIAL_STATE_QUALIFIED",)
    if status not in allowed:
        errors.append(f"Disallowed or incomplete initial-state status: {status!r}.")
    return (str(status), []) if not errors else ("BLOCKED", errors)


def classify_phase23p_single_episode_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
    require_persisted: bool = False,
    expected_episode_id: str = "p16_nominal_approach_00",
    expected_controller_version: Optional[str] = None,
    diagnostic_mode: bool = False,
    expected_max_control_steps: Optional[int] = None,
) -> Tuple[str, list[str]]:
    """Fail-closed parent classification for Phase 2.3P single-episode reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return "BLOCKED", ["Phase 2.3P report is missing, empty, or not a JSON object."]
    if report.get("episode_id") != expected_episode_id:
        errors.append(
            f"Unexpected episode_id: {report.get('episode_id')!r} (expected {expected_episode_id!r})."
        )
    if expected_controller_version is not None and report.get("controller_version") != expected_controller_version:
        errors.append(
            f"Unexpected controller_version: {report.get('controller_version')!r} "
            f"(expected {expected_controller_version!r})."
        )
    if report.get("training_occurred") is not False:
        errors.append("training_occurred must be strictly False.")
    if diagnostic_mode:
        if report.get("persisted") is not False:
            errors.append("diagnostic_mode report must have persisted=False.")
        if report.get("diagnostic_mode") is not True:
            errors.append("diagnostic_mode must be True in report.")
        cap = expected_max_control_steps if expected_max_control_steps is not None else 200
        steps = report.get("completed_control_steps")
        if not isinstance(steps, int) or steps < 0 or steps > cap:
            errors.append(f"Expected 0 <= completed_control_steps <= {cap}, got {steps!r}.")
        status = report.get("status")
        allowed = (
            ("DIAGNOSTIC_COMPLETED_GRACEFUL", "DIAGNOSTIC_COMPLETED_WITH_FORCED_EXIT")
            if allow_forced_exit
            else ("DIAGNOSTIC_COMPLETED_GRACEFUL",)
        )
        if status not in allowed:
            errors.append(f"Disallowed or aborted diagnostic status: {status!r}.")
        return (str(status), []) if not errors else ("BLOCKED", errors)
    if report.get("completed_control_steps") != 400:
        errors.append(f"Expected 400 completed_control_steps, got {report.get('completed_control_steps')!r}.")
    if report.get("physics_substeps_executed") != 2000:
        errors.append(f"Expected 2000 physics_substeps_executed, got {report.get('physics_substeps_executed')!r}.")
    if report.get("observation_frame_count") != 80:
        errors.append(f"Expected 80 observation_frame_count, got {report.get('observation_frame_count')!r}.")
    val = report.get("validation")
    if not isinstance(val, dict) or val.get("qualified") is not True:
        errors.append("validation.qualified is not True.")
    if require_persisted:
        p_info = report.get("persistence_info")
        if report.get("persisted") is not True or not isinstance(p_info, dict) or p_info.get("episode_independently_readable") is not True:
            errors.append("Artifact persistence or independent readback verification failed.")
    status = report.get("status")
    allowed = ("EPISODE_COLLECTED_GRACEFUL", "EPISODE_COLLECTED_WITH_FORCED_EXIT") if allow_forced_exit else ("EPISODE_COLLECTED_GRACEFUL",)
    if status not in allowed:
        errors.append(f"Disallowed or incomplete status: {status!r}.")
    return (str(status), []) if not errors else ("BLOCKED", errors)


def _is_qualification_report_candidate(obj: Any) -> bool:
    """Strict schema check distinguishing Phase 2.3/2.3O/2.3S/2.3W/2.3P summary reports from log JSON or raw datasets."""
    if not isinstance(obj, dict):
        return False
    if "status" not in obj:
        return False
    if obj.get("kind") == "SCENE_INTEGRITY_SMOKE_TEST":
        return "SCENE_INTEGRITY_VERIFIED" in obj and "physics_substeps_executed" in obj
    if obj.get("kind") == "ONE_ACTION_REPAIRED_SMOKE_TEST":
        return "ONE_ACTION_REPAIRED_VERIFIED" in obj and "controller_invocation_count" in obj
    if "verdicts" in obj and isinstance(obj.get("verdicts"), dict):
        return ("kind" in obj) or ("physics_substeps_executed" in obj)
    # Phase 2.3P collector stdout summary JSON (distinct from raw dataset payload which has telemetry_frames).
    return (
        "episode_id" in obj
        and "validation" in obj
        and "persistence_info" in obj
        and "telemetry_frames" not in obj
    )


def extract_inline_qualification_report(stdout_text: str) -> Optional[Dict[str, Any]]:
    """Extract the unique structured Phase 2.3 JSON report from stdout (fails closed if missing or ambiguous)."""
    if not isinstance(stdout_text, str) or not stdout_text.strip():
        return None
    stripped = stdout_text.strip()
    try:
        parsed = json.loads(stripped)
        return parsed if _is_qualification_report_candidate(parsed) else None
    except Exception:
        pass

    decoder = json.JSONDecoder()
    candidates: list[Dict[str, Any]] = []
    pos = 0
    while True:
        idx = stripped.find("{", pos)
        if idx < 0:
            break
        try:
            candidate, end_offset = decoder.raw_decode(stripped[idx:])
            if _is_qualification_report_candidate(candidate):
                candidates.append(candidate)
                pos = idx + end_offset
                continue
        except Exception:
            pass
        pos = idx + 1
    if len(candidates) != 1:
        return None
    return candidates[0]


def validate_phase23_inline_report(
    report: Any,
    *,
    expected_substeps: int = 25,
) -> Tuple[bool, list[str]]:
    """Fail-closed validator for Phase 2.3 neutral physics qualification inline reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return False, ["Inline qualification report is missing, empty, or not a JSON object."]
    if report.get("status") != "QUALIFIED":
        errors.append(f"Report status must be 'QUALIFIED', got {report.get('status')!r}.")
    substeps = report.get("physics_substeps_executed")
    if isinstance(substeps, bool) or substeps != expected_substeps:
        errors.append(f"Expected {expected_substeps} physics_substeps_executed, got {substeps!r}.")
    if report.get("task_controller_invoked") is not False:
        errors.append(f"task_controller_invoked must be strictly False, got {report.get('task_controller_invoked')!r}.")
    verdicts = report.get("verdicts")
    if not isinstance(verdicts, dict):
        errors.append("verdicts dict is missing.")
    else:
        if verdicts.get("ISAAC_SIM_RUNTIME_READY") is not True:
            errors.append("verdicts.ISAAC_SIM_RUNTIME_READY is not True.")
        if verdicts.get("CLEAN_SHUTDOWN_VERIFIED") is not True:
            errors.append("verdicts.CLEAN_SHUTDOWN_VERIFIED is not True.")
    shutdown_info = report.get("shutdown_info")
    if not isinstance(shutdown_info, dict) or shutdown_info.get("shutdown_ok") is not True:
        errors.append("shutdown_info.shutdown_ok is not True.")
    return len(errors) == 0, errors


def validate_phase23_forced_exit_report(
    report: Any,
    *,
    expected_substeps: int = 25,
) -> Tuple[bool, list[str]]:
    """Strict validator for PHYSICS_QUALIFIED_WITH_FORCED_EXIT reports (never marks clean shutdown)."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return False, ["Forced-exit report is missing, empty, or not a JSON object."]
    if report.get("status") != "PHYSICS_QUALIFIED_WITH_FORCED_EXIT":
        errors.append(
            f"Report status must be 'PHYSICS_QUALIFIED_WITH_FORCED_EXIT', got {report.get('status')!r}."
        )
    substeps = report.get("physics_substeps_executed")
    if isinstance(substeps, bool) or substeps != expected_substeps:
        errors.append(f"Expected {expected_substeps} physics_substeps_executed, got {substeps!r}.")
    if report.get("task_controller_invoked") is not False:
        errors.append(f"task_controller_invoked must be strictly False, got {report.get('task_controller_invoked')!r}.")
    if report.get("forced_exit_requested") is not True:
        errors.append("forced_exit_requested must be strictly True.")
    verdicts = report.get("verdicts")
    if not isinstance(verdicts, dict):
        errors.append("verdicts dict is missing.")
    else:
        for req_true in (
            "ISAAC_SIM_RUNTIME_READY",
            "FRANKA_SCENE_READY",
            "FRANKA_BACKEND_READY",
            "PHYSICS_SMOKE_TEST_READY",
            "TELEMETRY_LIVE_VERIFIED",
            "BOUNDED_SHUTDOWN_FORCED_EXIT",
        ):
            if verdicts.get(req_true) is not True:
                errors.append(f"verdicts.{req_true} is not True.")
        if verdicts.get("CLEAN_SHUTDOWN_VERIFIED") is not False:
            errors.append("verdicts.CLEAN_SHUTDOWN_VERIFIED must be strictly False for forced exit.")
    shutdown_info = report.get("shutdown_info")
    if not isinstance(shutdown_info, dict):
        errors.append("shutdown_info dict is missing.")
    else:
        if shutdown_info.get("shutdown_ok") is not False:
            errors.append("shutdown_info.shutdown_ok must be strictly False for forced exit.")
        if shutdown_info.get("shutdown_timed_out") is not True:
            errors.append("shutdown_info.shutdown_timed_out must be strictly True for forced exit.")
    return len(errors) == 0, errors


def classify_phase23_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
    expected_substeps: int = 25,
) -> Tuple[str, list[str]]:
    """Explicit parent classification for Phase 2.3 live qualification reports."""
    ok_clean, clean_errs = validate_phase23_inline_report(report, expected_substeps=expected_substeps)
    if ok_clean:
        return "QUALIFIED", []
    if allow_forced_exit:
        ok_forced, forced_errs = validate_phase23_forced_exit_report(report, expected_substeps=expected_substeps)
        if ok_forced:
            return "PHYSICS_QUALIFIED_WITH_FORCED_EXIT", []
        return "BLOCKED", forced_errs
    return "BLOCKED", clean_errs


def classify_phase23o_controller_smoke_result(
    report: Any,
    *,
    allow_forced_exit: bool = False,
    expected_substeps: int = 5,
) -> Tuple[str, list[str]]:
    """Fail-closed parent classification for Phase 2.3O single-action controller smoke reports."""
    errors: list[str] = []
    if not isinstance(report, dict) or not report:
        return "BLOCKED", ["Inline controller smoke report is missing, empty, or not a JSON object."]
    if report.get("kind") != "SINGLE_ACTION_CONTROLLER_SMOKE_TEST":
        errors.append(f"Unexpected report kind: {report.get('kind')!r}.")
    if report.get("controller_invocation_count") != 1:
        errors.append(
            f"Expected controller_invocation_count == 1, got {report.get('controller_invocation_count')!r}."
        )
    substeps = report.get("physics_substeps_executed")
    if isinstance(substeps, bool) or substeps != expected_substeps:
        errors.append(f"Expected {expected_substeps} physics_substeps_executed, got {substeps!r}.")
    if report.get("live_episode_collected") is not False:
        errors.append("live_episode_collected must be strictly False.")
    if report.get("training_occurred") is not False:
        errors.append("training_occurred must be strictly False.")
    if report.get("persistent_volume_written") is not False:
        errors.append("persistent_volume_written must be strictly False.")
    verdicts = report.get("verdicts")
    if not isinstance(verdicts, dict):
        errors.append("verdicts dict is missing.")
    else:
        for key in (
            "ISAAC_SIM_RUNTIME_READY",
            "FRANKA_SCENE_READY",
            "FRANKA_BACKEND_READY",
            "CONTROLLER_INITIALIZED",
            "CONTROLLER_ACTION_COMPUTED",
            "CONTROLLER_ACTION_VALIDATED",
            "CONTROLLER_ACTION_APPLIED",
            "PHYSICS_SUBSTEPS_COMPLETED",
            "POST_ACTION_TELEMETRY_VERIFIED",
        ):
            if verdicts.get(key) is not True:
                errors.append(f"verdicts.{key} is not True.")
    status = report.get("status")
    shutdown_info = report.get("shutdown_info") if isinstance(report.get("shutdown_info"), dict) else {}
    if status == "QUALIFIED":
        if not isinstance(verdicts, dict) or verdicts.get("CLEAN_SHUTDOWN_VERIFIED") is not True:
            errors.append("verdicts.CLEAN_SHUTDOWN_VERIFIED is not True.")
        if shutdown_info.get("shutdown_ok") is not True:
            errors.append("shutdown_info.shutdown_ok is not True.")
        return ("QUALIFIED", []) if not errors else ("BLOCKED", errors)
    if allow_forced_exit and status == "CONTROLLER_SMOKE_QUALIFIED_WITH_FORCED_EXIT":
        if report.get("forced_exit_requested") is not True:
            errors.append("forced_exit_requested must be strictly True.")
        if not isinstance(verdicts, dict) or verdicts.get("BOUNDED_SHUTDOWN_FORCED_EXIT") is not True:
            errors.append("verdicts.BOUNDED_SHUTDOWN_FORCED_EXIT is not True.")
        if not isinstance(verdicts, dict) or verdicts.get("CLEAN_SHUTDOWN_VERIFIED") is not False:
            errors.append("verdicts.CLEAN_SHUTDOWN_VERIFIED must be strictly False for forced exit.")
        if shutdown_info.get("shutdown_ok") is not False or shutdown_info.get("shutdown_timed_out") is not True:
            errors.append("shutdown_info must indicate shutdown_ok=False and shutdown_timed_out=True for forced exit.")
        return ("CONTROLLER_SMOKE_QUALIFIED_WITH_FORCED_EXIT", []) if not errors else ("BLOCKED", errors)
    errors.append(f"Unexpected or disallowed controller smoke status: {status!r}.")
    return "BLOCKED", errors


def build_modal_worker_command(
    *,
    job_id: str,
    job_kind: str,
    isaaclab_repo: str,
    output_dir: str,
    approver_identity: str,
    eula_accepted_at: str,
    eula_version: str,
    eula_source: str,
    episode_steps: Optional[int] = None,
    allow_forced_exit: bool = False,
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    episode_id: str = "p16_nominal_approach_00",
    controller_version: str = "probe1_controller_v1",
    arm_b_manifest_path: str = "",
    expected_arm_b_manifest_sha256: str = "",
    diagnostic_mode: bool = False,
    max_control_steps: Optional[int] = None,
) -> Tuple[list[str], str, Dict[str, str]]:
    """Build the remote subprocess command, report filename, and env overrides for a Modal job_kind."""
    env_overrides: Dict[str, str] = {}
    if job_kind == "physics_pass":
        cmd = [
            sys.executable,
            "Research-003/scripts/run_phase03g_qualification.py",
            "--supervised",
            "--physics-only",
            "--provider",
            "modal",
            "--job-id",
            job_id,
            "--isaaclab-repo",
            isaaclab_repo,
            "--output-dir",
            output_dir,
            "--execute",
            "--accept-nvidia-eula",
            "--approve-existing-image-use",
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
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0"})
        return cmd, "phase03g_qualification_report.json", env_overrides
    if job_kind == "phase03g_qualification":
        cmd = [
            sys.executable,
            "Research-003/scripts/run_phase03g_qualification.py",
            "--supervised",
            "--provider",
            "modal",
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
        return cmd, "phase03g_qualification_report.json", env_overrides
    if job_kind in ("phase043_smoke_collection", "phase043_pilot_collection"):
        collection_mode = "smoke" if job_kind == "phase043_smoke_collection" else "pilot"
        cmd = [
            sys.executable,
            "-u",
            "Research-003/scripts/run_phase043_collection.py",
            "--job-id",
            job_id,
            "--mode",
            collection_mode,
            "--output-dir",
            output_dir,
            "--physics-only",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-existing-image-use",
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
        if episode_steps is not None:
            cmd.extend(["--episode-steps", str(int(episode_steps))])
        env_overrides.update(
            {"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"}
        )
        return cmd, "collection_manifest.json", env_overrides
    if job_kind == "phase03f_qualification":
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
        return cmd, "phase03f_qualification_report.json", env_overrides
    if job_kind == "phase23_live_qualification":
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23_live_qualification.py",
            "--owner-approved",
            "--eula-accepted",
            "--smoke-steps",
            "5",
        ]
        if output_dir:
            cmd.extend(["--output-dir", output_dir])
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        return cmd, "phase23_live_qualification_inline.json", env_overrides
    if job_kind == "phase23_controller_smoke_test":
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23o_controller_smoke_test.py",
            "--owner-approved",
            "--eula-accepted",
        ]
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        return cmd, "phase23_controller_smoke_test_inline.json", env_overrides
    if job_kind == "phase23_initial_state_smoke_test":
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23s_initial_state_smoke_test.py",
            "--owner-approved",
            "--eula-accepted",
        ]
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        return cmd, "phase23_initial_state_smoke_test_inline.json", env_overrides
    if job_kind == "phase23w_scene_integrity_smoke_test":
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23w_scene_integrity_smoke_test.py",
            "--owner-approved",
            "--eula-accepted",
        ]
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        return cmd, "phase23w_scene_integrity_smoke_test_inline.json", env_overrides
    if job_kind == "phase23x_one_action_repaired_smoke_test":
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23x_one_action_smoke_test.py",
            "--owner-approved",
            "--eula-accepted",
        ]
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        return cmd, "phase23x_one_action_repaired_smoke_test_inline.json", env_overrides
    if job_kind == "phase23p_single_episode":
        clean_ep_id = str(episode_id).strip()
        if not clean_ep_id:
            raise ValueError("episode_id must be non-empty for phase23p_single_episode.")
        clean_ctrl_ver = str(controller_version).strip()
        allowed_ctrl_vers = ("probe1_controller_v1", "probe1_controller_v2", "probe1_controller_v2_1")
        if clean_ctrl_ver not in allowed_ctrl_vers:
            raise ValueError(
                f"Unsupported controller_version {clean_ctrl_ver!r}; allowed: {allowed_ctrl_vers!r}."
            )
        if diagnostic_mode and output_dir:
            raise ValueError("diagnostic_mode forbids remote output_dir / artifact persistence.")
        cmd = [
            sys.executable,
            "Research-003/src/probe1_world_model/phase23p_single_episode_collector.py",
            "--episode-id",
            clean_ep_id,
            "--controller-version",
            clean_ctrl_ver,
            "--enforce-velocity-limit-abort",
            "--require-scene-integrity-validation",
        ]
        if owner_authorized:
            cmd.append("--owner-authorized")
        cmd.extend(["--execution-authorized", str(int(execution_authorized))])
        if diagnostic_mode:
            eff_steps = int(max_control_steps) if max_control_steps is not None else 200
            if not (1 <= eff_steps <= 400):
                raise ValueError(f"max_control_steps must be in [1, 400] for diagnostic_mode, got {eff_steps}.")
            import tempfile
            import uuid

            diag_tmp_path = str(
                Path(tempfile.gettempdir()) / f"horos_diag_{clean_ep_id}_{uuid.uuid4().hex[:8]}.json"
            )
            cmd.extend(
                [
                    "--diagnostic-mode",
                    "--max-control-steps",
                    str(eff_steps),
                    "--diagnostic-payload-out",
                    diag_tmp_path,
                ]
            )
        elif output_dir:
            cmd.extend(
                [
                    "--approve-remote-artifact-write",
                    "--output-path",
                    f"{output_dir.rstrip('/')}/{clean_ep_id}.json",
                ]
            )
        if allow_forced_exit:
            cmd.append("--allow-forced-exit")
        if str(arm_b_manifest_path).strip():
            cmd.extend(["--arm-b-manifest-path", str(arm_b_manifest_path).strip()])
        if str(expected_arm_b_manifest_sha256).strip():
            cmd.extend(["--expected-arm-b-manifest-sha256", str(expected_arm_b_manifest_sha256).strip()])
        env_overrides.update({"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"})
        report_name = f"{clean_ep_id}_diagnostic_{clean_ctrl_ver}.json" if diagnostic_mode else f"{clean_ep_id}.json"
        return cmd, report_name, env_overrides
    if job_kind == "smoke_test":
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
        return cmd, "phase03b_smoke_test_report.json", env_overrides
    raise ValueError(f"Unsupported job_kind for worker dispatch: {job_kind!r}")


def _terminate_process_tree(proc: Any, *, grace_seconds: float = 5.0) -> None:
    """Terminate a timed-out subprocess cleanly, escalating to kill() so no orphans remain."""
    import signal

    if proc.poll() is not None:
        return
    try:
        if os.name != "nt" and hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=grace_seconds)
    except Exception:
        try:
            if os.name != "nt" and hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass


def _extract_last_stage_marker(stderr_text: str) -> Optional[str]:
    """Extract the last [HOROS_STAGE] stage name from stderr diagnostics."""
    last: Optional[str] = None
    for line in (stderr_text or "").splitlines():
        if "[HOROS_STAGE]" in line:
            idx = line.find("{")
            if idx >= 0:
                try:
                    rec = json.loads(line[idx:])
                    if isinstance(rec, dict) and rec.get("stage"):
                        last = str(rec["stage"])
                except Exception:
                    continue
    return last


def _run_phase23_subprocess_streaming(
    *,
    cmd: list[str],
    run_cwd: Optional[str],
    sub_env: Dict[str, str],
    subprocess_timeout: float,
) -> Dict[str, Any]:
    """Run Phase 2.3 qualification using temp file-backed stdout/stderr so timeout preserves partial logs."""
    import subprocess
    import tempfile

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_fh, tempfile.TemporaryFile(
        mode="w+", encoding="utf-8"
    ) as err_fh:
        popen_kwargs: Dict[str, Any] = {}
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            env=sub_env,
            stdout=out_fh,
            stderr=err_fh,
            text=True,
            **popen_kwargs,
        )
        timed_out = False
        try:
            returncode = proc.wait(timeout=subprocess_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            _terminate_process_tree(proc, grace_seconds=5.0)
            err_fh.write(f"\n[HOROS][SUPERVISOR] Subprocess timed out after {subprocess_timeout}s.\n")
        out_fh.flush()
        err_fh.flush()
        out_fh.seek(0)
        err_fh.seek(0)
        stdout_text = out_fh.read()
        stderr_text = err_fh.read()

    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout": stdout_text[-20000:],
        "stderr": stderr_text[-20000:],
        "last_stage": _extract_last_stage_marker(stderr_text),
    }


def _run_collection_subprocess_with_streaming_logs(
    *,
    cmd: list[str],
    run_cwd: Optional[str],
    sub_env: Dict[str, str],
    output_dir: Path,
    job_id: str,
    subprocess_timeout: float,
) -> Dict[str, Any]:
    """Run collection subprocess with unbuffered file-backed stdout/stderr and timeout diagnostics."""
    import subprocess
    from datetime import datetime, timezone

    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = output_dir / "collection_child.stdout.log"
    stderr_log = output_dir / "collection_child.stderr.log"
    progress_path = output_dir / "collection_progress.json"
    supervisor_report_path = output_dir / "collection_supervisor_report.json"

    t0 = time.monotonic()
    timed_out = False
    popen_kwargs: Dict[str, Any] = {}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    with stdout_log.open("w", encoding="utf-8") as out_fh, stderr_log.open("w", encoding="utf-8") as err_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            env=sub_env,
            stdout=out_fh,
            stderr=err_fh,
            text=True,
            **popen_kwargs,
        )
        try:
            returncode = proc.wait(timeout=subprocess_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            _terminate_process_tree(proc, grace_seconds=5.0)
            err_fh.write(f"\n[HOROS][SUPERVISOR] Subprocess timed out after {subprocess_timeout}s.\n")
        out_fh.flush()
        err_fh.flush()

    elapsed = round(time.monotonic() - t0, 3)
    progress_data: Dict[str, Any] = {}
    if progress_path.exists():
        try:
            progress_data = json.loads(progress_path.read_text(encoding="utf-8"))
        except Exception:
            progress_data = {}

    if timed_out:
        timeout_stage = progress_data.get("current_stage") or "unknown"
        prev_details = progress_data.get("details") if isinstance(progress_data.get("details"), dict) else {}
        progress_data = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "job_id": job_id,
            "current_stage": "timeout_interrupted",
            "timeout_stage": timeout_stage,
            "elapsed_seconds": elapsed,
            "episode_id": progress_data.get("episode_id"),
            "completed_stages": progress_data.get("completed_stages", []),
            "last_error": progress_data.get("last_error") or prev_details.get("error"),
            "exception_type": progress_data.get("exception_type") or prev_details.get("exception_type"),
            "traceback": progress_data.get("traceback") or prev_details.get("traceback"),
            "failed_at_stage": progress_data.get("failed_at_stage") or prev_details.get("failed_at_stage"),
            "last_successful_stage": progress_data.get("last_successful_stage"),
            "last_operation_entered": progress_data.get("last_operation_entered") or prev_details.get("last_operation_entered"),
            "duration_ms": progress_data.get("duration_ms") or prev_details.get("duration_ms"),
        }
        progress_path.write_text(json.dumps(progress_data, indent=2), encoding="utf-8")

    manifest_path = output_dir / "collection_manifest.json"
    episodes_collected = 0
    dataset_valid = False
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            episodes_collected = int(m.get("num_episodes", 0))
            dataset_valid = bool((m.get("quality_report") or {}).get("passed")) and episodes_collected > 0
        except Exception:
            dataset_valid = False

    if timed_out or (progress_data.get("episode_id") and not dataset_valid):
        collection_status = "INTERRUPTED"
    elif returncode == 0 and dataset_valid:
        collection_status = "COMPLETE"
    else:
        collection_status = "FAILED"

    supervisor_report = {
        "job_id": job_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timed_out": timed_out,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "timeout_stage": progress_data.get("timeout_stage") or progress_data.get("current_stage"),
        "last_error": progress_data.get("last_error"),
        "exception_type": progress_data.get("exception_type"),
        "failed_at_stage": progress_data.get("failed_at_stage"),
        "last_successful_stage": progress_data.get("last_successful_stage"),
        "last_operation_entered": progress_data.get("last_operation_entered"),
        "episodes_collected": episodes_collected,
        "collection_status": collection_status,
        "dataset_valid": dataset_valid,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "progress_path": str(progress_path),
    }
    supervisor_report_path.write_text(json.dumps(supervisor_report, indent=2), encoding="utf-8")

    stdout_tail = stdout_log.read_text(encoding="utf-8", errors="replace")[-4000:] if stdout_log.exists() else ""
    stderr_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:] if stderr_log.exists() else ""
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout": stdout_tail,
        "stderr": stderr_tail,
        "supervisor_report": supervisor_report,
    }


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
    approve_existing_image_use: bool = False,
    collection_subprocess_timeout_seconds: Optional[int] = None,
    episode_steps: Optional[int] = None,
    allow_forced_exit: bool = False,
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    episode_id: str = "p16_nominal_approach_00",
    controller_version: str = "probe1_controller_v1",
    arm_b_manifest_path: str = "",
    expected_arm_b_manifest_sha256: str = "",
    diagnostic_mode: bool = False,
    max_control_steps: Optional[int] = None,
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
            approve_existing_image_use=approve_existing_image_use,
            approve_gpu_provisioning=approve_gpu_provisioning,
            approve_paid_job_execution=approve_paid_job_execution,
            approve_remote_artifact_write=approve_remote_artifact_write,
            approver_identity=approver_identity,
            eula_record=eula_record,
        )
        is_phase23_inline_job = job_kind in (
            "phase23_live_qualification",
            "phase23_controller_smoke_test",
            "phase23_initial_state_smoke_test",
            "phase23w_scene_integrity_smoke_test",
            "phase23x_one_action_repaired_smoke_test",
            "phase23p_single_episode",
        )
        if job_kind == "physics_pass" or (
            job_kind in ("phase043_smoke_collection", "phase043_pilot_collection")
            and approve_existing_image_use
            and not approve_remote_image_build
        ):
            gate.require_for_existing_image_execution()
        elif is_phase23_inline_job:
            gate.require_valid_eula_record()
            if approve_existing_image_use and not approve_remote_image_build:
                gate.require_for_action("existing_image_use")
            else:
                gate.require_for_action("image_build")
            gate.require_for_action("gpu_provision")
            if approve_paid_job_execution is not True:
                raise PermissionError(
                    "Action 'paid_execute' blocked; missing explicit human approvals: ['approve_paid_job_execution']"
                )
        else:
            gate.require_all_live_approvals()
        if job_kind in (
            "phase03g_qualification",
            "physics_pass",
            "phase043_smoke_collection",
            "phase043_pilot_collection",
            "phase23_live_qualification",
            "phase23_controller_smoke_test",
            "phase23_initial_state_smoke_test",
            "phase23w_scene_integrity_smoke_test",
            "phase23x_one_action_repaired_smoke_test",
            "phase23p_single_episode",
        ):
            apply_nvidia_eula_env_after_validation(gate)
        else:
            os.environ["ACCEPT_EULA"] = "Y"
            os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

        effective_output_dir = (
            output_dir
            if (not is_phase23_inline_job or approve_remote_artifact_write)
            else ""
        )
        cmd, report_filename, env_overrides = build_modal_worker_command(
            job_id=job_id,
            job_kind=job_kind,
            isaaclab_repo=isaaclab_repo,
            output_dir=effective_output_dir,
            approver_identity=approver_identity,
            eula_accepted_at=eula_accepted_at,
            eula_version=eula_version,
            eula_source=eula_source,
            episode_steps=episode_steps,
            allow_forced_exit=allow_forced_exit,
            owner_authorized=owner_authorized,
            execution_authorized=execution_authorized,
            episode_id=episode_id,
            controller_version=controller_version,
            arm_b_manifest_path=arm_b_manifest_path,
            expected_arm_b_manifest_sha256=expected_arm_b_manifest_sha256,
            diagnostic_mode=diagnostic_mode,
            max_control_steps=max_control_steps,
        )
        sub_env = os.environ.copy()
        sub_env.update(env_overrides)

        run_cwd = (
            str(REPO_ROOT)
            if (REPO_ROOT / "Research-003").exists()
            else ("/workspace/horos-probe-1" if Path("/workspace/horos-probe-1").exists() else None)
        )
        reserved_startup_teardown = min(180, max(60, max_duration_seconds // 5))
        default_sub_timeout = max(60, max_duration_seconds - reserved_startup_teardown)
        if collection_subprocess_timeout_seconds is not None:
            subprocess_timeout = int(collection_subprocess_timeout_seconds)
        elif job_kind in ("phase043_smoke_collection", "phase23_live_qualification", "phase23_controller_smoke_test", "phase23_initial_state_smoke_test", "phase23w_scene_integrity_smoke_test", "phase23x_one_action_repaired_smoke_test"):
            subprocess_timeout = min(180, default_sub_timeout)
        elif job_kind == "phase23p_single_episode":
            subprocess_timeout = min(300, default_sub_timeout)
        else:
            subprocess_timeout = default_sub_timeout
        timed_out = False
        last_stage: Optional[str] = None
        supervisor_report: Optional[Dict[str, Any]] = None
        if is_phase23_inline_job:
            stream_res = _run_phase23_subprocess_streaming(
                cmd=cmd,
                run_cwd=run_cwd,
                sub_env=sub_env,
                subprocess_timeout=subprocess_timeout,
            )
            returncode = stream_res["returncode"]
            timed_out = stream_res["timed_out"]
            stdout_text = stream_res["stdout"]
            stderr_text = stream_res["stderr"]
            last_stage = stream_res["last_stage"]
        elif job_kind in ("phase043_smoke_collection", "phase043_pilot_collection"):
            stream_res = _run_collection_subprocess_with_streaming_logs(
                cmd=cmd,
                run_cwd=run_cwd,
                sub_env=sub_env,
                output_dir=Path(output_dir),
                job_id=job_id,
                subprocess_timeout=subprocess_timeout,
            )
            returncode = stream_res["returncode"]
            timed_out = stream_res["timed_out"]
            stdout_text = stream_res["stdout"]
            stderr_text = stream_res["stderr"]
            supervisor_report = stream_res["supervisor_report"]
        else:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=run_cwd,
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=subprocess_timeout,
                    check=False,
                )
                returncode = proc.returncode
                stdout_text = proc.stdout
                stderr_text = proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                returncode = 124
                stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr_text = f"Subprocess timed out after {subprocess_timeout}s (total budget {max_duration_seconds}s): {exc}"

        if job_kind in ("phase03g_qualification", "physics_pass"):
            persistence = persist_and_verify_modal_artifacts(
                output_dir=Path(output_dir),
                report_filename=report_filename,
                manifest_filename="phase03g_qualification_report.manifest.json",
                commit_fn=lambda: (sim_outputs_volume.commit(), kit_cache_volume.commit()),
            )
            if persistence["verification_status"] != "PASS":
                returncode = 1
        elif job_kind in ("phase043_smoke_collection", "phase043_pilot_collection"):
            manifest_file = Path(output_dir) / report_filename
            if manifest_file.exists():
                persistence = persist_and_verify_modal_artifacts(
                    output_dir=Path(output_dir),
                    report_filename=report_filename,
                    manifest_filename="collection_manifest.manifest.json",
                    commit_fn=lambda: (sim_outputs_volume.commit(), kit_cache_volume.commit()),
                )
                if persistence["verification_status"] != "PASS":
                    returncode = 1
            else:
                sim_outputs_volume.commit()
                kit_cache_volume.commit()
                persistence = {
                    "persisted": False,
                    "diagnostic_artifacts_persisted": True,
                    "verification_status": "FAIL",
                    "report_path": str(manifest_file),
                    "manifest_path": str(Path(output_dir) / "collection_manifest.manifest.json"),
                    "reason": "Collection manifest missing; diagnostic logs and supervisor report committed.",
                }
                returncode = 124 if timed_out else 1
        elif is_phase23_inline_job:
            if approve_remote_artifact_write:
                sim_outputs_volume.commit()
                kit_cache_volume.commit()
                persistence = {
                    "persisted": True,
                    "verification_status": "PASS",
                    "output_dir": effective_output_dir,
                    "reason": "Explicit approve_remote_artifact_write=True granted.",
                }
            else:
                persistence = {
                    "persisted": False,
                    "verification_status": "INLINE_ONLY",
                    "output_dir": None,
                    "reason": "Returned inline via Modal function result; approve_remote_artifact_write=False (no volume commit).",
                }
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
        report_validation_errors: list[str] = []
        qualification_classification: Optional[str] = None
        if is_phase23_inline_job and (
            not approve_remote_artifact_write or job_kind == "phase23p_single_episode"
        ):
            parsed_inline = extract_inline_qualification_report(stdout_text)
            if parsed_inline is not None:
                report_payload = parsed_inline
            if job_kind == "phase23_controller_smoke_test":
                qualification_classification, report_validation_errors = classify_phase23o_controller_smoke_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                )
            elif job_kind == "phase23_initial_state_smoke_test":
                qualification_classification, report_validation_errors = classify_phase23s_initial_state_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                )
            elif job_kind == "phase23w_scene_integrity_smoke_test":
                qualification_classification, report_validation_errors = classify_phase23w_scene_integrity_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                )
            elif job_kind == "phase23x_one_action_repaired_smoke_test":
                qualification_classification, report_validation_errors = classify_phase23x_one_action_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                )
            elif job_kind == "phase23p_single_episode":
                qualification_classification, report_validation_errors = classify_phase23p_single_episode_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                    require_persisted=bool(approve_remote_artifact_write and not diagnostic_mode),
                    expected_episode_id=episode_id,
                    expected_controller_version=controller_version,
                    diagnostic_mode=diagnostic_mode,
                    expected_max_control_steps=max_control_steps,
                )
            else:
                qualification_classification, report_validation_errors = classify_phase23_result(
                    parsed_inline,
                    allow_forced_exit=allow_forced_exit,
                )
            if qualification_classification == "BLOCKED":
                returncode = 1 if returncode == 0 else returncode
        else:
            try:
                report_payload = json.loads(
                    (Path(output_dir) / report_filename).read_text(encoding="utf-8")
                )
            except Exception:
                pass
            if is_phase23_inline_job:
                if job_kind == "phase23_controller_smoke_test":
                    qualification_classification, report_validation_errors = classify_phase23o_controller_smoke_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                    )
                elif job_kind == "phase23_initial_state_smoke_test":
                    qualification_classification, report_validation_errors = classify_phase23s_initial_state_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                    )
                elif job_kind == "phase23w_scene_integrity_smoke_test":
                    qualification_classification, report_validation_errors = classify_phase23w_scene_integrity_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                    )
                elif job_kind == "phase23x_one_action_repaired_smoke_test":
                    qualification_classification, report_validation_errors = classify_phase23x_one_action_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                    )
                elif job_kind == "phase23p_single_episode":
                    qualification_classification, report_validation_errors = classify_phase23p_single_episode_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                        require_persisted=bool(approve_remote_artifact_write and not diagnostic_mode),
                        expected_episode_id=episode_id,
                        expected_controller_version=controller_version,
                        diagnostic_mode=diagnostic_mode,
                        expected_max_control_steps=max_control_steps,
                    )
                else:
                    qualification_classification, report_validation_errors = classify_phase23_result(
                        report_payload,
                        allow_forced_exit=allow_forced_exit,
                    )
                if qualification_classification == "BLOCKED":
                    returncode = 1 if returncode == 0 else returncode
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
        diagnostic_artifact_bundle: Optional[Dict[str, Any]] = None
        if diagnostic_mode and job_kind == "phase23p_single_episode":
            from probe1_world_model.phase23ac29_diagnostic_artifact import (
                load_and_encode_ephemeral_diagnostic_payload,
            )

            diag_tmp_arg: Optional[Path] = None
            if "--diagnostic-payload-out" in cmd:
                idx_out = cmd.index("--diagnostic-payload-out")
                if idx_out + 1 < len(cmd):
                    diag_tmp_arg = Path(cmd[idx_out + 1])
            if diag_tmp_arg is not None:
                diagnostic_artifact_bundle = load_and_encode_ephemeral_diagnostic_payload(
                    diag_tmp_arg,
                    allow_diagnostic_artifact_return=True,
                    training_permitted=0,
                    persistence_enabled=0,
                    expected_episode_id=episode_id,
                    expected_control_steps=max_control_steps,
                )
            else:
                diagnostic_artifact_bundle = {
                    "transport": "modal_rpc_zlib_b64_v1",
                    "PAYLOAD_GENERATED": False,
                    "ARTIFACT_RETURNED": False,
                    "ARTIFACT_INTEGRITY_VERIFIED": False,
                    "payload_sha256": None,
                    "compressed_sha256": None,
                    "data_b64": None,
                    "errors": ["missing --diagnostic-payload-out argument for diagnostic_mode"],
                }
        return redact_secrets(
            {
                "job_id": job_id,
                "job_kind": job_kind,
                "returncode": returncode,
                "timed_out": timed_out,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "report_path": str(Path(output_dir) / report_filename),
                "supervisor_report": supervisor_report,
                "artifact_persistence": persistence,
                "diagnostic_artifact_bundle": diagnostic_artifact_bundle,
                "inline_qualification_report": (
                    report_payload if is_phase23_inline_job else None
                ),
                "qualification_classification": (
                    qualification_classification if is_phase23_inline_job else None
                ),
                "inline_report_validation_errors": (
                    report_validation_errors if is_phase23_inline_job else None
                ),
                "last_stage": last_stage if is_phase23_inline_job else None,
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
            "phase23_live_qualification",
            "phase23_controller_smoke_test",
            "phase23_initial_state_smoke_test",
            "phase23w_scene_integrity_smoke_test",
            "phase23x_one_action_repaired_smoke_test",
            "phase23p_single_episode",
            "physics_pass",
            "rgbd_replay",
        ),
        default="smoke_test",
    )
    parser.add_argument("--max-duration-seconds", type=int, default=900)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    parser.add_argument(
        "--collection-subprocess-timeout",
        type=int,
        default=None,
        help="Optional override for collection subprocess timeout (smoke defaults to 180s).",
    )
    parser.add_argument(
        "--episode-steps",
        type=int,
        default=None,
        help="Optional control-step horizon per episode for phase043 collection (defaults to 50).",
    )
    parser.add_argument(
        "--pinned-image-id",
        default=os.environ.get("HOROS_PINNED_MODAL_IMAGE_ID") or (PINNED_MODAL_IMAGE_ID or ""),
        help="Existing immutable Modal image ID (e.g. im-...) required for physics_pass.",
    )
    parser.add_argument("--execute", action="store_true", help="Disable dry-run and dispatch live Modal job.")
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
    parser.add_argument(
        "--allow-forced-exit",
        action="store_true",
        help="Opt-in subprocess-only forced exit for phase23_live_qualification when gVisor close() hangs.",
    )
    parser.add_argument(
        "--episode-id",
        default="p16_nominal_approach_00",
        help="Explicit canonical manifest episode ID for phase23p_single_episode.",
    )
    parser.add_argument(
        "--controller-version",
        choices=("probe1_controller_v1", "probe1_controller_v2", "probe1_controller_v2_1"),
        default="probe1_controller_v1",
        help="Explicit controller version for phase23p_single_episode (no implicit fallback).",
    )
    parser.add_argument(
        "--diagnostic-mode",
        action="store_true",
        help="Bounded diagnostic-only mode (no dataset persistence; defaults to 200 control steps).",
    )
    parser.add_argument(
        "--max-control-steps",
        type=int,
        default=None,
        help="Explicit step cap (1..400) for --diagnostic-mode (defaults to 200).",
    )
    parser.add_argument(
        "--arm-b-manifest-path",
        default="",
        help="Optional explicit path to separate versioned Arm B experiment manifest.",
    )
    parser.add_argument(
        "--expected-arm-b-manifest-sha256",
        default="",
        help="Optional expected raw-file SHA-256 of the Arm B experiment manifest.",
    )
    parser.add_argument(
        "--owner-authorized",
        action="store_true",
        help="Explicit independent episode-execution authorization flag for phase23p_single_episode.",
    )
    parser.add_argument(
        "--execution-authorized",
        type=int,
        default=0,
        help="Explicit independent episode-execution authorization integer (must be 1 for phase23p_single_episode).",
    )
    args = parser.parse_args(argv)

    infra_cfg = ModalSimInfraConfig(dry_run=not args.execute, timeout_seconds=args.max_duration_seconds)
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
    try:
        if args.job_kind == "phase23p_single_episode":
            clean_ep_id = str(args.episode_id).strip()
            if not clean_ep_id:
                raise ValueError("--episode-id must be non-empty for phase23p_single_episode.")
            default_output_dir = f"{MODAL_DATASET_OUTPUT_DIR}/{clean_ep_id}"
        elif args.job_kind in ("phase043_smoke_collection", "phase043_pilot_collection"):
            default_output_dir = f"{MODAL_DATASET_OUTPUT_DIR}/{args.job_id}"
        else:
            default_output_dir = MODAL_SMOKE_TEST_REPORT_DIR
        job_cfg = ModalJobConfig(
            job_id=args.job_id,
            job_kind=args.job_kind,
            output_dir=default_output_dir,
            dry_run=not args.execute,
            max_duration_seconds=args.max_duration_seconds,
            max_spend_usd=args.max_spend_usd,
            pinned_image_id=(args.pinned_image_id or "").strip() or None,
            subprocess_timeout_override_seconds=args.collection_subprocess_timeout,
            episode_steps=args.episode_steps,
            approval=gate,
        )
        plan = plan_or_validate_modal_job(job_cfg, infra_cfg)
    except (PermissionError, ValueError) as exc:
        print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
        return 1

    if plan.get("dry_run", True):
        if job_cfg.job_kind == "phase23p_single_episode":
            plan["controller_version"] = str(args.controller_version).strip()
            plan["episode_id"] = str(args.episode_id).strip()
            plan["diagnostic_mode"] = bool(args.diagnostic_mode)
            if args.diagnostic_mode:
                plan["max_control_steps"] = int(args.max_control_steps) if args.max_control_steps is not None else 200
                plan["remote_artifact_write_permitted"] = False
            else:
                plan["max_control_steps"] = 400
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

    eula_build_args: Optional[Dict[str, str]] = None
    use_existing_img = job_cfg.job_kind == "physics_pass" or (
        job_cfg.job_kind in ("phase043_smoke_collection", "phase043_pilot_collection")
        and gate.approve_existing_image_use
        and not gate.approve_remote_image_build
    )
    if use_existing_img:
        gate.require_for_existing_image_execution()
        _, img_err = _resolve_immutable_physics_image(job_cfg.pinned_image_id)
        if img_err is not None:
            print(
                json.dumps(
                    {
                        "status": "BLOCKED_BY_IMAGE_REFERENCE",
                        "gpu_provisioned": False,
                        "remote_image_built": False,
                        "credits_spent": 0.0,
                        "reason": img_err,
                    },
                    indent=2,
                )
            )
            return 1
    elif job_cfg.job_kind in ("phase23_live_qualification", "phase23_controller_smoke_test", "phase23_initial_state_smoke_test", "phase23w_scene_integrity_smoke_test", "phase23x_one_action_repaired_smoke_test", "phase23p_single_episode"):
        gate.require_valid_eula_record()
        if gate.approve_existing_image_use and not gate.approve_remote_image_build:
            gate.require_for_action("existing_image_use")
        else:
            gate.require_for_action("image_build")
            try:
                eula_build_args = _build_validated_image_build_args(gate)
            except PermissionError as exc:
                print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
                return 1
        gate.require_for_action("gpu_provision")
        if gate.approve_paid_job_execution is not True:
            print(
                json.dumps(
                    {
                        "status": "BLOCKED",
                        "reason": "Action 'paid_execute' blocked; missing explicit human approvals: ['approve_paid_job_execution']",
                    },
                    indent=2,
                )
            )
            return 1
    else:
        gate.require_all_live_approvals()
        gate.require_for_action("image_build")
        if job_cfg.job_kind in (
            "phase03g_qualification",
            "phase043_smoke_collection",
            "phase043_pilot_collection",
            "phase23_live_qualification",
        ):
            try:
                eula_build_args = _build_validated_image_build_args(gate)
            except PermissionError as exc:
                print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
                return 1

    if app is not None and run_probe1_smoke_test_remote is not None:
        live_app, live_worker = app, run_probe1_smoke_test_remote
    else:
        live_app, live_worker = _create_modal_app_and_worker(
            eula_build_args=eula_build_args,
            timeout_seconds=job_cfg.max_duration_seconds,
            job_kind=job_cfg.job_kind,
            pinned_image_id=job_cfg.pinned_image_id,
        )

    spawn_kwargs = {
        "job_id": job_cfg.job_id,
        "job_kind": job_cfg.job_kind,
        "isaaclab_repo": job_cfg.isaaclab_repo,
        "output_dir": job_cfg.output_dir,
        "max_duration_seconds": job_cfg.max_duration_seconds,
        "accept_nvidia_eula": gate.nvidia_eula_accepted,
        "approve_remote_image_build": gate.approve_remote_image_build,
        "approve_existing_image_use": gate.approve_existing_image_use,
        "approve_gpu_provisioning": gate.approve_gpu_provisioning,
        "approve_paid_job_execution": gate.approve_paid_job_execution,
        "approve_remote_artifact_write": gate.approve_remote_artifact_write,
        "approver_identity": gate.approver_identity or "",
        "eula_accepted_at": args.eula_accepted_at,
        "eula_version": args.eula_version,
        "eula_source": args.eula_source,
    }
    if args.collection_subprocess_timeout is not None and "collection_subprocess_timeout_seconds" in inspect.signature(
        run_probe1_smoke_test_remote_fn
    ).parameters:
        spawn_kwargs["collection_subprocess_timeout_seconds"] = int(args.collection_subprocess_timeout)
    if args.episode_steps is not None and "episode_steps" in inspect.signature(
        run_probe1_smoke_test_remote_fn
    ).parameters:
        spawn_kwargs["episode_steps"] = int(args.episode_steps)
    if args.allow_forced_exit and job_cfg.job_kind in (
        "phase23_live_qualification",
        "phase23_controller_smoke_test",
        "phase23_initial_state_smoke_test",
        "phase23w_scene_integrity_smoke_test",
        "phase23x_one_action_repaired_smoke_test",
        "phase23p_single_episode",
    ):
        spawn_kwargs["allow_forced_exit"] = True
    if job_cfg.job_kind == "phase23p_single_episode":
        if not args.owner_authorized or int(args.execution_authorized) != 1:
            print(
                json.dumps(
                    {
                        "status": "EXECUTION_NOT_AUTHORIZED",
                        "reason": "phase23p_single_episode requires explicit --owner-authorized and --execution-authorized 1 independently of paid execution.",
                    },
                    indent=2,
                )
            )
            return 1
        spawn_kwargs["owner_authorized"] = True
        spawn_kwargs["execution_authorized"] = 1
        spawn_kwargs["episode_id"] = str(args.episode_id).strip()
        spawn_kwargs["controller_version"] = str(args.controller_version).strip()
        if args.diagnostic_mode:
            if gate.approve_remote_artifact_write:
                print(
                    json.dumps(
                        {
                            "status": "BLOCKED",
                            "reason": "--diagnostic-mode forbids --approve-remote-artifact-write.",
                        },
                        indent=2,
                    )
                )
                return 1
            eff_steps = int(args.max_control_steps) if args.max_control_steps is not None else 200
            if not (1 <= eff_steps <= 400):
                print(
                    json.dumps(
                        {
                            "status": "BLOCKED",
                            "reason": f"--max-control-steps must be in [1, 400], got {eff_steps}.",
                        },
                        indent=2,
                    )
                )
                return 1
            spawn_kwargs["diagnostic_mode"] = True
            spawn_kwargs["max_control_steps"] = eff_steps
        if str(args.arm_b_manifest_path).strip():
            spawn_kwargs["arm_b_manifest_path"] = str(args.arm_b_manifest_path).strip()
        if str(args.expected_arm_b_manifest_sha256).strip():
            spawn_kwargs["expected_arm_b_manifest_sha256"] = str(args.expected_arm_b_manifest_sha256).strip()
    result = execute_modal_function_call(
        live_app=live_app,
        live_worker=live_worker,
        spawn_kwargs=spawn_kwargs,
        max_duration_seconds=job_cfg.max_duration_seconds,
    )
    if job_cfg.job_kind in (
        "phase23_live_qualification",
        "phase23_controller_smoke_test",
        "phase23_initial_state_smoke_test",
        "phase23w_scene_integrity_smoke_test",
        "phase23x_one_action_repaired_smoke_test",
        "phase23p_single_episode",
    ):
        if job_cfg.job_kind == "phase23_controller_smoke_test":
            cls, rep_errs = classify_phase23o_controller_smoke_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
            )
        elif job_cfg.job_kind == "phase23_initial_state_smoke_test":
            cls, rep_errs = classify_phase23s_initial_state_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
            )
        elif job_cfg.job_kind == "phase23w_scene_integrity_smoke_test":
            cls, rep_errs = classify_phase23w_scene_integrity_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
            )
        elif job_cfg.job_kind == "phase23x_one_action_repaired_smoke_test":
            cls, rep_errs = classify_phase23x_one_action_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
            )
        elif job_cfg.job_kind == "phase23p_single_episode":
            cls, rep_errs = classify_phase23p_single_episode_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
                require_persisted=bool(gate.approve_remote_artifact_write and not args.diagnostic_mode),
                expected_episode_id=str(args.episode_id).strip(),
                expected_controller_version=str(args.controller_version).strip(),
                diagnostic_mode=bool(args.diagnostic_mode),
                expected_max_control_steps=(
                    int(args.max_control_steps) if args.max_control_steps is not None else (200 if args.diagnostic_mode else None)
                ),
            )
        else:
            cls, rep_errs = classify_phase23_result(
                result.get("inline_qualification_report"),
                allow_forced_exit=bool(args.allow_forced_exit),
            )
        result["qualification_classification"] = cls
        result["inline_report_validation_errors"] = rep_errs
        if cls == "BLOCKED":
            result["returncode"] = 1 if result.get("returncode") in (0, None) else result.get("returncode")
    print(json.dumps(redact_secrets(result), indent=2))
    return 0 if result.get("returncode") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
