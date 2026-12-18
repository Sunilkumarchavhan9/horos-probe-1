"""Phase 0.3G Controlled Live Runtime Qualification & Evidence Verification.

Validates all 11 required live runtime checks, configurable duration/spend limits,
and SHA-256 artifact integrity without ever fabricating runtime evidence or
converting NOT_VERIFIED / mocked results into PASS.
"""

from __future__ import annotations

import hashlib
import json
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from probe1_3d.modal_sim_infra import (
    PINNED_ISAACLAB_COMMIT,
    PINNED_ISAACLAB_VERSION,
    PINNED_ISAACSIM_VERSION,
)
from probe1_3d.phase03f_qualification import Phase03FCheckResult

VALID_ISAACSIM_VERSIONS: Tuple[str, ...] = ("5.1.0", "5.1.0.0")
PINNED_ISAACLAB_INTERNAL_VERSION = "0.54.2"


def detect_isaacsim_version(isaacsim_mod: Any = None) -> Optional[str]:
    """Detect Isaac Sim version from module attribute or installed package metadata."""
    raw = getattr(isaacsim_mod, "__version__", None) if isaacsim_mod is not None else None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    for dist_name in ("isaacsim-core", "isaacsim"):
        try:
            ver = importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
    return None

MANIFEST_SCHEMA_VERSION = "probe1_phase03g_manifest_v1"

PHYSICS_ONLY_REQUIRED_CHECKS: Tuple[str, ...] = (
    "01_modal_gpu_allocation_and_identity",
    "02_nvidia_driver_and_cuda",
    "03_vulkan_device_enumeration",
    "05_isaac_sim_startup",
    "06_isaac_lab_compatibility",
    "07_franka_scene_initialization",
    "08_physics_stepping",
    "09_gravity_and_contact_measurable",
)
PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS: Tuple[str, ...] = (
    "04_rtx_rendering_capability",
    "10_camera_rgbd_frames",
)

ELEVEN_CHECK_NAMES: Tuple[str, ...] = (
    "01_modal_gpu_allocation_and_identity",
    "02_nvidia_driver_and_cuda",
    "03_vulkan_device_enumeration",
    "04_rtx_rendering_capability",
    "05_isaac_sim_startup",
    "06_isaac_lab_compatibility",
    "07_franka_scene_initialization",
    "08_physics_stepping",
    "09_gravity_and_contact_measurable",
    "10_camera_rgbd_frames",
    "11_artifact_persistence_and_integrity",
)


def compute_artifact_sha256(artifact_path: Path) -> str:
    """Compute SHA-256 hex digest for a persisted qualification artifact."""
    h = hashlib.sha256()
    with artifact_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_persisted_artifact_integrity(
    artifact_path: Path,
    *,
    expected_sha256: Optional[str] = None,
) -> Phase03FCheckResult:
    """Verify a qualification artifact exists, is non-empty, and matches expected SHA-256."""
    if not artifact_path.exists() or not artifact_path.is_file():
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Qualification artifact persisted and readable on disk.",
            actual_observation=f"Artifact missing at {artifact_path}.",
            evidence_location=str(artifact_path),
            failure_reason="Persisted artifact file not found.",
        )
    size_bytes = artifact_path.stat().st_size
    if size_bytes <= 0:
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Non-empty qualification artifact.",
            actual_observation="Artifact file is 0 bytes.",
            evidence_location=str(artifact_path),
            failure_reason="Empty artifact file.",
        )
    actual_sha = compute_artifact_sha256(artifact_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.strip().lower():
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior=f"Artifact SHA-256 == {expected_sha256}.",
            actual_observation=f"Artifact SHA-256 == {actual_sha}.",
            evidence_location=str(artifact_path),
            runtime_metadata={"actual_sha256": actual_sha, "size_bytes": size_bytes},
            failure_reason="Artifact SHA-256 mismatch.",
        )
    return Phase03FCheckResult(
        check_name="11_artifact_persistence_and_integrity",
        status="PASS",
        expected_behavior="Qualification artifact persisted with verified SHA-256.",
        actual_observation=f"Verified {size_bytes} bytes, sha256={actual_sha[:16]}...",
        evidence_location=str(artifact_path),
        runtime_metadata={"actual_sha256": actual_sha, "size_bytes": size_bytes},
    )


def write_detached_sha256_manifest(report_path: Path, manifest_path: Path) -> Dict[str, Any]:
    """Write a detached sidecar SHA-256 manifest for an already-finalized report file."""
    if not report_path.exists() or not report_path.is_file():
        raise FileNotFoundError(f"Cannot write manifest; report missing at {report_path}.")
    size_bytes = report_path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Cannot write manifest; report at {report_path} is 0 bytes.")
    digest = compute_artifact_sha256(report_path)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "artifact_filename": report_path.name,
        "sha256": digest,
        "size_bytes": size_bytes,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_report_against_detached_manifest(
    report_path: Path,
    manifest_path: Path,
) -> Phase03FCheckResult:
    """Verify the final persisted report bytes against its detached SHA-256 manifest."""
    if not report_path.exists() or not report_path.is_file():
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Final report and detached manifest exist and match SHA-256.",
            actual_observation=f"Report missing at {report_path}.",
            evidence_location=str(report_path),
            failure_reason="Qualification report file missing.",
        )
    if not manifest_path.exists() or not manifest_path.is_file():
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Detached SHA-256 manifest exists alongside report.",
            actual_observation=f"Detached manifest missing at {manifest_path}.",
            evidence_location=str(manifest_path),
            failure_reason="Detached manifest file missing.",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Valid JSON detached manifest.",
            actual_observation=f"Failed to parse manifest: {exc}",
            evidence_location=str(manifest_path),
            failure_reason="Corrupted detached manifest JSON.",
        )

    expected_sha = manifest.get("sha256")
    expected_size = manifest.get("size_bytes")
    expected_name = manifest.get("artifact_filename")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not isinstance(expected_sha, str)
        or len(expected_sha) != 64
        or not isinstance(expected_size, int)
        or expected_size <= 0
        or expected_name != report_path.name
    ):
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior="Well-formed detached manifest matching report filename.",
            actual_observation=f"Invalid manifest fields: {manifest!r}",
            evidence_location=str(manifest_path),
            failure_reason="Invalid detached manifest metadata.",
        )

    actual_size = report_path.stat().st_size
    actual_sha = compute_artifact_sha256(report_path)
    if actual_size != expected_size or actual_sha.lower() != expected_sha.lower():
        return Phase03FCheckResult(
            check_name="11_artifact_persistence_and_integrity",
            status="FAIL",
            expected_behavior=f"Report matches manifest sha256={expected_sha} ({expected_size} B).",
            actual_observation=f"Observed sha256={actual_sha} ({actual_size} B).",
            evidence_location=str(report_path),
            runtime_metadata={
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "expected_size_bytes": expected_size,
                "actual_size_bytes": actual_size,
                "manifest_path": str(manifest_path),
            },
            failure_reason="Report bytes do not match detached manifest (tampered or truncated).",
        )

    return Phase03FCheckResult(
        check_name="11_artifact_persistence_and_integrity",
        status="PASS",
        expected_behavior="Final persisted report matches detached SHA-256 manifest.",
        actual_observation=f"Verified {actual_size} bytes, sha256={actual_sha[:16]}...",
        evidence_location=str(report_path),
        runtime_metadata={
            "sha256": actual_sha,
            "size_bytes": actual_size,
            "manifest_path": str(manifest_path),
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        },
    )


def evaluate_physics_only_status(
    checks: Dict[str, Any],
    *,
    failure_reason: Optional[str] = None,
    shutdown_error: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Evaluate physics-only qualification separately from full 11-point qualification."""
    if failure_reason:
        return "FAIL", f"Simulation/runtime failure: {failure_reason}"
    if shutdown_error:
        return "FAIL", f"Shutdown error: {shutdown_error}"

    for name in PHYSICS_ONLY_REQUIRED_CHECKS:
        item = checks.get(name)
        status = item.get("status") if isinstance(item, dict) else getattr(item, "status", None)
        if status != "PASS":
            return "FAIL", f"Required physics-only check {name!r} status={status!r} != 'PASS'."

    for name in PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS:
        item = checks.get(name)
        status = item.get("status") if isinstance(item, dict) else getattr(item, "status", None)
        if status not in ("NOT_VERIFIED", "SKIPPED"):
            return "FAIL", f"Permitted skipped check {name!r} has unexpected status={status!r}."

    allowed = set(PHYSICS_ONLY_REQUIRED_CHECKS) | set(PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS) | {"11_artifact_persistence_and_integrity"}
    for name, item in checks.items():
        if name not in allowed:
            status = item.get("status") if isinstance(item, dict) else getattr(item, "status", None)
            if status in ("NOT_VERIFIED", "SKIPPED", "FAIL"):
                return "FAIL", f"Unexpected check {name!r} with status={status!r}."

    return "PASS", None


def validate_physics_only_qualification_report(
    report_path: Path,
    manifest_path: Path,
    *,
    expected_job_id: str,
    expected_phase: str = "0.3G",
    expected_started_after_utc: Optional[str] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Strictly validate a persisted physics-only qualification report and its SHA-256 manifest."""
    if not report_path.exists() or not report_path.is_file():
        return False, f"Qualification report missing at {report_path}.", None

    art = verify_report_against_detached_manifest(report_path, manifest_path)
    if art.status != "PASS":
        return False, f"Detached SHA-256 manifest verification failed: {art.failure_reason}", None

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON in qualification report: {exc}", None

    if not isinstance(report, dict):
        return False, "Qualification report root must be a JSON object.", None
    if report.get("phase") != expected_phase:
        return False, f"Unexpected phase {report.get('phase')!r} != {expected_phase!r}.", report
    if report.get("job_id") != expected_job_id:
        return False, f"Report job_id {report.get('job_id')!r} != expected {expected_job_id!r}.", report

    exec_mode = report.get("execution_mode")
    phys_flag = (report.get("measurements") or {}).get("physics_only") if isinstance(report.get("measurements"), dict) else None
    if exec_mode != "physics_only" and phys_flag is not True:
        return False, f"Report does not identify physics-only execution mode (execution_mode={exec_mode!r}).", report

    if expected_started_after_utc is not None:
        gen_ts = report.get("generated_at_utc")
        if not isinstance(gen_ts, str) or not gen_ts.strip():
            return False, "Report missing generated_at_utc for freshness check.", report
        try:
            gen_dt = datetime.fromisoformat(gen_ts.replace("Z", "+00:00"))
            min_dt = datetime.fromisoformat(expected_started_after_utc.replace("Z", "+00:00"))
            if gen_dt < min_dt:
                return False, f"Stale qualification report ({gen_ts} < {expected_started_after_utc}).", report
        except ValueError as exc:
            return False, f"Invalid timestamp in report freshness check: {exc}", report

    if report.get("overall_status") == "FAIL":
        return False, f"Report overall_status is FAIL: {report.get('reason')}", report
    if report.get("physics_only_status") != "PASS":
        return False, f"Report physics_only_status={report.get('physics_only_status')!r} != 'PASS'.", report

    checks = report.get("checks")
    if not isinstance(checks, dict):
        return False, "Report missing checks dictionary.", report

    phys_status, phys_reason = evaluate_physics_only_status(
        checks,
        failure_reason=report.get("reason"),
        shutdown_error=report.get("shutdown_error"),
    )
    if phys_status != "PASS":
        return False, phys_reason or "Physics-only check validation failed.", report

    return True, "PHYSICS_ONLY_REPORT_VERIFIED", report


def persist_and_verify_modal_artifacts(
    *,
    output_dir: Path,
    report_filename: str,
    manifest_filename: str,
    commit_fn: Callable[[], None],
) -> Dict[str, Any]:
    """Commit Modal volume only after report & manifest exist, then verify post-commit."""
    report_path = output_dir / report_filename
    manifest_path = output_dir / manifest_filename

    pre_check = verify_report_against_detached_manifest(report_path, manifest_path)
    if pre_check.status != "PASS":
        return {
            "persisted": False,
            "verification_status": "FAIL",
            "report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "sha256": None,
            "size_bytes": None,
            "reason": f"Pre-commit verification failed: {pre_check.failure_reason}",
        }

    try:
        commit_fn()
    except Exception as exc:
        return {
            "persisted": False,
            "verification_status": "FAIL",
            "report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "sha256": None,
            "size_bytes": None,
            "reason": f"Modal volume commit failed: {exc}",
        }

    post_check = verify_report_against_detached_manifest(report_path, manifest_path)
    if post_check.status != "PASS":
        return {
            "persisted": False,
            "verification_status": "FAIL",
            "report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "sha256": None,
            "size_bytes": None,
            "reason": f"Post-commit verification failed: {post_check.failure_reason}",
        }

    return {
        "persisted": True,
        "verification_status": "PASS",
        "report_path": str(report_path),
        "manifest_path": str(manifest_path),
        "sha256": post_check.runtime_metadata["sha256"],
        "size_bytes": post_check.runtime_metadata["size_bytes"],
        "reason": None,
    }


def evaluate_eleven_point_runtime_evidence(
    *,
    gpu_name: Optional[str],
    driver_version: Optional[str],
    cuda_available: Optional[bool],
    vulkan_initialized: Optional[bool],
    rtx_rendering_verified: Optional[bool],
    isaacsim_version: Optional[str],
    isaaclab_version: Optional[str],
    isaaclab_git_commit: Optional[str] = None,
    franka_initialized: Optional[bool],
    physics_stepped: Optional[bool],
    gravity_drop_m: Optional[float],
    contact_force_finite: Optional[bool],
    rgbd_frames_valid: Optional[bool],
    artifact_check: Optional[Phase03FCheckResult] = None,
    evidence_location: str = "modal:l40s_qualification",
    provider: str = "modal",
) -> Dict[str, Phase03FCheckResult]:
    """Evaluate all 11 Phase 0.3G checks strictly from observed runtime evidence."""

    def _bool_check(
        name: str,
        val: Optional[bool],
        expected: str,
        obs_true: str,
        obs_false: str,
    ) -> Phase03FCheckResult:
        if val is None:
            return Phase03FCheckResult(
                check_name=name,
                status="NOT_VERIFIED",
                expected_behavior=expected,
                actual_observation="No runtime observation recorded.",
                evidence_location=evidence_location,
                failure_reason="Runtime evidence missing.",
            )
        return Phase03FCheckResult(
            check_name=name,
            status="PASS" if val else "FAIL",
            expected_behavior=expected,
            actual_observation=obs_true if val else obs_false,
            evidence_location=evidence_location,
            failure_reason=None if val else obs_false,
        )

    checks: Dict[str, Phase03FCheckResult] = {}

    expected_gpu_desc = (
        "NVIDIA L40S allocated on Modal."
        if provider == "modal"
        else f"RT-capable NVIDIA GPU (L40S/L4/RTX 4090) allocated on {provider}."
    )
    gpu_ok = False
    if gpu_name is not None:
        gl = gpu_name.lower()
        gpu_ok = ("l40s" in gl) if provider == "modal" else any(tok in gl for tok in ("l40s", "l4", "rtx 4090"))

    if gpu_name is None:
        checks["01_modal_gpu_allocation_and_identity"] = Phase03FCheckResult(
            check_name="01_modal_gpu_allocation_and_identity",
            status="NOT_VERIFIED",
            expected_behavior=expected_gpu_desc,
            actual_observation="GPU identity not observed.",
            evidence_location=evidence_location,
            failure_reason="Missing GPU identity.",
        )
    elif gpu_ok:
        checks["01_modal_gpu_allocation_and_identity"] = Phase03FCheckResult(
            check_name="01_modal_gpu_allocation_and_identity",
            status="PASS",
            expected_behavior=expected_gpu_desc,
            actual_observation=f"Observed GPU: {gpu_name} (provider={provider})",
            evidence_location=evidence_location,
        )
    else:
        checks["01_modal_gpu_allocation_and_identity"] = Phase03FCheckResult(
            check_name="01_modal_gpu_allocation_and_identity",
            status="FAIL",
            expected_behavior=expected_gpu_desc,
            actual_observation=f"Unexpected GPU: {gpu_name}",
            evidence_location=evidence_location,
            failure_reason=f"Expected {expected_gpu_desc}, got {gpu_name!r}.",
        )

    drv_cuda_ok = (
        None
        if (driver_version is None or cuda_available is None)
        else (bool(driver_version.strip()) and bool(cuda_available))
    )
    checks["02_nvidia_driver_and_cuda"] = _bool_check(
        "02_nvidia_driver_and_cuda",
        drv_cuda_ok,
        "NVIDIA driver present and CUDA available.",
        f"driver={driver_version}, cuda_available=True",
        f"driver={driver_version}, cuda_available={cuda_available}",
    )
    checks["03_vulkan_device_enumeration"] = _bool_check(
        "03_vulkan_device_enumeration",
        vulkan_initialized,
        "Vulkan device enumerated via vulkaninfo.",
        "Vulkan NVIDIA device enumerated.",
        "Vulkan device enumeration failed.",
    )
    checks["04_rtx_rendering_capability"] = _bool_check(
        "04_rtx_rendering_capability",
        rtx_rendering_verified,
        "Headless RTX rendering initialized.",
        "Headless RTX rendering verified.",
        "Headless RTX rendering failed.",
    )
    isaacsim_ok: Optional[bool]
    if isaacsim_version is None:
        isaacsim_ok = None
    else:
        isaacsim_ok = isaacsim_version in VALID_ISAACSIM_VERSIONS

    checks["05_isaac_sim_startup"] = _bool_check(
        "05_isaac_sim_startup",
        isaacsim_ok,
        f"Isaac Sim {PINNED_ISAACSIM_VERSION} started (raw in {VALID_ISAACSIM_VERSIONS}).",
        f"isaacsim=={isaacsim_version} (normalized={PINNED_ISAACSIM_VERSION})",
        f"isaacsim=={isaacsim_version} not in {VALID_ISAACSIM_VERSIONS}",
    )

    isaaclab_ok: Optional[bool]
    if isaaclab_version is None:
        isaaclab_ok = None
    elif PINNED_ISAACLAB_VERSION.lstrip("v") in isaaclab_version:
        isaaclab_ok = True
    elif isaaclab_version == PINNED_ISAACLAB_INTERNAL_VERSION:
        isaaclab_ok = isaaclab_git_commit == PINNED_ISAACLAB_COMMIT
    else:
        isaaclab_ok = False

    checks["06_isaac_lab_compatibility"] = _bool_check(
        "06_isaac_lab_compatibility",
        isaaclab_ok,
        f"Isaac Lab {PINNED_ISAACLAB_VERSION} (or {PINNED_ISAACLAB_INTERNAL_VERSION} at {PINNED_ISAACLAB_COMMIT}) compatible.",
        f"isaaclab=={isaaclab_version}, commit={isaaclab_git_commit or 'v2.3.2_tag'}",
        f"isaaclab=={isaaclab_version}, commit={isaaclab_git_commit} incompatible",
    )
    checks["07_franka_scene_initialization"] = _bool_check(
        "07_franka_scene_initialization",
        franka_initialized,
        "Franka Panda scene initialized.",
        "Franka articulation initialized.",
        "Franka articulation failed to initialize.",
    )
    checks["08_physics_stepping"] = _bool_check(
        "08_physics_stepping",
        physics_stepped,
        "Physics simulation advances over real steps.",
        "Physics stepping succeeded.",
        "Physics stepping failed.",
    )
    grav_contact_ok = (
        None
        if (gravity_drop_m is None or contact_force_finite is None)
        else (gravity_drop_m >= 1e-3 and bool(contact_force_finite))
    )
    checks["09_gravity_and_contact_measurable"] = _bool_check(
        "09_gravity_and_contact_measurable",
        grav_contact_ok,
        "Measurable gravity drop >= 1e-3 m and finite contact forces.",
        f"gravity_drop_m={gravity_drop_m}, contact_force_finite=True",
        f"gravity_drop_m={gravity_drop_m}, contact_force_finite={contact_force_finite}",
    )
    checks["10_camera_rgbd_frames"] = _bool_check(
        "10_camera_rgbd_frames",
        rgbd_frames_valid,
        "Both RGB-D cameras produce finite 320x180 RGB + positive depth.",
        "Valid RGB-D frames captured.",
        "RGB-D frame capture failed.",
    )
    checks["11_artifact_persistence_and_integrity"] = artifact_check or Phase03FCheckResult(
        check_name="11_artifact_persistence_and_integrity",
        status="NOT_VERIFIED",
        expected_behavior="Qualification artifact persisted and SHA-256 verified.",
        actual_observation="Artifact persistence not checked.",
        evidence_location=evidence_location,
        failure_reason="Missing artifact integrity check.",
    )
    return checks
