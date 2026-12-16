"""HOROS PROBE-1 — Phase 0.4.8 Non-Provisioning R580 Host Verification & Stage Gate.

Reuses `brev_runtime_preflight` and `probe1_3d.runtime_preflight` without
duplicating compatibility checks or provisioning any GPU resources.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from probe1_3d.runtime_preflight import (  # noqa: E402
    HostSystemSnapshot,
    MIN_NVIDIA_DRIVER,
    REQUIRED_NVIDIA_DRIVER_BRANCH,
    _parse_ver_tuple,
)

VALIDATION_STATUSES = (
    "HOST_AVAILABLE",
    "HOST_UNAVAILABLE",
    "DRIVER_MISMATCH",
    "PREFLIGHT_FAILED",
    "PREFLIGHT_PASSED",
    "NOT_VERIFIED",
)

PHYSICS_ONLY_REQUIRED_PASS_CHECKS = (
    "01_modal_gpu_allocation_and_identity",
    "02_nvidia_driver_and_cuda",
    "03_vulkan_device_enumeration",
    "05_isaac_sim_startup",
    "06_isaac_lab_compatibility",
    "07_franka_scene_initialization",
    "08_physics_stepping",
    "09_gravity_and_contact_measurable",
)


def is_r580_driver_compliant(driver_version: Optional[str]) -> bool:
    """Return True iff `580.65.06 <= driver < 581.0.0`."""
    if not driver_version:
        return False
    parts = _parse_ver_tuple(driver_version)
    if parts is None:
        return False
    padded = (parts + (0, 0, 0))[:3]
    return padded[0] == REQUIRED_NVIDIA_DRIVER_BRANCH and padded >= MIN_NVIDIA_DRIVER


def classify_r580_host_preflight(
    preflight_result: Optional[Dict[str, Any]],
    *,
    host_reachable: bool = True,
) -> Dict[str, Any]:
    """Classify host verification into explicit Phase 0.4.8 fail-closed states."""
    if not host_reachable:
        return {
            "status": "HOST_UNAVAILABLE",
            "host_status": "HOST_UNAVAILABLE",
            "ready": False,
            "next_stage_allowed": False,
            "gpu_provisioned": False,
            "cloud_spend_usd": 0.0,
            "blocking_reasons": ["Target native Linux R580 host is unavailable or unreachable."],
        }
    if preflight_result is None:
        return {
            "status": "NOT_VERIFIED",
            "host_status": "NOT_VERIFIED",
            "ready": False,
            "next_stage_allowed": False,
            "gpu_provisioned": False,
            "cloud_spend_usd": 0.0,
            "blocking_reasons": ["Host preflight evidence has not been collected."],
        }

    snap = preflight_result.get("snapshot", {})
    drv = snap.get("nvidia_driver_version")
    blockers = list(preflight_result.get("blocking_reasons", []))

    if not is_r580_driver_compliant(drv):
        return {
            "status": "DRIVER_MISMATCH",
            "host_status": "HOST_AVAILABLE",
            "ready": False,
            "next_stage_allowed": False,
            "gpu_provisioned": False,
            "cloud_spend_usd": 0.0,
            "driver_version": drv,
            "blocking_reasons": blockers
            or [f"NVIDIA driver {drv!r} is outside required R580 range (580.65.06 <= driver < 581.0.0)."],
        }

    if not preflight_result.get("ready", False) or blockers:
        return {
            "status": "PREFLIGHT_FAILED",
            "host_status": "HOST_AVAILABLE",
            "ready": False,
            "next_stage_allowed": False,
            "gpu_provisioned": False,
            "cloud_spend_usd": 0.0,
            "driver_version": drv,
            "blocking_reasons": blockers or ["Host preflight failed."],
        }

    return {
        "status": "PREFLIGHT_PASSED",
        "host_status": "HOST_AVAILABLE",
        "ready": True,
        "next_stage_allowed": True,
        "gpu_provisioned": False,
        "cloud_spend_usd": 0.0,
        "driver_version": drv,
        "blocking_reasons": [],
    }


def run_non_provisioning_host_verification(
    *,
    snapshot: Optional[HostSystemSnapshot] = None,
    brev_probe: Optional[Any] = None,
    isaaclab_repo_path: Optional[Path | str] = None,
    persistent_dir: Path = Path("/home/ubuntu/workspace/horos_artifacts"),
    host_only: bool = True,
    host_reachable: bool = True,
) -> Dict[str, Any]:
    """Run non-provisioning host verification reusing `brev_runtime_preflight`."""
    if not host_reachable:
        return classify_r580_host_preflight(None, host_reachable=False)

    import brev_runtime_preflight as brev_pf  # noqa: E402

    raw = brev_pf.evaluate_brev_host_readiness(
        snapshot=snapshot,
        brev_probe=brev_probe,
        isaaclab_repo_path=isaaclab_repo_path,
        persistent_dir=persistent_dir,
        host_only=host_only,
        require_docker=True,
        require_vulkan=not host_only,
    )
    classified = classify_r580_host_preflight(raw, host_reachable=True)
    classified["preflight"] = raw
    return classified


def should_proceed_to_operation_a(
    physics_only_report: Optional[Dict[str, Any]],
    *,
    full_qual_authorized: bool = False,
    report_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Fail-closed stage gate: stop if physics-only failed, manifest invalid, or Operation A unauthorized."""
    if report_path is not None:
        from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest

        m_path = manifest_path or report_path.with_suffix(".manifest.json")
        art = verify_report_against_detached_manifest(report_path, m_path)
        if art.status != "PASS":
            return False, f"STOPPED: physics-only artifact manifest check failed: {art.failure_reason}"

    if physics_only_report is None:
        return False, "NOT_VERIFIED: physics-only smoke test has not been executed."

    if physics_only_report.get("overall_status") == "FAIL":
        return False, f"STOPPED: physics-only stage overall_status=FAIL ({physics_only_report.get('reason')})."

    checks = physics_only_report.get("checks", {})
    failed_or_missing = [
        name
        for name in PHYSICS_ONLY_REQUIRED_PASS_CHECKS
        if checks.get(name, {}).get("status") != "PASS"
    ]
    if failed_or_missing:
        return (
            False,
            f"STOPPED: physics-only stage did not pass required checks {failed_or_missing}; do not run Operation A.",
        )

    if not full_qual_authorized:
        return False, "BLOCKED_BY_APPROVAL: explicit founder authorization required before Operation A."

    return True, "AUTHORIZED_FOR_OPERATION_A"
