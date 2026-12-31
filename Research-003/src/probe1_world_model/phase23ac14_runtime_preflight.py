"""Phase 2.3AC.14 — Deterministic fail-closed offline preflight for AC.13 live diagnostic.

Validates static deployment configuration, pinned Isaac Sim / Isaac Lab / GPU specs,
controller and Arm B manifest SHA-256 digests, AC.13 diagnostic configuration, and
strict execution boundaries without launching Modal, Isaac Sim, or GPU workloads.

Runtime capabilities that can only be verified inside the live Modal L40S container
(CUDA driver compatibility, Vulkan ICD rendering, NGC secret injection, Isaac Sim 5.1.0
startup/shutdown, live 500 Hz ContactSensor matrix capture) are explicitly reported as
``NOT_VERIFIED`` — never fabricated as ``PASS``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from probe1_3d.modal_sim_infra import (
    MODAL_APP_NAME,
    MODAL_GPU_TYPE,
    MODAL_MEMORY_MIB,
    MODAL_NGC_SECRET_NAME,
    MODAL_SIM_OUTPUTS_VOLUME_NAME,
    MODAL_TIMEOUT_SECONDS,
    PINNED_H5PY_VERSION,
    PINNED_ISAACLAB_VERSION,
    PINNED_ISAACSIM_VERSION,
    PINNED_MODAL_IMAGE_ID,
    PINNED_NUMPY_VERSION,
    PINNED_PYTEST_VERSION,
    PINNED_PYTHON_VERSION,
    PINNED_TORCH_VERSION,
)
from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_VERSION_V2_1,
    resolve_controller_provenance,
)
from probe1_world_model.phase23ac8_qualification_spec import (
    FullEpisodeQualificationSpec,
)
from probe1_world_model.phase23p_single_episode_collector import (
    ARM_B_MANIFEST_SHA256,
    DEFAULT_ARM_B_MANIFEST_PATH,
    load_and_verify_arm_b_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AC13_CONFIG_PATH = (
    REPO_ROOT / "Research-003" / "configs" / "phase23ac13_v21_telemetry_01.json"
)
DEFAULT_DOCKERFILE_PATH = (
    REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"
)
DEFAULT_MODAL_APP_PATH = (
    REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"
)

EXPECTED_DIAGNOSTIC_ID = "phase23ac13-v21-telemetry-01"
EXPECTED_EPISODE_ID = "p16_nominal_approach_v2_00"
EXPECTED_CONTROL_STEPS = 200
EXPECTED_SUBSTEPS_PER_CONTROL = 5
EXPECTED_PHYSICS_SUBSTEPS = 1000
EXPECTED_PHYSICS_HZ = 500
EXPECTED_CONTROL_HZ = 100
EXPECTED_ISAACSIM_VERSION = "5.1.0"
EXPECTED_GPU_TYPE = "L40S"


def _check_entry(
    check_id: str,
    status: str,
    detail: str,
    *,
    blocker: Optional[str] = None,
    evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if status not in ("PASS", "FAIL", "NOT_VERIFIED"):
        raise ValueError(f"Invalid check status: {status!r}")
    return {
        "check_id": check_id,
        "status": status,
        "detail": detail,
        "blocker": blocker,
        "evidence": evidence or {},
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_ac14_runtime_preflight(
    *,
    config_path: Path = DEFAULT_AC13_CONFIG_PATH,
    repo_root: Path = REPO_ROOT,
    dockerfile_path: Path = DEFAULT_DOCKERFILE_PATH,
    modal_app_path: Path = DEFAULT_MODAL_APP_PATH,
    expected_isaacsim_version: str = PINNED_ISAACSIM_VERSION,
    expected_gpu_type: str = MODAL_GPU_TYPE,
    pinned_modal_image_id: Optional[str] = None,
    runtime_probe: Optional[Callable[[], Dict[str, Any]]] = None,
    training_permitted: int = 0,
    execution_authorized: int = 0,
    persistence_enabled: int = 0,
) -> Dict[str, Any]:
    """Run deterministic fail-closed offline preflight for AC.13 live diagnostic."""
    checks: List[Dict[str, Any]] = []
    blockers: List[str] = []

    def add(
        check_id: str,
        status: str,
        detail: str,
        *,
        blocker: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        checks.append(_check_entry(check_id, status, detail, blocker=blocker, evidence=evidence))
        if status == "FAIL" and blocker:
            blockers.append(blocker)

    # 1. Execution boundary flags must stay strictly disabled for AC.14 preflight.
    if training_permitted == 0 and execution_authorized == 0 and persistence_enabled == 0:
        add(
            "execution_boundaries_disabled",
            "PASS",
            "TRAINING_PERMITTED=0, EXECUTION_AUTHORIZED=0, PERSISTENCE_ENABLED=0.",
        )
    else:
        add(
            "execution_boundaries_disabled",
            "FAIL",
            f"Got training={training_permitted}, execution={execution_authorized}, persistence={persistence_enabled}.",
            blocker="AC.14 preflight requires TRAINING_PERMITTED=0, EXECUTION_AUTHORIZED=0, PERSISTENCE_ENABLED=0.",
        )

    # 2. Load and validate AC.13 diagnostic configuration.
    cfg: Optional[Dict[str, Any]] = None
    if not config_path.is_file():
        add(
            "ac13_config_exists",
            "FAIL",
            f"Config file missing: {config_path}",
            blocker=f"Missing AC.13 diagnostic configuration: {config_path}",
        )
    else:
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("AC.13 config root must be a JSON object.")
            cfg = loaded
            add("ac13_config_exists", "PASS", f"Loaded {config_path.name}.")
        except Exception as exc:
            add(
                "ac13_config_exists",
                "FAIL",
                f"Failed to parse AC.13 config: {exc}",
                blocker=f"Invalid JSON in AC.13 diagnostic configuration: {exc}",
            )

    if cfg is not None:
        expected_fields = {
            "experiment_id": EXPECTED_DIAGNOSTIC_ID,
            "episode_id": EXPECTED_EPISODE_ID,
            "controller_version": CONTROLLER_VERSION_V2_1,
            "max_control_steps": EXPECTED_CONTROL_STEPS,
            "substeps_per_control": EXPECTED_SUBSTEPS_PER_CONTROL,
            "expected_physics_substeps": EXPECTED_PHYSICS_SUBSTEPS,
            "physics_hz": EXPECTED_PHYSICS_HZ,
            "control_hz": EXPECTED_CONTROL_HZ,
            "diagnostic_mode": True,
            "retries": 0,
            "training_permitted": 0,
            "execution_authorized": 0,
            "persistence_enabled": 0,
            "approve_remote_artifact_write": False,
            "dataset_writes_enabled": False,
            "promote_to_qualified_dataset": False,
        }
        mismatches = {
            k: {"expected": v, "actual": cfg.get(k)}
            for k, v in expected_fields.items()
            if cfg.get(k) != v
        }
        if not mismatches:
            add(
                "ac13_config_schema_and_limits",
                "PASS",
                "All AC.13 diagnostic identity, timing, retry, and safety-boundary fields match.",
                evidence=expected_fields,
            )
        else:
            add(
                "ac13_config_schema_and_limits",
                "FAIL",
                f"AC.13 config mismatches: {mismatches}",
                blocker=f"Fix AC.13 diagnostic config field mismatch(es): {sorted(mismatches.keys())}",
                evidence={"mismatches": mismatches},
            )

        # 3. Verify V2.1 controller source & SHA-256.
        ctrl_rel = str(cfg.get("controller_source_path", ""))
        ctrl_path = repo_root / ctrl_rel
        expected_ctrl_sha = str(cfg.get("controller_implementation_sha256", ""))
        prov = resolve_controller_provenance(CONTROLLER_VERSION_V2_1)
        if not ctrl_rel or not ctrl_path.is_file():
            add(
                "controller_sha256",
                "FAIL",
                f"Controller source missing: {ctrl_path}",
                blocker=f"Missing V2.1 controller source file: {ctrl_path}",
            )
        else:
            actual_ctrl_sha = _sha256_file(ctrl_path)
            if (
                actual_ctrl_sha.lower() == expected_ctrl_sha.lower()
                and actual_ctrl_sha.lower() == str(prov["controller_implementation_sha256"]).lower()
            ):
                add(
                    "controller_sha256",
                    "PASS",
                    f"V2.1 controller SHA-256 verified ({actual_ctrl_sha[:12]}...).",
                    evidence={"sha256": actual_ctrl_sha, "path": ctrl_rel},
                )
            else:
                add(
                    "controller_sha256",
                    "FAIL",
                    f"Controller SHA-256 mismatch: disk={actual_ctrl_sha}, cfg={expected_ctrl_sha}, prov={prov['controller_implementation_sha256']}",
                    blocker="Restore or re-pin V2.1 controller SHA-256 to match disk and provenance resolver.",
                )

        # 4. Verify Arm B manifest existence, schema, and SHA-256.
        manifest_rel = str(cfg.get("arm_b_manifest_path", ""))
        manifest_path = repo_root / manifest_rel
        expected_manifest_sha = str(cfg.get("expected_arm_b_manifest_sha256", ""))
        if not manifest_rel or not manifest_path.is_file():
            add(
                "arm_b_manifest_sha256",
                "FAIL",
                f"Arm B manifest missing: {manifest_path}",
                blocker=f"Missing Arm B manifest file: {manifest_path}",
            )
        else:
            try:
                verified = load_and_verify_arm_b_manifest(
                    manifest_path,
                    expected_sha256=expected_manifest_sha,
                    episode_id=str(cfg.get("episode_id", "")),
                    controller_version=CONTROLLER_VERSION_V2_1,
                    allow_diagnostic_controller_override=True,
                )
                if expected_manifest_sha.lower() != ARM_B_MANIFEST_SHA256.lower():
                    raise ValueError(
                        f"Config manifest SHA-256 {expected_manifest_sha} != canonical {ARM_B_MANIFEST_SHA256}."
                    )
                add(
                    "arm_b_manifest_sha256",
                    "PASS",
                    f"Arm B manifest verified ({ARM_B_MANIFEST_SHA256[:12]}...).",
                    evidence={
                        "sha256": verified["manifest_sha256"],
                        "path": manifest_rel or str(DEFAULT_ARM_B_MANIFEST_PATH),
                    },
                )
            except Exception as exc:
                add(
                    "arm_b_manifest_sha256",
                    "FAIL",
                    f"Arm B manifest verification failed: {exc}",
                    blocker=f"Arm B manifest check failed: {exc}",
                )

    # 5. Pinned Isaac Sim & GPU configuration.
    if expected_isaacsim_version == EXPECTED_ISAACSIM_VERSION:
        add(
            "isaacsim_version_pin",
            "PASS",
            f"Isaac Sim pinned to {expected_isaacsim_version} (Isaac Lab {PINNED_ISAACLAB_VERSION}).",
            evidence={
                "isaacsim_version": expected_isaacsim_version,
                "isaaclab_version": PINNED_ISAACLAB_VERSION,
                "python_version": PINNED_PYTHON_VERSION,
                "torch_version": PINNED_TORCH_VERSION,
                "numpy_version": PINNED_NUMPY_VERSION,
                "h5py_version": PINNED_H5PY_VERSION,
                "pytest_version": PINNED_PYTEST_VERSION,
            },
        )
    else:
        add(
            "isaacsim_version_pin",
            "FAIL",
            f"Expected Isaac Sim {EXPECTED_ISAACSIM_VERSION}, got {expected_isaacsim_version!r}.",
            blocker=f"Pin Isaac Sim version to {EXPECTED_ISAACSIM_VERSION}.",
        )

    if expected_gpu_type == EXPECTED_GPU_TYPE:
        add(
            "modal_gpu_config",
            "PASS",
            f"Modal app {MODAL_APP_NAME!r} configured for {expected_gpu_type} ({MODAL_MEMORY_MIB} MiB, timeout {MODAL_TIMEOUT_SECONDS}s).",
            evidence={
                "app_name": MODAL_APP_NAME,
                "gpu_type": expected_gpu_type,
                "memory_mib": MODAL_MEMORY_MIB,
                "timeout_seconds": MODAL_TIMEOUT_SECONDS,
                "outputs_volume": MODAL_SIM_OUTPUTS_VOLUME_NAME,
                "ngc_secret_name": MODAL_NGC_SECRET_NAME,
            },
        )
    else:
        add(
            "modal_gpu_config",
            "FAIL",
            f"Expected GPU {EXPECTED_GPU_TYPE}, got {expected_gpu_type!r}.",
            blocker=f"Configure Modal GPU type to {EXPECTED_GPU_TYPE}.",
        )

    # 6. Static Dockerfile & Modal entrypoint artifact presence.
    if dockerfile_path.is_file():
        df_text = dockerfile_path.read_text(encoding="utf-8")
        has_sim_pin = f"isaacsim[all,extscache]=={EXPECTED_ISAACSIM_VERSION}" in df_text
        has_vulkan = "libvulkan1" in df_text and "vulkan-tools" in df_text
        if has_sim_pin and has_vulkan:
            add(
                "dockerfile_pins_and_vulkan_deps",
                "PASS",
                f"{dockerfile_path.name} pins Isaac Sim {EXPECTED_ISAACSIM_VERSION} and installs Vulkan/GL libs.",
            )
        else:
            add(
                "dockerfile_pins_and_vulkan_deps",
                "FAIL",
                f"Dockerfile missing expected pins (isaacsim={has_sim_pin}, vulkan={has_vulkan}).",
                blocker="Ensure Dockerfile.isaaclab23 pins Isaac Sim 5.1.0 and installs libvulkan1 + vulkan-tools.",
            )
    else:
        add(
            "dockerfile_pins_and_vulkan_deps",
            "FAIL",
            f"Dockerfile missing: {dockerfile_path}",
            blocker=f"Missing Dockerfile: {dockerfile_path}",
        )

    if modal_app_path.is_file():
        app_text = modal_app_path.read_text(encoding="utf-8")
        supports_diag = "--diagnostic-mode" in app_text or "diagnostic_mode" in app_text
        forbids_persist = "diagnostic_mode forbids remote output_dir" in app_text
        if supports_diag and forbids_persist:
            add(
                "modal_entrypoint_diagnostic_guard",
                "PASS",
                f"{modal_app_path.name} supports diagnostic_mode and blocks remote persistence.",
            )
        else:
            add(
                "modal_entrypoint_diagnostic_guard",
                "FAIL",
                f"Modal app guard check failed (supports_diag={supports_diag}, forbids_persist={forbids_persist}).",
                blocker="Ensure modal_sim_app.py supports diagnostic_mode and forbids remote output_dir.",
            )
    else:
        add(
            "modal_entrypoint_diagnostic_guard",
            "FAIL",
            f"Modal app entrypoint missing: {modal_app_path}",
            blocker=f"Missing Modal app entrypoint: {modal_app_path}",
        )

    # 7. Owner-approval safety boundaries must remain unapproved (all 7 pending).
    spec = FullEpisodeQualificationSpec()
    pending = spec.owner_approval_pending_thresholds()
    if len(pending) == 7:
        add(
            "owner_approval_boundaries_intact",
            "PASS",
            "All 7 owner-approval safety thresholds remain None / REQUIRES_OWNER_APPROVAL.",
            evidence={"pending_thresholds": pending},
        )
    else:
        add(
            "owner_approval_boundaries_intact",
            "FAIL",
            f"Expected 7 pending owner thresholds, found {len(pending)}: {pending}",
            blocker="Restore all 7 owner-approval thresholds to unapproved (None).",
        )

    # 8. Pinned Modal image ID (optional offline; required before immutable physics_pass).
    eff_image_id = (
        pinned_modal_image_id
        or os.environ.get("HOROS_PINNED_MODAL_IMAGE_ID")
        or PINNED_MODAL_IMAGE_ID
    )
    if eff_image_id:
        add(
            "pinned_modal_image_id",
            "PASS",
            f"Pinned Modal image ID supplied ({eff_image_id}).",
            evidence={"pinned_modal_image_id": eff_image_id},
        )
    else:
        add(
            "pinned_modal_image_id",
            "NOT_VERIFIED",
            "No pinned Modal image ID set in source or HOROS_PINNED_MODAL_IMAGE_ID; must be confirmed or supplied before live launch.",
        )

    # 9. Live-only runtime capabilities — NEVER report PASS without an actual probe result.
    probe_data = runtime_probe() if runtime_probe is not None else {}
    live_capabilities = (
        ("live_cuda_available", "CUDA driver & PyTorch CUDA availability on L40S"),
        ("live_vulkan_available", "Vulkan ICD & headless RT rendering on L40S"),
        ("live_isaacsim_import", "Isaac Sim 5.1.0 Python runtime import & EULA gate"),
        ("live_modal_secret_present", f"Modal secret {MODAL_NGC_SECRET_NAME!r} injected"),
    )
    for key, desc in live_capabilities:
        val = probe_data.get(key)
        if val is True:
            add(key, "PASS", f"Verified by runtime probe: {desc}.")
        elif val is False:
            add(key, "FAIL", f"Runtime probe failed: {desc}.", blocker=f"Resolve live runtime dependency: {desc}")
        else:
            add(key, "NOT_VERIFIED", f"Not verified offline (requires live Modal L40S probe): {desc}.")

    has_fail = any(c["status"] == "FAIL" for c in checks)
    decision = "BLOCKED" if has_fail else "READY_FOR_OWNER_AUTHORIZATION"
    return {
        "schema_version": "probe1_phase23ac14_preflight_v1.0",
        "experiment_id": EXPECTED_DIAGNOSTIC_ID,
        "decision": decision,
        "training_permitted": training_permitted,
        "execution_authorized": execution_authorized,
        "persistence_enabled": persistence_enabled,
        "live_execution_occurred": False,
        "counts": {
            "PASS": sum(1 for c in checks if c["status"] == "PASS"),
            "FAIL": sum(1 for c in checks if c["status"] == "FAIL"),
            "NOT_VERIFIED": sum(1 for c in checks if c["status"] == "NOT_VERIFIED"),
        },
        "checks": checks,
        "blockers": blockers,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3AC.14 offline runtime preflight.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_AC13_CONFIG_PATH)
    parser.add_argument("--pinned-image-id", type=str, default=None)
    args = parser.parse_args(argv)
    report = run_ac14_runtime_preflight(
        config_path=args.config_path,
        pinned_modal_image_id=args.pinned_image_id,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["decision"] == "READY_FOR_OWNER_AUTHORIZATION" else 2


if __name__ == "__main__":
    raise SystemExit(main())
