"""Phase 2.3AC.15 — Controlled V2.1 live diagnostic launch authorization gate.

Wraps the AC.14 offline preflight and adds explicit launch-authorization requirements
for the single bounded 200-step diagnostic ``phase23ac13-v21-telemetry-01``.

A passing preflight, valid manifest, present secret, or passing test suite is NEVER
treated as authorization to launch. Execution remains strictly blocked until all
prerequisites and separate explicit owner authorization are supplied.

This module never launches Modal, never allocates a GPU, never imports or starts
Isaac Sim, and never prints secret values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from probe1_3d.modal_sim_infra import (
    MODAL_GPU_TYPE,
    MODAL_NGC_SECRET_NAME,
    NvidiaEulaAcceptanceRecord,
)
from probe1_world_model.phase23ac14_runtime_preflight import (
    DEFAULT_AC13_CONFIG_PATH,
    EXPECTED_CONTROL_STEPS,
    EXPECTED_DIAGNOSTIC_ID,
    EXPECTED_EPISODE_ID,
    run_ac14_runtime_preflight,
)


def build_diagnostic_launch_command(
    *,
    pinned_image_id: str = "<PINNED_MODAL_IMAGE_ID>",
    approver_identity: str = "<OWNER_IDENTITY>",
    eula_accepted_at_utc: str = "<ISO8601_UTC_TIMESTAMP>",
    arm_b_manifest_path: str = "Research-003/reports/phase2_3/phase23ac_arm_b_manifest.json",
    expected_arm_b_manifest_sha256: str = "254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1",
) -> List[str]:
    """Return the exact argv list for the single bounded 200-step AC.13 diagnostic."""
    return [
        "python",
        "Research-003/scripts/modal_sim_app.py",
        "--execute",
        "--job-id",
        EXPECTED_DIAGNOSTIC_ID,
        "--job-kind",
        "phase23p_single_episode",
        "--episode-id",
        EXPECTED_EPISODE_ID,
        "--controller-version",
        "probe1_controller_v2_1",
        "--diagnostic-mode",
        "--max-control-steps",
        str(EXPECTED_CONTROL_STEPS),
        "--arm-b-manifest-path",
        arm_b_manifest_path,
        "--expected-arm-b-manifest-sha256",
        expected_arm_b_manifest_sha256,
        "--pinned-image-id",
        pinned_image_id,
        "--accept-nvidia-eula",
        "--approver",
        approver_identity,
        "--eula-accepted-at",
        eula_accepted_at_utc,
        "--approve-existing-image-use",
        "--approve-gpu-provisioning",
        "--approve-paid-job-execution",
        "--owner-authorized",
        "--execution-authorized",
        "1",
    ]


def evaluate_ac15_launch_gate(
    *,
    config_path: Path = DEFAULT_AC13_CONFIG_PATH,
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    pinned_modal_image_id: Optional[str] = None,
    eula_record: Optional[NvidiaEulaAcceptanceRecord] = None,
    approver_identity: Optional[str] = None,
    ngc_secret_confirmed: Optional[bool] = None,
    use_ngc_runtime_secret: Optional[str] = None,
    modal_sdk_available: Optional[bool] = None,
    runtime_probe: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate strict fail-closed launch authorization for ``phase23ac13-v21-telemetry-01``."""
    blockers: List[str] = []
    gates: List[Dict[str, Any]] = []

    def add_gate(gate_id: str, status: str, detail: str, blocker: Optional[str] = None) -> None:
        gates.append({"gate_id": gate_id, "status": status, "detail": detail})
        if status in ("BLOCKED", "FAIL") and blocker:
            blockers.append(blocker)

    # Always run AC.14 offline preflight with strict zero execution/persistence/training flags.
    preflight = run_ac14_runtime_preflight(
        config_path=config_path,
        pinned_modal_image_id=pinned_modal_image_id,
        runtime_probe=runtime_probe,
        training_permitted=training_permitted,
        execution_authorized=0,
        persistence_enabled=persistence_enabled,
    )
    if preflight["decision"] == "READY_FOR_OWNER_AUTHORIZATION":
        add_gate(
            "ac14_offline_preflight",
            "PASS",
            f"AC.14 static preflight passed ({preflight['counts']['PASS']} PASS, {preflight['counts']['NOT_VERIFIED']} NOT_VERIFIED).",
        )
    else:
        add_gate(
            "ac14_offline_preflight",
            "FAIL",
            f"AC.14 preflight blocked: {preflight['blockers']}",
            blocker="Resolve AC.14 offline preflight blocker(s) before requesting launch authorization.",
        )

    # Training & persistence MUST remain strictly disabled for diagnostic-only launch.
    if training_permitted == 0 and persistence_enabled == 0:
        add_gate("diagnostic_only_boundaries", "PASS", "TRAINING_PERMITTED=0 and PERSISTENCE_ENABLED=0.")
    else:
        add_gate(
            "diagnostic_only_boundaries",
            "FAIL",
            f"Got training_permitted={training_permitted}, persistence_enabled={persistence_enabled}.",
            blocker="Diagnostic-only launch requires TRAINING_PERMITTED=0 and PERSISTENCE_ENABLED=0.",
        )

    # Pinned Modal image ID is mandatory for immutable launch.
    if pinned_modal_image_id and pinned_modal_image_id.strip():
        add_gate("pinned_modal_image_id", "PASS", f"Pinned image ID supplied ({pinned_modal_image_id.strip()}).")
    else:
        add_gate(
            "pinned_modal_image_id",
            "BLOCKED",
            "No pinned Modal image ID supplied.",
            blocker="Supply an immutable pinned Modal image ID via --pinned-image-id or HOROS_PINNED_MODAL_IMAGE_ID.",
        )

    # Modal SDK availability (never leaks credentials).
    sdk_ok = (
        modal_sdk_available
        if modal_sdk_available is not None
        else importlib.util.find_spec("modal") is not None
    )
    if sdk_ok:
        add_gate("modal_sdk_available", "PASS", "Modal Python SDK import spec found.")
    else:
        add_gate(
            "modal_sdk_available",
            "BLOCKED",
            "Modal Python SDK is not installed in this Python environment.",
            blocker="Install Modal SDK and authenticate in the launch environment (do not run without owner authorization).",
        )

    # Conditional NGC secret check matching modal_sim_app.py (strict validation on env flag).
    raw_ngc_flag = (
        os.environ.get("HOROS_USE_NGC_RUNTIME_SECRET")
        if use_ngc_runtime_secret is None
        else use_ngc_runtime_secret
    )
    if raw_ngc_flag in (None, "", "0"):
        add_gate(
            "ngc_secret_confirmed",
            "PASS",
            "HOROS_USE_NGC_RUNTIME_SECRET disabled; NGC runtime secret not attached by modal_sim_app.py.",
        )
    elif raw_ngc_flag == "1":
        if ngc_secret_confirmed is True:
            add_gate("ngc_secret_confirmed", "PASS", f"Secret reference {MODAL_NGC_SECRET_NAME!r} confirmed present.")
        elif ngc_secret_confirmed is False:
            add_gate(
                "ngc_secret_confirmed",
                "BLOCKED",
                f"Secret reference {MODAL_NGC_SECRET_NAME!r} reported missing.",
                blocker=f"Configure Modal secret {MODAL_NGC_SECRET_NAME!r} with NGC_API_KEY and NGC_ORG.",
            )
        else:
            add_gate(
                "ngc_secret_confirmed",
                "BLOCKED",
                f"Secret reference {MODAL_NGC_SECRET_NAME!r} not yet verified on Modal.",
                blocker=f"Confirm Modal secret {MODAL_NGC_SECRET_NAME!r} exists before launch.",
            )
    else:
        add_gate(
            "ngc_secret_confirmed",
            "FAIL",
            f"Invalid HOROS_USE_NGC_RUNTIME_SECRET value {raw_ngc_flag!r}; expected unset, '0', or '1'.",
            blocker="Set HOROS_USE_NGC_RUNTIME_SECRET to '0', '1', or unset.",
        )

    # Explicit auditable NVIDIA EULA acceptance record.
    if eula_record is not None and approver_identity and approver_identity.strip():
        try:
            eula_record.validate(approver_identity)
            add_gate("nvidia_eula_acceptance", "PASS", f"Validated EULA record ({eula_record.eula_version}).")
        except PermissionError as exc:
            add_gate(
                "nvidia_eula_acceptance",
                "BLOCKED",
                f"Invalid EULA record: {exc}",
                blocker=f"Provide valid NvidiaEulaAcceptanceRecord matching approver identity: {exc}",
            )
    else:
        add_gate(
            "nvidia_eula_acceptance",
            "BLOCKED",
            "No explicit owner NVIDIA EULA acceptance record supplied.",
            blocker="Supply an explicit NvidiaEulaAcceptanceRecord with owner identity and ISO-8601 UTC timestamp.",
        )

    # Separate explicit owner launch authorization (preflight/tests/manifest never imply this).
    if owner_authorized is True and execution_authorized == 1:
        add_gate("explicit_owner_authorization", "PASS", "Explicit owner authorization granted.")
    else:
        add_gate(
            "explicit_owner_authorization",
            "BLOCKED",
            f"Owner authorization not granted (owner_authorized={owner_authorized}, execution_authorized={execution_authorized}).",
            blocker="Explicit separate owner authorization (owner_authorized=True and execution_authorized=1) is required to launch.",
        )

    decision = "BLOCKED" if blockers else "READY_FOR_OWNER_AUTHORIZATION"
    return {
        "schema_version": "probe1_phase23ac15_launch_gate_v1.0",
        "experiment_id": EXPECTED_DIAGNOSTIC_ID,
        "episode_id": EXPECTED_EPISODE_ID,
        "gpu_type": MODAL_GPU_TYPE,
        "decision": decision,
        "live_execution_occurred": False,
        "training_permitted": training_permitted,
        "execution_authorized": execution_authorized,
        "persistence_enabled": persistence_enabled,
        "gates": gates,
        "blockers": blockers,
        "launch_command_template": build_diagnostic_launch_command(
            pinned_image_id=pinned_modal_image_id or "<PINNED_MODAL_IMAGE_ID>",
            approver_identity=approver_identity or "<OWNER_IDENTITY>",
            eula_accepted_at_utc=(eula_record.accepted_at_utc if eula_record else None) or "<ISO8601_UTC_TIMESTAMP>",
        ),
        "preflight_decision": preflight["decision"],
        "preflight_counts": preflight["counts"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3AC.15 launch authorization gate.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_AC13_CONFIG_PATH)
    parser.add_argument("--pinned-image-id", type=str, default=None)
    args = parser.parse_args(argv)
    report = evaluate_ac15_launch_gate(
        config_path=args.config_path,
        pinned_modal_image_id=args.pinned_image_id,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["decision"] == "READY_FOR_OWNER_AUTHORIZATION" else 2


if __name__ == "__main__":
    raise SystemExit(main())
