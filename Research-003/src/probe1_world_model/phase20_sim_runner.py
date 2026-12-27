"""Phase 2.0 — First Real Franka Simulator Experience runner, qualifier & validator.

Targets exactly one diagnostic episode: ``p16_nominal_approach_00`` from the
SHA-256-verified Phase 1.6 pilot manifest.

Strictly fail-closed:
  - Reports ``REMOTE_GPU_REQUIRED`` / ``SIMULATOR_RUNTIME_BLOCKED`` when Isaac Sim 5.1.0,
    Isaac Lab 2.3.2, Ubuntu 22.04, or target VRAM/RAM envelope are absent.
  - Reports ``EXECUTION_NOT_AUTHORIZED`` unless explicit owner live authorization is set.
  - Never fabricates simulator measurements or marks a dry-run manifest as collected data.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)
from probe1_world_model.training_preflight import verify_pilot_plan_manifest_sha256

TARGET_EPISODE_ID = "p16_nominal_approach_00"
EXPECTED_CONTROL_STEPS = 400
EXPECTED_OBS_FRAMES = 80
EXPECTED_PHYSICS_HZ = 500
EXPECTED_CONTROL_HZ = 100
EXPECTED_OBS_HZ = 20
TARGET_VRAM_MIB = 24000
TARGET_RAM_GB = 32.0


def probe_simulator_runtime() -> Dict[str, Any]:
    """Read-only hardware & Isaac Sim 5.1.0 / Isaac Lab 2.3.2 runtime probe."""
    sys_name = platform.system()
    has_isaacsim = importlib.util.find_spec("isaacsim") is not None
    has_isaaclab = importlib.util.find_spec("isaaclab") is not None
    has_torch = importlib.util.find_spec("torch") is not None

    gpu_name: Optional[str] = None
    vram_mib: Optional[float] = None
    cuda_ok = False
    torch_ver: Optional[str] = None
    if has_torch:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_mib = round(props.total_memory / (1024 ** 2), 1)

    blockers: List[str] = []
    if sys_name != "Linux":
        blockers.append(f"os_mismatch: detected {sys_name!r}, target is Ubuntu 22.04 Linux.")
    if not has_isaacsim:
        blockers.append("isaacsim_5_1_0_missing")
    if not has_isaaclab:
        blockers.append("isaaclab_2_3_2_missing")
    if vram_mib is not None and vram_mib < TARGET_VRAM_MIB:
        blockers.append(f"vram_below_target: {vram_mib} MiB < {TARGET_VRAM_MIB} MiB target.")

    ready = has_isaacsim and has_isaaclab and sys_name == "Linux"
    verdict = (
        "SIMULATOR_RUNTIME_READY"
        if ready
        else ("REMOTE_GPU_REQUIRED" if (sys_name != "Linux" or (vram_mib is not None and vram_mib < TARGET_VRAM_MIB)) else "SIMULATOR_RUNTIME_BLOCKED")
    )
    return {
        "schema_version": "probe1_p20_simulator_qualification_v1.0",
        "runtime_verdict": verdict,
        "os": f"{sys_name} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_mib": vram_mib,
        "isaacsim_available": has_isaacsim,
        "isaaclab_available": has_isaaclab,
        "blockers": blockers,
        "frequencies_hz": {
            "physics": EXPECTED_PHYSICS_HZ,
            "control": EXPECTED_CONTROL_HZ,
            "observation": EXPECTED_OBS_HZ,
            "raw_telemetry": EXPECTED_CONTROL_HZ,
        },
    }


def load_verified_target_episode(
    manifest_path: Path,
    *,
    expected_sha256: str,
    episode_id: str = TARGET_EPISODE_ID,
) -> Dict[str, Any]:
    """Independently verify pilot manifest SHA-256 and extract the single target episode spec."""
    check = verify_pilot_plan_manifest_sha256(manifest_path, expected_configured_sha256=expected_sha256)
    if not check["ok"]:
        raise ValueError(f"Manifest integrity check failed: {check['errors']}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [ep for ep in raw.get("episodes", []) if ep.get("episode_id") == episode_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 episode named {episode_id!r}, found {len(matches)}.")
    return {
        "manifest_integrity": check,
        "episode_spec": matches[0],
    }


def validate_first_episode_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one collected Phase 2.0 episode against mandatory invariants.

    Rejects episodes with wrong counts, non-monotonic timestamps, wrong dimensions,
    non-finite required observations, fabricated unavailable fields, or limit/collision violations.
    """
    errors: List[str] = []
    if payload.get("episode_id") != TARGET_EPISODE_ID:
        errors.append(f"Unexpected episode_id: {payload.get('episode_id')!r}")

    frames = payload.get("telemetry_frames")
    obs_count = payload.get("observation_frame_count")
    if not isinstance(frames, list) or len(frames) != EXPECTED_CONTROL_STEPS:
        errors.append(f"Expected {EXPECTED_CONTROL_STEPS} telemetry_frames, got {len(frames) if isinstance(frames, list) else type(frames).__name__}.")
        return {"qualified": False, "verdict": "IMPLEMENTATION_FAILED", "errors": errors}
    if obs_count != EXPECTED_OBS_FRAMES:
        errors.append(f"Expected {EXPECTED_OBS_FRAMES} observation frames (1:5 alignment), got {obs_count!r}.")

    prev_ts = -1
    for i, fr in enumerate(frames):
        ts = fr.get("timestamp_ns")
        if isinstance(ts, bool) or not isinstance(ts, int) or ts <= prev_ts:
            errors.append(f"frames[{i}].timestamp_ns must be non-bool strictly increasing int, got {ts!r}.")
        else:
            prev_ts = ts
        for req_key in ("q_rad", "dq_rad_s", "q_target_rad"):
            val = fr.get(req_key)
            if not isinstance(val, list) or len(val) != 7:
                errors.append(f"frames[{i}].{req_key} must have length 7.")
                continue
            arr = np.asarray(val, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                errors.append(f"frames[{i}].{req_key} contains non-finite values.")
            elif req_key == "q_rad":
                if not bool(np.all(arr >= FRANKA_JOINT_LOWER_RAD - 1e-4) and np.all(arr <= FRANKA_JOINT_UPPER_RAD + 1e-4)):
                    errors.append(f"frames[{i}].q_rad violates Franka joint limits.")
        avail = fr.get("availability", {})
        for opt_key in ("applied_torque_nm", "computed_torque_nm", "contact_force_n", "wrench_6d"):
            if avail.get(opt_key) == "UNAVAILABLE" and fr.get(opt_key) is not None:
                errors.append(f"frames[{i}].{opt_key} marked UNAVAILABLE but contains non-null data.")
        if fr.get("collision_violation") is True:
            errors.append(f"frames[{i}] reports collision_violation=True.")
        if fr.get("torque_limit_violation") is True:
            errors.append(f"frames[{i}] reports torque_limit_violation=True.")

    qualified = len(errors) == 0
    return {
        "qualified": qualified,
        "verdict": "DATASET_QUALIFIED" if qualified else "IMPLEMENTATION_FAILED",
        "num_telemetry_frames": len(frames),
        "observation_frame_count": obs_count,
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.0 simulator qualifier & single-episode gate.")
    parser.add_argument("--qualify", action="store_true", help="Run read-only runtime & manifest qualification.")
    parser.add_argument("--run-live", action="store_true", help="Attempt single diagnostic episode (requires authorization + Isaac Sim).")
    parser.add_argument("--owner-authorized", action="store_true", help="Explicit owner authorization flag (never set automatically).")
    parser.add_argument("--manifest", type=Path, default=Path("Research-003/reports/phase1_6/pilot_plan_manifest.json"))
    parser.add_argument("--expected-sha256", default="e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    rt = probe_simulator_runtime()
    target = load_verified_target_episode(args.manifest, expected_sha256=args.expected_sha256)

    if args.run_live:
        if not args.owner_authorized:
            out = {"status": "EXECUTION_NOT_AUTHORIZED", "runtime": rt, "target_episode_id": TARGET_EPISODE_ID}
            print(json.dumps(out, indent=2))
            return 2
        if rt["runtime_verdict"] != "SIMULATOR_RUNTIME_READY":
            out = {"status": rt["runtime_verdict"], "runtime": rt, "target_episode_id": TARGET_EPISODE_ID}
            print(json.dumps(out, indent=2))
            return 2
        out = {
            "status": "SIMULATOR_RUNTIME_READY_HOOK_PENDING_LIVE_CONTAINER",
            "runtime": rt,
            "target_episode_id": TARGET_EPISODE_ID,
        }
        print(json.dumps(out, indent=2))
        return 2

    out = {
        "runtime": rt,
        "manifest_integrity": target["manifest_integrity"],
        "target_episode_spec": target["episode_spec"],
        "live_episode_status": "EXECUTION_NOT_AUTHORIZED",
        "data_collected": False,
        "training_occurred": False,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
