"""Phase 2.3AC.29 — Diagnostic-only artifact retention and integrity verification.

Provides safe local retention and verification for single diagnostic payloads
without enabling dataset persistence (``PERSISTENCE_ENABLED=0``) or model
training (``TRAINING_PERMITTED=0``).

Explicitly separates three outcomes:
- ``PAYLOAD_GENERATED``
- ``ARTIFACT_RETURNED``
- ``ARTIFACT_INTEGRITY_VERIFIED``

Never uploads to external storage and refuses to write into production dataset paths.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_DIAGNOSTIC_SCHEMAS = (
    "probe1_p23p_single_episode_v1.0",
    "probe1_p23p_single_episode_v1.1",
)
FORBIDDEN_DATASET_PATH_TOKENS = ("/datasets/", "\\datasets\\")


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_contains_nonfinite(v) for v in value)
    if isinstance(value, dict):
        return any(_contains_nonfinite(v) for v in value.values())
    return False


def _is_dataset_path(target: Path) -> bool:
    s = str(target)
    return any(tok in s for tok in FORBIDDEN_DATASET_PATH_TOKENS)


def verify_diagnostic_payload_integrity(
    payload: Dict[str, Any],
    *,
    expected_sha256: Optional[str] = None,
    expected_episode_id: Optional[str] = None,
    expected_control_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Verify schema, finiteness, ordering, dimensions, and SHA-256 of a diagnostic payload."""
    errors: List[str] = []

    if not isinstance(payload, dict):
        return {
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": ["payload must be a dict"],
            "computed_sha256": None,
        }

    schema = payload.get("schema_version")
    if schema not in ALLOWED_DIAGNOSTIC_SCHEMAS:
        errors.append(f"unsupported schema_version={schema!r}")

    episode_id = payload.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        errors.append("missing or empty episode_id")
    elif expected_episode_id is not None and episode_id != expected_episode_id:
        errors.append(f"episode_id mismatch: got {episode_id!r}, expected {expected_episode_id!r}")

    if _contains_nonfinite(payload):
        errors.append("payload contains NaN or Infinity values")

    frames = payload.get("telemetry_frames")
    if not isinstance(frames, list) or len(frames) == 0:
        errors.append("telemetry_frames must be a non-empty list")
    else:
        if expected_control_steps is not None and len(frames) != expected_control_steps:
            errors.append(f"control step count mismatch: got {len(frames)}, expected {expected_control_steps}")
        prev_ts: Optional[int] = None
        seen_steps: set[int] = set()
        for idx, fr in enumerate(frames):
            if not isinstance(fr, dict):
                errors.append(f"frame[{idx}] is not a dict")
                break
            ts = fr.get("timestamp_ns")
            if isinstance(ts, bool) or not isinstance(ts, int):
                errors.append(f"frame[{idx}] missing integer timestamp_ns")
                break
            if prev_ts is not None and ts <= prev_ts:
                errors.append(f"non-increasing timestamp_ns at frame[{idx}]: {ts} <= {prev_ts}")
                break
            prev_ts = ts
            sidx = fr.get("control_step_idx")
            if isinstance(sidx, int) and not isinstance(sidx, bool):
                if sidx in seen_steps:
                    errors.append(f"duplicate control_step_idx={sidx} at frame[{idx}]")
                    break
                seen_steps.add(sidx)
            for key in ("q_rad", "dq_rad_s", "q_target_rad"):
                vec = fr.get(key)
                if not isinstance(vec, list) or len(vec) != 7:
                    errors.append(f"frame[{idx}].{key} must be length-7 list")
                    break
                if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in vec):
                    errors.append(f"frame[{idx}].{key} contains non-numeric or non-finite value")
                    break

    computed_sha: Optional[str] = None
    if not any("NaN" in e for e in errors):
        try:
            computed_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
        except ValueError as exc:
            errors.append(f"canonical JSON serialization failed: {exc}")

    if expected_sha256 is not None and computed_sha is not None and computed_sha.lower() != expected_sha256.lower():
        errors.append(f"sha256 mismatch: computed={computed_sha}, expected={expected_sha256}")

    return {
        "ARTIFACT_INTEGRITY_VERIFIED": len(errors) == 0,
        "computed_sha256": computed_sha,
        "schema_version": schema,
        "episode_id": episode_id,
        "frame_count": len(frames) if isinstance(frames, list) else 0,
        "errors": errors,
    }


def retain_diagnostic_artifact(
    payload: Dict[str, Any],
    output_path: Path,
    *,
    allow_diagnostic_artifact_return: bool = False,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    expected_episode_id: Optional[str] = None,
    expected_control_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Write and verify a single diagnostic-only artifact locally with fail-closed guards."""
    if training_permitted != 0:
        raise PermissionError("Diagnostic artifact retention forbids TRAINING_PERMITTED != 0.")
    if persistence_enabled != 0:
        raise PermissionError("Diagnostic artifact retention requires PERSISTENCE_ENABLED == 0.")
    if allow_diagnostic_artifact_return is not True:
        raise PermissionError("Explicit allow_diagnostic_artifact_return=True is required.")
    if _is_dataset_path(output_path):
        raise PermissionError(f"Refusing to write diagnostic artifact into dataset path: {output_path}")

    pre_check = verify_diagnostic_payload_integrity(
        payload,
        expected_episode_id=expected_episode_id,
        expected_control_steps=expected_control_steps,
    )
    if pre_check["computed_sha256"] is None:
        return {
            "PAYLOAD_GENERATED": False,
            "ARTIFACT_RETURNED": False,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": pre_check["errors"],
            "artifact_path": None,
            "size_bytes": 0,
            "payload_sha256": None,
        }

    raw = _canonical_json_bytes(payload)
    payload_sha = pre_check["computed_sha256"]
    result: Dict[str, Any] = {
        "PAYLOAD_GENERATED": True,
        "ARTIFACT_RETURNED": False,
        "ARTIFACT_INTEGRITY_VERIFIED": False,
        "schema_version": payload.get("schema_version"),
        "episode_id": payload.get("episode_id"),
        "payload_sha256": payload_sha,
        "artifact_path": str(output_path),
        "size_bytes": len(raw),
        "training_permitted": 0,
        "persistence_enabled": 0,
        "errors": [],
    }

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(output_path)
        result["ARTIFACT_RETURNED"] = True
    except OSError as exc:
        result["errors"].append(f"artifact write failed: {exc}")
        return result

    loaded = json.loads(output_path.read_bytes().decode("utf-8"))
    post_check = verify_diagnostic_payload_integrity(
        loaded,
        expected_sha256=payload_sha,
        expected_episode_id=expected_episode_id,
        expected_control_steps=expected_control_steps,
    )
    result["ARTIFACT_INTEGRITY_VERIFIED"] = bool(post_check["ARTIFACT_INTEGRITY_VERIFIED"])
    result["errors"] = list(post_check["errors"])
    return result


def encode_diagnostic_artifact_bundle(
    payload: Dict[str, Any],
    *,
    allow_diagnostic_artifact_return: bool = False,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    expected_episode_id: Optional[str] = None,
    expected_control_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Compress & checksum a diagnostic payload for RPC return independent of stdout."""
    if training_permitted != 0:
        raise PermissionError("Diagnostic artifact return forbids TRAINING_PERMITTED != 0.")
    if persistence_enabled != 0:
        raise PermissionError("Diagnostic artifact return requires PERSISTENCE_ENABLED == 0.")
    if allow_diagnostic_artifact_return is not True:
        raise PermissionError("Explicit allow_diagnostic_artifact_return=True is required.")

    check = verify_diagnostic_payload_integrity(
        payload,
        expected_episode_id=expected_episode_id,
        expected_control_steps=expected_control_steps,
    )
    if check["computed_sha256"] is None:
        return {
            "transport": "modal_rpc_zlib_b64_v1",
            "PAYLOAD_GENERATED": False,
            "ARTIFACT_RETURNED": False,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "payload_sha256": None,
            "compressed_sha256": None,
            "raw_size_bytes": 0,
            "compressed_size_bytes": 0,
            "schema_version": payload.get("schema_version") if isinstance(payload, dict) else None,
            "episode_id": payload.get("episode_id") if isinstance(payload, dict) else None,
            "data_b64": None,
            "errors": check["errors"],
        }

    raw = _canonical_json_bytes(payload)
    comp = zlib.compress(raw, level=6)
    return {
        "transport": "modal_rpc_zlib_b64_v1",
        "PAYLOAD_GENERATED": True,
        "ARTIFACT_RETURNED": False,
        "ARTIFACT_INTEGRITY_VERIFIED": False,
        "payload_sha256": check["computed_sha256"],
        "compressed_sha256": hashlib.sha256(comp).hexdigest(),
        "raw_size_bytes": len(raw),
        "compressed_size_bytes": len(comp),
        "schema_version": payload.get("schema_version"),
        "episode_id": payload.get("episode_id"),
        "frame_count": check["frame_count"],
        "data_b64": base64.b64encode(comp).decode("ascii"),
        "training_permitted": 0,
        "persistence_enabled": 0,
        "errors": list(check["errors"]),
    }


def receive_and_verify_diagnostic_artifact(
    bundle: Optional[Dict[str, Any]],
    output_path: Path,
    *,
    allow_diagnostic_artifact_return: bool = False,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    expected_episode_id: Optional[str] = None,
    expected_control_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Decode, independently verify SHA-256, and store a returned diagnostic bundle locally."""
    if not isinstance(bundle, dict) or not bundle.get("data_b64"):
        return {
            "PAYLOAD_GENERATED": bool(bundle.get("PAYLOAD_GENERATED")) if isinstance(bundle, dict) else False,
            "ARTIFACT_RETURNED": False,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": ["missing or empty diagnostic artifact bundle"],
            "artifact_path": None,
            "payload_sha256": bundle.get("payload_sha256") if isinstance(bundle, dict) else None,
        }
    try:
        comp = base64.b64decode(bundle["data_b64"].encode("ascii"), validate=True)
    except Exception as exc:
        return {
            "PAYLOAD_GENERATED": bool(bundle.get("PAYLOAD_GENERATED")),
            "ARTIFACT_RETURNED": False,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": [f"base64 decode failed: {exc}"],
            "artifact_path": None,
            "payload_sha256": bundle.get("payload_sha256"),
        }

    exp_comp_sha = bundle.get("compressed_sha256")
    if exp_comp_sha and hashlib.sha256(comp).hexdigest().lower() != str(exp_comp_sha).lower():
        return {
            "PAYLOAD_GENERATED": bool(bundle.get("PAYLOAD_GENERATED")),
            "ARTIFACT_RETURNED": True,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": ["compressed_sha256 mismatch"],
            "artifact_path": None,
            "payload_sha256": bundle.get("payload_sha256"),
        }

    try:
        raw = zlib.decompress(comp)
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {
            "PAYLOAD_GENERATED": bool(bundle.get("PAYLOAD_GENERATED")),
            "ARTIFACT_RETURNED": True,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": [f"decompress/json decode failed: {exc}"],
            "artifact_path": None,
            "payload_sha256": bundle.get("payload_sha256"),
        }

    exp_sha = bundle.get("payload_sha256")
    pre = verify_diagnostic_payload_integrity(
        payload,
        expected_sha256=exp_sha,
        expected_episode_id=expected_episode_id,
        expected_control_steps=expected_control_steps,
    )
    if not pre["ARTIFACT_INTEGRITY_VERIFIED"]:
        return {
            "PAYLOAD_GENERATED": bool(bundle.get("PAYLOAD_GENERATED")),
            "ARTIFACT_RETURNED": True,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "errors": pre["errors"],
            "artifact_path": None,
            "payload_sha256": pre["computed_sha256"],
        }

    return retain_diagnostic_artifact(
        payload,
        output_path,
        allow_diagnostic_artifact_return=allow_diagnostic_artifact_return,
        training_permitted=training_permitted,
        persistence_enabled=persistence_enabled,
        expected_episode_id=expected_episode_id,
        expected_control_steps=expected_control_steps,
    )


def validate_ephemeral_payload_path(path: Path) -> Path:
    """Validate that a diagnostic handoff path is ephemeral and free of traversal/dataset writes."""
    raw_str = str(path)
    if ".." in Path(raw_str).parts:
        raise PermissionError(f"Path traversal forbidden for diagnostic payload path: {path}")
    resolved = path.resolve()
    res_str = str(resolved)
    if _is_dataset_path(resolved) or "/vol/" in res_str or "\\vol\\" in res_str:
        raise PermissionError(f"Diagnostic payload path cannot target /datasets/ or persistent /vol/: {resolved}")
    return resolved


def load_and_encode_ephemeral_diagnostic_payload(
    tmp_path: Path,
    *,
    allow_diagnostic_artifact_return: bool = True,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    expected_episode_id: Optional[str] = None,
    expected_control_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Read an ephemeral diagnostic payload file, encode for Modal RPC, and always unlink it."""
    try:
        safe_path = validate_ephemeral_payload_path(tmp_path)
    except PermissionError as exc:
        return {
            "transport": "modal_rpc_zlib_b64_v1",
            "PAYLOAD_GENERATED": False,
            "ARTIFACT_RETURNED": False,
            "ARTIFACT_INTEGRITY_VERIFIED": False,
            "payload_sha256": None,
            "compressed_sha256": None,
            "data_b64": None,
            "errors": [str(exc)],
        }

    try:
        if not safe_path.is_file():
            return {
                "transport": "modal_rpc_zlib_b64_v1",
                "PAYLOAD_GENERATED": False,
                "ARTIFACT_RETURNED": False,
                "ARTIFACT_INTEGRITY_VERIFIED": False,
                "payload_sha256": None,
                "compressed_sha256": None,
                "data_b64": None,
                "errors": [f"missing ephemeral diagnostic payload file: {safe_path}"],
            }
        try:
            payload = json.loads(safe_path.read_bytes().decode("utf-8"))
        except Exception as exc:
            return {
                "transport": "modal_rpc_zlib_b64_v1",
                "PAYLOAD_GENERATED": False,
                "ARTIFACT_RETURNED": False,
                "ARTIFACT_INTEGRITY_VERIFIED": False,
                "payload_sha256": None,
                "compressed_sha256": None,
                "data_b64": None,
                "errors": [f"invalid JSON in ephemeral diagnostic payload file: {exc}"],
            }
        if not isinstance(payload, dict) or not payload.get("telemetry_frames"):
            return {
                "transport": "modal_rpc_zlib_b64_v1",
                "PAYLOAD_GENERATED": False,
                "ARTIFACT_RETURNED": False,
                "ARTIFACT_INTEGRITY_VERIFIED": False,
                "payload_sha256": None,
                "compressed_sha256": None,
                "data_b64": None,
                "errors": ["ephemeral diagnostic payload missing non-empty telemetry_frames"],
            }
        return encode_diagnostic_artifact_bundle(
            payload,
            allow_diagnostic_artifact_return=allow_diagnostic_artifact_return,
            training_permitted=training_permitted,
            persistence_enabled=persistence_enabled,
            expected_episode_id=expected_episode_id,
            expected_control_steps=expected_control_steps,
        )
    finally:
        try:
            if safe_path.exists():
                safe_path.unlink()
        except OSError:
            pass


def classify_seven_thresholds() -> List[Dict[str, str]]:
    """Classify each of the 7 qualification thresholds for diagnostic vs qualification use."""
    return [
        {"field": "min_required_insertion_depth_m", "unit": "m", "classification": "QUALIFICATION_ONLY", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "approved_min_stable_insertion_frames", "unit": "frames", "classification": "QUALIFICATION_ONLY", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "max_allowed_contact_force_n", "unit": "N", "classification": "DUAL_PURPOSE", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "approved_sustained_force_min_duration_s", "unit": "s", "classification": "QUALIFICATION_ONLY", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "max_allowed_peak_contact_force_n", "unit": "N", "classification": "DUAL_PURPOSE", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "max_allowed_force_impulse_ns", "unit": "N*s", "classification": "QUALIFICATION_ONLY", "status": "REQUIRES_OWNER_APPROVAL"},
        {"field": "max_allowed_altitude_error_m", "unit": "m", "classification": "DUAL_PURPOSE", "status": "REQUIRES_OWNER_APPROVAL"},
    ]


def evaluate_ac31a_diagnostic_preflight(
    *,
    expected_config_sha256: str,
    actual_config: Dict[str, Any],
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    authorization_expired: bool = False,
    allow_diagnostic_artifact_return: bool = False,
    training_permitted: int = 0,
    persistence_enabled: int = 0,
    eula_accepted: bool = False,
    pinned_image_id: str = "",
    qualification_thresholds_approved: bool = False,
    runtime_abort_limits_confirmed: bool = False,
) -> Dict[str, Any]:
    """Separate DIAGNOSTIC_EXECUTION_ELIGIBLE from DATASET_QUALIFICATION_ELIGIBLE."""
    canonical = _canonical_json_bytes(actual_config)
    computed_sha = hashlib.sha256(canonical).hexdigest()
    blockers: List[str] = []

    if training_permitted != 0:
        blockers.append("TRAINING_PERMITTED must be 0")
    if persistence_enabled != 0:
        blockers.append("PERSISTENCE_ENABLED must be 0")
    if not owner_authorized or execution_authorized != 1:
        blockers.append("fresh single-run owner authorization required")
    if authorization_expired:
        blockers.append("prior authorization is expired")
    if computed_sha.lower() != expected_config_sha256.lower():
        blockers.append(f"config sha256 mismatch: computed={computed_sha}, expected={expected_config_sha256}")
    if not eula_accepted:
        blockers.append("NVIDIA EULA acceptance required")
    if not pinned_image_id.strip():
        blockers.append("pinned Modal image ID required")
    if not allow_diagnostic_artifact_return:
        blockers.append("allow_diagnostic_artifact_return=True required")
    if not runtime_abort_limits_confirmed:
        blockers.append("runtime abort limits not confirmed")

    diag_eligible = len(blockers) == 0
    return {
        "DIAGNOSTIC_EXECUTION_ELIGIBLE": diag_eligible,
        "DATASET_QUALIFICATION_ELIGIBLE": bool(diag_eligible and qualification_thresholds_approved),
        "computed_config_sha256": computed_sha,
        "blockers": blockers,
        "threshold_classification": classify_seven_thresholds(),
    }
