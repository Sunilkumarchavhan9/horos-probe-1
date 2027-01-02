"""AC.37 — Pre-shutdown artifact capture & outer-supervisor reconciliation.

Live AC.36 evidence showed that calling ``sim_app.close()`` on the owner/main
thread under Isaac Sim 5.1.0 exited the inner Python process cleanly with code
``0`` before post-close JSON reporting executed. This module guarantees that
telemetry artifacts are serialized, flushed, and SHA-256 hashed **before**
``shutdown_fn()`` is invoked, while always executing cleanup even when
serialization fails and keeping artifact validity strictly independent of
shutdown validity and container cleanup.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

PRE_SHUTDOWN_MARKER_PREFIX = "AC37_PRE_CLOSE_ARTIFACT:"


def compute_canonical_sha256(payload: Dict[str, Any]) -> str:
    stripped = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def capture_before_shutdown(
    payload: Dict[str, Any],
    *,
    artifact_path: Path,
    shutdown_fn: Callable[[], Dict[str, Any]],
    emit_marker_fn: Optional[Callable[[str], None]] = None,
    flush_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Serialize & hash ``payload`` to ``artifact_path`` BEFORE calling ``shutdown_fn``.

    Cleanup (``shutdown_fn``) is always invoked even if serialization fails.
    Artifact validity is tracked separately from shutdown validity.
    """
    serialization_ok = False
    serialization_error: Optional[str] = None
    artifact_sha256: Optional[str] = None
    artifact_size_bytes = 0
    tmp_path = artifact_path.with_suffix(artifact_path.suffix + ".tmp")

    try:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(payload)
        artifact_sha256 = compute_canonical_sha256(record)
        record["payload_sha256"] = artifact_sha256
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        with open(tmp_path, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, artifact_path)
        artifact_size_bytes = len(encoded)
        serialization_ok = True

        marker = {
            "artifact_path": str(artifact_path),
            "artifact_sha256": artifact_sha256,
            "artifact_size_bytes": artifact_size_bytes,
            "serialization_ok": True,
        }
        if emit_marker_fn is not None:
            emit_marker_fn(PRE_SHUTDOWN_MARKER_PREFIX + json.dumps(marker, sort_keys=True))
        if flush_fn is not None:
            flush_fn()
    except BaseException as exc:
        serialization_error = f"{type(exc).__name__}: {exc}"
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
    finally:
        # Always attempt simulator cleanup regardless of serialization outcome.
        shutdown_info = shutdown_fn()

    shutdown_ok = bool(isinstance(shutdown_info, dict) and shutdown_info.get("shutdown_ok") is True)
    return {
        "serialization_ok": serialization_ok,
        "serialization_error": serialization_error,
        "artifact_path": str(artifact_path),
        "artifact_sha256": artifact_sha256,
        "artifact_size_bytes": artifact_size_bytes,
        "shutdown_ok": shutdown_ok,
        "shutdown_info": shutdown_info,
        "evidence_complete": bool(serialization_ok and artifact_sha256 and shutdown_ok),
    }


def reconcile_outer_supervisor_outcome(
    *,
    artifact_path: Path,
    process_returncode: Optional[int],
    container_terminated: Optional[bool],
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Independently verify artifact, process exit, and container cleanup on outer supervisor.

    Never reports ``qualification_evidence_complete=True`` when any required
    evidence is missing, corrupted, or indicates incomplete shutdown.
    """
    errors = []
    artifact_exists = artifact_path.is_file()
    artifact_valid = False
    observed_sha256: Optional[str] = None
    artifact_size_bytes = 0

    if not artifact_exists:
        errors.append("missing pre-shutdown artifact file")
    else:
        try:
            raw = artifact_path.read_bytes()
            artifact_size_bytes = len(raw)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("artifact root must be a JSON object")
            recorded = data.get("payload_sha256")
            observed_sha256 = compute_canonical_sha256(data)
            if not recorded or recorded != observed_sha256:
                errors.append("artifact payload_sha256 mismatch")
            elif expected_sha256 is not None and observed_sha256 != expected_sha256:
                errors.append("artifact SHA-256 does not match pre-close marker")
            else:
                artifact_valid = True
        except Exception as exc:
            errors.append(f"artifact parse/verify error: {type(exc).__name__}: {exc}")

    process_exit_ok = (process_returncode == 0)
    if not process_exit_ok:
        errors.append(f"process exit not clean: returncode={process_returncode!r}")

    container_cleanup_ok = (container_terminated is True)
    if not container_cleanup_ok:
        errors.append(f"container termination not verified: {container_terminated!r}")

    return {
        "artifact_exists": artifact_exists,
        "artifact_valid": artifact_valid,
        "artifact_sha256": observed_sha256,
        "artifact_size_bytes": artifact_size_bytes,
        "process_returncode": process_returncode,
        "process_exit_ok": process_exit_ok,
        "container_terminated": container_terminated,
        "container_cleanup_ok": container_cleanup_ok,
        "post_close_json_required": False,
        "qualification_evidence_complete": bool(
            artifact_valid and process_exit_ok and container_cleanup_ok and len(errors) == 0
        ),
        "errors": errors,
    }
