"""AC.37 deterministic offline tests for pre-shutdown artifact capture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from probe1_world_model.phase23ac37_pre_shutdown_capture import (
    PRE_SHUTDOWN_MARKER_PREFIX,
    capture_before_shutdown,
    reconcile_outer_supervisor_outcome,
)


def _sample_payload() -> Dict[str, Any]:
    return {
        "episode_id": "phase23ac37-first-contact-candidate",
        "control_hz": 100,
        "physics_hz": 500,
        "telemetry_frames": [{"control_step_idx": 0, "substep_force_norms_n": [0.0, 0.0, 0.0, 0.0, 0.0]}],
    }


def test_capture_serializes_flushes_and_hashes_before_shutdown(tmp_path: Path) -> None:
    events: List[str] = []
    art = tmp_path / "diag.json"

    def _emit(line: str) -> None:
        events.append("emit")
        assert line.startswith(PRE_SHUTDOWN_MARKER_PREFIX)

    def _flush() -> None:
        events.append("flush")

    def _shutdown() -> Dict[str, Any]:
        # Artifact MUST already exist on disk when shutdown runs!
        assert art.is_file()
        events.append("shutdown")
        return {"shutdown_ok": True}

    res = capture_before_shutdown(
        _sample_payload(),
        artifact_path=art,
        shutdown_fn=_shutdown,
        emit_marker_fn=_emit,
        flush_fn=_flush,
    )
    assert events == ["emit", "flush", "shutdown"]
    assert res["serialization_ok"] is True
    assert res["shutdown_ok"] is True
    assert res["evidence_complete"] is True
    assert res["artifact_size_bytes"] > 0
    assert len(res["artifact_sha256"]) == 64


def test_inner_process_early_exit_during_close_preserves_artifact_and_outer_verifies(tmp_path: Path) -> None:
    art = tmp_path / "diag_exit.json"
    emitted: List[str] = []

    class _SimulatedKitHardExit(BaseException):
        pass

    def _hard_exit_shutdown() -> Dict[str, Any]:
        assert art.is_file()
        raise _SimulatedKitHardExit("simulated process exit inside sim_app.close()")

    with pytest.raises(_SimulatedKitHardExit):
        capture_before_shutdown(
            _sample_payload(),
            artifact_path=art,
            shutdown_fn=_hard_exit_shutdown,
            emit_marker_fn=emitted.append,
        )

    assert len(emitted) == 1
    marker = json.loads(emitted[0][len(PRE_SHUTDOWN_MARKER_PREFIX):])
    # Outer supervisor reconciles WITHOUT needing post-close JSON!
    outer = reconcile_outer_supervisor_outcome(
        artifact_path=art,
        process_returncode=0,
        container_terminated=True,
        expected_sha256=marker["artifact_sha256"],
    )
    assert outer["artifact_valid"] is True
    assert outer["process_exit_ok"] is True
    assert outer["container_cleanup_ok"] is True
    assert outer["qualification_evidence_complete"] is True


def test_serialization_failure_still_executes_cleanup_and_fails_closed(tmp_path: Path) -> None:
    art = tmp_path / "bad.json"
    shutdown_called = {"n": 0}

    def _shutdown() -> Dict[str, Any]:
        shutdown_called["n"] += 1
        return {"shutdown_ok": True}

    bad_payload = {"unserializable": object()}
    res = capture_before_shutdown(bad_payload, artifact_path=art, shutdown_fn=_shutdown)
    assert shutdown_called["n"] == 1
    assert res["serialization_ok"] is False
    assert res["shutdown_ok"] is True
    assert res["evidence_complete"] is False
    assert res["serialization_error"] is not None


def test_outer_supervisor_rejects_missing_corrupt_nonzero_or_unterminated(tmp_path: Path) -> None:
    missing = reconcile_outer_supervisor_outcome(
        artifact_path=tmp_path / "missing.json",
        process_returncode=0,
        container_terminated=True,
    )
    assert missing["qualification_evidence_complete"] is False
    assert missing["artifact_valid"] is False

    art = tmp_path / "valid.json"
    capture_before_shutdown(_sample_payload(), artifact_path=art, shutdown_fn=lambda: {"shutdown_ok": True})

    bad_rc = reconcile_outer_supervisor_outcome(
        artifact_path=art, process_returncode=1, container_terminated=True
    )
    assert bad_rc["artifact_valid"] is True
    assert bad_rc["process_exit_ok"] is False
    assert bad_rc["qualification_evidence_complete"] is False

    bad_ctr = reconcile_outer_supervisor_outcome(
        artifact_path=art, process_returncode=0, container_terminated=False
    )
    assert bad_ctr["artifact_valid"] is True
    assert bad_ctr["container_cleanup_ok"] is False
    assert bad_ctr["qualification_evidence_complete"] is False
