from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
SRC_DIR = REPO_ROOT / "Research-003" / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import modal_sim_app  # noqa: E402
import run_phase043_collection as col_runner  # noqa: E402


def test_progress_tracker_records_utc_perf_duration_and_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tracker = col_runner.CollectionProgressTracker(job_id="smoke-diag-01", output_dir=tmp_path)
    tracker.record("franka_body_lookup_start", "ep_0", {"perf_counter_start": 12.345})
    tracker.record("franka_body_lookup_complete", "ep_0", {"duration_ms": 4.2, "success": True})

    prog = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog["job_id"] == "smoke-diag-01"
    assert prog["episode_id"] == "ep_0"
    assert prog["current_stage"] == "franka_body_lookup_complete"
    assert prog["duration_ms"] == 4.2
    assert prog["success"] is True
    assert prog["utc_timestamp"]
    assert isinstance(prog["perf_counter"], float)

    # Simulate an incomplete operation: last _start marker identifies the suspected blocking boundary
    tracker.record("initial_physics_step_start", "ep_0", {"perf_counter_start": 15.0})
    prog2 = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog2["current_stage"] == "initial_physics_step_start"

    err = capsys.readouterr().err
    assert "stage=franka_body_lookup_complete" in err
    assert "duration_ms=4.2" in err
    assert "stage=initial_physics_step_start" in err


def test_diagnostic_smoke_timeout_is_180s_and_pilot_retains_720s(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_smoke = modal_sim_app.main(
        [
            "--job-id",
            "phase043-modal-smoke-04",
            "--job-kind",
            "phase043_smoke_collection",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
        ]
    )
    assert rc_smoke == 0
    smoke_out = json.loads(capsys.readouterr().out)
    assert smoke_out["cost_and_timeout_limitations"]["lifecycle_deadline"]["modal_function_timeout_seconds"] == 900
    assert smoke_out["cost_and_timeout_limitations"]["lifecycle_deadline"]["physics_subprocess_timeout_seconds"] == 180
    assert smoke_out["cost_and_timeout_limitations"]["execution_isolation"]["retries"] == 0

    rc_pilot = modal_sim_app.main(
        [
            "--job-id",
            "phase043-modal-pilot-01",
            "--job-kind",
            "phase043_pilot_collection",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
        ]
    )
    assert rc_pilot == 0
    pilot_out = json.loads(capsys.readouterr().out)
    assert pilot_out["cost_and_timeout_limitations"]["lifecycle_deadline"]["physics_subprocess_timeout_seconds"] == 720
