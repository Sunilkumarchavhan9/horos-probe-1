"""Phase 2.3H regression tests: stage markers, streaming timeout logs & bounded shutdown."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import modal_sim_app  # noqa: E402
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD  # noqa: E402
from probe1_world_model.phase21_episode_collector import (  # noqa: E402
    IsaacLabFrankaBackend,
    emit_stage_marker,
)


class _FakeCtx:
    def reset(self) -> None:
        pass

    def step(self, render: bool = False) -> None:
        pass

    def stop(self) -> None:
        pass


class _FakeScene:
    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


class _FakeFranka:
    def __init__(self) -> None:
        self.joint_names = [f"panda_joint{i + 1}" for i in range(7)]
        self.data = SimpleNamespace(
            joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
            applied_torque=None,
            computed_torque=None,
        )

    def set_joint_position_target(self, target: List[float]) -> None:
        pass


def test_emit_stage_marker_includes_utc_pid_and_elapsed(capsys: pytest.CaptureFixture[str]) -> None:
    t0 = time.monotonic()
    rec = emit_stage_marker("launcher_start", t0=t0)
    err = capsys.readouterr().err
    assert "[HOROS_STAGE]" in err
    payload = json.loads(err.split("[HOROS_STAGE] ", 1)[1].strip())
    assert payload["stage"] == "launcher_start"
    assert isinstance(payload["pid"], int) and payload["pid"] > 0
    assert "T" in payload["ts_utc"]
    assert payload["elapsed_s"] == rec["elapsed_s"]


def test_bounded_shutdown_handles_normal_exception_timeout_and_repeat() -> None:
    # 1. Normal shutdown + idempotent repeat
    closed = {"count": 0}

    class _NormalApp:
        def close(self) -> None:
            closed["count"] += 1

    b_ok = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": _NormalApp(),
                "sim_ctx": _FakeCtx(),
                "scene": _FakeScene(),
                "franka": _FakeFranka(),
            }
        },
    )
    b_ok.start()
    sd1 = b_ok.shutdown()
    assert sd1["shutdown_ok"] is True
    assert sd1["shutdown_timed_out"] is False
    assert closed["count"] == 1
    sd2 = b_ok.shutdown()
    assert sd2["shutdown_ok"] is True
    assert closed["count"] == 1

    # 2. Exception during close -> shutdown_ok False
    class _BoomApp:
        def close(self) -> None:
            raise RuntimeError("close exploded")

    b_err = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": _BoomApp(),
                "sim_ctx": _FakeCtx(),
                "scene": _FakeScene(),
                "franka": _FakeFranka(),
            }
        },
    )
    b_err.start()
    sd_err = b_err.shutdown()
    assert sd_err["shutdown_ok"] is False
    assert sd_err["shutdown_timed_out"] is False
    assert any("close exploded" in e for e in sd_err["errors"])

    # 3. Hanging close -> bounded timeout, shutdown_ok False, shutdown_timed_out True
    class _HangingApp:
        def close(self) -> None:
            time.sleep(2.0)

    b_hang = IsaacLabFrankaBackend(
        headless=True,
        shutdown_timeout_seconds=0.1,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": _HangingApp(),
                "sim_ctx": _FakeCtx(),
                "scene": _FakeScene(),
                "franka": _FakeFranka(),
            }
        },
    )
    b_hang.start()
    sd_hang = b_hang.shutdown()
    assert sd_hang["shutdown_ok"] is False
    assert sd_hang["shutdown_timed_out"] is True
    assert sd_hang["shutdown_duration_seconds"] < 1.0


def test_streaming_subprocess_preserves_partial_logs_and_last_stage_on_timeout() -> None:
    script = (
        "import sys, time, json; "
        "print('partial_stdout_line', flush=True); "
        "print('[HOROS_STAGE] ' + json.dumps({'stage': 'interactive_scene_start'}), file=sys.stderr, flush=True); "
        "time.sleep(5)"
    )
    res = modal_sim_app._run_phase23_subprocess_streaming(
        cmd=[sys.executable, "-c", script],
        run_cwd=None,
        sub_env=dict(),
        subprocess_timeout=0.4,
    )
    assert res["timed_out"] is True
    assert res["returncode"] == 124
    assert "partial_stdout_line" in res["stdout"]
    assert res["last_stage"] == "interactive_scene_start"
    ok, _ = modal_sim_app.validate_phase23_inline_report(
        modal_sim_app.extract_inline_qualification_report(res["stdout"])
    )
    assert ok is False


def test_neutral_physics_qualification_emits_all_25_substep_markers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    b = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": SimpleNamespace(close=lambda: None),
                "sim_ctx": _FakeCtx(),
                "scene": _FakeScene(),
                "franka": _FakeFranka(),
            }
        },
    )
    qual = b.run_neutral_physics_qualification(control_intervals=5, substeps_per_interval=5)
    err = capsys.readouterr().err
    assert qual["physics_substeps_executed"] == 25
    assert qual["shutdown_info"]["shutdown_ok"] is True
    assert '"stage":"physics_step_1_start"' in err
    assert '"stage":"physics_step_25_done"' in err
    assert '"stage":"shutdown_done"' in err
