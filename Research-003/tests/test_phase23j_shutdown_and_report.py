"""Phase 2.3J regression tests: Strategy B shutdown & trailing-log-safe report extraction."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import modal_sim_app  # noqa: E402
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD  # noqa: E402
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend  # noqa: E402


def _make_report(*, status: str = "QUALIFIED", clean_shutdown: bool = True, substeps: int = 25) -> dict:
    return {
        "status": status,
        "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
        "task_controller_invoked": False,
        "physics_substeps_executed": substeps,
        "shutdown_info": {"shutdown_ok": clean_shutdown},
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": True,
            "FRANKA_BACKEND_READY": True,
            "PHYSICS_SMOKE_TEST_READY": True,
            "TELEMETRY_LIVE_VERIFIED": True,
            "CLEAN_SHUTDOWN_VERIFIED": clean_shutdown,
        },
    }


def test_default_shutdown_strategy_b_skips_sim_ctx_stop_and_closes_app() -> None:
    events: List[str] = []
    ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: events.append("stop"))
    app = SimpleNamespace(close=lambda: events.append("close"))
    franka = SimpleNamespace(
        joint_names=[f"panda_joint{i + 1}" for i in range(7)],
        data=SimpleNamespace(
            joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
        ),
    )
    b = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={"create_runtime": lambda _s: {"sim_app": app, "sim_ctx": ctx, "scene": None, "franka": franka}},
    )
    assert b.call_sim_ctx_stop is False
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is True
    assert sd["stop_duration_seconds"] is None
    assert sd["close_duration_seconds"] is not None
    assert events == ["close"]


def test_strategy_b_close_timeout_and_exception_fail_closed() -> None:
    app_hang = SimpleNamespace(close=lambda: time.sleep(2.0))
    franka = SimpleNamespace(
        joint_names=[f"panda_joint{i + 1}" for i in range(7)],
        data=SimpleNamespace(joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(), joint_vel=np.zeros(7)),
    )
    b_hang = IsaacLabFrankaBackend(
        headless=True,
        shutdown_timeout_seconds=0.1,
        runtime_hooks={"create_runtime": lambda _s: {"sim_app": app_hang, "sim_ctx": SimpleNamespace(stop=lambda: None), "scene": None, "franka": franka}},
    )
    b_hang.start()
    sd = b_hang.shutdown()
    assert sd["shutdown_ok"] is False
    assert sd["shutdown_timed_out"] is True

    app_err = SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("close boom")))
    b_err = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={"create_runtime": lambda _s: {"sim_app": app_err, "sim_ctx": None, "scene": None, "franka": franka}},
    )
    b_err.start()
    sd2 = b_err.shutdown()
    assert sd2["shutdown_ok"] is False
    assert any("close boom" in e for e in sd2["errors"])


def test_extract_report_survives_banner_noise_and_trailing_kit_warnings() -> None:
    report = _make_report(status="BLOCKED", clean_shutdown=False, substeps=25)
    stdout = (
        "[INFO][AppLauncher]: Loading experience file: /opt/IsaacLab/apps/isaaclab.python.headless.kit\n"
        '{"unrelated": "fragment", "status": "ok"}\n'
        + json.dumps(report, indent=2)
        + "\n2026-12-28T08:52:05Z [Warning] [omni.physx.plugin] USD stage detach not called!\n"
        "2026-12-28T08:52:05Z [Warning] [carb] Recursive unloadAllPlugins() detected!\n"
    )
    extracted = modal_sim_app.extract_inline_qualification_report(stdout)
    assert extracted == report
    # Parser recovers the real BLOCKED report, validator MUST still reject it!
    ok, errs = modal_sim_app.validate_phase23_inline_report(extracted)
    assert ok is False
    assert any("status" in e for e in errs)
    assert any("CLEAN_SHUTDOWN_VERIFIED" in e for e in errs)


def test_extract_report_ignores_non_schema_json_and_handles_missing_or_malformed() -> None:
    assert modal_sim_app.extract_inline_qualification_report('{"foo": "bar"}') is None
    assert modal_sim_app.extract_inline_qualification_report('{"status": "QUALIFIED"}') is None
    assert modal_sim_app.extract_inline_qualification_report("{broken") is None
    assert modal_sim_app.extract_inline_qualification_report("") is None
