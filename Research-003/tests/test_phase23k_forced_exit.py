"""Phase 2.3K regression tests: bounded forced exit semantics & honest verdict separation."""

from __future__ import annotations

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
from probe1_world_model.phase21_episode_collector import (  # noqa: E402
    FRANKA_ARM_JOINT_NAMES,
    IsaacLabFrankaBackend,
)
from probe1_world_model.phase23_live_qualification import run_live_qualification  # noqa: E402


class _HangingCloseBackend(IsaacLabFrankaBackend):
    def __init__(self) -> None:
        franka = SimpleNamespace(
            joint_names=list(FRANKA_ARM_JOINT_NAMES) + ["panda_finger_joint1", "panda_finger_joint2"],
            data=SimpleNamespace(
                joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
                joint_vel=np.zeros(7, dtype=np.float64),
                applied_torque=None,
                computed_torque=None,
            ),
            set_joint_position_target=lambda t, joint_ids=None: None,
        )
        scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
        ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: None)
        app = SimpleNamespace(close=lambda: time.sleep(2.0))
        super().__init__(
            headless=True,
            shutdown_timeout_seconds=0.1,
            runtime_hooks={
                "create_runtime": lambda _s: {"sim_app": app, "sim_ctx": ctx, "scene": scene, "franka": franka}
            },
        )


def test_forced_exit_flushes_complete_report_and_never_marks_clean_shutdown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_codes: List[int] = []
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        smoke_control_steps=5,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=_HangingCloseBackend(),
        output_dir=None,
        allow_forced_exit=True,
        exit_fn=lambda code: exit_codes.append(code),
    )
    out = capsys.readouterr().out
    assert exit_codes == [0]
    assert res["status"] == "PHYSICS_QUALIFIED_WITH_FORCED_EXIT"
    assert res["physics_substeps_executed"] == 25
    assert res["verdicts"]["PHYSICS_SMOKE_TEST_READY"] is True
    assert res["verdicts"]["TELEMETRY_LIVE_VERIFIED"] is True
    assert res["verdicts"]["BOUNDED_SHUTDOWN_FORCED_EXIT"] is True
    # Forced exit must NEVER be classified as graceful shutdown!
    assert res["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is False
    assert res["shutdown_info"]["shutdown_ok"] is False

    # Recoverable by parent extractor, AND strict 6/6 validator still rejects it!
    extracted = modal_sim_app.extract_inline_qualification_report(out)
    assert extracted is not None
    assert extracted["status"] == "PHYSICS_QUALIFIED_WITH_FORCED_EXIT"
    assert extracted["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is False
    ok, errs = modal_sim_app.validate_phase23_inline_report(extracted)
    assert ok is False
    assert any("QUALIFIED" in e for e in errs)
    assert any("CLEAN_SHUTDOWN_VERIFIED" in e for e in errs)


def test_without_allow_forced_exit_returns_blocked_and_no_exit_call() -> None:
    exit_codes: List[int] = []
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        smoke_control_steps=5,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=_HangingCloseBackend(),
        output_dir=None,
        allow_forced_exit=False,
        exit_fn=lambda code: exit_codes.append(code),
    )
    assert exit_codes == []
    assert res["status"] == "BLOCKED"
    assert res["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is False
    assert res["verdicts"]["BOUNDED_SHUTDOWN_FORCED_EXIT"] is False
