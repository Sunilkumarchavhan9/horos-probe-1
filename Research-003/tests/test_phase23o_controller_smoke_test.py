"""Phase 2.3O regression tests: single-action controller smoke test & dispatch wiring.

Pure CPU tests with mocked simulator objects — NEVER represent live Isaac Sim execution.
"""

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
from probe1_world_model.phase23o_controller_smoke_test import run_controller_smoke_test  # noqa: E402


def _make_smoke_backend(*, with_peg: bool = True, hang_close: bool = False) -> IsaacLabFrankaBackend:
    q_full = np.zeros(9, dtype=np.float32)
    q_full[:7] = FRANKA_HOME_Q_RAD.astype(np.float32)
    franka = SimpleNamespace(
        joint_names=list(FRANKA_ARM_JOINT_NAMES) + ["panda_finger_joint1", "panda_finger_joint2"],
        data=SimpleNamespace(
            joint_pos=q_full,
            joint_vel=np.zeros(9, dtype=np.float32),
            applied_torque=None,
            computed_torque=None,
        ),
        set_joint_position_target=lambda t, joint_ids=None: None,
    )
    peg = (
        SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=np.array([0.50, 0.0, 0.120], dtype=np.float32),
                root_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                root_lin_vel_w=np.zeros(3, dtype=np.float32),
                root_ang_vel_w=np.zeros(3, dtype=np.float32),
            )
        )
        if with_peg
        else None
    )
    cs = SimpleNamespace(data=SimpleNamespace(force_matrix_w=np.zeros((1, 1, 4, 3), dtype=np.float32)))
    ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: None)
    scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    app = SimpleNamespace(close=(lambda: time.sleep(2.0)) if hang_close else (lambda: None))
    return IsaacLabFrankaBackend(
        headless=True,
        shutdown_timeout_seconds=0.1 if hang_close else 5.0,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": app,
                "sim_ctx": ctx,
                "scene": scene,
                "franka": franka,
                "peg": peg,
                "contact_sensor": cs,
            }
        },
    )


def test_controller_smoke_dispatch_and_authorization_gate() -> None:
    cmd, rep_name, _ = modal_sim_app.build_modal_worker_command(
        job_id="p23o-test",
        job_kind="phase23_controller_smoke_test",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T10:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
    )
    assert "phase23o_controller_smoke_test.py" in cmd[1]
    assert "--allow-forced-exit" in cmd
    assert rep_name == "phase23_controller_smoke_test_inline.json"

    unauth = run_controller_smoke_test(owner_approved=False, eula_accepted=False)
    assert unauth["status"] == "OWNER_APPROVAL_REQUIRED"
    assert unauth["verdicts"]["CONTROLLER_ACTION_COMPUTED"] is False


def test_controller_smoke_runs_one_action_and_five_substeps() -> None:
    res = run_controller_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=_make_smoke_backend(with_peg=True, hang_close=False),
    )
    assert res["status"] == "QUALIFIED"
    assert res["controller_invocation_count"] == 1
    assert res["physics_substeps_executed"] == 5
    assert res["action_summary"]["shape"] == [1, 7]
    assert res["live_episode_collected"] is False
    assert res["persistent_volume_written"] is False
    assert res["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is True
    assert res["verdicts"]["BOUNDED_SHUTDOWN_FORCED_EXIT"] is False


def test_controller_smoke_blocks_on_missing_peg_and_separates_forced_exit() -> None:
    res_bad = run_controller_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=_make_smoke_backend(with_peg=False),
    )
    assert res_bad["status"] == "BLOCKED"
    assert res_bad["verdicts"]["CONTROLLER_ACTION_COMPUTED"] is False
    assert "missing_peg_tip_geometry" in (res_bad["failure_error"] or "")

    codes: List[int] = []
    res_fe = run_controller_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=_make_smoke_backend(with_peg=True, hang_close=True),
        allow_forced_exit=True,
        exit_fn=lambda c: codes.append(c),
    )
    assert codes == [0]
    assert res_fe["status"] == "CONTROLLER_SMOKE_QUALIFIED_WITH_FORCED_EXIT"
    assert res_fe["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is False
    assert res_fe["verdicts"]["BOUNDED_SHUTDOWN_FORCED_EXIT"] is True
