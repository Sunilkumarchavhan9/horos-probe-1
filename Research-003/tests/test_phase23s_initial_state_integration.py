"""Phase 2.3S regression tests — approved initial-state integration & smoke diagnostic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
    INITIAL_STATE_CONTRACT_VERSION,
    InitialStateContract,
    InitialStateStrategy,
    apply_deterministic_initial_state,
)
from probe1_world_model.phase23s_initial_state_smoke_test import (
    run_initial_state_smoke_test,
)

JOINT_NAMES_9DOF = list(CANONICAL_ARM_JOINT_NAMES) + list(CANONICAL_FINGER_JOINT_NAMES)
_MODAL_APP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"


def _load_modal_sim_app():
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23s", _MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeFranka9:
    def __init__(self, *, corrupt: bool = False) -> None:
        self.data = SimpleNamespace(
            joint_pos=np.zeros((1, 9), dtype=np.float32),
            joint_vel=np.full((1, 9), -3.24, dtype=np.float32),
        )
        self.corrupt = corrupt
        self.writes = 0

    def write_joint_state_to_sim(self, q: Any, dq: Any) -> None:
        self.writes += 1
        q_arr = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        dq_arr = dq.detach().cpu().numpy() if hasattr(dq, "detach") else np.asarray(dq)
        assert q_arr.shape == (1, 9) and dq_arr.shape == (1, 9)
        self.data.joint_pos = q_arr.copy()
        if self.corrupt:
            bad = dq_arr.copy()
            bad[0, 4] = -3.2417
            self.data.joint_vel = bad
        else:
            self.data.joint_vel = dq_arr.copy()


class _FakeSmokeBackend:
    def __init__(self, *, corrupt: bool = False, shutdown_ok: bool = True, timed_out: bool = False) -> None:
        self._franka = _FakeFranka9(corrupt=corrupt)
        self._sim_ctx = SimpleNamespace(reset=lambda: None)
        self.shutdown_ok = shutdown_ok
        self.timed_out = timed_out

    def start(self) -> Dict[str, Any]:
        return {"scene_spec_present": True, "joint_names": JOINT_NAMES_9DOF}

    def shutdown(self) -> Dict[str, Any]:
        return {"shutdown_ok": self.shutdown_ok, "shutdown_timed_out": self.timed_out}


def test_torch_tensor_conversion_preserves_device_and_dtype() -> None:
    torch = pytest.importorskip("torch")
    franka = _FakeFranka9()
    franka.data.joint_pos = torch.zeros((1, 9), dtype=torch.float32)
    franka.data.joint_vel = torch.zeros((1, 9), dtype=torch.float32)

    res = apply_deterministic_initial_state(
        franka=franka,
        joint_names=JOINT_NAMES_9DOF,
        contract=InitialStateContract(strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL, readback_atol=1e-6),
    )
    assert res["applied"] is True
    assert res["state_shape"] == [1, 9]
    assert "float32" in res["state_dtype"]
    assert "float32" in res["vel_dtype"]
    assert res["finger_positions_m"] == pytest.approx([0.04, 0.04], abs=1e-6)
    assert np.allclose(res["validation"]["q_rad"], FRANKA_HOME_Q_RAD, atol=1e-6)


def test_initial_state_smoke_test_gates_and_graceful_pass() -> None:
    unauth = run_initial_state_smoke_test(owner_approved=False, eula_accepted=False)
    assert unauth["status"] == "OWNER_APPROVAL_REQUIRED"
    assert unauth["controller_invocation_count"] == 0
    assert unauth["live_episode_collected"] is False

    rt_ok = {"runtime_verdict": "SIMULATOR_RUNTIME_READY"}
    res = run_initial_state_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report=rt_ok,
        backend=_FakeSmokeBackend(shutdown_ok=True),
    )
    assert res["status"] == "INITIAL_STATE_QUALIFIED"
    assert res["initial_state_contract_version"] == INITIAL_STATE_CONTRACT_VERSION
    assert res["initial_state_applied"] is True
    assert res["initial_state_readback_verified"] is True
    assert res["arm_joint_ids"] == [0, 1, 2, 3, 4, 5, 6]
    assert res["finger_joint_ids"] == [7, 8]
    assert res["dq_rad_s"] == [0.0] * 7
    assert res["finger_positions_m"] == pytest.approx([0.04, 0.04], abs=1e-6)
    assert res["controller_invocation_count"] == 0
    assert res["physics_substeps_executed"] == 0
    assert res["live_episode_collected"] is False
    assert res["training_occurred"] is False
    assert res["persistent_volume_written"] is False
    assert res["shutdown_mode"] == "GRACEFUL"


def test_initial_state_smoke_forced_exit_and_mismatch_fail_closed() -> None:
    rt_ok = {"runtime_verdict": "SIMULATOR_RUNTIME_READY"}
    exits: List[int] = []
    res_forced = run_initial_state_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report=rt_ok,
        backend=_FakeSmokeBackend(shutdown_ok=False, timed_out=True),
        allow_forced_exit=True,
        exit_fn=lambda c: exits.append(c),
    )
    assert exits == [0]
    assert res_forced["status"] == "INITIAL_STATE_QUALIFIED_WITH_FORCED_EXIT"
    assert res_forced["shutdown_mode"] == "FORCED_EXIT"
    assert res_forced["verdicts"]["CLEAN_SHUTDOWN_VERIFIED"] is False

    res_bad = run_initial_state_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report=rt_ok,
        backend=_FakeSmokeBackend(corrupt=True),
    )
    assert res_bad["status"] == "BLOCKED"
    assert res_bad["initial_state_readback_verified"] is False


def test_modal_dispatch_for_phase23_initial_state_smoke_test() -> None:
    mod = _load_modal_sim_app()
    cmd, report_file, env_overrides = mod.build_modal_worker_command(
        job_id="phase23s-init-01",
        job_kind="phase23_initial_state_smoke_test",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
    )
    assert "phase23s_initial_state_smoke_test.py" in " ".join(cmd)
    assert "phase23p_single_episode_collector.py" not in " ".join(cmd)
    assert "phase23o_controller_smoke_test.py" not in " ".join(cmd)
    assert report_file == "phase23_initial_state_smoke_test_inline.json"
    assert env_overrides["ENABLE_CAMERAS"] == "0"
    assert "--allow-forced-exit" in cmd
