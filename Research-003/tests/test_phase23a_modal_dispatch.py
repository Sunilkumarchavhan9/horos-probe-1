"""Phase 2.3A tests: Modal dispatch wiring, neutral physics-only backend & approval gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import modal_sim_app  # noqa: E402
from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)
from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    NvidiaEulaAcceptanceRecord,
    plan_or_validate_modal_job,
)
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend  # noqa: E402
from probe1_world_model.phase23_live_qualification import run_live_qualification  # noqa: E402


class _DummyApp:
    def close(self) -> None:
        self.closed = True


class _DummyCtx:
    def __init__(self, fail_at: int | None = None) -> None:
        self.steps = 0
        self.stopped = False
        self.fail_at = fail_at

    def reset(self) -> None:
        pass

    def step(self) -> None:
        if self.fail_at is not None and self.steps == self.fail_at:
            raise RuntimeError("boom")
        self.steps += 1

    def stop(self) -> None:
        self.stopped = True


class _DummyScene:
    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


class _DummyFranka:
    def __init__(self) -> None:
        self.joint_names = [f"panda_joint{i + 1}" for i in range(7)]
        self.targets: List[List[float]] = []
        self.data = SimpleNamespace(
            joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
            applied_torque=None,
            computed_torque=None,
        )

    def set_joint_position_target(self, target: List[float]) -> None:
        self.targets.append(list(target))


def test_build_modal_worker_command_dispatches_phase23_and_rejects_unknown() -> None:
    cmd, report_name, env = modal_sim_app.build_modal_worker_command(
        job_id="p23a-test",
        job_kind="phase23_live_qualification",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-27T11:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
    )
    assert "phase23_live_qualification.py" in cmd[1]
    assert "--output-dir" not in cmd
    assert "run_phase03b_smoke_test.py" not in " ".join(cmd)
    assert "run_phase03g_qualification.py" not in " ".join(cmd)
    assert report_name == "phase23_live_qualification_inline.json"
    assert env["ENABLE_CAMERAS"] == "0"

    with pytest.raises(ValueError, match="Unsupported job_kind"):
        modal_sim_app.build_modal_worker_command(
            job_id="bad",
            job_kind="totally_unknown_job",
            isaaclab_repo="/opt/IsaacLab",
            output_dir="",
            approver_identity="owner",
            eula_accepted_at="2026-12-27T11:00:00Z",
            eula_version="v1",
            eula_source="cli",
        )


def test_neutral_physics_qualification_skips_controller_and_runs_25_substeps(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_controller(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("FrankaPegInHoleController.compute_step MUST NOT be called in Phase 2.3A!")

    monkeypatch.setattr(FrankaPegInHoleController, "compute_step", _forbid_controller, raising=False)

    holder: Dict[str, Any] = {}

    def _create(_spec: Any) -> Dict[str, Any]:
        app = _DummyApp()
        ctx = _DummyCtx()
        scene = _DummyScene()
        franka = _DummyFranka()
        holder.update({"app": app, "ctx": ctx})
        return {"sim_app": app, "sim_ctx": ctx, "scene": scene, "franka": franka}

    backend = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks={"create_runtime": _create})
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        smoke_control_steps=5,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=backend,
        output_dir=None,
    )
    assert res["status"] == "QUALIFIED"
    assert res["task_controller_invoked"] is False
    assert res["physics_substeps_executed"] == 25
    assert holder["ctx"].steps == 25
    assert holder["ctx"].stopped is True
    assert holder["app"].closed is True
    assert res["persistent_volume_written"] is False
    assert res["live_episode_collected"] is False
    assert res["training_occurred"] is False
    for fr in res["smoke_frames"]:
        assert len(fr["q_rad"]) == 7 and all(np.isfinite(fr["q_rad"]))
        assert len(fr["dq_rad_s"]) == 7 and all(np.isfinite(fr["dq_rad_s"]))


def test_neutral_physics_qualification_shuts_down_on_failure() -> None:
    holder: Dict[str, Any] = {}

    def _create(_spec: Any) -> Dict[str, Any]:
        app = _DummyApp()
        ctx = _DummyCtx(fail_at=3)
        holder.update({"app": app, "ctx": ctx})
        return {"sim_app": app, "sim_ctx": ctx, "scene": _DummyScene(), "franka": _DummyFranka()}

    backend = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks={"create_runtime": _create})
    with pytest.raises(RuntimeError, match="boom"):
        backend.run_neutral_physics_qualification(control_intervals=5, substeps_per_interval=5)
    assert holder["ctx"].stopped is True
    assert holder["app"].closed is True


def test_approval_gates_preserve_remote_write_isolation() -> None:
    # Missing approval prevents live dispatch
    cfg = ModalJobConfig(job_id="p23a-unauth", job_kind="phase23_live_qualification", dry_run=False)
    with pytest.raises(PermissionError):
        plan_or_validate_modal_job(cfg, ModalSimInfraConfig(dry_run=False))

    # Inline-only qualification passes without approve_remote_artifact_write
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="owner",
        accepted_at_utc="2026-12-27T11:00:00Z",
    )
    gate_inline = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=False,
        approver_identity="owner",
        eula_record=eula,
    )
    cfg_ok = ModalJobConfig(
        job_id="p23a-inline",
        job_kind="phase23_live_qualification",
        dry_run=False,
        approval=gate_inline,
    )
    plan = plan_or_validate_modal_job(cfg_ok, ModalSimInfraConfig(dry_run=False))
    assert plan["status"] == "AUTHORIZED_FOR_MODAL_DISPATCH"
    # HumanApprovalGate globally remains strict for other jobs
    with pytest.raises(PermissionError):
        gate_inline.require_all_live_approvals()


def test_modal_dry_run_reports_zero_spend_and_no_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    ec = modal_sim_app.main(["--job-id", "phase23a-dry-run", "--job-kind", "phase23_live_qualification"])
    assert ec == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DRY_RUN_ONLY"
    assert out["gpu_provisioned"] is False
    assert out["remote_image_built"] is False
    assert out["isaac_sim_executed"] is False
    assert out["credits_spent"] == 0.0
    assert out["cost_and_timeout_limitations"]["is_hard_billing_cap"] is False
    assert out["job_config"]["max_duration_seconds"] == 900
