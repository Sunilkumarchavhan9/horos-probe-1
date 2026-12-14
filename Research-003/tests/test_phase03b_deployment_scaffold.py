"""CPU tests for Phase 0.3B container pins, two-stage runner, and fail-closed smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from probe1_3d.runtime_preflight import PINNED_ISAACLAB_COMMIT
from probe1_3d.sim_assets import FRANKA_PINNED_COMMIT
from probe1_3d.two_stage_runner import (
    PhysicsOnlyPassConfig,
    PhysicsTrajectoryRecord,
    RGBDRenderReplayConfig,
    build_two_stage_execution_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_pins_exact_runtime_versions() -> None:
    dockerfile = REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"
    text = dockerfile.read_text(encoding="utf-8")
    assert "FROM ubuntu:22.04" in text
    assert "python3.11" in text
    assert "torch==2.7.0" in text
    assert "isaacsim[all,extscache]==5.1.0" in text
    assert PINNED_ISAACLAB_COMMIT in text
    assert FRANKA_PINNED_COMMIT in text


def test_bootstrap_script_enforces_preflight_and_smoke_test() -> None:
    script = REPO_ROOT / "Research-003" / "scripts" / "bootstrap_remote_pod.sh"
    text = script.read_text(encoding="utf-8")
    assert "probe1_3d.runtime_preflight" in text
    assert "READY_FOR_SMOKE_TEST" in text
    assert "pytest Research-003/tests" in text
    assert "run_phase03b_smoke_test.py" in text


def test_two_stage_runner_enforces_physics_first_render_second() -> None:
    pass1 = PhysicsOnlyPassConfig()
    assert pass1.cameras_enabled is False
    assert pass1.control_hz == 100
    assert pass1.observation_hz == 20

    with pytest.raises(ValueError, match="cameras_enabled=False"):
        PhysicsOnlyPassConfig(cameras_enabled=True)

    with pytest.raises(ValueError, match="integer multiple"):
        PhysicsOnlyPassConfig(control_hz=100, observation_hz=30)

    with pytest.raises(ValueError, match="cameras_enabled=True"):
        RGBDRenderReplayConfig(cameras_enabled=False)

    with pytest.raises(ValueError, match="accepted physics trajectory"):
        RGBDRenderReplayConfig(require_accepted_physics_trajectory=False)

    pass2 = RGBDRenderReplayConfig()
    rejected = PhysicsTrajectoryRecord(
        episode_id="ep_0001",
        physics_passed=False,
        num_steps=100,
        trajectory_sha256="a" * 64,
        rejection_reason="penetration_limit",
    )
    with pytest.raises(ValueError, match="penetration_limit"):
        build_two_stage_execution_plan(pass1, pass2, rejected)

    accepted = PhysicsTrajectoryRecord(
        episode_id="ep_0002",
        physics_passed=True,
        num_steps=200,
        trajectory_sha256="b" * 64,
    )
    plan = build_two_stage_execution_plan(pass1, pass2, accepted)
    assert plan["architecture"] == "two_stage_physics_first_render_second"
    assert plan["pass1_physics_only"]["cameras_enabled"] is False
    assert plan["pass2_rgbd_replay"]["cameras_enabled"] is True
    assert plan["trajectory"]["episode_id"] == "ep_0002"


def test_smoke_test_script_fails_closed_without_isaaclab_host(tmp_path: Path) -> None:
    import importlib.util

    script_path = REPO_ROOT / "Research-003" / "scripts" / "run_phase03b_smoke_test.py"
    spec = importlib.util.spec_from_file_location("run_phase03b_smoke_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "smoke_out"
    exit_code = mod.main(
        [
            "--isaaclab-repo",
            str(tmp_path / "nonexistent_isaaclab"),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 1
    report = json.loads((out_dir / "phase03b_smoke_test_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "BLOCKED"
    assert report["task_trajectories_recorded"] == 0
    assert report["preflight"]["status"] == "BLOCKED"
