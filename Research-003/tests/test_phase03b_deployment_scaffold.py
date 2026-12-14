"""CPU tests for Phase 0.3B.0 Modal infra, approval gates, two-stage runner, and smoke test."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.modal_sim_infra import (
    MODAL_DATASET_OUTPUT_DIR,
    MODAL_GPU_TYPE,
    MODAL_MEMORY_MIB,
    MODAL_NGC_SECRET_NAME,
    MODAL_SMOKE_TEST_REPORT_DIR,
    PINNED_ISAACLAB_VERSION,
    PINNED_ISAACSIM_VERSION,
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    build_runtime_gpu_attestation,
    plan_or_validate_modal_job,
    redact_secrets,
)
from probe1_3d.runtime_preflight import PINNED_ISAACLAB_COMMIT
from probe1_3d.sim_assets import FRANKA_PINNED_COMMIT
from probe1_3d.two_stage_runner import (
    PhysicsOnlyPassConfig,
    PhysicsTrajectoryRecord,
    RGBDRenderReplayConfig,
    build_two_stage_execution_plan,
    execute_pass1_physics_only,
    execute_pass2_rgbd_replay,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, mod_name: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dockerfile_pins_versions_and_no_auto_eula() -> None:
    dockerfile = REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"
    text = dockerfile.read_text(encoding="utf-8")
    assert "FROM ubuntu:22.04" in text
    assert "python3.11" in text
    assert "torch==2.7.0" in text
    assert "isaacsim[all,extscache]==5.1.0" in text
    assert PINNED_ISAACLAB_COMMIT in text
    assert FRANKA_PINNED_COMMIT in text
    assert "ACCEPT_EULA=Y" not in text
    assert "OMNI_KIT_ACCEPT_EULA=YES" not in text


def test_bootstrap_script_enforces_preflight_blocking_reasons_and_gates() -> None:
    script = REPO_ROOT / "Research-003" / "scripts" / "bootstrap_remote_pod.sh"
    text = script.read_text(encoding="utf-8")
    assert "probe1_3d.runtime_preflight" in text
    assert "READY_FOR_SMOKE_TEST" in text
    assert "blocking_reasons" in text
    assert 'payload.get("blockers"' not in text
    assert "--accept-nvidia-eula" in text
    assert "--execute" in text
    assert "pytest Research-003/tests" in text
    assert "run_phase03b_smoke_test.py" in text


def test_modal_infra_config_offline_and_dry_run_default() -> None:
    cfg = ModalSimInfraConfig()
    assert cfg.gpu_type == MODAL_GPU_TYPE == "L40S"
    assert cfg.memory_mib >= 32768
    assert cfg.dry_run is True
    assert cfg.smoke_test_report_dir == MODAL_SMOKE_TEST_REPORT_DIR
    assert cfg.dataset_output_dir == MODAL_DATASET_OUTPUT_DIR
    assert cfg.smoke_test_report_dir != cfg.dataset_output_dir
    assert cfg.ngc_secret_name == MODAL_NGC_SECRET_NAME

    pins = cfg.pinned_versions()
    assert pins["isaacsim_version"] == PINNED_ISAACSIM_VERSION == "5.1.0"
    assert pins["isaaclab_version"] == PINNED_ISAACLAB_VERSION == "v2.3.2"
    assert pins["isaaclab_commit"] == PINNED_ISAACLAB_COMMIT
    assert pins["franka_commit"] == FRANKA_PINNED_COMMIT

    job = ModalJobConfig(job_id="smoke-001", job_kind="smoke_test")
    assert job.dry_run is True
    plan = plan_or_validate_modal_job(job, cfg)
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["dry_run"] is True
    assert plan["gpu_provisioned"] is False
    assert plan["remote_image_built"] is False
    assert plan["isaac_sim_executed"] is False
    assert plan["credits_spent"] == 0.0

    with pytest.raises(ValueError, match="L40S"):
        ModalSimInfraConfig(gpu_type="A100")
    with pytest.raises(ValueError, match="32768"):
        ModalSimInfraConfig(memory_mib=16384)


def test_modal_explicit_human_approval_gates() -> None:
    infra_live = ModalSimInfraConfig(dry_run=False)
    unapproved = HumanApprovalGate()
    job_live = ModalJobConfig(
        job_id="smoke-live-001",
        job_kind="smoke_test",
        dry_run=False,
        approval=unapproved,
    )
    with pytest.raises(PermissionError, match="approver_identity"):
        plan_or_validate_modal_job(job_live, infra_live)

    partial = HumanApprovalGate(
        nvidia_eula_accepted=False,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Sunil Kumar Chavhan",
    )
    with pytest.raises(PermissionError, match="nvidia_eula_accepted"):
        partial.require_for_action("paid_execute")

    full = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Sunil Kumar Chavhan",
    )
    authorized = plan_or_validate_modal_job(
        ModalJobConfig(job_id="smoke-live-002", job_kind="smoke_test", dry_run=False, approval=full),
        infra_live,
    )
    assert authorized["status"] == "AUTHORIZED_FOR_MODAL_DISPATCH"
    assert authorized["dry_run"] is False


def test_modal_cli_defaults_to_dry_run_and_blocks_unapproved_execute(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script_module("Research-003/scripts/modal_sim_app.py", "modal_sim_app")

    rc_default = mod.main([])
    assert rc_default == 0
    out_default = json.loads(capsys.readouterr().out)
    assert out_default["status"] == "DRY_RUN_ONLY"
    assert out_default["gpu_provisioned"] is False

    rc_blocked = mod.main(["--execute"])
    assert rc_blocked == 1
    out_blocked = json.loads(capsys.readouterr().out)
    assert out_blocked["status"] == "BLOCKED"


def test_secret_redaction_and_attestation() -> None:
    payload = {
        "NGC_API_KEY": "nvapi-secret-value-12345678",
        "headers": {"Authorization": "Bearer supersecret_token_999"},
        "nested": [{"api_key": "abc", "note": "safe value"}],
    }
    redacted = redact_secrets(payload)
    assert redacted["NGC_API_KEY"] == "[REDACTED]"
    assert redacted["headers"]["Authorization"] == "[REDACTED]"
    assert redacted["nested"][0]["api_key"] == "[REDACTED]"
    assert redacted["nested"][0]["note"] == "safe value"

    att = build_runtime_gpu_attestation(
        gpu_name="NVIDIA L40S",
        gpu_vram_mib=46068,
        nvidia_driver_version="580.65.06",
        cuda_available=True,
        vulkan_icd_present=False,
        headless_rgbd_verified=False,
    )
    assert att["observed_runtime"]["gpu_name"] == "NVIDIA L40S"
    assert att["observed_runtime"]["headless_rgbd_verified"] is False
    assert "Vulkan" in att["modal_rendering_caveat"]


def test_two_stage_runner_enforces_integrity_restoration_and_alignment() -> None:
    pass1 = PhysicsOnlyPassConfig()
    pass2 = RGBDRenderReplayConfig()
    assert pass1.cameras_enabled is False
    assert pass1.decimation_ratio == 5

    with pytest.raises(ValueError, match="cameras_enabled=False"):
        PhysicsOnlyPassConfig(cameras_enabled=True)
    with pytest.raises(ValueError, match="integer multiple"):
        PhysicsOnlyPassConfig(control_hz=100, observation_hz=30)
    with pytest.raises(ValueError, match="cameras_enabled=True"):
        RGBDRenderReplayConfig(cameras_enabled=False)
    with pytest.raises(ValueError, match="accepted physics trajectory"):
        RGBDRenderReplayConfig(require_accepted_physics_trajectory=False)
    with pytest.raises(ValueError, match="state restoration"):
        RGBDRenderReplayConfig(require_state_restoration_check=False)

    valid_sha = "a" * 64
    init_sha = "b" * 64

    rejected = PhysicsTrajectoryRecord(
        episode_id="ep_0001",
        physics_passed=False,
        num_steps=100,
        trajectory_sha256=valid_sha,
        initial_state_sha256=init_sha,
        rejection_reason="penetration_limit",
    )
    with pytest.raises(ValueError, match="penetration_limit"):
        build_two_stage_execution_plan(pass1, pass2, rejected)

    missing_init = PhysicsTrajectoryRecord(
        episode_id="ep_0002",
        physics_passed=True,
        num_steps=100,
        trajectory_sha256=valid_sha,
        initial_state_sha256=None,
    )
    with pytest.raises(ValueError, match="initial_state_sha256"):
        build_two_stage_execution_plan(pass1, pass2, missing_init)

    bad_hex = PhysicsTrajectoryRecord(
        episode_id="ep_0003",
        physics_passed=True,
        num_steps=100,
        trajectory_sha256="z" * 64,
        initial_state_sha256=init_sha,
    )
    with pytest.raises(ValueError, match="trajectory_sha256"):
        build_two_stage_execution_plan(pass1, pass2, bad_hex)

    misaligned_steps = PhysicsTrajectoryRecord(
        episode_id="ep_0004",
        physics_passed=True,
        num_steps=103,
        trajectory_sha256=valid_sha,
        initial_state_sha256=init_sha,
    )
    with pytest.raises(ValueError, match="decimation ratio"):
        build_two_stage_execution_plan(pass1, pass2, misaligned_steps)

    accepted = PhysicsTrajectoryRecord(
        episode_id="ep_0005",
        physics_passed=True,
        num_steps=200,
        trajectory_sha256=valid_sha,
        initial_state_sha256=init_sha,
        seed=42,
    )
    plan = build_two_stage_execution_plan(pass1, pass2, accepted)
    assert plan["architecture"] == "two_stage_physics_first_render_second"
    assert plan["execution_mode"] == "STATIC_PLAN_ONLY"
    assert plan["live_simulator_executed"] is False
    assert plan["alignment_contract"]["expected_camera_frames"] == 40
    assert plan["alignment_contract"]["seed_preserved"] == 42

    with pytest.raises(NotImplementedError, match="NOT_IMPLEMENTED"):
        execute_pass1_physics_only()
    with pytest.raises(NotImplementedError, match="NOT_IMPLEMENTED"):
        execute_pass2_rgbd_replay()


def test_smoke_test_script_fails_closed_and_never_fabricates_readings(tmp_path: Path) -> None:
    script_text = (REPO_ROOT / "Research-003" / "scripts" / "run_phase03b_smoke_test.py").read_text(
        encoding="utf-8"
    )
    assert "np.zeros((6,))" not in script_text
    assert "np.zeros((64, 3))" not in script_text
    assert "NOT_IMPLEMENTED" in script_text

    mod = _load_script_module("Research-003/scripts/run_phase03b_smoke_test.py", "run_phase03b_smoke_test")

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

    # Camera validator rejects missing or non-finite buffers and accepts valid 320x180 frames.
    empty_cam = SimpleNamespace(data=SimpleNamespace(output={}))
    res_empty = mod._validate_camera_frame(empty_cam, 180, 320)
    assert res_empty["passed"] is False
    assert res_empty["status"] == "UNAVAILABLE"

    nan_cam = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.ones((180, 320, 3), dtype=np.float32),
                "distance_to_image_plane": np.full((180, 320), np.nan, dtype=np.float32),
            }
        )
    )
    res_nan = mod._validate_camera_frame(nan_cam, 180, 320)
    assert res_nan["passed"] is False
    assert res_nan["depth_finite"] is False

    good_cam = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.ones((180, 320, 3), dtype=np.float32),
                "distance_to_image_plane": np.ones((180, 320), dtype=np.float32),
            }
        )
    )
    res_good = mod._validate_camera_frame(good_cam, 180, 320)
    assert res_good["passed"] is True
    assert res_good["status"] == "PASSED"
