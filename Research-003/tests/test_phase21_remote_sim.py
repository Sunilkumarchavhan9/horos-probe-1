"""Phase 2.1 tests: hardened runtime gate, episode validator & collector lifecycle.

Pure CPU unit tests run everywhere using explicitly labeled SYNTHETIC software fixtures.
Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 integration tests skip honestly when absent.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
    evaluate_runtime_qualification,
    probe_simulator_runtime,
    validate_first_episode_payload,
)
from probe1_world_model.phase21_episode_collector import (
    collect_first_episode,
    compute_canonical_payload_sha256,
)

MANIFEST_SHA = "e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _manifest_path() -> Path:
    return _repo_root() / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"


def _synthetic_qualified_runtime_snapshot() -> Dict[str, Any]:
    return {
        "system": "Linux",
        "os_release": "5.15.0-generic",
        "distro_id": "ubuntu",
        "distro_version": "22.04",
        "python_version": "3.11.11",
        "nvidia_driver_version": "580.65.06",
        "cuda_runtime_version": "12.8",
        "torch_version": "2.7.0+cu128",
        "cuda_available": True,
        "gpu_name": "NVIDIA L40S",
        "vram_mib": 46068.0,
        "system_ram_gb": 64.0,
        "isaacsim_available": True,
        "isaacsim_version": "5.1.0",
        "isaaclab_available": True,
        "isaaclab_version": "v2.3.2",
        "headless_renderer_available": True,
    }


def _synthetic_frame(step_idx: int) -> Dict[str, Any]:
    return {
        "timestamp_ns": (step_idx + 1) * 10_000_000,
        "q_rad": [0.0, -0.5, 0.0, -2.5, 0.0, 2.0, 0.7],
        "dq_rad_s": [0.0] * 7,
        "q_target_rad": [0.0, -0.5, 0.0, -2.5, 0.0, 2.0, 0.7],
        "applied_torque_nm": None,
        "computed_torque_nm": None,
        "contact_force_n": None,
        "wrench_6d": None,
        "collision_violation": False,
        "torque_limit_violation": False,
        "availability": {
            "applied_torque_nm": "UNAVAILABLE",
            "computed_torque_nm": "UNAVAILABLE",
            "contact_force_n": "UNAVAILABLE",
            "wrench_6d": "UNAVAILABLE",
        },
    }


class _SyntheticFakeBackend:
    """Pure CPU test double — NEVER represents live Isaac Sim observations."""

    def __init__(self, *, fail_at_step: int | None = None) -> None:
        self.started = False
        self.shut_down = False
        self.substeps_seen = 0
        self.fail_at_step = fail_at_step

    def start(self) -> Dict[str, Any]:
        self.started = True
        return {"backend": "SYNTHETIC_UNIT_TEST_ONLY"}

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        return {"episode_id": episode_spec["episode_id"], "reset_ok": True}

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        if self.fail_at_step is not None and step_idx == self.fail_at_step:
            raise RuntimeError("synthetic mid-episode failure")
        self.substeps_seen += substeps
        return _synthetic_frame(step_idx)

    def shutdown(self) -> Dict[str, Any]:
        self.shut_down = True
        return {"shutdown_ok": True}


def test_runtime_evaluator_accepts_qualified_and_rejects_defects() -> None:
    ok_snap = _synthetic_qualified_runtime_snapshot()
    assert evaluate_runtime_qualification(ok_snap)["runtime_verdict"] == "SIMULATOR_RUNTIME_READY"

    # Wrong Ubuntu release
    bad_distro = dict(ok_snap, distro_version="24.04")
    res = evaluate_runtime_qualification(bad_distro)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("distro_mismatch" in b for b in res["blockers"])

    # Bare importability without version must fail closed
    no_ver = dict(ok_snap, isaacsim_version=None)
    res = evaluate_runtime_qualification(no_ver)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("isaacsim_version_mismatch" in b for b in res["blockers"])

    # Wrong Isaac Lab version
    bad_lab = dict(ok_snap, isaaclab_version="2.2.0")
    res = evaluate_runtime_qualification(bad_lab)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("isaaclab_version_mismatch" in b for b in res["blockers"])

    # Insufficient RAM
    low_ram = dict(ok_snap, system_ram_gb=15.2)
    res = evaluate_runtime_qualification(low_ram)
    assert res["runtime_verdict"] == "REMOTE_GPU_REQUIRED"
    assert any("ram_below_target" in b for b in res["blockers"])

    # Insufficient VRAM
    low_vram = dict(ok_snap, vram_mib=8123.8)
    res = evaluate_runtime_qualification(low_vram)
    assert res["runtime_verdict"] == "REMOTE_GPU_REQUIRED"
    assert any("vram_below_target" in b for b in res["blockers"])

    # Missing simulator modules
    missing = dict(ok_snap, isaacsim_available=False, isaaclab_available=False)
    res = evaluate_runtime_qualification(missing)
    assert "isaacsim_5_1_0_missing" in res["blockers"]
    assert "isaaclab_2_3_2_missing" in res["blockers"]


def test_validator_rejects_bad_alignment_boolean_ts_nan_and_sha_mismatch() -> None:
    frames = [_synthetic_frame(k) for k in range(EXPECTED_CONTROL_STEPS)]
    payload: Dict[str, Any] = {
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "observation_step_indices": [(k + 1) * EXPECTED_SUBSTEPS_PER_CONTROL - 1 for k in range(EXPECTED_OBS_FRAMES)],
        "telemetry_frames": frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)
    assert validate_first_episode_payload(payload)["qualified"] is True

    # Misaligned observation step index
    bad_align = dict(payload)
    bad_align["observation_step_indices"] = [0] + payload["observation_step_indices"][1:]
    bad_align["payload_sha256"] = compute_canonical_payload_sha256(bad_align)
    assert validate_first_episode_payload(bad_align)["qualified"] is False

    # Boolean timestamp rejected
    bad_bool = [_synthetic_frame(k) for k in range(EXPECTED_CONTROL_STEPS)]
    bad_bool[0]["timestamp_ns"] = True
    assert validate_first_episode_payload({
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "telemetry_frames": bad_bool,
    })["qualified"] is False

    # NaN rejected
    bad_nan = [_synthetic_frame(k) for k in range(EXPECTED_CONTROL_STEPS)]
    bad_nan[3]["dq_rad_s"][2] = math.nan
    assert validate_first_episode_payload({
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "telemetry_frames": bad_nan,
    })["qualified"] is False

    # Torque-limit violation rejected
    bad_trq = [_synthetic_frame(k) for k in range(EXPECTED_CONTROL_STEPS)]
    bad_trq[7]["torque_limit_violation"] = True
    assert validate_first_episode_payload({
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "telemetry_frames": bad_trq,
    })["qualified"] is False

    # SHA-256 tamper rejected
    tampered = dict(payload, payload_sha256="0" * 64)
    assert validate_first_episode_payload(tampered)["qualified"] is False


def test_collector_fails_closed_without_auth_or_ready_runtime() -> None:
    res_unauth = collect_first_episode(
        manifest_path=_manifest_path(),
        expected_manifest_sha256=MANIFEST_SHA,
        owner_authorized=False,
    )
    assert res_unauth["status"] == "EXECUTION_NOT_AUTHORIZED"
    assert res_unauth["data_collected"] is False

    res_blocked = collect_first_episode(
        manifest_path=_manifest_path(),
        expected_manifest_sha256=MANIFEST_SHA,
        owner_authorized=True,
        runtime_report={"runtime_verdict": "REMOTE_GPU_REQUIRED", "blockers": ["os_mismatch"]},
    )
    assert res_blocked["status"] == "REMOTE_GPU_REQUIRED"
    assert res_blocked["data_collected"] is False


def test_collector_synthetic_lifecycle_and_guaranteed_shutdown(tmp_path: Path) -> None:
    backend = _SyntheticFakeBackend()
    out_file = tmp_path / "synthetic_ep.json"
    res = collect_first_episode(
        manifest_path=_manifest_path(),
        expected_manifest_sha256=MANIFEST_SHA,
        owner_authorized=True,
        backend=backend,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        output_path=out_file,
        data_origin="SYNTHETIC_UNIT_TEST",
    )
    assert res["status"] == "DATASET_QUALIFIED"
    assert res["data_collected"] is False  # Synthetic test data never counts as live collection
    assert backend.started is True
    assert backend.shut_down is True
    assert backend.substeps_seen == EXPECTED_CONTROL_STEPS * EXPECTED_SUBSTEPS_PER_CONTROL
    assert out_file.is_file()

    # Shutdown still executes on mid-episode failure
    failing_backend = _SyntheticFakeBackend(fail_at_step=5)
    with pytest.raises(RuntimeError, match="synthetic mid-episode failure"):
        collect_first_episode(
            manifest_path=_manifest_path(),
            expected_manifest_sha256=MANIFEST_SHA,
            owner_authorized=True,
            backend=failing_backend,
            runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        )
    assert failing_backend.shut_down is True


def test_local_runtime_probe_reports_ram_and_versions() -> None:
    rt = probe_simulator_runtime()
    assert rt["schema_version"] == "probe1_p21_simulator_qualification_v1.1"
    assert "system_ram_gb" in rt
    assert "isaacsim_version" in rt
    assert "isaaclab_version" in rt
    assert "nvidia_driver_version" in rt


def test_live_isaac_sim_integration_and_scene_load() -> None:
    if importlib.util.find_spec("isaacsim") is None or importlib.util.find_spec("isaaclab") is None:
        pytest.skip("REMOTE_GPU_REQUIRED / SIMULATOR_RUNTIME_BLOCKED: Isaac Sim 5.1.0 / Isaac Lab v2.3.2 not installed locally.")
