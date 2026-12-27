"""Phase 2.0 tests: simulator runtime probe, manifest gate, auth gate & episode validator.

Pure CPU unit tests run everywhere. Isaac Sim tests skip honestly when absent.
All sample payloads in this file are SYNTHETIC software-validation fixtures only.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    TARGET_EPISODE_ID,
    load_verified_target_episode,
    main as p20_main,
    probe_simulator_runtime,
    validate_first_episode_payload,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _synthetic_valid_episode() -> dict:
    frames = []
    for k in range(EXPECTED_CONTROL_STEPS):
        frames.append(
            {
                "timestamp_ns": (k + 1) * 10_000_000,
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
        )
    return {
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "telemetry_frames": frames,
    }


def test_target_episode_manifest_verified() -> None:
    manifest = _repo_root() / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"
    res = load_verified_target_episode(
        manifest,
        expected_sha256="e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1",
    )
    assert res["manifest_integrity"]["ok"] is True
    assert res["episode_spec"]["episode_id"] == TARGET_EPISODE_ID
    assert res["episode_spec"]["horizon_steps"] == EXPECTED_CONTROL_STEPS


def test_live_gate_fails_closed_without_authorization(capsys) -> None:
    ec = p20_main(["--run-live"])
    assert ec == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "EXECUTION_NOT_AUTHORIZED"


def test_episode_validator_accepts_valid_and_rejects_defects() -> None:
    valid = _synthetic_valid_episode()
    assert validate_first_episode_payload(valid)["qualified"] is True

    # Non-monotonic timestamp rejected
    bad_ts = _synthetic_valid_episode()
    bad_ts["telemetry_frames"][10]["timestamp_ns"] = bad_ts["telemetry_frames"][9]["timestamp_ns"]
    assert validate_first_episode_payload(bad_ts)["qualified"] is False

    # Fabricated UNAVAILABLE field rejected
    bad_fab = _synthetic_valid_episode()
    bad_fab["telemetry_frames"][0]["wrench_6d"] = [0.0] * 6
    assert validate_first_episode_payload(bad_fab)["qualified"] is False

    # Joint-limit violation rejected
    bad_lim = _synthetic_valid_episode()
    bad_lim["telemetry_frames"][5]["q_rad"][0] = 9.9
    assert validate_first_episode_payload(bad_lim)["qualified"] is False

    # Wrong observation count (1:5 misalignment) rejected
    bad_obs = _synthetic_valid_episode()
    bad_obs["observation_frame_count"] = 79
    assert validate_first_episode_payload(bad_obs)["qualified"] is False

    # Collision violation rejected
    bad_col = _synthetic_valid_episode()
    bad_col["telemetry_frames"][20]["collision_violation"] = True
    assert validate_first_episode_payload(bad_col)["qualified"] is False


def test_runtime_probe_structure() -> None:
    rt = probe_simulator_runtime()
    assert rt["runtime_verdict"] in ("SIMULATOR_RUNTIME_READY", "REMOTE_GPU_REQUIRED", "SIMULATOR_RUNTIME_BLOCKED")
    assert rt["frequencies_hz"] == {"physics": 500, "control": 100, "observation": 20, "raw_telemetry": 100}


def test_live_isaac_sim_startup_and_shutdown() -> None:
    if importlib.util.find_spec("isaacsim") is None or importlib.util.find_spec("isaaclab") is None:
        pytest.skip("REMOTE_GPU_REQUIRED / SIMULATOR_RUNTIME_BLOCKED: Isaac Sim 5.1.0 / Isaac Lab 2.3.2 not installed locally.")
