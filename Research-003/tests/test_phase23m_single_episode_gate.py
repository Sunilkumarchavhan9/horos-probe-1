"""Phase 2.3M regression tests: single-episode gate, atomic persistence & controller API check.

Pure CPU software-validation tests using explicitly labeled SYNTHETIC fixtures only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_3d.franka_peginhole_controller import FrankaPegInHoleController
from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
)
from probe1_world_model.phase21_episode_collector import compute_canonical_payload_sha256
from probe1_world_model.phase23m_single_episode_gate import (
    SingleEpisodeGateConfig,
    evaluate_single_episode_authorization,
    verify_controller_entrypoint,
    write_and_verify_episode_atomically,
)


def _synthetic_episode_payload() -> Dict[str, Any]:
    frames = [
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
        for k in range(EXPECTED_CONTROL_STEPS)
    ]
    payload: Dict[str, Any] = {
        "data_origin": "SYNTHETIC_UNIT_TEST",
        "episode_id": TARGET_EPISODE_ID,
        "observation_frame_count": EXPECTED_OBS_FRAMES,
        "observation_step_indices": [(k + 1) * EXPECTED_SUBSTEPS_PER_CONTROL - 1 for k in range(EXPECTED_OBS_FRAMES)],
        "telemetry_frames": frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)
    return payload


def test_single_episode_gate_verifies_canonical_manifest_and_blocks_without_auth() -> None:
    cfg = SingleEpisodeGateConfig()
    res = evaluate_single_episode_authorization(cfg)
    assert res["status"] == "EXECUTION_NOT_AUTHORIZED"
    assert res["episode_id"] == TARGET_EPISODE_ID
    assert res["episode_spec"]["horizon_steps"] == 400
    assert res["episode_spec"]["seed"] == 3402026
    assert res["training_permitted"] == 0
    assert res["approve_remote_artifact_write"] is False
    assert res["data_collected"] is False

    # Unknown episode rejected
    with pytest.raises(ValueError, match="Expected exactly 1 episode"):
        SingleEpisodeGateConfig(episode_id="does_not_exist").validate()

    # Step-count mismatch rejected
    with pytest.raises(ValueError, match="horizon_steps"):
        SingleEpisodeGateConfig(expected_horizon_steps=100).validate()

    # Non-zero training_permitted rejected
    with pytest.raises(PermissionError, match="TRAINING_PERMITTED"):
        SingleEpisodeGateConfig(training_permitted=1).validate()


def test_controller_entrypoint_audit_detects_real_smoke25_api() -> None:
    ctrl = FrankaPegInHoleController()
    assert verify_controller_entrypoint(ctrl) == "compute_action"
    # Document the real audit finding: compute_step does NOT exist on Smoke-25 controller
    assert not hasattr(ctrl, "compute_step")

    with pytest.raises(RuntimeError, match="neither 'compute_action' nor 'compute_safe_action'"):
        verify_controller_entrypoint(object())


def test_atomic_episode_write_verifies_readback_and_prevents_duplicates(tmp_path: Path) -> None:
    target = tmp_path / "p16_nominal_approach_00.json"
    payload = _synthetic_episode_payload()
    meta = write_and_verify_episode_atomically(payload, target)
    assert meta["episode_serialized"] is True
    assert meta["episode_validated"] is True
    assert meta["episode_persisted"] is True
    assert meta["episode_independently_readable"] is True
    assert target.is_file()

    # Duplicate write refused
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_and_verify_episode_atomically(payload, target)

    # Tampered SHA rejected before touching disk
    bad_target = tmp_path / "tampered.json"
    bad_payload = dict(payload, payload_sha256="0" * 64)
    with pytest.raises(ValueError, match="payload_sha256 mismatch"):
        write_and_verify_episode_atomically(bad_payload, bad_target)
    assert not bad_target.exists()
