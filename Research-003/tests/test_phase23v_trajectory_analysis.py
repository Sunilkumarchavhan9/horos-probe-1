"""Unit tests for Phase 2.3V offline trajectory analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from probe1_world_model.phase23v_trajectory_analysis import (
    EXPECTED_PAYLOAD_SHA256,
    EXPECTED_RAW_FILE_SHA256,
    analyze_episode_trajectory,
    compute_canonical_payload_sha256,
    load_verified_episode,
    run_phase23v_analysis,
)


def _make_synthetic_freefall_payload(n_frames: int = 12) -> dict:
    frames = []
    vz = -0.13734
    z = 0.148901
    for i in range(n_frames):
        if i > 0:
            vz += -9.81 * 0.01
            z += vz * 0.01
        stage = "terminal" if i == n_frames - 1 else ("contact" if i == 11 else "approach")
        mode = 4 if i == n_frames - 1 else (2 if i == 11 else 0)
        cf = [1.0, 0.0, 2.0] if i == 11 else [0.0, 0.0, 0.0]
        frames.append(
            {
                "control_step_idx": i,
                "simulation_step": (i + 1) * 5,
                "timestamp_ns": (i + 1) * 10_000_000,
                "task_stage": stage,
                "operational_mode": mode,
                "q_rad": [0.0, -0.569, 0.0, -2.81, 0.0, 2.241, 0.785],
                "dq_rad_s": [0.0] * 7,
                "q_target_rad": [0.0, -0.569, 0.0, -2.81, 0.0, 2.241, 0.785],
                "applied_torque_nm": [0.1] * 7,
                "computed_torque_nm": [0.1] * 7,
                "contact_force_n": cf,
                "wrench_6d": None,
                "peg_tip_position_m": [0.5, 0.0, z],
                "peg_tip_velocity_m_s": [0.0, 0.0, vz],
                "hole_relative_position_m": [0.00359, -0.0144, z - 0.035],
                "torque_saturation": False,
                "torque_limit_violation": False,
                "velocity_limit_violation": False,
                "collision_violation": False,
            }
        )
    payload = {
        "episode_id": "p16_nominal_approach_00",
        "schema_version": "probe1_p23p_single_episode_v1.0",
        "controller_commit": "e6fe623991d75dbd87630bd0a3560fccd5a14315",
        "manifest_plan_sha256": "synthetic",
        "episode_spec": {"hole_offset_xy_m": [-0.00359, 0.0144]},
        "telemetry_frames": frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)
    return payload


def test_analyze_detects_free_fall_and_hole_mismatch() -> None:
    payload = _make_synthetic_freefall_payload(12)
    rows, summary = analyze_episode_trajectory(payload)
    assert len(rows) == 12
    assert summary["peg_tip_summary"]["free_fall_confirmed"] is True
    assert summary["geometry"]["hole_offset_norm_m"] == pytest.approx(0.014841, abs=1e-5)
    assert summary["root_cause_hypotheses"]["H2_peg_unattached_free_fall_geometry"] == "PROVED_PRIMARY"
    assert summary["root_cause_hypotheses"]["H3_target_hole_center_mismatch"] == "PROVED_SECONDARY"
    assert summary["contact_summary"]["non_zero_force_frames"] == 1
    assert summary["contact_summary"]["wrench_6d_available_frames"] == 0


def test_load_verified_episode_rejects_hash_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "ep.json"
    p.write_text(json.dumps(_make_synthetic_freefall_payload(5)), encoding="utf-8")
    with pytest.raises(ValueError, match="Raw file SHA-256 mismatch"):
        load_verified_episode(
            p,
            expected_raw_sha256="0" * 64,
            expected_payload_sha256="0" * 64,
        )


def test_committed_phase23v_artifacts_exist_and_are_consistent() -> None:
    reports_dir = Path(__file__).resolve().parents[1] / "reports" / "phase2_3"
    summary_path = reports_dir / "phase23v_ep00_analysis_summary.json"
    csv_path = reports_dir / "phase23v_ep00_trajectory_metrics.csv"
    md_path = reports_dir / "PHASE2_3V_EP00_TRAJECTORY_ANALYSIS.md"
    for p in (
        summary_path,
        csv_path,
        md_path,
        reports_dir / "phase23v_peg_tip_trajectory.svg",
        reports_dir / "phase23v_errors_and_contact.svg",
        reports_dir / "phase23v_stage_and_mode.svg",
    ):
        assert p.is_file(), f"Missing Phase 2.3V artifact: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frame_count"] == 400
    assert summary["artifact_hashes"]["raw_file_sha256"] == EXPECTED_RAW_FILE_SHA256
    assert summary["artifact_hashes"]["computed_payload_sha256"] == EXPECTED_PAYLOAD_SHA256
    assert summary["peg_tip_summary"]["free_fall_confirmed"] is True
    assert summary["contact_summary"]["non_zero_force_frames"] == 15
    assert summary["safety_and_telemetry_audit"]["torque_saturation_count"] == 0


def test_local_immutable_episode_if_present(tmp_path: Path) -> None:
    ep_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "phase23u_verified_ep00"
        / "p16_nominal_approach_00.json"
    )
    if not ep_path.is_file():
        pytest.skip("Local read-only episode artifact not present in this checkout.")
    summary = run_phase23v_analysis(ep_path, tmp_path)
    assert summary["frame_count"] == 400
    assert (tmp_path / "phase23v_ep00_trajectory_metrics.csv").is_file()
    assert (tmp_path / "phase23v_ep00_analysis_summary.json").is_file()
