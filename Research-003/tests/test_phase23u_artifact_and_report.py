"""Phase 2.3U regression tests — collector stdout summary extraction & task-outcome separation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_MODAL_APP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"


def _load_modal_sim_app():
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23u", _MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_p23p_summary(*, persisted: bool = True, readable: bool = True) -> dict:
    return {
        "status": "EPISODE_COLLECTED_WITH_FORCED_EXIT",
        "episode_id": "p16_nominal_approach_00",
        "controller_commit": "e6fe623991d75dbd87630bd0a3560fccd5a14315",
        "manifest_plan_sha256": "e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1",
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "termination_reason": "COMPLETE_APPROACH",
        "validation": {
            "qualified": True,
            "verdict": "DATASET_QUALIFIED",
            "num_telemetry_frames": 400,
            "observation_frame_count": 80,
            "errors": [],
        },
        "payload_sha256": "29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776",
        "persisted": persisted,
        "persistence_info": {
            "episode_id": "p16_nominal_approach_00",
            "target_path": "/vol/sim_outputs/datasets/p16_nominal_approach_00/p16_nominal_approach_00.json",
            "payload_sha256": "29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776",
            "file_sha256": "51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53",
            "episode_serialized": True,
            "episode_validated": True,
            "episode_persisted": persisted,
            "episode_independently_readable": readable,
        },
        "shutdown_mode": "FORCED_EXIT",
        "training_occurred": False,
    }


def test_extract_p23p_summary_ignores_banners_and_raw_dataset() -> None:
    mod = _load_modal_sim_app()
    summary = _sample_p23p_summary()
    raw_dataset = {
        "status": "EPISODE_COLLECTED_WITH_FORCED_EXIT",
        "episode_id": "p16_nominal_approach_00",
        "telemetry_frames": [{"control_step_idx": 0}],
    }
    stdout_text = (
        "[INFO][AppLauncher]: Using device: cuda:0\n"
        + json.dumps(raw_dataset)
        + "\n"
        + json.dumps(summary, indent=2)
        + "\n[Warning] trailing kit message\n"
    )
    extracted = mod.extract_inline_qualification_report(stdout_text)
    assert extracted is not None
    assert "telemetry_frames" not in extracted
    assert extracted["persistence_info"]["episode_independently_readable"] is True

    cls, errs = mod.classify_phase23p_single_episode_result(
        extracted, allow_forced_exit=True, require_persisted=True
    )
    assert cls == "EPISODE_COLLECTED_WITH_FORCED_EXIT"
    assert errs == []


def test_missing_or_unreadable_summary_fails_closed() -> None:
    mod = _load_modal_sim_app()
    assert mod.extract_inline_qualification_report("no json here") is None

    cls_missing, errs_missing = mod.classify_phase23p_single_episode_result(
        None, allow_forced_exit=True, require_persisted=True
    )
    assert cls_missing == "BLOCKED"
    assert errs_missing

    unreadable = _sample_p23p_summary(persisted=True, readable=False)
    cls_bad, _ = mod.classify_phase23p_single_episode_result(
        unreadable, allow_forced_exit=True, require_persisted=True
    )
    assert cls_bad == "BLOCKED"


def test_forced_exit_remains_distinct_from_graceful() -> None:
    mod = _load_modal_sim_app()
    summary = _sample_p23p_summary()
    cls_strict, _ = mod.classify_phase23p_single_episode_result(
        summary, allow_forced_exit=False, require_persisted=True
    )
    assert cls_strict == "BLOCKED"
    assert summary["shutdown_mode"] == "FORCED_EXIT"
