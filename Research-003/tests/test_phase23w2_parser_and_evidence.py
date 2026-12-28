"""Regression tests for Phase 2.3W.2 inline JSON extraction and live evidence preservation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from probe1_world_model.phase23w_scene_integrity_smoke_test import run_scene_integrity_smoke_test


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23w2", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_saved_live_report() -> dict:
    p = Path(__file__).resolve().parents[1] / "reports" / "phase2_3" / "phase23w_scene_integrity_01_live_report.json"
    assert p.is_file(), f"Missing verbatim Phase 2.3W live report: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_extracts_valid_phase23w_json_amid_log_lines_and_forced_exit() -> None:
    app_mod = _load_modal_sim_app()
    rep = _load_saved_live_report()
    stdout = (
        "[INFO][AppLauncher]: Using device: cuda:0\n"
        "[Warning] some kit banner {\"ignored\": true}\n"
        + json.dumps(rep, indent=2)
        + "\n[Warning] trailing message after report flush\n"
    )
    parsed = app_mod.extract_inline_qualification_report(stdout)
    assert parsed == rep
    cls, errs = app_mod.classify_phase23w_scene_integrity_result(parsed, allow_forced_exit=True)
    assert cls == "SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT"
    assert errs == []

    # Without allow_forced_exit, forced-exit report must be BLOCKED.
    cls_strict, errs_strict = app_mod.classify_phase23w_scene_integrity_result(parsed, allow_forced_exit=False)
    assert cls_strict == "BLOCKED"
    assert errs_strict


def test_extractor_rejects_empty_malformed_and_ambiguous_stdout() -> None:
    app_mod = _load_modal_sim_app()
    rep = _load_saved_live_report()
    assert app_mod.extract_inline_qualification_report("") is None
    assert app_mod.extract_inline_qualification_report("   \n  ") is None
    assert app_mod.extract_inline_qualification_report("[INFO] {\"status\": broken") is None
    ambiguous = json.dumps(rep) + "\n" + json.dumps(rep)
    assert app_mod.extract_inline_qualification_report(ambiguous) is None


def test_classifier_rejects_missing_verdict_and_dishonest_shutdown() -> None:
    app_mod = _load_modal_sim_app()
    rep = _load_saved_live_report()

    missing = dict(rep, PEG_HAND_ATTACHMENT_VERIFIED=False)
    cls, errs = app_mod.classify_phase23w_scene_integrity_result(missing, allow_forced_exit=True)
    assert cls == "BLOCKED"
    assert any("PEG_HAND_ATTACHMENT_VERIFIED" in e for e in errs)

    dishonest = dict(rep, shutdown_mode="GRACEFUL")
    cls2, errs2 = app_mod.classify_phase23w_scene_integrity_result(dishonest, allow_forced_exit=True)
    assert cls2 == "BLOCKED"
    assert any("FORCED_EXIT" in e for e in errs2)

    fake_ok = dict(rep, shutdown_info={"shutdown_ok": True, "shutdown_timed_out": False})
    cls3, errs3 = app_mod.classify_phase23w_scene_integrity_result(fake_ok, allow_forced_exit=True)
    assert cls3 == "BLOCKED"
    assert any("shutdown_ok" in e for e in errs3)


def test_classifier_accepts_all_true_graceful_report() -> None:
    app_mod = _load_modal_sim_app()
    rep = dict(
        _load_saved_live_report(),
        status="SCENE_INTEGRITY_QUALIFIED",
        shutdown_mode="GRACEFUL",
        shutdown_info={"shutdown_ok": True, "shutdown_timed_out": False, "errors": []},
    )
    cls, errs = app_mod.classify_phase23w_scene_integrity_result(rep, allow_forced_exit=False)
    assert cls == "SCENE_INTEGRITY_QUALIFIED"
    assert errs == []
    _ = run_scene_integrity_smoke_test  # ensure smoke module stays importable
