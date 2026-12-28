"""Phase 2.3F regression tests: scene-builder import & fail-closed inline report validation.

Pure CPU tests — NEVER represent live Isaac Sim qualification.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import modal_sim_app  # noqa: E402
from probe1_3d import isaac_live_scene  # noqa: E402
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend  # noqa: E402


def _valid_qualified_report() -> Dict[str, Any]:
    return {
        "status": "QUALIFIED",
        "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
        "task_controller_invoked": False,
        "physics_substeps_executed": 25,
        "shutdown_info": {"shutdown_ok": True},
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": True,
            "FRANKA_BACKEND_READY": True,
            "PHYSICS_SMOKE_TEST_READY": True,
            "TELEMETRY_LIVE_VERIFIED": True,
            "CLEAN_SHUTDOWN_VERIFIED": True,
        },
    }


def test_scene_builder_export_and_backend_reference() -> None:
    fn = getattr(isaac_live_scene, "build_isaac_lab_interactive_scene_cfg", None)
    assert callable(fn)
    sig = inspect.signature(fn)
    assert "spec" in sig.parameters
    assert "num_envs" in sig.parameters

    src = inspect.getsource(IsaacLabFrankaBackend._build_default_runtime_objects)
    assert "build_isaac_lab_interactive_scene_cfg" in src
    assert "build_peg_in_hole_interactive_scene_cfg" not in src


def test_extract_inline_report_handles_kit_banner_and_invalid_outputs() -> None:
    raw = _valid_qualified_report()
    banner = "[INFO][AppLauncher]: Loading experience file: /opt/IsaacLab/apps/isaaclab.python.headless.kit\n"
    import json

    parsed = modal_sim_app.extract_inline_qualification_report(banner + json.dumps(raw, indent=2))
    assert parsed == raw
    assert modal_sim_app.extract_inline_qualification_report("") is None
    assert modal_sim_app.extract_inline_qualification_report(banner) is None
    assert modal_sim_app.extract_inline_qualification_report("{malformed json") is None


def test_validate_phase23_inline_report_strict_fail_closed() -> None:
    ok, errs = modal_sim_app.validate_phase23_inline_report(_valid_qualified_report())
    assert ok is True and errs == []

    for bad_report in (
        None,
        {},
        "not-a-dict",
        dict(_valid_qualified_report(), status=None),
        dict(_valid_qualified_report(), status="BLOCKED"),
        dict(_valid_qualified_report(), physics_substeps_executed=24),
        dict(_valid_qualified_report(), physics_substeps_executed=True),
        dict(_valid_qualified_report(), task_controller_invoked=True),
        dict(_valid_qualified_report(), shutdown_info={"shutdown_ok": False}),
        dict(_valid_qualified_report(), verdicts={"ISAAC_SIM_RUNTIME_READY": False, "CLEAN_SHUTDOWN_VERIFIED": True}),
        dict(_valid_qualified_report(), verdicts={"ISAAC_SIM_RUNTIME_READY": True, "CLEAN_SHUTDOWN_VERIFIED": False}),
    ):
        ok, errs = modal_sim_app.validate_phase23_inline_report(bad_report)
        assert ok is False and len(errs) >= 1


def test_backend_propagates_import_error_and_shuts_down() -> None:
    closed = {"done": False}

    class _FakeApp:
        def close(self) -> None:
            closed["done"] = True

    def _boom(_spec: Any) -> Dict[str, Any]:
        raise ImportError("missing scene helper")

    backend = IsaacLabFrankaBackend(headless=True, runtime_hooks={"create_runtime": _boom})
    with pytest.raises(ImportError, match="missing scene helper"):
        backend.start()
    assert backend._sim_app is None
    assert closed["done"] is False
