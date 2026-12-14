"""Phase 0.3G.1 regression tests: AST undefined names, Phase 0.3G runner, and budget/timeout semantics."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_3d.modal_sim_infra import ModalJobConfig, plan_or_validate_modal_job

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_have_no_undefined_names() -> None:
    """Catch undefined symbol bugs such as validate_vulkan_and_rtx_runtime."""
    scripts = (
        "Research-003/scripts/run_phase03f_qualification.py",
        "Research-003/scripts/run_phase03g_qualification.py",
        "Research-003/scripts/run_phase03e_qualification.py",
        "Research-003/scripts/run_phase03b_smoke_test.py",
        "Research-003/scripts/modal_sim_app.py",
    )
    allowed_builtins = set(dir(builtins)) | {"__file__"}
    for rel in scripts:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        defined = set(allowed_builtins)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
                for arg in node.args.args + node.args.kwonlyargs:
                    defined.add(arg.arg)
            elif isinstance(node, ast.Import):
                defined.update((a.asname or a.name.split(".")[0]) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                defined.update((a.asname or a.name) for a in node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
        undef = sorted(
            {
                n.id
                for n in ast.walk(tree)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined
            }
        )
        assert undef == [], f"Undefined names in {rel}: {undef}"


def test_modal_phase03g_dispatch_and_budget_limitations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    job = ModalJobConfig(
        job_id="p03g-dry",
        job_kind="phase03g_qualification",
        max_duration_seconds=900,
        max_spend_usd=1.00,
    )
    plan = plan_or_validate_modal_job(job)
    assert plan["status"] == "DRY_RUN_ONLY"
    lim = plan["cost_and_timeout_limitations"]
    assert lim["is_hard_billing_cap"] is False
    assert lim["cold_image_build_excluded"] is True
    assert lim["subprocess_timeout_seconds"] == 900
    assert lim["modal_container_timeout_seconds"] == 3600

    app_mod = _load_mod("Research-003/scripts/modal_sim_app.py", "modal_sim_app_03g1")
    rc = app_mod.main(["--job-id", "p03g-cli", "--job-kind", "phase03g_qualification"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["job_config"]["job_kind"] == "phase03g_qualification"
    assert out["cost_and_timeout_limitations"]["is_hard_billing_cap"] is False

    app_src = (REPO_ROOT / "Research-003/scripts/modal_sim_app.py").read_text(encoding="utf-8")
    assert "run_phase03g_qualification.py" in app_src
    assert "TimeoutExpired" in app_src


def test_phase03g_runner_dry_run_and_mocked_live_evidence_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_mod("Research-003/scripts/run_phase03g_qualification.py", "run_phase03g_03g1")

    # 1. Dry-run defaults to BLOCKED_BY_APPROVAL with all 11 checks NOT_VERIFIED
    dry_dir = tmp_path / "dry"
    rc_dry = mod.main(["--isaaclab-repo", str(tmp_path / "missing"), "--output-dir", str(dry_dir)])
    assert rc_dry == 0
    rep_dry = json.loads((dry_dir / "phase03g_qualification_report.json").read_text(encoding="utf-8"))
    assert rep_dry["overall_status"] == "BLOCKED_BY_APPROVAL"
    assert len(rep_dry["checks"]) == 11
    assert all(c["status"] == "NOT_VERIFIED" for c in rep_dry["checks"].values())

    # 2. Synthetic/mocked end-to-end check of runner wiring (NOT live runtime proof)
    monkeypatch.setattr(
        mod,
        "evaluate_runtime_compatibility",
        lambda **kwargs: {"status": "READY_FOR_SMOKE_TEST", "compatible": True},
    )

    def _fake_obs(output_dir: Path) -> Dict[str, Any]:
        return {
            "gpu_name": "NVIDIA L40S",
            "driver_version": "580.65.06",
            "cuda_available": True,
            "vulkan_initialized": True,
            "rtx_rendering_verified": True,
            "isaacsim_version": "5.1.0",
            "isaaclab_version": "2.3.2",
            "franka_initialized": True,
            "physics_stepped": True,
            "gravity_drop_m": 0.049,
            "contact_force_finite": True,
            "rgbd_frames_valid": True,
            "measurements": {"synthetic_test_only": True},
        }

    monkeypatch.setattr(mod, "_collect_live_observations", _fake_obs)
    live_dir = tmp_path / "live_mocked"
    rc_ok = mod.main(
        [
            "--isaaclab-repo",
            str(tmp_path / "unused"),
            "--output-dir",
            str(live_dir),
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Test Reviewer",
            "--eula-accepted-at",
            "2026-12-14T22:25:00Z",
        ]
    )
    assert rc_ok == 0
    rep_path = live_dir / "phase03g_qualification_report.json"
    manifest_path = live_dir / "phase03g_qualification_report.manifest.json"
    rep_ok = json.loads(rep_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert rep_ok["overall_status"] == "PASS"
    assert len(manifest["sha256"]) == 64
    assert manifest["artifact_filename"] == "phase03g_qualification_report.json"
