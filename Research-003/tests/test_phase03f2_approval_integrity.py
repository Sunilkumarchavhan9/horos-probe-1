"""Phase 0.3F.2 tests proving Modal approval-gate integrity and execution ordering.

Uses mocked Modal SDK operations to prove that missing approvals, empty approver
identity, or dry-run mode NEVER invoke app.run(), .remote(), or volume.commit().
"""

from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    plan_or_validate_modal_job,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_FIVE_APPROVAL_FLAGS = (
    "nvidia_eula_accepted",
    "approve_remote_image_build",
    "approve_gpu_provisioning",
    "approve_paid_job_execution",
    "approve_remote_artifact_write",
)

FLAG_TO_CLI = {
    "nvidia_eula_accepted": "--accept-nvidia-eula",
    "approve_remote_image_build": "--approve-remote-image-build",
    "approve_gpu_provisioning": "--approve-gpu-provisioning",
    "approve_paid_job_execution": "--approve-paid-job-execution",
    "approve_remote_artifact_write": "--approve-remote-artifact-write",
}


def _load_modal_app_with_mock_sdk(monkeypatch: pytest.MonkeyPatch):
    calls: Dict[str, List[Any]] = {
        "app_run": [],
        "remote": [],
        "volume_commit": [],
        "image_build": [],
    }

    class _MockVolume:
        @classmethod
        def from_name(cls, name: str, create_if_missing: bool = True):
            return cls()

        def commit(self):
            calls["volume_commit"].append(True)

    class _MockImage:
        @classmethod
        def from_dockerfile(cls, path: str):
            calls["image_build"].append(path)
            return cls()

        def env(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class _MockSecret:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

    class _MockRemoteFn:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, **kwargs):
            calls["remote"].append(kwargs)
            return {"returncode": 0, "stdout": "", "stderr": ""}

    class _MockApp:
        def __init__(self, name: str):
            self.name = name

        def function(self, **kwargs):
            def _wrap(fn):
                return _MockRemoteFn(fn)
            return _wrap

        @contextmanager
        def run(self):
            calls["app_run"].append(True)
            yield

    mock_modal = ModuleType("modal")
    mock_modal.App = _MockApp  # type: ignore[attr-defined]
    mock_modal.Volume = _MockVolume  # type: ignore[attr-defined]
    mock_modal.Image = _MockImage  # type: ignore[attr-defined]
    mock_modal.Secret = _MockSecret  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", mock_modal)

    path = REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_mocked_03f2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, calls


@pytest.mark.parametrize("missing_flag", ALL_FIVE_APPROVAL_FLAGS)
def test_each_of_five_gates_missing_blocks_plan_and_modal_run(
    missing_flag: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kwargs = {f: True for f in ALL_FIVE_APPROVAL_FLAGS}
    kwargs[missing_flag] = False
    gate = HumanApprovalGate(approver_identity="Sunil Kumar Chavhan", **kwargs)
    job = ModalJobConfig(job_id="gate-test", job_kind="smoke_test", dry_run=False, approval=gate)
    infra = ModalSimInfraConfig(dry_run=False)

    with pytest.raises(PermissionError):
        plan_or_validate_modal_job(job, infra)

    mod, calls = _load_modal_app_with_mock_sdk(monkeypatch)
    argv = ["--job-id", "gate-cli", "--execute", "--approver", "Sunil Kumar Chavhan"]
    for flag, cli_arg in FLAG_TO_CLI.items():
        if flag != missing_flag:
            argv.append(cli_arg)

    rc = mod.main(argv)
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED"
    assert calls["app_run"] == []
    assert calls["remote"] == []
    assert calls["volume_commit"] == []


@pytest.mark.parametrize("bad_approver", [None, "", "   "])
def test_empty_approver_identity_blocks_all_execution(
    bad_approver: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kwargs = {f: True for f in ALL_FIVE_APPROVAL_FLAGS}
    gate = HumanApprovalGate(approver_identity=bad_approver, **kwargs)
    with pytest.raises(PermissionError, match="approver_identity"):
        gate.require_all_live_approvals()

    mod, calls = _load_modal_app_with_mock_sdk(monkeypatch)
    argv = ["--execute", "--approver", bad_approver or ""] + list(FLAG_TO_CLI.values())
    rc = mod.main(argv)
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
    assert calls["app_run"] == []
    assert calls["remote"] == []


def test_dry_run_never_invokes_modal_run_or_remote(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod, calls = _load_modal_app_with_mock_sdk(monkeypatch)
    rc = mod.main(["--job-id", "dry-check"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DRY_RUN_ONLY"
    assert out["remote_image_built"] is False
    assert out["gpu_provisioned"] is False
    assert out["isaac_sim_executed"] is False
    assert calls["app_run"] == []
    assert calls["remote"] == []
    assert calls["volume_commit"] == []


def test_all_five_approvals_present_allows_mocked_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod, calls = _load_modal_app_with_mock_sdk(monkeypatch)
    argv = [
        "--job-id",
        "ok-dispatch",
        "--execute",
        "--approver",
        "Sunil Kumar Chavhan",
        "--eula-accepted-at",
        "2026-12-14T22:25:00Z",
    ] + list(FLAG_TO_CLI.values())
    rc = mod.main(argv)
    assert rc == 0
    assert len(calls["app_run"]) == 1
    assert len(calls["remote"]) == 1


def test_remote_worker_enforces_all_approvals_and_no_auto_eula() -> None:
    app_src = (REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py").read_text(encoding="utf-8")
    assert "gate.require_all_live_approvals()" in app_src
    # Require all approvals inside both main() and remote worker
    assert app_src.count("gate.require_all_live_approvals()") >= 2

    dockerfile = (REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23").read_text(
        encoding="utf-8"
    )
    assert "ACCEPT_EULA=Y" not in dockerfile
    assert "OMNI_KIT_ACCEPT_EULA=YES" not in dockerfile
