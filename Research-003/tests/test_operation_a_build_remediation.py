"""Operation A Build Failure Remediation Regression Tests.

Verifies:
1. Dockerfile.isaaclab23 dependency consistency (torch==2.7.0, torchvision==0.22.0,
   torchaudio==2.7.0 cu128, isaacsim==5.1.0, pinned IsaacLab commit).
2. Scoped build-time EULA ARGs defaulting to empty (never baked as runtime ENV).
3. _build_validated_image_build_args() fail-closed gating before image construction.
4. Dry-run behavior (zero GPU, zero image build, zero spend) and Operation A isolation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalSimInfraConfig,
    NvidiaEulaAcceptanceRecord,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE_PATH = REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal_sim_app  # noqa: E402


def test_dockerfile_pins_torchaudio_and_scopes_eula_build_args() -> None:
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert '"torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0"' in text
    assert "https://download.pytorch.org/whl/cu128" in text
    assert '"isaacsim[all,extscache]==5.1.0"' in text
    assert "ISAACLAB_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0" in text

    # EULA ARGs must default to empty and NEVER be baked into runtime ENV
    assert 'ARG ACCEPT_EULA=""' in text
    assert 'ARG OMNI_KIT_ACCEPT_EULA=""' in text
    assert "ENV ACCEPT_EULA" not in text
    assert "ENV OMNI_KIT_ACCEPT_EULA" not in text
    assert 'ACCEPT_EULA="${ACCEPT_EULA}" OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA}" ./isaaclab.sh --install' in text

    pinned = ModalSimInfraConfig().pinned_versions()
    assert pinned["torch_version"] == "2.7.0"
    assert pinned["torchvision_version"] == "0.22.0"
    assert pinned["torchaudio_version"] == "2.7.0"


def test_build_validated_image_build_args_requires_approval_and_eula() -> None:
    bad_gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=False,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="SUNIL KUMAR CHAVHAN",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="SUNIL KUMAR CHAVHAN",
            accepted_at_utc="2026-12-15T06:54:32Z",
        ),
    )
    with pytest.raises(PermissionError):
        modal_sim_app._build_validated_image_build_args(bad_gate)

    good_gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="SUNIL KUMAR CHAVHAN",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="SUNIL KUMAR CHAVHAN",
            accepted_at_utc="2026-12-15T06:54:32Z",
        ),
    )
    assert modal_sim_app._build_validated_image_build_args(good_gate) == {
        "ACCEPT_EULA": "Y",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    }


def test_operation_a_dry_run_and_pre_image_approval_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_dry = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-qual-01",
            "--job-kind",
            "phase03g_qualification",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "1.00",
        ]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["status"] == "DRY_RUN_ONLY"
    assert dry_out["gpu_provisioned"] is False
    assert dry_out["remote_image_built"] is False
    assert dry_out["credits_spent"] == 0.0
    assert dry_out["pinned_versions"]["torchaudio_version"] == "2.7.0"

    # Missing EULA timestamp must block BEFORE _create_modal_app_and_worker is called
    create_called = False

    def _fail_if_called(**kwargs: object) -> None:
        nonlocal create_called
        create_called = True
        raise AssertionError("_create_modal_app_and_worker must not run when EULA is invalid.")

    monkeypatch.setattr(modal_sim_app, "modal", object())
    monkeypatch.setattr(modal_sim_app, "_create_modal_app_and_worker", _fail_if_called)

    rc_blk = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-qual-01",
            "--job-kind",
            "phase03g_qualification",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "SUNIL KUMAR CHAVHAN",
        ]
    )
    assert rc_blk == 1
    assert create_called is False
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"


def test_import_and_dry_run_have_zero_modal_side_effects_and_verify_call_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    events: list[tuple[str, Any]] = []

    class _MockImageObj:
        def env(self, _d: dict[str, str]) -> "_MockImageObj":
            return self

        def add_local_dir(self, *_a: object, **_kw: object) -> "_MockImageObj":
            return self

    class _MockImage:
        @classmethod
        def from_dockerfile(cls, path: str, build_args: dict[str, str] | None = None) -> _MockImageObj:
            events.append(("Image.from_dockerfile", {"path": path, "build_args": build_args}))
            return _MockImageObj()

    class _MockVolume:
        @classmethod
        def from_name(cls, name: str, **_kw: object) -> object:
            events.append(("Volume.from_name", name))
            return object()

    class _MockCtx:
        def __enter__(self) -> "_MockCtx":
            events.append(("App.run.enter", None))
            return self

        def __exit__(self, *_a: object) -> None:
            events.append(("App.run.exit", None))

    class _MockApp:
        def __init__(self, name: str) -> None:
            events.append(("App", name))

        def function(self, **_kw: object):
            def _dec(fn):
                return type("_RemoteFn", (), {"remote": staticmethod(lambda **k: (events.append(("worker.remote", k["job_kind"])), {"returncode": 0})[1])})()
            return _dec

        def run(self) -> _MockCtx:
            return _MockCtx()

    fake_modal = type("FakeModal", (), {"Image": _MockImage, "Volume": _MockVolume, "App": _MockApp})()
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    spec = importlib.util.spec_from_file_location("modal_sim_app_side_effect_check", SCRIPTS_DIR / "modal_sim_app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Importing modal_sim_app.py MUST NOT call Image.from_dockerfile, Volume.from_name, or App()
    assert events == []

    # 2. Dry-run MUST NOT call Image.from_dockerfile, Volume.from_name, or App()
    rc_dry = mod.main(
        ["--job-id", "phase03g-qual-01", "--job-kind", "phase03g_qualification", "--max-spend-usd", "1.00"]
    )
    assert rc_dry == 0
    capsys.readouterr()
    assert events == []

    # 3. Approved execution MUST validate gates first, then construct volumes, image (exactly once), app, and run
    orig_builder = mod._build_validated_image_build_args

    def _tracked_builder(g):
        res = orig_builder(g)
        events.append(("gate.validated", dict(res)))
        return res

    monkeypatch.setattr(mod, "_build_validated_image_build_args", _tracked_builder)
    rc_exec = mod.main(
        [
            "--job-id",
            "phase03g-qual-01",
            "--job-kind",
            "phase03g_qualification",
            "--max-spend-usd",
            "1.00",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-15T06:54:32Z",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "SUNIL KUMAR CHAVHAN",
        ]
    )
    assert rc_exec == 0
    capsys.readouterr()
    names = [e[0] for e in events]
    assert names == [
        "gate.validated",
        "Volume.from_name",
        "Volume.from_name",
        "Image.from_dockerfile",
        "App",
        "App.run.enter",
        "worker.remote",
        "App.run.exit",
    ]
    img_call = next(e for e in events if e[0] == "Image.from_dockerfile")
    assert img_call[1]["build_args"] == {"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"}


def test_worker_image_sets_pythonpath_and_fails_closed_without_build_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _MockImageObj:
        def env(self, d: dict[str, str]) -> "_MockImageObj":
            captured["env"] = dict(d)
            return self

        def add_local_dir(self, local_dir: str, remote_path: str = "", **_kw: object) -> "_MockImageObj":
            captured["add_local_dir"] = {"local_dir": local_dir, "remote_path": remote_path}
            return self

    class _ImageWithBuildArgs:
        @classmethod
        def from_dockerfile(cls, path: str, build_args: dict[str, str] | None = None) -> _MockImageObj:
            return _MockImageObj()

    class _MockApp:
        def __init__(self, _name: str) -> None:
            pass

        def function(self, **_kw: object):
            return lambda fn: fn

    fake_modal = type(
        "FakeModal",
        (),
        {
            "Image": _ImageWithBuildArgs,
            "Volume": type("V", (), {"from_name": staticmethod(lambda *a, **k: object())}),
            "App": _MockApp,
        },
    )()
    monkeypatch.setattr(modal_sim_app, "modal", fake_modal)

    modal_sim_app._create_modal_app_and_worker(
        eula_build_args={"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"}
    )
    assert captured["env"] == {
        "PYTHONPATH": "/workspace/horos-probe-1/Research-003/src",
        "XDG_CACHE_HOME": "/vol/kit_cache/xdg_cache",
        "OMNI_CACHE_DIR": "/vol/kit_cache/omni_cache",
    }
    assert captured["add_local_dir"]["remote_path"] == "/workspace/horos-probe-1/Research-003"

    # Fail closed if modal.Image.from_dockerfile lacks build_args when eula_build_args is required
    class _ImageNoBuildArgs:
        @classmethod
        def from_dockerfile(cls, path: str) -> _MockImageObj:
            return _MockImageObj()

    fake_modal_old = type(
        "FakeModalOld",
        (),
        {
            "Image": _ImageNoBuildArgs,
            "Volume": type("V", (), {"from_name": staticmethod(lambda *a, **k: object())}),
            "App": _MockApp,
        },
    )()
    monkeypatch.setattr(modal_sim_app, "modal", fake_modal_old)
    with pytest.raises(RuntimeError, match="lacks build_args support"):
        modal_sim_app._create_modal_app_and_worker(
            eula_build_args={"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"}
        )


def test_worker_is_module_global_registered_with_serialized_false_and_volumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Worker must be a module-global function (not nested closure)
    assert hasattr(modal_sim_app, "run_probe1_smoke_test_remote_fn")
    assert modal_sim_app.run_probe1_smoke_test_remote_fn.__qualname__ == "run_probe1_smoke_test_remote_fn"

    fn_kwargs: dict[str, object] = {}

    class _MockImageObj:
        def env(self, _d: dict[str, str]) -> "_MockImageObj":
            return self

        def add_local_dir(self, *_a: object, **_kw: object) -> "_MockImageObj":
            return self

    class _MockImage:
        @classmethod
        def from_dockerfile(cls, _path: str, build_args: dict[str, str] | None = None) -> _MockImageObj:
            return _MockImageObj()

    class _MockApp:
        def __init__(self, _name: str) -> None:
            pass

        def function(self, **kw: object):
            fn_kwargs.update(kw)
            return lambda fn: fn

    fake_modal = type(
        "FakeModal",
        (),
        {
            "Image": _MockImage,
            "Volume": type("V", (), {"from_name": staticmethod(lambda name, **_k: f"vol:{name}")}),
            "App": _MockApp,
        },
    )()
    monkeypatch.setattr(modal_sim_app, "modal", fake_modal)

    _app, registered = modal_sim_app._create_modal_app_and_worker(
        eula_build_args={"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"}
    )
    assert registered is modal_sim_app.run_probe1_smoke_test_remote_fn
    assert fn_kwargs["serialized"] is False
    assert fn_kwargs["volumes"] == {
        "/vol/sim_outputs": "vol:horos-probe1-sim-outputs",
        "/vol/kit_cache": "vol:horos-probe1-kit-cache",
    }
