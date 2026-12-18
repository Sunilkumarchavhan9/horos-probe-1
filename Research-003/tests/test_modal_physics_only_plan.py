from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
SRC_DIR = REPO_ROOT / "Research-003" / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import modal_sim_app  # noqa: E402
import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.modal_sim_infra import PINNED_ISAACLAB_COMMIT  # noqa: E402
from probe1_3d.runtime_preflight import HostSystemSnapshot, evaluate_runtime_compatibility  # noqa: E402


def _modal_snapshot(driver_version: str = "620.70.10") -> HostSystemSnapshot:
    return HostSystemSnapshot(
        os_name="Linux",
        distro_id="ubuntu",
        distro_version="22.04",
        machine="x86_64",
        python_version="3.11.11",
        glibc_version="2.35",
        nvidia_driver_version=driver_version,
        gpu_name="NVIDIA L40S",
        gpu_vram_mib=46068,
        cpu_cores=8,
        system_ram_gib=64.0,
        disk_free_gib=150.0,
        isaacsim_version="5.1.0.0",
        isaaclab_version="0.54.2",
        isaaclab_repo_path="/opt/IsaacLab",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
    )


def test_strict_full_rendering_driver_policy_preserved() -> None:
    res = evaluate_runtime_compatibility(_modal_snapshot("620.70.10"), physics_only=False)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"
    assert res["driver_policy_mode"] == "strict_full_rendering"
    assert res["full_rendering_qualified"] is False
    assert any("outside validated R580 branch" in b for b in res["blocking_reasons"])


def test_diagnostic_physics_only_driver_policy_allows_post_r580_with_warning() -> None:
    res = evaluate_runtime_compatibility(_modal_snapshot("620.70.10"), physics_only=True)
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["driver_policy_mode"] == "diagnostic_physics_only"
    assert res["actual_driver_version"] == "620.70.10"
    assert res["full_rendering_qualified"] is False
    assert any("DIAGNOSTIC_PHYSICS_ONLY_DRIVER_EXCEPTION" in w for w in res["warnings"])


def test_diagnostic_physics_only_still_rejects_old_or_missing_driver() -> None:
    res_old = evaluate_runtime_compatibility(_modal_snapshot("575.51.03"), physics_only=True)
    assert res_old["compatible"] is False
    assert any("< minimum 580.65.06" in b for b in res_old["blocking_reasons"])

    res_none = evaluate_runtime_compatibility(_modal_snapshot(""), physics_only=True)
    assert res_none["compatible"] is False


def test_physics_only_launch_config_pins_headless_kit_and_disables_cameras(tmp_path: Path) -> None:
    apps_dir = tmp_path / "apps"
    apps_dir.mkdir(parents=True, exist_ok=True)
    kit_file = apps_dir / "isaaclab.python.headless.kit"
    kit_file.write_text("# mock kit\n", encoding="utf-8")

    cfg = qual_runner.build_physics_only_launch_config(tmp_path)
    assert cfg["experience"] == "isaaclab.python.headless.kit"
    assert cfg["experience_path"] == str(kit_file)
    assert cfg["headless"] is True
    assert cfg["enable_cameras"] is False
    assert cfg["env"] == {"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0"}
    assert cfg["verify_driver_version_preserved"] is True


def test_modal_sim_app_physics_pass_worker_command_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    cmd, report_name, env_overrides = modal_sim_app.build_modal_worker_command(
        job_id="phase03g-modal-phys-01",
        job_kind="physics_pass",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/smoke_test_reports",
        approver_identity="Sunilkumarchavhan9",
        eula_accepted_at="2026-12-17T18:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="founder_explicit_authorization",
    )
    assert "--physics-only" in cmd
    assert "--supervised" in cmd
    assert "--provider" in cmd and "modal" in cmd
    assert "--allow-unverified-driver-bypass" not in cmd
    assert report_name == "phase03g_qualification_report.json"
    assert env_overrides == {"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0"}

    rc = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-modal-phys-01",
            "--job-kind",
            "physics_pass",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
        ]
    )
    assert rc == 0
    out: Dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["gpu_provisioned"] is False
    assert out["credits_spent"] == 0.0
    assert out["job_config"]["job_kind"] == "physics_pass"

    lim = out["cost_and_timeout_limitations"]
    assert lim["is_hard_billing_cap"] is False
    assert lim["estimated_runtime_compute_cost_usd"] <= 5.0
    assert lim["lifecycle_deadline"]["total_lifecycle_deadline_seconds"] == 900
    assert lim["lifecycle_deadline"]["modal_function_timeout_seconds"] == 900
    assert lim["lifecycle_deadline"]["physics_subprocess_timeout_seconds"] == 720
    assert lim["lifecycle_deadline"]["enforced_from_before_remote_dispatch"] is True

    iso = lim["execution_isolation"]
    assert iso["max_containers"] == 1
    assert iso["min_containers"] == 0
    assert iso["max_inputs"] == 1
    assert iso["retries"] == 0
    assert iso["single_use_containers"] is True
    assert iso["gpu_count"] == 1
    assert iso["background_jobs"] is False

    cost = lim["complete_cost_estimate_usd"]
    for key in (
        "gpu_l40s_cost_usd",
        "cpu_cost_usd",
        "memory_32gib_cost_usd",
        "startup_cost_usd",
        "execution_cost_usd",
        "artifact_persistence_and_teardown_cost_usd",
        "warm_cached_image_total_max_usd",
        "cold_image_build_cost_estimate_usd",
    ):
        assert key in cost and cost[key] >= 0.0

    assert lim["image_reuse_status"]["force_rebuild"] is False
    assert lim["image_reuse_status"]["requires_immutable_image"] is True
    assert lim["image_reuse_status"]["uses_from_dockerfile"] is False
    assert lim["image_reuse_status"]["status"] == "BLOCKED_BY_IMAGE_REFERENCE"


def test_native_function_call_completes_without_retry() -> None:
    calls: Dict[str, Any] = {"spawned": 0, "canceled": 0}

    class _FakeFC:
        object_id = "fc-test-ok-123"

        def get(self, timeout: float | None = None) -> Dict[str, Any]:
            return {"returncode": 0, "job_id": "j1"}

        def cancel(self, terminate_containers: bool = False) -> None:
            calls["canceled"] += 1

    class _FakeWorker:
        def spawn(self, **kwargs: Any) -> _FakeFC:
            calls["spawned"] += 1
            return _FakeFC()

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeApp:
        def run(self) -> _FakeCtx:
            return _FakeCtx()

    res = modal_sim_app.execute_modal_function_call(
        live_app=_FakeApp(),
        live_worker=_FakeWorker(),
        spawn_kwargs={"job_id": "j1", "job_kind": "physics_pass"},
        max_duration_seconds=900,
    )
    assert res["returncode"] == 0
    assert res["function_call_id"] == "fc-test-ok-123"
    assert res["timed_out"] is False
    assert calls["spawned"] == 1
    assert calls["canceled"] == 0


def test_native_function_call_timeout_cancels_with_terminate_containers() -> None:
    calls: Dict[str, Any] = {"spawned": 0, "terminate_containers": None}

    class _FakeFC:
        object_id = "fc-test-timeout-456"

        def get(self, timeout: float | None = None) -> Dict[str, Any]:
            raise TimeoutError("deadline expired")

        def cancel(self, terminate_containers: bool = False) -> None:
            calls["terminate_containers"] = terminate_containers

    class _FakeWorker:
        def spawn(self, **kwargs: Any) -> _FakeFC:
            calls["spawned"] += 1
            return _FakeFC()

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeApp:
        def run(self) -> _FakeCtx:
            return _FakeCtx()

    res = modal_sim_app.execute_modal_function_call(
        live_app=_FakeApp(),
        live_worker=_FakeWorker(),
        spawn_kwargs={"job_id": "j2", "job_kind": "physics_pass"},
        max_duration_seconds=900,
    )
    assert res["returncode"] == 124
    assert res["timed_out"] is True
    assert res["function_call_id"] == "fc-test-timeout-456"
    assert res["cancellation_requested"] is True
    assert res["terminate_containers_requested"] is True
    assert res["cancellation_confirmed"] is True
    assert res["cancellation_error"] is None
    assert calls["spawned"] == 1
    assert calls["terminate_containers"] is True


def test_native_function_call_timeout_records_cancellation_failure() -> None:
    class _FakeFC:
        object_id = "fc-test-cancel-err-789"

        def get(self, timeout: float | None = None) -> Dict[str, Any]:
            raise TimeoutError("deadline expired")

        def cancel(self, terminate_containers: bool = False) -> None:
            raise RuntimeError("modal api unavailable")

    class _FakeWorker:
        def spawn(self, **kwargs: Any) -> _FakeFC:
            return _FakeFC()

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeApp:
        def run(self) -> _FakeCtx:
            return _FakeCtx()

    res = modal_sim_app.execute_modal_function_call(
        live_app=_FakeApp(),
        live_worker=_FakeWorker(),
        spawn_kwargs={"job_id": "j3", "job_kind": "physics_pass"},
        max_duration_seconds=900,
    )
    assert res["returncode"] == 124
    assert res["timed_out"] is True
    assert res["cancellation_requested"] is True
    assert res["cancellation_confirmed"] is False
    assert "modal api unavailable" in str(res["cancellation_error"])


def test_physics_pass_blocks_without_pinned_image_id(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(modal_sim_app, "modal", object())
    rc = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-modal-phys-01",
            "--job-kind",
            "physics_pass",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-17T18:00:00Z",
            "--eula-source",
            "founder_explicit_authorization",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunilkumarchavhan9",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED_BY_IMAGE_REFERENCE"
    assert out["gpu_provisioned"] is False
    assert out["remote_image_built"] is False
    assert out["credits_spent"] == 0.0


def test_physics_pass_action_specific_gates_and_no_image_build_required(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing --approve-existing-image-use must block even if --approve-remote-image-build is passed
    rc_missing_existing = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-modal-phys-01",
            "--job-kind",
            "physics_pass",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-17T18:00:00Z",
            "--eula-source",
            "founder_explicit_authorization",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunilkumarchavhan9",
        ]
    )
    assert rc_missing_existing == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"

    # Missing GPU / paid / remote-write approvals must still block
    for omit_flag in (
        "--approve-gpu-provisioning",
        "--approve-paid-job-execution",
        "--approve-remote-artifact-write",
        "--accept-nvidia-eula",
    ):
        base_args = [
            "--job-id",
            "phase03g-modal-phys-01",
            "--job-kind",
            "physics_pass",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-17T18:00:00Z",
            "--eula-source",
            "founder_explicit_authorization",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunilkumarchavhan9",
        ]
        filtered = [a for a in base_args if a != omit_flag]
        assert modal_sim_app.main(filtered) == 1
        assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"

    # Image-building job kinds MUST still require --approve-remote-image-build
    rc_build_missing = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-qual-04",
            "--job-kind",
            "phase03g_qualification",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-17T18:00:00Z",
            "--eula-source",
            "founder_explicit_authorization",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunilkumarchavhan9",
        ]
    )
    assert rc_build_missing == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"

    # physics_pass with existing-image approval (WITHOUT --approve-remote-image-build) dispatches via Image.from_id
    events: Dict[str, Any] = {"from_id": None, "from_dockerfile": False, "spawned": 0}

    class _FakeImg:
        def env(self, *_a: Any, **_kw: Any) -> "_FakeImg":
            return self

        def add_local_dir(self, *_a: Any, **_kw: Any) -> "_FakeImg":
            return self

    class _FakeImageCls:
        @staticmethod
        def from_id(image_id: str) -> _FakeImg:
            events["from_id"] = image_id
            return _FakeImg()

        @staticmethod
        def from_dockerfile(*_a: Any, **_kw: Any) -> _FakeImg:
            events["from_dockerfile"] = True
            return _FakeImg()

    class _FakeVol:
        @staticmethod
        def from_name(*_a: Any, **_kw: Any) -> object:
            return object()

    class _FakeFC:
        object_id = "fc-ok-1"

        def get(self, timeout: float | None = None) -> Dict[str, Any]:
            return {"returncode": 0}

    class _FakeWorker:
        def spawn(self, **_kw: Any) -> _FakeFC:
            events["spawned"] += 1
            return _FakeFC()

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    class _FakeApp:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def function(self, **_kw: Any):
            return lambda fn: _FakeWorker()

        def run(self) -> _FakeCtx:
            return _FakeCtx()

    fake_modal = type("FakeModal", (), {"Image": _FakeImageCls, "Volume": _FakeVol, "App": _FakeApp})()
    monkeypatch.setattr(modal_sim_app, "modal", fake_modal)
    rc_ok = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-modal-phys-01",
            "--job-kind",
            "physics_pass",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
            "--execute",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-17T18:00:00Z",
            "--eula-source",
            "founder_explicit_authorization",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunilkumarchavhan9",
        ]
    )
    assert rc_ok == 0
    assert events["from_id"] == "im-wL9XuJayzChwRHFFcTmd43"
    assert events["from_dockerfile"] is False
    assert events["spawned"] == 1


def test_physics_pass_resolves_from_id_and_never_calls_from_dockerfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: Dict[str, Any] = {"from_id": None, "from_dockerfile": False}

    class _FakeImage:
        def env(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

    class _FakeImageCls:
        @staticmethod
        def from_id(image_id: str) -> _FakeImage:
            called["from_id"] = image_id
            return _FakeImage()

        @staticmethod
        def from_dockerfile(*args: Any, **kwargs: Any) -> _FakeImage:
            called["from_dockerfile"] = True
            return _FakeImage()

    class _FakeModal:
        Image = _FakeImageCls

    monkeypatch.setattr(modal_sim_app, "modal", _FakeModal)
    img, err = modal_sim_app._resolve_immutable_physics_image("im-testpinned12345")
    assert err is None
    assert img is not None
    assert called["from_id"] == "im-testpinned12345"
    assert called["from_dockerfile"] is False
