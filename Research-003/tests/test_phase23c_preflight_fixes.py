"""Phase 2.3C regression tests: version normalization, Isaac Lab provenance & manifest portability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase20_sim_runner import (
    PINNED_ISAACLAB_COMMIT,
    PINNED_ISAACLAB_ROOT,
    _normalize_ver,
    evaluate_runtime_qualification,
    main as p20_main,
)


def _base_snapshot() -> Dict[str, Any]:
    return {
        "system": "Linux",
        "os_release": "5.15.0-generic",
        "distro_id": "ubuntu",
        "distro_version": "22.04",
        "python_version": "3.11.11",
        "nvidia_driver_version": "620.70.10",
        "cuda_runtime_version": "12.8",
        "torch_version": "2.7.0+cu128",
        "cuda_available": True,
        "gpu_name": "NVIDIA L40S",
        "vram_mib": 45508.0,
        "system_ram_gb": 32.0,
        "isaacsim_available": True,
        "isaacsim_version": "5.1.0.0",
        "isaaclab_available": True,
        "isaaclab_version": "0.54.2",
        "isaaclab_repo_path": PINNED_ISAACLAB_ROOT,
        "isaaclab_git_commit": PINNED_ISAACLAB_COMMIT,
        "isaaclab_git_dirty": False,
        "isaaclab_package_resolves_to_repo": True,
        "headless_renderer_available": True,
    }


def test_normalize_ver_trailing_zeros_only() -> None:
    assert _normalize_ver("5.1.0") == _normalize_ver("5.1.0.0") == "5.1"
    assert _normalize_ver("v5.1.0.0+cu128") == "5.1"
    assert _normalize_ver("5.1.0.1") == "5.1.0.1"
    assert _normalize_ver("5.1.1") == "5.1.1"
    assert _normalize_ver("5.2.0") == "5.2"
    assert _normalize_ver("5.0.1") == "5.0.1"


@pytest.mark.parametrize("ver", ["5.1.0", "5.1.0.0", "5.1.0.0.0"])
def test_isaacsim_equivalent_versions_pass(ver: str) -> None:
    snap = _base_snapshot()
    snap["isaacsim_version"] = ver
    res = evaluate_runtime_qualification(snap)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_READY", res["blockers"]


@pytest.mark.parametrize("bad_ver", ["5.1.0.1", "5.1.1", "5.2.0", "4.5.0", "5.0.1", None])
def test_isaacsim_different_versions_rejected(bad_ver: str | None) -> None:
    snap = _base_snapshot()
    snap["isaacsim_version"] = bad_ver
    res = evaluate_runtime_qualification(snap)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("isaacsim_version_mismatch" in b for b in res["blockers"])


def test_isaaclab_provenance_verified_strictly() -> None:
    # Valid 0.54.2 + exact /opt/IsaacLab + pinned commit + clean + package inside repo
    ok_res = evaluate_runtime_qualification(_base_snapshot())
    assert ok_res["runtime_verdict"] == "SIMULATOR_RUNTIME_READY"

    # Wrong commit rejected
    bad_commit = _base_snapshot()
    bad_commit["isaaclab_git_commit"] = "0" * 40
    res = evaluate_runtime_qualification(bad_commit)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("isaaclab_provenance_failed" in b for b in res["blockers"])

    # Dirty checkout rejected
    dirty = _base_snapshot()
    dirty["isaaclab_git_dirty"] = True
    res = evaluate_runtime_qualification(dirty)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("git_dirty" in b for b in res["blockers"])

    # Unverifiable dirty status (None) rejected
    dirty_none = _base_snapshot()
    dirty_none["isaaclab_git_dirty"] = None
    res = evaluate_runtime_qualification(dirty_none)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("git_dirty" in b for b in res["blockers"])

    # Package resolved outside /opt/IsaacLab rejected
    outside = _base_snapshot()
    outside["isaaclab_package_resolves_to_repo"] = False
    res = evaluate_runtime_qualification(outside)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("package_resolves_to_repo" in b for b in res["blockers"])

    # Missing repo path rejected
    no_repo = _base_snapshot()
    no_repo["isaaclab_repo_path"] = "/tmp/other_isaaclab"
    res = evaluate_runtime_qualification(no_repo)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("repo_path" in b for b in res["blockers"])

    # Missing provenance fields altogether rejected
    missing = _base_snapshot()
    for k in ("isaaclab_repo_path", "isaaclab_git_commit", "isaaclab_git_dirty", "isaaclab_package_resolves_to_repo"):
        missing.pop(k)
    res = evaluate_runtime_qualification(missing)
    assert res["runtime_verdict"] == "SIMULATOR_RUNTIME_BLOCKED"
    assert any("isaaclab_provenance_failed" in b for b in res["blockers"])


def test_manifest_path_works_from_repo_root_and_research003(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for cwd in (repo_root, repo_root / "Research-003"):
        monkeypatch.chdir(cwd)
        ec = p20_main(["--run-live"])
        assert ec == 2
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "EXECUTION_NOT_AUTHORIZED"
