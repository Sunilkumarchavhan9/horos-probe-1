"""Regression tests for isolated per-scene_hash subprocess orchestration in run_phase043_collection.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_phase043_collection as col_runner  # noqa: E402
from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest  # noqa: E402
from probe1_3d.trajectory_collector import build_physical_variation_matrix  # noqa: E402


def _make_args(output_dir: Path, *, mode: str = "pilot", child_timeout: float = 5.0) -> argparse.Namespace:
    return argparse.Namespace(
        job_id="pilot-test",
        mode=mode,
        output_dir=output_dir,
        physics_only=True,
        enable_cameras=False,
        accept_nvidia_eula=True,
        approve_remote_image_build=False,
        approve_existing_image_use=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver="Sunil Kumar Chavhan",
        eula_accepted_at="2026-12-17T18:51:02Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="founder_explicit_authorization",
        worker_scene_hash="",
        child_timeout_seconds=child_timeout,
    )


def _write_fake_worker_outputs(
    worker_dir: Path,
    scene_hash: str,
    group_specs: Sequence[Any],
    *,
    outcomes: Dict[str, str] | None = None,
) -> None:
    ep_dir = worker_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_recs = []
    cfg_vers = []
    for sp in group_specs:
        h5_p = ep_dir / f"{sp.episode_id}.h5"
        h5_p.write_bytes(b"FAKE_H5_" + sp.episode_id.encode("utf-8"))
        outcome = (outcomes or {}).get(sp.episode_id, "SUCCESS" if sp.expected_regime == "nominal" else "FAILED")
        ep_recs.append(
            {
                "episode_id": sp.episode_id,
                "group_id": scene_hash,
                "num_obs_frames": 10,
                "hdf5_path": str(h5_p),
                "success": outcome == "SUCCESS",
                "termination_reason": "inserted" if outcome == "SUCCESS" else "jammed",
                "episode_outcome": outcome,
            }
        )
        cfg_vers.append({"episode_id": sp.episode_id, "verified": True})
    (worker_dir / "collection_manifest.json").write_text(
        json.dumps({"episodes": ep_recs, "config_verifications": cfg_vers}, indent=2),
        encoding="utf-8",
    )


def test_12_unique_configs_launch_12_children_and_disjoint_splits(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot")
    assert len(specs) == 12
    tracker = col_runner.CollectionProgressTracker(job_id="pilot-12", output_dir=tmp_path)
    launched_hashes: List[str] = []

    def _fake_spawn(*, worker_dir: Path, scene_hash: str, group_specs: Any, **_kw: Any) -> Dict[str, Any]:
        launched_hashes.append(scene_hash)
        _write_fake_worker_outputs(worker_dir, scene_hash, group_specs)
        return {"returncode": 0, "timed_out": False}

    rc = col_runner.run_isolated_pilot_orchestration(
        specs=specs, args=_make_args(tmp_path), tracker=tracker, spawn_fn=_fake_spawn
    )
    assert rc == 0
    assert len(launched_hashes) == 12
    assert len(set(launched_hashes)) == 12

    manifest = json.loads((tmp_path / "collection_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_episodes"] == 12
    assert manifest["num_incomplete_episodes"] == 0
    assert manifest["quality_report"]["passed"] is True

    # Disjoint 8 / 2 / 2 splits
    tr_cfgs = {w["environment_config_hash"] for w in manifest["splits"]["train"]}
    va_cfgs = {w["environment_config_hash"] for w in manifest["splits"]["val"]}
    te_cfgs = {w["environment_config_hash"] for w in manifest["splits"]["test"]}
    assert len(tr_cfgs) == 8 and len(va_cfgs) == 2 and len(te_cfgs) == 2
    assert not (tr_cfgs & va_cfgs) and not (tr_cfgs & te_cfgs) and not (va_cfgs & te_cfgs)

    # Both SUCCESS and FAILED outcomes preserved
    outcomes = {r["episode_outcome"] for r in manifest["episodes"]}
    assert "SUCCESS" in outcomes and "FAILED" in outcomes

    sha_res = verify_report_against_detached_manifest(
        report_path=tmp_path / "collection_manifest.json",
        manifest_path=tmp_path / "collection_manifest.manifest.json",
    )
    assert sha_res.status == "PASS"


def test_shared_scene_hash_reuses_same_child(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot", seeds_per_config=2)[:4]  # 2 configs x 2 seeds = 4 eps
    tracker = col_runner.CollectionProgressTracker(job_id="shared-hash", output_dir=tmp_path)
    calls: List[List[str]] = []

    def _fake_spawn(*, worker_dir: Path, scene_hash: str, group_specs: Any, **_kw: Any) -> Dict[str, Any]:
        calls.append([s.episode_id for s in group_specs])
        _write_fake_worker_outputs(worker_dir, scene_hash, group_specs)
        return {"returncode": 0, "timed_out": False}

    rc = col_runner.run_isolated_pilot_orchestration(
        specs=specs, args=_make_args(tmp_path), tracker=tracker, spawn_fn=_fake_spawn
    )
    assert rc == 0
    assert len(calls) == 2
    assert [len(c) for c in calls] == [2, 2]


def test_child_failure_and_timeout_preserve_completed_artifacts(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot")[:4]
    tracker = col_runner.CollectionProgressTracker(job_id="partial-fail", output_dir=tmp_path)

    def _fake_spawn(*, worker_dir: Path, scene_hash: str, group_specs: Any, **_kw: Any) -> Dict[str, Any]:
        ep_id = group_specs[0].episode_id
        if ep_id == "ep_pilot_0001":
            return {"returncode": 1, "timed_out": False}
        if ep_id == "ep_pilot_0002":
            return {"returncode": 124, "timed_out": True}
        _write_fake_worker_outputs(worker_dir, scene_hash, group_specs)
        return {"returncode": 0, "timed_out": False}

    rc = col_runner.run_isolated_pilot_orchestration(
        specs=specs, args=_make_args(tmp_path), tracker=tracker, spawn_fn=_fake_spawn
    )
    assert rc == 1
    assert (tmp_path / "episodes" / "ep_pilot_0000.h5").exists()
    assert (tmp_path / "episodes" / "ep_pilot_0003.h5").exists()
    assert not (tmp_path / "episodes" / "ep_pilot_0001.h5").exists()

    manifest = json.loads((tmp_path / "collection_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_episodes"] == 2
    assert manifest["num_incomplete_episodes"] == 2
    assert manifest["quality_report"]["passed"] is False
    inc_status = {r["episode_id"]: r["status"] for r in manifest["incomplete_episodes"]}
    assert inc_status == {"ep_pilot_0001": "FAILED", "ep_pilot_0002": "INTERRUPTED"}

    sha_res = verify_report_against_detached_manifest(
        report_path=tmp_path / "collection_manifest.json",
        manifest_path=tmp_path / "collection_manifest.manifest.json",
    )
    assert sha_res.status == "PASS"


def test_duplicate_episode_ids_and_conflicting_artifacts_fail_closed(tmp_path: Path) -> None:
    sp = build_physical_variation_matrix(mode="pilot")[0]
    with pytest.raises(ValueError, match="Duplicate episode_id"):
        col_runner.group_specs_by_scene_hash([sp, sp])

    ep_dir = tmp_path / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / f"{sp.episode_id}.h5").write_bytes(b"EXISTING")
    tracker = col_runner.CollectionProgressTracker(job_id="conflict", output_dir=tmp_path)
    with pytest.raises(ValueError, match="Conflicting episode artifact"):
        col_runner.run_isolated_pilot_orchestration(
            specs=[sp], args=_make_args(tmp_path), tracker=tracker, spawn_fn=lambda **_kw: {"returncode": 0}
        )


def test_hanging_child_process_is_terminated_and_does_not_block_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = build_physical_variation_matrix(mode="pilot")[:2]
    tracker = col_runner.CollectionProgressTracker(job_id="hang-test", output_dir=tmp_path)

    # Swap sys.executable command with a short Python sleep for child 0, fast exit for child 1
    import subprocess

    orig_popen = subprocess.Popen
    call_idx = 0

    def _mock_popen(cmd: List[str], **kwargs: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return orig_popen([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs)
        return orig_popen([sys.executable, "-c", "import sys; sys.exit(1)"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _mock_popen)
    rc = col_runner.run_isolated_pilot_orchestration(
        specs=specs, args=_make_args(tmp_path, child_timeout=0.15), tracker=tracker
    )
    assert rc == 1
    manifest = json.loads((tmp_path / "collection_manifest.json").read_text(encoding="utf-8"))
    assert [w["timed_out"] for w in manifest["workers"]] == [True, False]
