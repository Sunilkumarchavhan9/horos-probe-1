"""Phase 2D focused tests: fail-closed dataset eligibility & velocity enforcement in split builder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed in this environment (use .venv-torch).", allow_module_level=True)

from probe1_world_model.predictive_dataset_pipeline import (
    build_dataset_manifest,
    split_episodes_to_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EPISODES = [
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase23u_verified_ep00/p16_nominal_approach_00.json",
    REPO_ROOT / "Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json",
]


def _load_real():
    if not all(p.is_file() for p in REAL_EPISODES):
        pytest.skip("Real episode artifacts absent.")
    return build_dataset_manifest(REAL_EPISODES)


def test_enforce_requires_episode_metas() -> None:
    records, _ = _load_real()
    ids = [r.episode_id for r in records]
    with pytest.raises(ValueError, match="episode_metas is required"):
        split_episodes_to_windows(
            records,
            train_ids=ids[:3],
            val_ids=[ids[3]],
            test_ids=[ids[4]],
            enforce_velocity_contract=True,
        )


def test_rejects_mixed_native_and_derived_dq_by_default() -> None:
    records, manifest = _load_real()
    ids = [r.episode_id for r in records]
    with pytest.raises(ValueError, match="Mixed velocity sources rejected"):
        split_episodes_to_windows(
            records,
            train_ids=ids[:3],
            val_ids=[ids[3]],
            test_ids=[ids[4]],
            episode_metas=manifest["episodes"],
            enforce_velocity_contract=True,
            allow_mixed_sources=False,
        )


def test_require_native_dq_rejects_derived_episodes() -> None:
    records, manifest = _load_real()
    ids = [r.episode_id for r in records]
    with pytest.raises(ValueError, match="requires native_simulator"):
        split_episodes_to_windows(
            records,
            train_ids=[ids[0]],
            val_ids=[ids[1]],
            test_ids=[ids[2]],
            episode_metas=manifest["episodes"],
            enforce_velocity_contract=True,
            require_native_dq=True,
        )


def test_explicit_kinematics_only_derived_dq_and_near_dup_leakage_rejection() -> None:
    records, manifest = _load_real()
    ids = [r.episode_id for r in records]
    # smoke_22 (ids[0]) and smoke_26 (ids[2]) are near-duplicates (q_rmse ~0.0358 < 0.05)
    with pytest.raises(ValueError, match="Cross-split near-duplicate leakage detected"):
        split_episodes_to_windows(
            records,
            train_ids=[ids[0]],
            val_ids=[ids[1]],
            test_ids=[ids[2]],
            episode_metas=manifest["episodes"],
            enforce_velocity_contract=True,
            allow_mixed_sources=False,
            near_duplicate_q_rmse_threshold=0.05,
        )

    # Keeping near-duplicates together in train passes and returns full provenance + eligibility
    out = split_episodes_to_windows(
        records,
        train_ids=[ids[0], ids[2]],
        val_ids=[ids[1]],
        test_ids=[],
        episode_metas=manifest["episodes"],
        enforce_velocity_contract=True,
        allow_mixed_sources=False,
        near_duplicate_q_rmse_threshold=0.05,
    )
    assert out["velocity_contract"]["sources"] == ["finite_difference_derived"]
    assert out["eligibility"]["independent_episode_count"] == 3


def test_backward_compatible_default_call() -> None:
    records, _ = _load_real()
    ids = [r.episode_id for r in records]
    out = split_episodes_to_windows(records, train_ids=ids[:3], val_ids=[ids[3]], test_ids=[ids[4]])
    assert len(out["splits"]["train"]) == 1113
    assert "velocity_contract" not in out
