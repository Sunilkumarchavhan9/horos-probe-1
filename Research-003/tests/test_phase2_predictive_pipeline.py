"""Unit tests for Phase 2 real dataset-to-window, training, calibration & governance gates.

NOTE: Any synthetic fixture test in this file validates pipeline MECHANICS only and is
NEVER evidence of real-world predictive performance.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed in this environment (use .venv-torch).", allow_module_level=True)

import torch

from probe1_world_model.predictive_dataset_pipeline import (
    StateNormalizer,
    assert_persistence_authorized,
    assert_training_authorized,
    build_dataset_manifest,
    compute_calibration_metrics,
    evaluate_checkpoint,
    split_episodes_to_windows,
    train_franka_hctt_predictive,
    verify_reproducibility_preconditions,
)
from probe1_world_model.unified_embodied_contract import (
    UNIFIED_CONTRACT_VERSION,
    UNIFIED_COORDINATE_FRAME,
    UNIFIED_UNITS,
    WALL_FILTER_NAMES,
    EmbodimentSpec,
    UnifiedEpisodeRecord,
    adapt_franka_step_to_unified,
)
from probe1_world_model.unified_hctt_bridge import build_unified_causal_windows

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EPISODE_PATHS = [
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase23u_verified_ep00/p16_nominal_approach_00.json",
    REPO_ROOT / "Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json",
]


def _make_syn_episode(episode_id: str, n_steps: int = 36, offset: float = 0.0) -> UnifiedEpisodeRecord:
    emb = EmbodimentSpec(
        embodiment_id="franka_panda_7dof",
        dof=7,
        joint_names=tuple(f"panda_joint{i + 1}" for i in range(7)),
        end_effector_frame="panda_hand",
    )
    steps = []
    for i in range(n_steps):
        q = [offset + 0.005 * i] * 7
        dq = [0.5] * 7
        steps.append(
            adapt_franka_step_to_unified(
                {
                    "control_step_idx": i,
                    "timestamp_ns": (i + 1) * 10_000_000,
                    "control_dt_s": 0.01,
                    "q_rad": q,
                    "dq_rad_s": dq,
                    "q_target_rad": [offset + 0.005 * (i + 1)] * 7,
                }
            )
        )
    return UnifiedEpisodeRecord(
        contract_version=UNIFIED_CONTRACT_VERSION,
        episode_id=episode_id,
        embodiment=emb,
        units=dict(UNIFIED_UNITS),
        coordinate_frame=UNIFIED_COORDINATE_FRAME,
        filter_names=WALL_FILTER_NAMES,
        observable_steps=tuple(steps),
    )


def test_real_five_episodes_manifest_read_only() -> None:
    if not all(p.is_file() for p in REAL_EPISODE_PATHS):
        pytest.skip("Real experiment JSON artifacts not present locally.")
    records, manifest = build_dataset_manifest(REAL_EPISODE_PATHS, history_horizon=10, future_horizon=20)
    assert len(records) == 5
    assert manifest["num_episodes"] == 5
    assert manifest["total_control_steps"] == 2000
    assert manifest["total_causal_windows"] == 1855
    for ep in manifest["episodes"]:
        assert ep["wrench_6d_present_frames"] == 0
        assert ep["per_filter_friction_available"] is False
        assert len(ep["source_sha256"]) == 64


def test_episode_split_isolation_and_overlap_rejected() -> None:
    eps = [_make_syn_episode("e0"), _make_syn_episode("e1"), _make_syn_episode("e2")]
    out = split_episodes_to_windows(eps, train_ids=["e0"], val_ids=["e1"], test_ids=["e2"])
    assert out["audit"]["split_clean"] is True
    assert len(out["splits"]["train"]) == 7  # 36 - 10 - 20 + 1

    with pytest.raises(ValueError, match="Episode split leakage detected"):
        split_episodes_to_windows(eps, train_ids=["e0", "e1"], val_ids=["e1"], test_ids=["e2"])


def test_governance_gates_fail_closed() -> None:
    # Offline training must reject missing training_permitted or offline_training_authorized
    with pytest.raises(PermissionError, match="training_permitted"):
        assert_training_authorized({"training_permitted": 0, "offline_training_authorized": 1, "execution_authorized": 0})
    with pytest.raises(PermissionError, match="offline_training_authorized"):
        assert_training_authorized({"training_permitted": 1, "offline_training_authorized": 0, "execution_authorized": 0})
    # Offline training must NEVER allow physical/live robot execution_authorized != 0
    with pytest.raises(PermissionError, match="execution_authorized"):
        assert_training_authorized({"training_permitted": 1, "offline_training_authorized": 1, "execution_authorized": 1})
    # Valid offline-only permission passes with execution_authorized strictly 0
    assert_training_authorized({"training_permitted": 1, "offline_training_authorized": 1, "execution_authorized": 0})
    with pytest.raises(PermissionError, match="persistence_enabled"):
        assert_persistence_authorized({"persistence_enabled": 0})

    w = build_unified_causal_windows(_make_syn_episode("e0"))
    with pytest.raises(PermissionError):
        train_franka_hctt_predictive(w, w, w, {"training_permitted": 0, "offline_training_authorized": 0, "execution_authorized": 0})


def test_reproducibility_preconditions_fail_closed(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text('{"ok": true}', encoding="utf-8")
    import hashlib
    cfg_sha = hashlib.sha256(cfg_file.read_bytes()).hexdigest()
    out_dir = tmp_path / "new_exp_dir"
    manifest = {"manifest_sha256": "a" * 64, "num_episodes": 5}
    splits = {"train": [1, 2], "val": [3], "test": [4]}
    arch = {"d_model": 32, "num_layers": 1, "num_heads": 2, "d_head": 16, "ffn_mult": 2}
    from probe1_world_model.franka_hctt_world_model import FrankaHCTTWorldModel
    n_params = sum(p.numel() for p in FrankaHCTTWorldModel(**arch).parameters())

    ok = verify_reproducibility_preconditions(
        config_path=cfg_file,
        expected_config_sha256=cfg_sha,
        manifest=manifest,
        expected_manifest_sha256="a" * 64,
        expected_num_episodes=5,
        split_windows=splits,
        expected_split_counts={"train": 2, "val": 1, "test": 1},
        model_arch=arch,
        expected_param_count=n_params,
        output_dir=out_dir,
    )
    assert ok["output_dir_absent"] is True

    with pytest.raises(ValueError, match="Config SHA-256 mismatch"):
        verify_reproducibility_preconditions(
            config_path=cfg_file, expected_config_sha256="0" * 64,
            manifest=manifest, expected_manifest_sha256="a" * 64,
            expected_num_episodes=5, split_windows=splits,
            expected_split_counts={"train": 2, "val": 1, "test": 1},
            model_arch=arch, expected_param_count=n_params, output_dir=out_dir,
        )
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        verify_reproducibility_preconditions(
            config_path=cfg_file, expected_config_sha256=cfg_sha,
            manifest=manifest, expected_manifest_sha256="b" * 64,
            expected_num_episodes=5, split_windows=splits,
            expected_split_counts={"train": 2, "val": 1, "test": 1},
            model_arch=arch, expected_param_count=n_params, output_dir=out_dir,
        )
    with pytest.raises(ValueError, match="window count mismatch"):
        verify_reproducibility_preconditions(
            config_path=cfg_file, expected_config_sha256=cfg_sha,
            manifest=manifest, expected_manifest_sha256="a" * 64,
            expected_num_episodes=5, split_windows=splits,
            expected_split_counts={"train": 999, "val": 1, "test": 1},
            model_arch=arch, expected_param_count=n_params, output_dir=out_dir,
        )
    with pytest.raises(ValueError, match="parameter count mismatch"):
        verify_reproducibility_preconditions(
            config_path=cfg_file, expected_config_sha256=cfg_sha,
            manifest=manifest, expected_manifest_sha256="a" * 64,
            expected_num_episodes=5, split_windows=splits,
            expected_split_counts={"train": 2, "val": 1, "test": 1},
            model_arch=arch, expected_param_count=n_params + 1, output_dir=out_dir,
        )
    out_dir.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        verify_reproducibility_preconditions(
            config_path=cfg_file, expected_config_sha256=cfg_sha,
            manifest=manifest, expected_manifest_sha256="a" * 64,
            expected_num_episodes=5, split_windows=splits,
            expected_split_counts={"train": 2, "val": 1, "test": 1},
            model_arch=arch, expected_param_count=n_params, output_dir=out_dir,
        )


def test_normalizer_roundtrip_and_calibration_metrics() -> None:
    x = torch.randn(8, 10, 14) * 2.0 + 3.0
    norm = StateNormalizer.fit_on_train(x)
    rec = norm.denormalize(norm.normalize(x))
    assert torch.allclose(x, rec, atol=1e-5)

    target = torch.zeros(16, 20, 14)
    mean = torch.zeros(16, 20, 14)
    logvar = torch.zeros(16, 20, 14)  # std = 1.0
    cal = compute_calibration_metrics(mean, logvar, target, horizons=(1, 3, 5, 10, 20))
    assert cal["horizons_evaluated"] == ["h1", "h3", "h5", "h10", "h20"]
    assert cal["per_horizon"]["h1"]["coverage_1sigma"] == pytest.approx(1.0)
    assert np.isfinite(cal["per_horizon"]["h20"]["gaussian_nll"])


def test_training_checkpoint_reload_mechanics_only(tmp_path: Path) -> None:
    # Synthetic tiny-model mechanics test ONLY — NOT real-world predictive evidence
    eps = [
        _make_syn_episode("syn_tr_0", n_steps=34, offset=0.0),
        _make_syn_episode("syn_va_0", n_steps=34, offset=0.1),
        _make_syn_episode("syn_te_0", n_steps=34, offset=0.2),
    ]
    split = split_episodes_to_windows(eps, train_ids=["syn_tr_0"], val_ids=["syn_va_0"], test_ids=["syn_te_0"])
    ckpt_path = tmp_path / "syn_mechanics_test.pt"
    cfg = {
        "training_permitted": 1,
        "offline_training_authorized": 1,
        "execution_authorized": 0,
        "persistence_enabled": 1,
        "seed": 123,
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 1e-3,
        "dt_s": 0.01,
        "prediction_horizons": [1, 3, 5, 10, 20],
        "model_arch": {"d_model": 32, "num_layers": 1, "num_heads": 2, "d_head": 16, "ffn_mult": 2},
    }
    res = train_franka_hctt_predictive(
        split["splits"]["train"],
        split["splits"]["val"],
        split["splits"]["test"],
        cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )
    assert res["checkpoint"] is not None
    assert Path(res["checkpoint"]["path"]).is_file()
    assert len(res["checkpoint"]["sha256"]) == 64
    assert res["test_evaluation"]["wrench_6d_used"] is False
    assert res["test_evaluation"]["hctt_calibration"]["horizons_evaluated"] == ["h1", "h3", "h5", "h10", "h20"]

    reloaded = evaluate_checkpoint(ckpt_path, split["splits"]["test"], dt_s=0.01)
    assert reloaded["hctt_state_metrics"]["per_horizon"]["h1"]["q_rmse_rad"] == pytest.approx(
        res["test_evaluation"]["hctt_state_metrics"]["per_horizon"]["h1"]["q_rmse_rad"],
        abs=1e-6,
    )
