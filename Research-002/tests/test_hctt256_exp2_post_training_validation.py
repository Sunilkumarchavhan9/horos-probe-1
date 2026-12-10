"""Synthetic tests for HCTT-256 Experiment 2 read-only post-training validation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[1]
SRC_DIR = REPO_ROOT / "Research-002" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-002" / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from world_model_vnext.contracts import HCTTArchitectureConfig, LOCKED_HCTT_CONFIG  # noqa: E402
from world_model_vnext.hctt import HCTTWorldModel  # noqa: E402
from world_model_vnext.trainer import HCTTTrainingConfig, compute_split_sha256  # noqa: E402

_VAL_SPEC = importlib.util.spec_from_file_location(
    "run_hctt256_exp2_validation", SCRIPTS_DIR / "run_hctt256_exp2_validation.py"
)
assert _VAL_SPEC is not None and _VAL_SPEC.loader is not None
val_mod = importlib.util.module_from_spec(_VAL_SPEC)
_VAL_SPEC.loader.exec_module(val_mod)


def _make_synthetic_val_episode(sample_id: str, task: str, mass_val: float, mu_val: float, T: int = 32):
    from world_model_vnext.dataset import EpisodeArrayRecord

    s_dim = 23 if task == "compliant_prelift" else 15
    a_dim = 5 if task == "compliant_prelift" else 6
    rng = np.random.default_rng(abs(hash(sample_id)) % (2**31))
    states = rng.normal(0.0, 0.2, size=(T - 1, s_dim)).astype(np.float32)
    next_states = rng.normal(0.0, 0.2, size=(T - 1, s_dim)).astype(np.float32)
    actions = rng.normal(0.0, 0.1, size=(T - 1, a_dim)).astype(np.float32)
    wrenches = rng.normal(0.0, 0.2, size=(T - 1, 6)).astype(np.float32)
    next_wrenches = rng.normal(0.0, 0.2, size=(T - 1, 6)).astype(np.float32)
    return EpisodeArrayRecord(
        sample_id=sample_id,
        task=task,
        states=states,
        actions=actions,
        next_states=next_states,
        wrenches=wrenches,
        next_wrenches=next_wrenches,
        episode_length=T - 1,
    )


class _FakeAuditLoader:
    def __init__(self, root: Path, *, allowed_sample_ids):
        self.allowed_sample_ids = list(allowed_sample_ids)
        from types import SimpleNamespace

        self._meta = {}
        self.targets_by_sample_id = {}
        for idx, sid in enumerate(self.allowed_sample_ids):
            task = "compliant_prelift" if "prelift" in sid else "peg_in_hole"
            stratum = "nominal" if idx % 2 == 0 else "nonstationary_shift"
            regime = "Regime_A" if idx % 2 == 0 else "Regime_B"
            self._meta[sid] = {
                "stratum": stratum,
                "regime": regime,
                "mu": 0.3 + 0.1 * (idx % 4),
                "mass": (0.2 + 0.05 * (idx % 3)) if task == "compliant_prelift" else 0.35,
            }
            self.targets_by_sample_id[sid] = SimpleNamespace(
                canonical_episode_id=f"canon_{sid}",
                provenance_hash=hashlib.sha256(sid.encode("utf-8")).hexdigest(),
                task=task,
                stratum=stratum,
                regime=regime,
                seed=1000 + idx,
            )

    def get_batch_targets(self, sample_ids, anchor_steps, future_mask, *, horizon: int = 20):
        B = len(sample_ids)
        T_h = int(future_mask.shape[1])
        modes = torch.zeros((B, T_h), dtype=torch.long)
        for i in range(B):
            modes[i, 0] = i % 5
        return {
            "target_modes": modes,
            "target_mu": torch.tensor([self._meta[s]["mu"] for s in sample_ids], dtype=torch.float32),
            "target_mass": torch.tensor([self._meta[s]["mass"] for s in sample_ids], dtype=torch.float32),
            "strata": [self._meta[s]["stratum"] for s in sample_ids],
            "regimes": [self._meta[s]["regime"] for s in sample_ids],
        }

    def get_episode_meta(self, sample_id: str):
        return self._meta[sample_id]

    def assert_evaluation_eligible(self) -> None:
        return None


def test_aurc_delta_and_bootstrap_helpers():
    aurc = val_mod._compute_aurc(np.array([0.1, 0.2, 0.9]), np.array([0.05, 0.10, 0.80]))
    assert aurc is not None and aurc > 0.0

    d_mse = val_mod._metric_delta(2.0, 1.0, lower_is_better=True)
    assert d_mse["abs_diff"] == -1.0
    assert d_mse["pct_improvement"] == 50.0

    d_f1 = val_mod._metric_delta(0.5, 0.75, lower_is_better=False)
    assert d_f1["abs_diff"] == 0.25
    assert d_f1["pct_improvement"] == 50.0

    ci = val_mod._episode_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_bootstrap=200, seed=7)
    assert ci["n_episodes"] == 4
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]


def test_run_exp2_post_training_validation_synthetic_read_only(tmp_path: Path):
    val_ids = ["prelift_0", "prelift_1", "pih_0", "pih_1"]
    val_sha = compute_split_sha256(val_ids)
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps({"splits": {"val": {"sample_ids": val_ids}, "calib": {"sample_ids": ["sealed_calib"]}}}),
        encoding="utf-8",
    )

    arch = HCTTArchitectureConfig(d_model=32, num_layers=1, num_heads=2, d_head=16, dropout=0.0)
    model = HCTTWorldModel(arch)
    ckpt1_p = tmp_path / "exp1_best.pt"
    ckpt2_p = tmp_path / "exp2_best.pt"
    ckpt2_last_p = tmp_path / "exp2_last.pt"
    for p, ep, gs, ov in ((ckpt1_p, 39, 100, "v1"), (ckpt2_p, 40, 200, "v2"), (ckpt2_last_p, 40, 200, "v2")):
        torch.save(
            {
                "epoch": ep,
                "global_step": gs,
                "val_loss": 1.0,
                "objective_version": ov,
                "arch_config": arch.__dict__,
                "model_state_dict": model.state_dict(),
            },
            p,
        )

    cfg1_p = tmp_path / "cfg1.json"
    cfg2_p = tmp_path / "cfg2.json"
    cfg1_p.write_text(json.dumps({"expected_val_split_sha256": val_sha}), encoding="utf-8")
    cfg2_p.write_text(json.dumps({"expected_val_split_sha256": val_sha}), encoding="utf-8")

    rep2_p = tmp_path / "training_report.json"
    rep2_p.write_text(
        json.dumps(
            {
                "experiment_id": "hctt256_stage3_exp2_objective_v2_1",
                "run_id": "AUTH-HCTT256-STAGE3-EXP2-RESUME-01",
                "selected_checkpoint_epoch": 40,
                "best_val_loss": 0.915,
                "history": [{"epoch": 40, "train_loss": 0.86, "val_loss": 0.915}],
            }
        ),
        encoding="utf-8",
    )

    seen_allowlists = []

    def _fake_ds_ctor(root, *, task_filter=None, allowed_sample_ids=None):
        seen_allowlists.append(list(allowed_sample_ids or []))
        from world_model_vnext.dataset import HCTTTemporalDataset, WindowSampleIndex

        eps = [
            _make_synthetic_val_episode(
                sid,
                "compliant_prelift" if "prelift" in sid else "peg_in_hole",
                0.25,
                0.5,
            )
            for sid in (allowed_sample_ids or [])
            if task_filter is None or (task_filter == "compliant_prelift" and "prelift" in sid) or (task_filter == "peg_in_hole" and "pih" in sid)
        ]
        ds = HCTTTemporalDataset.__new__(HCTTTemporalDataset)
        ds.training_dirs = []
        ds.allowed_sample_ids = list(allowed_sample_ids or [])
        ds.episodes = eps
        ds.history_horizon = LOCKED_HCTT_CONFIG.history_horizon
        ds.future_horizon = LOCKED_HCTT_CONFIG.max_future_horizon
        ds.max_future_horizon = LOCKED_HCTT_CONFIG.max_future_horizon
        ds.dt_s = LOCKED_HCTT_CONFIG.dt_s
        ds.windows = [
            WindowSampleIndex(
                episode_idx=ep_idx,
                sample_id=ep.sample_id,
                task=ep.task,
                anchor_step=10,
                valid_hist_len=10,
                valid_future_len=20,
            )
            for ep_idx, ep in enumerate(eps)
        ]
        return ds

    def _fake_baselines(*, val_ds, audit_loader, checkpoint_root, condition, batch_size):
        stub = {
            "horizon_metrics": {
                f"H_{h}": {"n": 2, "state_mse": 1.0, "state_rmse": 1.0} for h in (1, 3, 5, 10, 20)
            },
            "contact_mode_metrics": {"macro_f1": 0.5},
        }
        return {
            "compliant_prelift": {"B1": stub, "B2": stub, "B3": stub, "B4": {"status": "CONFORMAL_CALIBRATION_ARTIFACT_ONLY"}},
            "peg_in_hole": {"B1": stub, "B2": stub, "B3": stub, "B4": {"status": "CONFORMAL_CALIBRATION_ARTIFACT_ONLY"}},
        }

    with (
        patch.object(val_mod, "HCTTTemporalDataset", side_effect=_fake_ds_ctor),
        patch.object(val_mod, "AuditTargetLoader", side_effect=_FakeAuditLoader),
    ):
        res = val_mod.run_exp2_post_training_validation(
            exp1_best_ckpt=ckpt1_p,
            exp2_best_ckpt=ckpt2_p,
            exp2_last_ckpt=ckpt2_last_p,
            exp2_training_report_path=rep2_p,
            exp1_config_path=cfg1_p,
            exp2_config_path=cfg2_p,
            production_root=tmp_path,
            split_manifest_path=manifest_p,
            phase34_checkpoint_root=tmp_path,
            batch_size=2,
            n_bootstrap=50,
            baseline_eval_fn=_fake_baselines,
        )

    assert res["evaluation_status"] == "READ_ONLY_VALIDATION_COMPLETE"
    assert res["checkpoint_integrity"]["all_unchanged"] is True
    assert all(al == val_ids for al in seen_allowlists)
    assert res["dataset_verification"]["calib_test_holdout_accessed"] is False
    assert res["exp2"]["task_eval"]["aggregate"]["conformal_coverage"] == "UNCALIBRATED_PRETRAINING"
    assert res["exp2"]["granular"]["sys_id_diag"]["by_task"]["peg_in_hole"]["mass"]["r2_status"] == "UNAVAILABLE_CONSTANT_TARGET_0.35KG"


def test_run_exp2_post_training_validation_rejects_split_mismatch(tmp_path: Path):
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"splits": {"val": {"sample_ids": ["a"]}}}), encoding="utf-8")
    cfg1_p = tmp_path / "cfg1.json"
    cfg2_p = tmp_path / "cfg2.json"
    cfg1_p.write_text(json.dumps({"expected_val_split_sha256": "0" * 64}), encoding="utf-8")
    cfg2_p.write_text(json.dumps({"expected_val_split_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="Validation split SHA-256 mismatch"):
        val_mod.run_exp2_post_training_validation(
            exp1_best_ckpt=tmp_path / "x.pt",
            exp2_best_ckpt=tmp_path / "y.pt",
            exp2_last_ckpt=tmp_path / "z.pt",
            exp2_training_report_path=tmp_path / "r.json",
            exp1_config_path=cfg1_p,
            exp2_config_path=cfg2_p,
            production_root=tmp_path,
            split_manifest_path=manifest_p,
            phase34_checkpoint_root=tmp_path,
        )
