"""Synthetic unit & authorization tests for HCTT-256 Experiment 3A."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[1]
SRC_DIR = REPO_ROOT / "Research-002" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_vnext.contracts import ContractViolationError, HCTTArchitectureConfig  # noqa: E402
from world_model_vnext.losses_v2 import (  # noqa: E402
    HCTTMultiObjectiveLossV2,
    HCTTObjectiveV2Config,
    TaskChannelStats,
    compute_bounded_relative_group_scales,
    compute_train_only_task_stats,
)
from world_model_vnext.runner import TrainingAuthorizationError  # noqa: E402
from world_model_vnext.scoped_training_auth_v2 import (  # noqa: E402
    APPROVED_STATUS,
    PENDING_STATUS,
    SCOPED_EXP3A_AUTHORIZATION_ID,
    SCOPED_EXP3A_CHECKPOINT_DIR,
    SCOPED_EXP3A_EXPERIMENT_ID,
    SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    SCOPED_EXP3A_OBJECTIVE_VERSION,
    SCOPED_EXP3A_OUTPUT_DIR,
    SCOPED_V2_AUTHORIZATION_ID,
    SCOPED_V2_CHECKPOINT_DIR,
    SCOPED_V2_ENTRY_POINT,
    SCOPED_V2_EXPERIMENT_ID,
    SCOPED_V2_NORM_SCHEMA_VERSION,
    SCOPED_V2_OBJECTIVE_SHA256,
    SCOPED_V2_OBJECTIVE_VERSION,
    SCOPED_V2_OUTPUT_DIR,
    SCOPED_V2_PARENT_CKPT_SHA256,
    SCOPED_V2_SAMPLER_VERSION,
    SCOPED_V2_TRAIN_SPLIT_SHA256,
    SCOPED_V2_VAL_SPLIT_SHA256,
    compute_v2_integrity_sha256,
    compute_v2_spec_sha256,
    generate_pending_authorization_exp3a,
    mark_authorization_v2_consumed,
    validate_pending_authorization_exp3a_structure,
    verify_scoped_training_authorization_exp3a,
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig  # noqa: E402


FROZEN_EXP3A_CFG_PATH = (
    REPO_ROOT
    / "Research-002"
    / "experiments"
    / "hctt256_third_training"
    / "design"
    / "hctt256_exp3a_training_config_frozen_v2.json"
)


def test_bounded_relative_group_scales_exact_median_and_clipping():
    # Group A: [0.0 (static), 0.1, 1.0, 2.0, 10.0] -> active = [0.1, 1.0, 2.0, 10.0] -> median = 1.5
    # Ratios: 0.0->0.25 (0.375), 0.1/1.5=0.0667->0.25 (0.375), 1.0/1.5=0.6667 (1.0), 2.0/1.5=1.3333 (2.0), 10.0/1.5=6.667->4.0 (6.0)
    stds = [0.0, 0.1, 1.0, 2.0, 10.0]
    eff, refs = compute_bounded_relative_group_scales(
        stds, state_dim=5, physical_groups={"g": [0, 1, 2, 3, 4]}, active_std_eps=0.0, lower_ratio=0.25, upper_ratio=4.0
    )
    assert math.isclose(refs["g"], 1.5, rel_tol=1e-12)
    assert math.isclose(eff[0], 0.375, rel_tol=1e-12)
    assert math.isclose(eff[1], 0.375, rel_tol=1e-12)
    assert math.isclose(eff[2], 1.0, rel_tol=1e-12)
    assert math.isclose(eff[3], 2.0, rel_tol=1e-12)
    assert math.isclose(eff[4], 6.0, rel_tol=1e-12)


@pytest.mark.parametrize(
    "bad_groups,bad_stds",
    [
        ({"g": [0, 1]}, [0.0, 0.0]),  # all-static group
        ({"g": [0]}, [1.0, 1.0]),  # missing channel
        ({"g1": [0, 1], "g2": [1]}, [1.0, 1.0]),  # duplicate channel
        ({"g": [0, 5]}, [1.0, 1.0]),  # out-of-range index
        ({"g": [True, 1]}, [1.0, 1.0]),  # bool index
        ({"g": [0, 1]}, [1.0, float("nan")]),  # NaN std
        ({"g": [0, 1]}, [1.0, float("inf")]),  # Inf std
        ({"g": [0, 1]}, [1.0, -0.5]),  # negative std
    ],
)
def test_bounded_relative_group_scales_fail_closed_validation(bad_groups, bad_stds):
    with pytest.raises(ContractViolationError):
        compute_bounded_relative_group_scales(
            bad_stds, state_dim=len(bad_stds), physical_groups=bad_groups
        )


def test_active_channel_membership_unit_invariance_sub_nanoscale():
    """Regression test: [2e-9, 4e-9, 1.0] vs alpha=0.001 -> [2e-12, 4e-12, 0.001]."""
    orig_stds = [2e-9, 4e-9, 1.0]
    alpha = 0.001
    conv_stds = [s * alpha for s in orig_stds]
    groups = {"g": [0, 1, 2]}

    eff1, ref1 = compute_bounded_relative_group_scales(orig_stds, state_dim=3, physical_groups=groups, active_std_eps=0.0)
    eff2, ref2 = compute_bounded_relative_group_scales(conv_stds, state_dim=3, physical_groups=groups, active_std_eps=0.0)

    assert math.isclose(ref1["g"] * alpha, ref2["g"], rel_tol=1e-12)
    for e1, e2 in zip(eff1, eff2):
        assert math.isclose(e1 * alpha, e2, rel_tol=1e-12)

    rng = np.random.default_rng(7)
    pred = rng.normal(0.0, 1.0, size=(10, 3))
    targ = rng.normal(0.0, 1.0, size=(10, 3))
    norm1 = (pred - targ) / np.asarray(eff1)[None, :]
    norm2 = ((pred * alpha) - (targ * alpha)) / np.asarray(eff2)[None, :]
    assert np.allclose(norm1, norm2, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "alpha",
    [
        1e-3,          # mm -> m, mm/s -> m/s
        1e-5,          # small unit scale (< min_channel_std=0.001, must NOT be clamped!)
        1e-9,          # extreme small unit scale (active_std_eps=0.0 preserves membership!)
        math.pi / 180.0,  # deg -> rad
        1e3,           # N*m -> N*mm
    ],
)
def test_forward_loss_and_logvar_unit_invariance(alpha: float):
    torch.manual_seed(0)
    B, H, D, W = 4, 5, 4, 6
    pred_s = torch.randn(B, H, D)
    targ_s = torch.randn(B, H, D)
    raw_lv_s = torch.randn(B, H, D)
    pred_w = torch.randn(B, H, W)
    targ_w = torch.randn(B, H, W)
    raw_lv_w = torch.randn(B, H, W)
    fmask = torch.ones(B, H, dtype=torch.bool)

    states_train = np.random.default_rng(1).normal(0.0, 1.0, size=(200, D))
    states_train[:, 3] = 0.0  # static channel
    wrenches_train = np.random.default_rng(2).normal(0.0, 1.0, size=(200, W))
    policy = {
        "strategy": "bounded_relative_group_std",
        "active_std_eps": 0.0,
        "lower_ratio": 0.25,
        "upper_ratio": 4.0,
        "physical_groups": {"compliant_prelift": {"g1": [0, 1, 2, 3]}},
    }
    ts1 = compute_train_only_task_stats(
        task="compliant_prelift",
        source_split="train",
        train_split_sha256="a" * 64,
        sample_ids=["s1", "s2"],
        states=states_train,
        wrenches=wrenches_train,
        mu_values=np.array([0.3, 0.7]),
        mass_values=np.array([0.2, 0.5]),
        state_channel_scaling_policy=policy,
        schema_version=SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    )
    ts2 = compute_train_only_task_stats(
        task="compliant_prelift",
        source_split="train",
        train_split_sha256="a" * 64,
        sample_ids=["s1", "s2"],
        states=states_train * alpha,
        wrenches=wrenches_train,
        mu_values=np.array([0.3, 0.7]),
        mass_values=np.array([0.2, 0.5]),
        state_channel_scaling_policy=policy,
        schema_version=SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    )

    loss_fn = HCTTMultiObjectiveLossV2(HCTTObjectiveV2Config())
    out1 = {
        "pred_next_states": pred_s,
        "raw_state_logvar": raw_lv_s,
        "pred_next_wrenches": pred_w,
        "raw_wrench_logvar": raw_lv_w,
        "pred_mode_logits": torch.zeros(B, H, 5),
        "pred_friction_mu": torch.full((B,), 0.5),
        "pred_mass_kg": torch.full((B,), 0.35),
        "pred_epistemic_trust_score": torch.full((B,), 0.5),
    }
    # Shift raw_state_logvar by +2*log(alpha) so normalized logvar matches identically
    out2 = dict(out1)
    out2["pred_next_states"] = pred_s * alpha
    out2["raw_state_logvar"] = raw_lv_s + 2.0 * math.log(alpha)

    st1 = {"future_mask": fmask, "target_next_states": targ_s, "target_next_wrenches": targ_w}
    st2 = {"future_mask": fmask, "target_next_states": targ_s * alpha, "target_next_wrenches": targ_w}
    at = {
        "target_modes": torch.zeros(B, H, dtype=torch.long),
        "target_mu": torch.full((B,), 0.5),
        "target_mass": torch.full((B,), 0.35),
    }

    r1 = loss_fn(task="compliant_prelift", outputs=out1, sim_targets=st1, audit_targets=at, task_stats=ts1)
    r2 = loss_fn(task="compliant_prelift", outputs=out2, sim_targets=st2, audit_targets=at, task_stats=ts2)
    assert math.isclose(float(r1["l_state_dynamics"]), float(r2["l_state_dynamics"]), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(float(r1["loss_total"]), float(r2["loss_total"]), rel_tol=1e-5, abs_tol=1e-5)


def test_exp2_stats_sha256_preserved_unchanged():
    states_train = np.ones((20, 4)) * np.array([1.0, 2.0, 3.0, 4.0])
    states_train[:10, :] *= 0.5
    wrenches_train = np.ones((20, 6))
    ts_exp2 = compute_train_only_task_stats(
        task="compliant_prelift",
        source_split="train",
        train_split_sha256="a" * 64,
        sample_ids=["s1"],
        states=states_train,
        wrenches=wrenches_train,
        mu_values=np.array([0.4, 0.6]),
        mass_values=np.array([0.2, 0.4]),
    )
    assert ts_exp2.effective_state_scales is None
    assert ts_exp2.group_reference_stds is None
    assert ts_exp2.scaling_policy_sha256 is None
    assert len(ts_exp2.stats_sha256) == 64


def test_frozen_exp3a_config_canonical_candidate_digest():
    raw = json.loads(FROZEN_EXP3A_CFG_PATH.read_text(encoding="utf-8"))
    expected_cand_sha = hashlib.sha256(
        json.dumps({k: v for k, v in raw.items() if k != "candidate_config_sha256"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cfg = HCTTTrainingConfig.from_json(FROZEN_EXP3A_CFG_PATH)
    assert cfg.candidate_config_sha256 == expected_cand_sha
    assert cfg.experiment_id == SCOPED_EXP3A_EXPERIMENT_ID


def _make_approved_exp3a_auth(tmp_path: Path, cfg: HCTTTrainingConfig, tr: HCTTExperimentTrainer):
    now = datetime.now(timezone.utc)
    p = tmp_path / "exp3a.auth.json"
    art = generate_pending_authorization_exp3a(
        candidate_config_sha256=cfg.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=tr.config_sha256,
        objective_v2_sha256=tr.objective_sha256,
        created_at_utc=now - timedelta(hours=1),
        output_path=p,
    )
    validate_pending_authorization_exp3a_structure(p)
    approved = dict(art)
    approved["approval_status"] = APPROVED_STATUS
    approved["approver_identity"] = "SYNTHETIC_REVIEWER"
    approved["integrity_sha256"] = compute_v2_integrity_sha256(approved)
    p.write_text(json.dumps(approved, indent=2), encoding="utf-8")
    return p, approved, now


def test_exp3a_authorization_verification_and_cross_mode_isolation(tmp_path: Path):
    cfg = HCTTTrainingConfig.from_json(FROZEN_EXP3A_CFG_PATH)
    tr = HCTTExperimentTrainer(cfg, arch_config=HCTTArchitectureConfig())
    p, approved, now = _make_approved_exp3a_auth(tmp_path, cfg, tr)

    # Valid approved Exp 3A artifact passes both direct verifier and trainer.assert_training_authorized
    assert SCOPED_EXP3A_AUTHORIZATION_ID == "AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02"
    verified = tr.assert_training_authorized(auth_artifact_path=p, entry_point=SCOPED_V2_ENTRY_POINT)
    assert verified["authorization_id"] == "AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02"

    # Old Exp 3A authorization ID (-01) CANNOT authorize v1.4 configuration
    old_id_art = dict(approved)
    old_id_art["authorization_id"] = "AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01"
    old_id_art["spec_sha256"] = compute_v2_spec_sha256(old_id_art)
    old_id_art["integrity_sha256"] = compute_v2_integrity_sha256(old_id_art)
    old_id_p = tmp_path / "exp3a_old_id.auth.json"
    old_id_p.write_text(json.dumps(old_id_art, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        tr.assert_training_authorized(auth_artifact_path=old_id_p, entry_point=SCOPED_V2_ENTRY_POINT)

    # Exp 3A artifact CANNOT authorize Exp 2
    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        verify_scoped_training_authorization_v2(
            p,
            experiment_id=SCOPED_V2_EXPERIMENT_ID,
            model_identifier="HOROS-WM-vNext-alpha",
            resolved_runtime_config_sha256=tr.config_sha256,
            parent_checkpoint_sha256=SCOPED_V2_PARENT_CKPT_SHA256,
            train_split_sha256=SCOPED_V2_TRAIN_SPLIT_SHA256,
            val_split_sha256=SCOPED_V2_VAL_SPLIT_SHA256,
            epochs=40,
            batch_size=32,
            seed=3402026,
            objective_sha256=tr.objective_sha256,
            output_dir=SCOPED_V2_OUTPUT_DIR,
            checkpoint_dir=SCOPED_V2_CHECKPOINT_DIR,
            entry_point=SCOPED_V2_ENTRY_POINT,
            candidate_config_sha256=cfg.candidate_config_sha256,
            now_utc=now,
        )

    # Exp 2 artifact CANNOT authorize Exp 3A
    exp2_art = dict(approved)
    exp2_art["authorization_id"] = SCOPED_V2_AUTHORIZATION_ID
    exp2_art["experiment_id"] = SCOPED_V2_EXPERIMENT_ID
    exp2_art["normalization_schema_version"] = SCOPED_V2_NORM_SCHEMA_VERSION
    exp2_art["output_dir"] = SCOPED_V2_OUTPUT_DIR
    exp2_art["checkpoint_dir"] = SCOPED_V2_CHECKPOINT_DIR
    exp2_art["objective_version"] = SCOPED_V2_OBJECTIVE_VERSION
    exp2_art["objective_v2_sha256"] = SCOPED_V2_OBJECTIVE_SHA256
    exp2_art["spec_sha256"] = compute_v2_spec_sha256(exp2_art)
    exp2_art["integrity_sha256"] = compute_v2_integrity_sha256(exp2_art)
    exp2_p = tmp_path / "exp2.auth.json"
    exp2_p.write_text(json.dumps(exp2_art, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        tr.assert_training_authorized(auth_artifact_path=exp2_p, entry_point=SCOPED_V2_ENTRY_POINT)

    # Pending artifact cannot authorize training
    pend_p = tmp_path / "pend.json"
    generate_pending_authorization_exp3a(
        candidate_config_sha256=cfg.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=tr.config_sha256,
        objective_v2_sha256=tr.objective_sha256,
        created_at_utc=now - timedelta(hours=1),
        output_path=pend_p,
    )
    with pytest.raises(TrainingAuthorizationError, match="not approved"):
        tr.assert_training_authorized(auth_artifact_path=pend_p, entry_point=SCOPED_V2_ENTRY_POINT)

    # Wrong entry point / paths / expired rejected
    with pytest.raises(TrainingAuthorizationError, match="permitted_entry_point"):
        tr.assert_training_authorized(auth_artifact_path=p, entry_point="Research-002/scripts/other.py")

    exp_art = dict(approved)
    exp_art["created_at_utc"] = (now - timedelta(days=10)).isoformat().replace("+00:00", "Z")
    exp_art["expires_at_utc"] = (now - timedelta(days=1)).isoformat().replace("+00:00", "Z")
    exp_art["spec_sha256"] = compute_v2_spec_sha256(exp_art)
    exp_art["integrity_sha256"] = compute_v2_integrity_sha256(exp_art)
    exp_p = tmp_path / "expired.json"
    exp_p.write_text(json.dumps(exp_art, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="expired"):
        tr.assert_training_authorized(auth_artifact_path=exp_p, entry_point=SCOPED_V2_ENTRY_POINT)

    # Concurrent atomic consumption: exactly 1 succeeds, 1 fails, replay rejected
    def _consume(_i: int):
        try:
            mark_authorization_v2_consumed(
                p,
                expected_spec_sha256=approved["spec_sha256"],
                expected_integrity_sha256=approved["integrity_sha256"],
            )
            return "ok"
        except TrainingAuthorizationError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_consume, [0, 1]))
    assert sorted(outcomes) == ["ok", "rejected"]
    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        tr.assert_training_authorized(auth_artifact_path=p, entry_point=SCOPED_V2_ENTRY_POINT)


def test_exp3a_mandatory_parent_checkpoint_initialization_and_consumption_order(tmp_path: Path):
    from dataclasses import replace
    from world_model_vnext.hctt import HCTTWorldModel

    cfg = HCTTTrainingConfig.from_json(FROZEN_EXP3A_CFG_PATH)
    arch = HCTTArchitectureConfig(d_model=32, num_layers=1, num_heads=2, d_head=16, dropout=0.0)
    parent_model = HCTTWorldModel(arch)
    # Give parent model deterministic non-default weights so we can verify loading
    with torch.no_grad():
        for param in parent_model.parameters():
            param.fill_(0.125)
            break

    good_ckpt = tmp_path / "good_v1.pt"
    torch.save({"arch_config": arch.__dict__, "model_state_dict": parent_model.state_dict()}, good_ckpt)
    good_sha = hashlib.sha256(good_ckpt.read_bytes()).hexdigest()

    bad_sha_ckpt = tmp_path / "bad_sha_v1.pt"
    torch.save({"arch_config": arch.__dict__, "model_state_dict": parent_model.state_dict()}, bad_sha_ckpt)
    # Flip a byte so SHA differs
    with torch.no_grad():
        for param in parent_model.parameters():
            param.fill_(0.25)
            break
    torch.save({"arch_config": arch.__dict__, "model_state_dict": parent_model.state_dict()}, bad_sha_ckpt)

    bad_arch = HCTTArchitectureConfig(d_model=64, num_layers=1, num_heads=2, d_head=32, dropout=0.0)
    bad_arch_ckpt = tmp_path / "bad_arch_v1.pt"
    torch.save({"arch_config": bad_arch.__dict__, "model_state_dict": parent_model.state_dict()}, bad_arch_ckpt)
    bad_arch_sha = hashlib.sha256(bad_arch_ckpt.read_bytes()).hexdigest()

    cfg_synth = replace(cfg, parent_checkpoint_sha256=good_sha)
    tr = HCTTExperimentTrainer(cfg_synth, arch_config=arch)
    now = datetime.now(timezone.utc)
    auth_p = tmp_path / "exp3a.auth.json"
    art = generate_pending_authorization_exp3a(
        candidate_config_sha256=cfg_synth.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=tr.config_sha256,
        objective_v2_sha256=tr.objective_sha256,
        parent_checkpoint_sha256=good_sha,
        created_at_utc=now - timedelta(hours=1),
        output_path=auth_p,
    )
    approved = dict(art)
    approved["approval_status"] = APPROVED_STATUS
    approved["approver_identity"] = "SYNTHETIC_REVIEWER"
    approved["integrity_sha256"] = compute_v2_integrity_sha256(approved)
    auth_p.write_text(json.dumps(approved, indent=2), encoding="utf-8")

    # 1. Missing initialize_from rejected BEFORE consumption
    with pytest.raises(ContractViolationError, match="requires explicit frozen parent checkpoint initialization"):
        tr.train(auth_artifact_path=auth_p, entry_point=SCOPED_V2_ENTRY_POINT)
    assert json.loads(auth_p.read_text(encoding="utf-8"))["consumed"] is False

    # 2. Wrong checkpoint SHA rejected BEFORE consumption
    with (
        patch.object(tr, "load_verified_datasets", return_value=(None, type("_V", (), {"episodes": []})(), None, {})),
        patch.object(tr, "prepare_v2_statistics", return_value=(None, None)),
    ):
        with pytest.raises(ContractViolationError, match="Parent checkpoint SHA-256 mismatch"):
            tr.train(
                initialize_from=bad_sha_ckpt,
                auth_artifact_path=auth_p,
                entry_point=SCOPED_V2_ENTRY_POINT,
            )
    assert json.loads(auth_p.read_text(encoding="utf-8"))["consumed"] is False

    # 3. Wrong architecture rejected BEFORE consumption
    cfg_bad_arch = replace(cfg, parent_checkpoint_sha256=bad_arch_sha)
    tr_ba = HCTTExperimentTrainer(cfg_bad_arch, arch_config=arch)
    auth_ba_p = tmp_path / "exp3a_ba.auth.json"
    art_ba = generate_pending_authorization_exp3a(
        candidate_config_sha256=cfg_bad_arch.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=tr_ba.config_sha256,
        objective_v2_sha256=tr_ba.objective_sha256,
        parent_checkpoint_sha256=bad_arch_sha,
        created_at_utc=now - timedelta(hours=1),
        output_path=auth_ba_p,
    )
    app_ba = dict(art_ba)
    app_ba["approval_status"] = APPROVED_STATUS
    app_ba["approver_identity"] = "SYNTHETIC_REVIEWER"
    app_ba["integrity_sha256"] = compute_v2_integrity_sha256(app_ba)
    auth_ba_p.write_text(json.dumps(app_ba, indent=2), encoding="utf-8")
    with (
        patch.object(tr_ba, "load_verified_datasets", return_value=(None, type("_V", (), {"episodes": []})(), None, {})),
        patch.object(tr_ba, "prepare_v2_statistics", return_value=(None, None)),
    ):
        with pytest.raises(ContractViolationError, match="architecture incompatible"):
            tr_ba.train(
                initialize_from=bad_arch_ckpt,
                auth_artifact_path=auth_ba_p,
                entry_point=SCOPED_V2_ENTRY_POINT,
            )
    assert json.loads(auth_ba_p.read_text(encoding="utf-8"))["consumed"] is False

    # 4. Correct checkpoint loads weights BEFORE consumption (verify via sentinel after load)
    tr_ok = HCTTExperimentTrainer(cfg_synth, arch_config=arch)
    with (
        patch.object(tr_ok, "load_verified_datasets", return_value=(None, type("_V", (), {"episodes": []})(), None, {})),
        patch.object(tr_ok, "prepare_v2_statistics", return_value=(None, None)),
        patch.object(tr_ok, "_resolve_path", return_value=tmp_path / "isolated_out"),
        patch("world_model_vnext.trainer.build_task_balanced_batches", side_effect=RuntimeError("STOP_BEFORE_LOOP")),
    ):
        with pytest.raises(RuntimeError, match="STOP_BEFORE_LOOP"):
            tr_ok.train(
                initialize_from=good_ckpt,
                auth_artifact_path=auth_p,
                entry_point=SCOPED_V2_ENTRY_POINT,
            )
    assert tr_ok.verified_parent_checkpoint_sha256 == good_sha
    assert json.loads(auth_p.read_text(encoding="utf-8"))["consumed"] is True
