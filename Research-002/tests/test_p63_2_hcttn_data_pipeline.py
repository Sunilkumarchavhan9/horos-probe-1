"""P63.2 end-to-end tests for HCTT-N dataset adapter, target loader, and benchmark runner.

Uses deterministic synthetic in-memory/tmp_path fixtures only.
Does not train models, modify weights, or claim empirical scientific performance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from world_model_vnext import (
    ActionSchemaMismatchError,
    COMPROMISED_HOLDOUT_ID,
    CompromisedHoldoutError,
    ContactStatus,
    ContactToken,
    ContractViolationError,
    EXECUTION_AUTHORIZED,
    GeometryValidity,
    HCTTNAuditTargetLoader,
    HCTTNBatchCollator,
    HCTTNBenchmarkRunner,
    HCTTNConfig,
    HCTTNDataset,
    HCTTNEpisodeRecord,
    HCTTNEpisodeTargets,
    HCTTNWorldModel,
    TRAINING_PERMITTED,
    get_compromised_sample_ids,
    validate_hcttn_episode,
    verify_redacted_benchmark_output,
)


def _build_contact_tokens_and_mask(T: int, active_per_step):
    tokens = np.zeros((T, 5, 21), dtype=np.float32)
    mask = np.zeros((T, 5), dtype=bool)
    for t in range(T):
        n_act = int(active_per_step[t])
        mask[t, :n_act] = True
        for f in range(n_act):
            tok = ContactToken(
                finger_id=f,
                normal_force=5.0 + 0.1 * t + f,
                shear_force=(0.5 + 0.02 * f, -0.2),
                deformation=0.3,
                slip_velocity=(0.0, 0.0),
                status=ContactStatus.STICKING,
                surface_normal=(0.0, 0.0, 1.0),
                action_history=(0.01 * t, 0.0, 0.0),
                sensor_confidence=0.95,
                contact_position=(10.0 + f, 2.0, 0.0),
                geometry_validity=GeometryValidity.VALID_MEASURED,
            )
            tokens[t, f] = tok.to_vector(schema_version="1.1.0")
    return tokens, mask


def _make_synthetic_episode(
    sample_id: str,
    T: int = 25,
    n_contacts: int = 4,
    dynamic_break_step: int = -1,
    action_dim: int = 12,
    seed: int = 6320,
):
    rng = np.random.default_rng(seed)
    states = np.cumsum(rng.normal(0.0, 0.05, size=(T, 23)), axis=0).astype(np.float32)
    next_states = np.concatenate([states[1:], states[-1:] + 0.01], axis=0).astype(np.float32)
    actions = rng.normal(0.0, 0.2, size=(T, action_dim)).astype(np.float32)
    wrenches = rng.normal(0.0, 0.5, size=(T, 6)).astype(np.float32)
    next_wrenches = np.concatenate([wrenches[1:], wrenches[-1:] + 0.01], axis=0).astype(np.float32)

    active_per_step = [n_contacts] * T
    if 0 <= dynamic_break_step < T:
        for t in range(dynamic_break_step, T):
            active_per_step[t] = max(3, n_contacts - 1)

    contact_tokens, contact_mask = _build_contact_tokens_and_mask(T, active_per_step)
    return {
        "sample_id": sample_id,
        "task": "variable_contact_manipulation",
        "states": states,
        "actions": actions,
        "wrenches": wrenches,
        "contact_tokens": contact_tokens,
        "contact_mask": contact_mask,
        "next_states": next_states,
        "next_wrenches": next_wrenches,
    }


def _make_targets_for_episode(sample_id: str, T: int, mask: np.ndarray, seed: int, include_all: bool = True):
    if not include_all:
        return HCTTNEpisodeTargets(sample_id=sample_id, provenance_hash=f"prov_{sample_id}", seed=seed)

    rng = np.random.default_rng(seed)
    cf = rng.normal(0.0, 1.0, size=(T, 5, 3))
    cm = np.zeros((T, 5), dtype=np.int64)
    for t in range(T):
        cm[t] = (t + np.arange(5)) % 5
    return HCTTNEpisodeTargets(
        sample_id=sample_id,
        provenance_hash=f"prov_{sample_id}",
        seed=seed,
        contact_forces=cf,
        contact_modes=cm,
        time_to_slip=np.full((T, 5), 0.3, dtype=np.float64),
        time_to_slip_identifiable_mask=mask.copy(),
        contact_loss_prob=(np.arange(T * 5).reshape(T, 5) % 2).astype(np.int64),
        dynamic_mass=np.linspace(0.3, 0.6, T),
        dynamic_mass_qualified_mask=np.ones(T, dtype=bool),
        friction_estimates=np.full((T, 5), 0.55, dtype=np.float64),
        friction_identifiable_mask=mask.copy(),
        compliance_estimates=np.full((T, 5), 2.5, dtype=np.float64),
        compliance_identifiable_mask=mask.copy(),
        stability_margin=np.full((T, 1), 0.4, dtype=np.float64),
        recovery_feasibility=(np.arange(T) % 4).astype(np.int64),
        trust_score_failure=(np.arange(T) % 2).astype(np.int64),
    )


def test_p63_2_01_valid_21d_tokens_and_n_3_4_5_mixed_batch():
    ep3 = validate_hcttn_episode(_make_synthetic_episode("s_n3", T=25, n_contacts=3, seed=1))
    ep4 = validate_hcttn_episode(_make_synthetic_episode("s_n4", T=25, n_contacts=4, seed=2))
    ep5 = validate_hcttn_episode(_make_synthetic_episode("s_n5", T=25, n_contacts=5, seed=3))

    ds = HCTTNDataset(episodes=[ep3, ep4, ep5], history_horizon=10, future_horizon=20)
    assert len(ds) == 75
    collator = HCTTNBatchCollator()
    # Grab anchor_step=10 from each episode (indices 10, 35, 60)
    batch = collator([ds[10], ds[35], ds[60]])
    assert batch["inputs"]["hist_contact_tokens"].shape == (3, 10, 5, 21)
    assert batch["inputs"]["contact_mask"].shape == (3, 10, 5)
    assert batch["inputs"]["future_actions"].shape == (3, 20, 12)
    assert batch["inputs"]["contact_mask"][0, -1].sum().item() == 3
    assert batch["inputs"]["contact_mask"][1, -1].sum().item() == 4
    assert batch["inputs"]["contact_mask"][2, -1].sum().item() == 5


def test_p63_2_02_contact_creation_and_removal_and_temporal_alignment():
    raw = _make_synthetic_episode("s_dyn", T=30, n_contacts=4, dynamic_break_step=12, seed=4)
    ep = validate_hcttn_episode(raw)
    ds = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20)

    # Anchor step t=0: left-padded history of length 1, hist_actions[0..9] all zero
    s0 = ds[0]
    assert s0["valid_hist_len"] == 1
    assert np.all(s0["hist_mask"][:9] == False)
    assert bool(s0["hist_mask"][9]) is True
    assert np.allclose(s0["hist_actions"], 0.0)
    assert np.allclose(s0["future_actions"], raw["actions"][0:20])

    # Anchor step t=5: causal past actions [a_0..a_4] in right-aligned slots [5..9], slot 4=0
    s5 = ds[5]
    assert s5["valid_hist_len"] == 6
    assert np.allclose(s5["hist_actions"][4], 0.0)
    assert np.allclose(s5["hist_actions"][5:10], raw["actions"][0:5])
    assert np.allclose(s5["future_actions"][0], raw["actions"][5])

    # Incremental delta_state[0] = next_states[5] - states[5], delta_state[k] = next_states[5+k] - next_states[4+k]
    assert np.allclose(s5["target_delta_state"][0], raw["next_states"][5] - raw["states"][5], atol=1e-6)
    assert np.allclose(s5["target_delta_state"][1], raw["next_states"][6] - raw["next_states"][5], atol=1e-6)

    # Future contact mask reflects contact breaking at step 12
    assert int(s5["future_contact_mask"][0].sum()) == 4
    assert int(s5["future_contact_mask"][7].sum()) == 3  # t=5+7=12


@pytest.mark.parametrize("legacy_dim", [5, 6])
def test_p63_2_03_rejects_legacy_5d_and_6d_actions(legacy_dim: int):
    raw = _make_synthetic_episode(f"s_legacy_{legacy_dim}", T=20, action_dim=legacy_dim, seed=5)
    with pytest.raises(ActionSchemaMismatchError, match="ACTION_SCHEMA_MISMATCH"):
        validate_hcttn_episode(raw)


def test_p63_2_04_privileged_input_rejection_and_target_separation():
    raw = _make_synthetic_episode("s_priv", T=20, seed=6)
    raw["mu_true"] = np.full(20, 0.5)
    with pytest.raises(ContractViolationError):
        validate_hcttn_episode(raw)

    ep = validate_hcttn_episode(_make_synthetic_episode("s_clean", T=20, seed=6))
    ds = HCTTNDataset(episodes=[ep])
    collator = HCTTNBatchCollator()
    batch = collator([ds[0]])
    # Model inputs contain zero privileged keys or targets
    assert "target_delta_state" not in batch["inputs"]
    assert "mu_true" not in batch["inputs"]
    assert "seed" not in batch["inputs"]


def test_p63_2_05_separate_target_loader_manifest_and_unidentifiable(tmp_path: Path):
    ep = validate_hcttn_episode(_make_synthetic_episode("s_tgt", T=30, n_contacts=4, seed=7))
    ds = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")

    # Reject global 1D contact_modes in manifest target file
    bad_tgt_file = tmp_path / "bad_target.json"
    bad_tgt_bytes = json.dumps({"contact_modes": [0] * 30}).encode("utf-8")
    bad_tgt_file.write_bytes(bad_tgt_bytes)
    bad_hash = hashlib.sha256(bad_tgt_bytes).hexdigest()
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps([{"sample_id": "s_tgt", "provenance_hash": bad_hash, "episode_length": 30, "target_file": "bad_target.json"}]),
        encoding="utf-8",
    )
    with pytest.raises(ContractViolationError, match="refusing to broadcast"):
        HCTTNAuditTargetLoader(manifest_path=bad_manifest, audit_dir=tmp_path)

    # Valid target record with partial identifiability (mass qualified False)
    tgt_rec = _make_targets_for_episode("s_tgt", 30, ep.contact_mask, seed=7, include_all=True)
    tgt_rec = HCTTNEpisodeTargets(
        sample_id=tgt_rec.sample_id,
        provenance_hash=tgt_rec.provenance_hash,
        seed=tgt_rec.seed,
        contact_forces=tgt_rec.contact_forces,
        contact_modes=tgt_rec.contact_modes,
        time_to_slip=tgt_rec.time_to_slip,
        time_to_slip_identifiable_mask=tgt_rec.time_to_slip_identifiable_mask,
        contact_loss_prob=tgt_rec.contact_loss_prob,
        dynamic_mass=tgt_rec.dynamic_mass,
        dynamic_mass_qualified_mask=np.zeros(30, dtype=bool),  # Unidentifiable!
        friction_estimates=tgt_rec.friction_estimates,
        friction_identifiable_mask=tgt_rec.friction_identifiable_mask,
        compliance_estimates=tgt_rec.compliance_estimates,
        compliance_identifiable_mask=tgt_rec.compliance_identifiable_mask,
        stability_margin=tgt_rec.stability_margin,
        recovery_feasibility=tgt_rec.recovery_feasibility,
        trust_score_failure=tgt_rec.trust_score_failure,
    )
    loader = HCTTNAuditTargetLoader(records=[tgt_rec])
    runner = HCTTNBenchmarkRunner()
    model = HCTTNWorldModel(HCTTNConfig())
    report = runner.run_read_only_benchmark(
        dataset=ds, model=model, target_loader=loader, allow_synthetic_verification=True
    )
    verify_redacted_benchmark_output(report)
    assert report["head_metrics"]["dynamic_mass"]["status"] == "UNIDENTIFIABLE"
    assert report["head_metrics"]["inertia"]["status"] == "UNSUPPORTED"


def test_p63_2_06_compromised_holdout_and_split_disjointness(tmp_path: Path):
    runner = HCTTNBenchmarkRunner()
    with pytest.raises(CompromisedHoldoutError):
        runner.audit_dataset([f"Research-002/experiments/stage35_production/{COMPROMISED_HOLDOUT_ID}"])

    comp_sid = sorted(get_compromised_sample_ids())[0]
    with pytest.raises(CompromisedHoldoutError):
        validate_hcttn_episode(_make_synthetic_episode(comp_sid, T=20, seed=8))

    ep1 = validate_hcttn_episode(_make_synthetic_episode("s_split_1", T=25, seed=9))
    ds = HCTTNDataset(episodes=[ep1])
    with pytest.raises(ContractViolationError, match="Split overlap"):
        runner.validate_dataset(ds, split_sample_ids={"train": {"s_split_1"}, "test": {"s_split_1"}})


def test_p63_2_07_missing_targets_untrained_checkpoint_rejection_and_e2e_pipeline():
    episodes = [
        validate_hcttn_episode(_make_synthetic_episode("e2e_n3", T=30, n_contacts=3, seed=10)),
        validate_hcttn_episode(_make_synthetic_episode("e2e_n4", T=30, n_contacts=4, seed=11)),
        validate_hcttn_episode(_make_synthetic_episode("e2e_n5", T=30, n_contacts=5, seed=12)),
    ]
    ds = HCTTNDataset(episodes=episodes, history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    model = HCTTNWorldModel(HCTTNConfig())
    runner = HCTTNBenchmarkRunner()

    # Without trained checkpoint and without allow_synthetic_verification -> refuses real execution
    with pytest.raises(ContractViolationError, match="No eligible trained HCTT-N checkpoint"):
        runner.run_read_only_benchmark(dataset=ds, model=model, checkpoint_path=None)

    # Missing privileged targets -> NOT_AVAILABLE reported honestly for target-loader heads
    sparse_targets = HCTTNAuditTargetLoader(
        records=[_make_targets_for_episode(ep.sample_id, 30, ep.contact_mask, seed=20 + i, include_all=False) for i, ep in enumerate(episodes)]
    )
    report = runner.run_read_only_benchmark(
        dataset=ds, model=model, target_loader=sparse_targets, allow_synthetic_verification=True
    )
    assert report["topology_counts"] == {"N=3": 2, "N=4": 2, "N=5": 2}
    assert report["head_metrics"]["delta_state"]["status"] == "EVALUATED"
    assert report["head_metrics"]["net_wrench"]["status"] == "EVALUATED"
    assert report["head_metrics"]["contact_forces"]["status"] == "NOT_AVAILABLE"
    assert report["head_metrics"]["dynamic_mass"]["status"] == "NOT_AVAILABLE"
    assert report["head_metrics"]["inertia"]["status"] == "UNSUPPORTED"
    assert report["governance"]["TRAINING_PERMITTED"] == 0
    assert report["governance"]["EXECUTION_AUTHORIZED"] == 0
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
