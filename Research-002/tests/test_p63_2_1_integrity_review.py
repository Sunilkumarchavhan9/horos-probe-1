"""P63.2.1 regression tests covering all 8 integrity & PR #62 CodeRabbit fix areas."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from world_model_vnext import (
    CompromisedHoldoutError,
    ContractViolationError,
    HCTTNAuditTargetLoader,
    HCTTNBatchCollator,
    HCTTNBenchmarkRunner,
    HCTTNConfig,
    HCTTNDataset,
    HCTTNEpisodeTargets,
    HCTTNReadOnlyEvaluator,
    HCTTNWorldModel,
    build_hcttn_temporal_windows,
    get_compromised_sample_ids,
    validate_hcttn_episode,
)


def _ep_dict(sample_id: str, T: int = 30, n_contacts: int = 4, task: str = "var_contact", seed: int = 1):
    rng = np.random.default_rng(seed)
    states = np.cumsum(rng.normal(0.0, 0.05, size=(T, 23)), axis=0).astype(np.float32)
    next_states = (states + 0.01).astype(np.float32)
    actions = rng.normal(0.0, 0.2, size=(T, 12)).astype(np.float32)
    wrenches = rng.normal(0.0, 0.5, size=(T, 6)).astype(np.float32)
    next_wrenches = (wrenches + 0.01).astype(np.float32)
    tokens = np.zeros((T, 5, 21), dtype=np.float32)
    mask = np.zeros((T, 5), dtype=bool)
    mask[:, :n_contacts] = True
    tokens[:, :n_contacts, 0] = 5.0
    return {
        "sample_id": sample_id,
        "task": task,
        "states": states,
        "actions": actions,
        "wrenches": wrenches,
        "contact_tokens": tokens,
        "contact_mask": mask,
        "next_states": next_states,
        "next_wrenches": next_wrenches,
    }


def test_01_quarantine_content_before_open_and_fatal_propagation(tmp_path: Path, monkeypatch):
    # Even on an innocent filename, content quarantine check must run BEFORE np.load and propagate as fatal
    innocent = tmp_path / "innocent_copy.npz"
    np.savez(innocent, **_ep_dict("s_ok"))

    def fake_compromised_content(path):
        return Path(path) == innocent

    def fail_if_np_load(*args, **kwargs):
        raise AssertionError("np.load should not be called on quarantined archive content")

    monkeypatch.setattr("world_model_vnext.hcttn_benchmark.is_compromised_holdout_file_content", fake_compromised_content)
    monkeypatch.setattr("world_model_vnext.hcttn_benchmark.np.load", fail_if_np_load)

    runner = HCTTNBenchmarkRunner()
    with pytest.raises(CompromisedHoldoutError):
        runner.audit_dataset([tmp_path])

    # Corrupt archive (not quarantined) should be counted as ARCHIVE_READ_ERROR without crashing audit
    monkeypatch.undo()
    bad_zip = tmp_path / "corrupt.npz"
    bad_zip.write_bytes(b"not_a_zip_archive")
    rep = runner.audit_dataset([tmp_path])
    assert rep["episodes_discovered"] == 2
    assert rep["rejection_reasons"].get("ARCHIVE_READ_ERROR") == 1


def test_02_history_window_strict_unpadded_enforcement(tmp_path: Path):
    ep = validate_hcttn_episode(_ep_dict("s_hist", T=30))
    ds_padded = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20, window_mode="allow_left_padding")
    model = HCTTNWorldModel(HCTTNConfig())
    runner = HCTTNBenchmarkRunner()

    # Benchmark runner rejects allow_left_padding datasets
    with pytest.raises(ContractViolationError, match="strict_unpadded"):
        runner.run_read_only_benchmark(ds_padded, model=model, allow_synthetic_verification=True)

    # Evaluator rejects any batch with False entries in hist_mask
    collator = HCTTNBatchCollator()
    batch = collator([ds_padded[0]])
    ev = HCTTNReadOnlyEvaluator()
    with pytest.raises(ContractViolationError, match="Left-padded or invalid history rows"):
        ev.evaluate_model(model, batch["inputs"], hist_mask=batch["hist_mask"])


def test_03_split_seed_integrity_and_task_filter_completeness(tmp_path: Path):
    ep1 = validate_hcttn_episode(_ep_dict("id_a", T=30, task="task_a"))
    # task_filter must NOT suppress missing requested sample IDs
    with pytest.raises(ContractViolationError, match="absent from dataset"):
        HCTTNDataset(episodes=[ep1], allowed_sample_ids={"id_a", "id_missing"}, task_filter="task_a")

    # List-of-dicts split without seeds -> seed_overlap_status == NOT_CHECKED (never 0)
    d_dir = tmp_path / "data"
    d_dir.mkdir()
    np.savez(d_dir / "id_a.npz", **_ep_dict("id_a", T=30))
    sm_no_seed = tmp_path / "split_no_seed.json"
    sm_no_seed.write_text(
        json.dumps({"splits": {"train": [{"sample_id": "id_a"}], "test": [{"sample_id": "id_b"}]}}),
        encoding="utf-8",
    )
    runner = HCTTNBenchmarkRunner()
    audit_no_seed = runner.audit_dataset([d_dir], split_manifest_path=sm_no_seed)
    assert audit_no_seed["split_overlap"]["seed_overlap_status"] == "NOT_CHECKED"
    assert audit_no_seed["split_overlap"]["seed_overlap_count"] is None
    assert audit_no_seed["target_availability"]["status"] == "NOT_CHECKED"
    assert audit_no_seed["target_availability"]["per_contact_targets_available"] is None

    # List-of-dicts split WITH overlapping seeds across distinct sample_ids -> detected!
    sm_overlap_seed = tmp_path / "split_seed_overlap.json"
    sm_overlap_seed.write_text(
        json.dumps({"splits": {"train": [{"sample_id": "id_a", "seed": 99}], "test": [{"sample_id": "id_b", "seed": 99}]}}),
        encoding="utf-8",
    )
    audit_seed = runner.audit_dataset([d_dir], split_manifest_path=sm_overlap_seed)
    assert audit_seed["split_overlap"]["seed_overlap_status"] == "CHECKED"
    assert audit_seed["split_overlap"]["seed_overlap_count"] == 1


def test_04_checkpoint_weight_binding_and_real_split_requirement(tmp_path: Path):
    ep = validate_hcttn_episode(_ep_dict("eval_1", T=30))
    ds = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    model = HCTTNWorldModel(HCTTNConfig())
    runner = HCTTNBenchmarkRunner()

    # Save matching checkpoint vs mismatched checkpoint
    good_ckpt = tmp_path / "good.pt"
    torch.save(model.state_dict(), good_ckpt)

    bad_model = HCTTNWorldModel(HCTTNConfig())
    with torch.no_grad():
        next(bad_model.parameters()).add_(1.0)
    bad_ckpt = tmp_path / "bad.pt"
    torch.save(bad_model.state_dict(), bad_ckpt)

    splits = {"train": {"other_1"}, "test": {"eval_1"}}
    # Mismatched checkpoint must be rejected
    with pytest.raises(ContractViolationError, match="do not match supplied checkpoint"):
        runner.run_read_only_benchmark(ds, model=model, checkpoint_path=bad_ckpt, split_sample_ids=splits)

    # Matching checkpoint + verified split passes as TRAINED_CHECKPOINT_EVALUATION
    rep = runner.run_read_only_benchmark(ds, model=model, checkpoint_path=good_ckpt, split_sample_ids=splits)
    assert rep["mode"] == "TRAINED_CHECKPOINT_EVALUATION"

    # Dataset IDs not matching eval split must be rejected
    with pytest.raises(ContractViolationError, match="do not match split"):
        runner.run_read_only_benchmark(ds, model=model, checkpoint_path=good_ckpt, split_sample_ids={"train": {"other_1"}, "test": {"other_2"}})


def test_05_full_batch_aggregation_and_manifest_window_identity():
    ep1 = validate_hcttn_episode(_ep_dict("agg_1", T=31, n_contacts=3, seed=10))
    ep2 = validate_hcttn_episode(_ep_dict("agg_2", T=31, n_contacts=4, seed=11))
    ds = HCTTNDataset(episodes=[ep1, ep2], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")

    # Target loader provides contact_forces for ep1 ONLY (ep2 missing -> batch 2 has NO contact_forces)
    t1 = HCTTNEpisodeTargets(
        sample_id="agg_1",
        provenance_hash="p1",
        episode_length=31,
        contact_forces=np.zeros((31, 5, 3), dtype=np.float64),
    )
    t2 = HCTTNEpisodeTargets(sample_id="agg_2", provenance_hash="p2", episode_length=31)
    loader = HCTTNAuditTargetLoader(records=[t1, t2])

    model = HCTTNWorldModel(HCTTNConfig())
    runner = HCTTNBenchmarkRunner()
    # batch_size=3 means batch 1 has ep1 windows (3 windows), batch 2 has ep2 windows (3 windows -> contact_forces NOT_AVAILABLE in last batch!)
    rep = runner.run_read_only_benchmark(
        ds, model=model, target_loader=loader, batch_size=3, allow_synthetic_verification=True
    )
    cf = rep["head_metrics"]["contact_forces"]
    assert cf["status"] == "EVALUATED"
    assert cf["mse"] is not None  # Must NOT be None from last_batch_metrics!
    assert cf["sample_count"] == 3 * 20 * 3

    # Distinct window configs (10, 20) vs (11, 19) on T=30 produce different manifest_sha256
    ep_short = validate_hcttn_episode(_ep_dict("win_id", T=30))
    ds_a = HCTTNDataset(episodes=[ep_short], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    ds_b = HCTTNDataset(episodes=[ep_short], history_horizon=11, future_horizon=19, window_mode="strict_unpadded")
    rep_a = HCTTNBenchmarkRunner(HCTTNReadOnlyEvaluator(horizons=(1, 5, 10))).run_read_only_benchmark(
        ds_a, model=model, allow_synthetic_verification=True
    )
    rep_b = HCTTNBenchmarkRunner(HCTTNReadOnlyEvaluator(horizons=(1, 5, 10))).run_read_only_benchmark(
        ds_b, model=model, allow_synthetic_verification=True
    )
    assert rep_a["manifest_sha256"] != rep_b["manifest_sha256"]


def test_06_dataset_and_collator_validation_fixes():
    # Reject 1 or 2 active contacts
    for bad_n in (1, 2):
        bad = _ep_dict(f"bad_n_{bad_n}", T=25, n_contacts=3)
        bad["contact_mask"][5] = False
        bad["contact_mask"][5, :bad_n] = True
        with pytest.raises(ContractViolationError, match="Unsupported active contact count"):
            validate_hcttn_episode(bad)

    # Zero active contacts is allowed
    ep_zero = _ep_dict("zero_ok", T=25, n_contacts=3)
    ep_zero["contact_mask"][5] = False
    assert validate_hcttn_episode(ep_zero).episode_length == 25

    # Reject non-scalar sample_id
    bad_sid = _ep_dict("ok", T=25)
    bad_sid["sample_id"] = np.array(["a", "b"])
    with pytest.raises(ContractViolationError, match="scalar string"):
        validate_hcttn_episode(bad_sid)

    # Reject nonpositive horizons
    ep = validate_hcttn_episode(_ep_dict("h_check", T=30))
    with pytest.raises(ContractViolationError, match="must be positive"):
        build_hcttn_temporal_windows([ep], history_horizon=0, future_horizon=20)
    with pytest.raises(ContractViolationError, match="must be positive"):
        HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=-5)

    # Preserve probing features in mixed batches
    d1 = _ep_dict("p_yes", T=30)
    d1["probing_path1_features"] = np.full((30, 5, 5), 0.77, dtype=np.float32)
    d1["probing_path2_features"] = np.full((30, 5), 0.88, dtype=np.float32)
    ep_yes = validate_hcttn_episode(d1)
    ep_no = validate_hcttn_episode(_ep_dict("p_no", T=30))
    ds_mix = HCTTNDataset(episodes=[ep_yes, ep_no], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    batch = HCTTNBatchCollator()([ds_mix[0], ds_mix[2]])
    assert "probing_path1_features" in batch["inputs"]
    assert "probing_path2_features" in batch["inputs"]
    assert torch.allclose(batch["inputs"]["probing_path1_features"][0], torch.full((5, 5), 0.77))
    assert torch.allclose(batch["inputs"]["probing_path2_features"][0], torch.full((5,), 0.88))


def test_07_target_loader_provenance_length_and_label_validation(tmp_path: Path):
    # Reject non-integral contact_modes (e.g. 1.9) and non-bool masks (e.g. 0.5)
    with pytest.raises(ContractViolationError, match="non-integral"):
        HCTTNEpisodeTargets(
            sample_id="bad_lbl",
            provenance_hash="x",
            contact_modes=np.full((10, 5), 1.9),
        )
    with pytest.raises(ContractViolationError, match="boolean or"):
        HCTTNEpisodeTargets(
            sample_id="bad_msk",
            provenance_hash="x",
            dynamic_mass_qualified_mask=np.full(10, 0.5),
        )

    # Tampered target file fails provenance SHA-256 verification
    tgt_file = tmp_path / "t.json"
    orig_bytes = json.dumps({"dynamic_mass": [0.4] * 30}).encode("utf-8")
    tgt_file.write_bytes(orig_bytes)
    good_hash = hashlib.sha256(orig_bytes).hexdigest()
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps([{"sample_id": "s_prov", "provenance_hash": good_hash, "episode_length": 30, "target_file": "t.json"}]),
        encoding="utf-8",
    )
    # Tamper after manifest creation
    tgt_file.write_bytes(json.dumps({"dynamic_mass": [0.9] * 30}).encode("utf-8"))
    with pytest.raises(ContractViolationError, match="Provenance hash mismatch"):
        HCTTNAuditTargetLoader(manifest_path=manifest, audit_dir=tmp_path)

    # Equal sample_ids and anchor_steps required
    loader = HCTTNAuditTargetLoader(
        records=[HCTTNEpisodeTargets(sample_id="s1", provenance_hash="p", episode_length=30)]
    )
    with pytest.raises(ContractViolationError, match="equal length"):
        loader.extract_batch_targets(["s1", "s1"], [10], {})

    # Target length mismatch against joined episode rejected
    ep = validate_hcttn_episode(_ep_dict("s1", T=30))
    ds = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    short_loader = HCTTNAuditTargetLoader(
        records=[HCTTNEpisodeTargets(sample_id="s1", provenance_hash="p", episode_length=20)]
    )
    with pytest.raises(ContractViolationError, match="episode_length"):
        HCTTNBenchmarkRunner().validate_dataset(ds, target_loader=short_loader)


def test_08_nested_report_redaction_and_batch_size_validation(tmp_path: Path):
    runner = HCTTNBenchmarkRunner()
    bad_nested = {
        "benchmark_id": "test",
        "head_metrics": {"delta_state": {"per_episode_targets": [1, 2, 3]}},
    }
    with pytest.raises(ContractViolationError, match="forbidden nested key"):
        runner.generate_benchmark_report(bad_nested, output_path=tmp_path / "r.json")

    ep = validate_hcttn_episode(_ep_dict("bs", T=30))
    ds = HCTTNDataset(episodes=[ep], history_horizon=10, future_horizon=20, window_mode="strict_unpadded")
    with pytest.raises(ContractViolationError, match="batch_size must be positive"):
        runner.run_read_only_benchmark(ds, model=HCTTNWorldModel(HCTTNConfig()), batch_size=0, allow_synthetic_verification=True)
