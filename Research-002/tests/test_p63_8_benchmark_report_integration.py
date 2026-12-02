"""Synthetic in-memory tests for P63.8 benchmark report & statistical evaluator integration."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    CompromisedHoldoutError,
    ContractViolationError,
    LOCKED_HCTT_CONFIG,
    REQUIRED_STATISTICAL_REPORT_KEYS,
    verify_redacted_benchmark_output,
)
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.runner import (
    EXECUTION_AUTHORIZED,
    HCTTTrainingRunner,
    TRAINING_PERMITTED,
    TrainingAuthorizationError,
)
from world_model_vnext.target_loader import AuditEpisodeTargets


class _SyntheticTargetLoader:
    """In-memory synthetic AuditTargetLoader stand-in (no disk or real dataset access)."""

    def __init__(self, targets: Dict[str, AuditEpisodeTargets]) -> None:
        self.targets_by_sample_id = targets
        self.is_compromised = False
        self.quarantine_status = "CLEAN"

    def assert_evaluation_eligible(self) -> None:
        if self.is_compromised:
            raise CompromisedHoldoutError("Compromised synthetic target loader")

    def get_batch_targets(
        self,
        sample_ids: List[str],
        anchor_steps: List[int],
        future_mask: torch.Tensor,
        horizon: int = LOCKED_HCTT_CONFIG.max_future_horizon,
    ) -> Dict[str, Any]:
        bsz = len(sample_ids)
        t_modes = torch.full((bsz, horizon), -1, dtype=torch.long)
        t_mu = torch.zeros((bsz,), dtype=torch.float32)
        t_mass = torch.zeros((bsz,), dtype=torch.float32)
        strata = []
        for i, sid in enumerate(sample_ids):
            ep = self.targets_by_sample_id[sid]
            valid_n = int(future_mask[i].sum().item())
            t_modes[i, :valid_n] = torch.from_numpy(ep.modes[:valid_n])
            t_mu[i] = ep.initial_mu_true
            t_mass[i] = ep.initial_mass_kg
            strata.append(ep.stratum)
        return {
            "target_modes": t_modes,
            "target_mu": t_mu,
            "target_mass": t_mass,
            "strata": strata,
        }


class _SyntheticTemporalDataset:
    """In-memory synthetic HCTTTemporalDataset stand-in (no disk or real dataset access)."""

    def __init__(self, batches: List[Dict[str, Any]], sample_ids: List[str]) -> None:
        self._batches = batches
        self.windows = [SimpleNamespace(sample_id=sid) for sid in sample_ids]
        self.training_dirs = []
        self.dt_s = 0.01

    def __len__(self) -> int:
        return len(self.windows)

    def iter_homogeneous_batches(self, batch_size: int = 32, shuffle: bool = False) -> List[Dict[str, Any]]:
        return self._batches


def _build_synthetic_pipeline_fixture() -> tuple[HCTTWorldModel, _SyntheticTemporalDataset, _SyntheticTargetLoader]:
    torch.manual_seed(0)
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    h_hist, h_fut, state_dim, action_dim, wrench_dim = 10, 20, 15, 6, 6

    targets: Dict[str, AuditEpisodeTargets] = {}
    sample_ids = ["syn_pih_0", "syn_pih_1", "syn_pih_2", "syn_pih_3"]
    for idx, sid in enumerate(sample_ids):
        # Include modes 0..3; omit mode 4 to also test absent-class disclosure
        modes = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 5)
        targets[sid] = AuditEpisodeTargets(
            sample_id=sid,
            canonical_episode_id=f"canon_{idx}",
            seed=1000 + idx,
            task="peg_in_hole",
            stratum="nominal" if idx < 2 else "ood_friction",
            regime="regime_a" if idx % 2 == 0 else "regime_b",
            provenance_hash=f"hash_{idx}",
            modes=modes,
            step_mu_true=np.full((20,), 0.4, dtype=np.float32),
            step_mass_kg=np.full((20,), 1.2, dtype=np.float32),
            initial_mu_true=0.4,
            initial_mass_kg=1.2,
        )

    batch = {
        "sample_ids": sample_ids,
        "anchor_steps": [9, 9, 9, 9],
        "task": "peg_in_hole",
        "hist_states": torch.zeros((4, h_hist, state_dim), dtype=torch.float32),
        "hist_prev_actions": torch.zeros((4, h_hist, action_dim), dtype=torch.float32),
        "hist_wrenches": torch.zeros((4, h_hist, wrench_dim), dtype=torch.float32),
        "hist_mask": torch.ones((4, h_hist), dtype=torch.bool),
        "future_actions": torch.zeros((4, h_fut, action_dim), dtype=torch.float32),
        "future_mask": torch.ones((4, h_fut), dtype=torch.bool),
        "target_next_states": torch.zeros((4, h_fut, state_dim), dtype=torch.float32),
        "target_next_wrenches": torch.zeros((4, h_fut, wrench_dim), dtype=torch.float32),
    }
    return model, _SyntheticTemporalDataset([batch], sample_ids), _SyntheticTargetLoader(targets)


def test_end_to_end_non_holdout_report_integration_and_schema() -> None:
    """Tests evaluate_hctt end-to-end with synthetic batches -> redacted report + bootstrap."""
    model, ds, loader = _build_synthetic_pipeline_fixture()
    evaluator = HCTTReadOnlyEvaluator(target_loader=loader)  # type: ignore[arg-type]

    report = evaluator.evaluate_hctt(model, ds, batch_size=4, bootstrap_replicates=100, bootstrap_seed=42)  # type: ignore[arg-type]
    verify_redacted_benchmark_output(report)

    assert "contact_mode_bootstrap" in report
    stat = report["contact_mode_bootstrap"]
    assert REQUIRED_STATISTICAL_REPORT_KEYS.issubset(set(stat.keys()))
    assert stat["resampling_unit"] == "episode"
    assert stat["n_episodes"] == 4
    assert stat["n_timesteps"] == 80
    assert stat["n_unique_source_clusters"] == 4
    assert stat["independence_metadata_verified"] is True
    assert stat["n_strata"] == 4
    assert stat["zero_support_classes_in_sample"] == [4]
    assert "4" in stat["absent_class_disclosure"]
    assert stat["point_estimate"] == pytest.approx(report["contact_mode_metrics"]["macro_f1_all_5"], abs=1e-4)
    assert 0.0 <= stat["ci95_lower"] <= stat["lcb95"] <= stat["bootstrap_median"] <= stat["ci95_upper"] <= 1.0


def test_deterministic_reproducibility_of_integrated_report() -> None:
    """Same synthetic inputs and bootstrap_seed yield identical statistical report."""
    model, ds, loader = _build_synthetic_pipeline_fixture()
    evaluator = HCTTReadOnlyEvaluator(target_loader=loader)  # type: ignore[arg-type]
    r1 = evaluator.evaluate_hctt(model, ds, bootstrap_replicates=100, bootstrap_seed=77)  # type: ignore[arg-type]
    r2 = evaluator.evaluate_hctt(model, ds, bootstrap_replicates=100, bootstrap_seed=77)  # type: ignore[arg-type]
    assert r1["contact_mode_bootstrap"] == r2["contact_mode_bootstrap"]


def test_malformed_or_missing_metadata_rejected_explicitly() -> None:
    """Missing sample_id, empty stratum/regime, or shared seed raises ContractViolationError."""
    _, _, loader = _build_synthetic_pipeline_fixture()
    buffers = {"unknown_sid": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)])}
    with pytest.raises(ContractViolationError):
        HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(buffers, loader)  # type: ignore[arg-type]

    # Empty regime rejected (never silently invented)
    bad_ep = loader.targets_by_sample_id["syn_pih_0"]
    loader.targets_by_sample_id["syn_pih_0"] = AuditEpisodeTargets(
        sample_id=bad_ep.sample_id,
        canonical_episode_id=bad_ep.canonical_episode_id,
        seed=bad_ep.seed,
        task=bad_ep.task,
        stratum=bad_ep.stratum,
        regime="   ",
        provenance_hash=bad_ep.provenance_hash,
        modes=bad_ep.modes,
        step_mu_true=bad_ep.step_mu_true,
        step_mass_kg=bad_ep.step_mass_kg,
        initial_mu_true=bad_ep.initial_mu_true,
        initial_mass_kg=bad_ep.initial_mass_kg,
    )
    with pytest.raises(ContractViolationError):
        HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(
            {"syn_pih_0": ([np.array([0], dtype=np.int64)], [np.array([0], dtype=np.int64)])},
            loader,  # type: ignore[arg-type]
        )


def test_redacted_report_validator_rejects_incomplete_or_leaked_bootstrap() -> None:
    """verify_redacted_benchmark_output rejects missing keys or identifier leaks."""
    model, ds, loader = _build_synthetic_pipeline_fixture()
    evaluator = HCTTReadOnlyEvaluator(target_loader=loader)  # type: ignore[arg-type]
    report = evaluator.evaluate_hctt(model, ds, bootstrap_replicates=50, bootstrap_seed=1)  # type: ignore[arg-type]

    bad_missing = dict(report)
    bad_stat = dict(report["contact_mode_bootstrap"])
    bad_stat.pop("lcb95")
    bad_missing["contact_mode_bootstrap"] = bad_stat
    with pytest.raises(ContractViolationError):
        verify_redacted_benchmark_output(bad_missing)

    bad_leak = dict(report)
    bad_leak_stat = dict(report["contact_mode_bootstrap"])
    bad_leak_stat["sample_id"] = "leaked"
    bad_leak["contact_mode_bootstrap"] = bad_leak_stat
    with pytest.raises(ContractViolationError):
        verify_redacted_benchmark_output(bad_leak)


def test_holdout_and_training_governance_locks_preserved() -> None:
    """Preserves TRAINING_PERMITTED=0, EXECUTION_AUTHORIZED=0, and holdout quarantine."""
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert BENCHMARK_ACCEPTANCE_TARGETS["contact_mode_macro_f1_min"] == 0.85

    runner = HCTTTrainingRunner()
    with pytest.raises(TrainingAuthorizationError):
        runner.train()

    _, _, loader = _build_synthetic_pipeline_fixture()
    loader.is_compromised = True
    with pytest.raises(CompromisedHoldoutError):
        loader.assert_evaluation_eligible()
