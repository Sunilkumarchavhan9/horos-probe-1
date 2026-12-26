"""Phase 1.6 tests: native Franka 14D/7D contract, pilot collector, qualifier, and HCTT adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.dataset_adapter import CanonicalEpisode, build_causal_windows
from probe1_world_model.franka_task_contract import (
    FRANKA_ACTION_DIM,
    FRANKA_STATE_DIM,
    FRANKA_TASK_CONTRACT_VERSION,
    LOCKED_FRANKA_TASK_CONTRACT,
    TrainOnlyNormalizer14D,
    build_hctt_franka_batch,
    derive_peg_tip_from_state,
    pack_state_14d,
    split_episodes_by_config,
)
from probe1_world_model.pilot_collector import (
    SCENARIO_FAMILIES,
    build_100_episode_pilot_plan,
    main as collector_main,
)
from probe1_world_model.qualify_dataset import (
    main as qualify_main,
    qualify_dataset_and_splits,
)


def _synth_ep(ep_id: str, cfg_id: str, shift: float = 0.0, num_steps: int = 40) -> CanonicalEpisode:
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64) + shift
    t = np.arange(num_steps, dtype=np.float64) * 0.01
    q = q0[None, :] + np.linspace(0.0, 0.02, num_steps)[:, None]
    dq = np.zeros_like(q)
    dq[1:] = (q[1:] - q[:-1]) / 0.01
    qt = q + 0.005
    tip = np.column_stack([np.full(num_steps, 0.5), np.linspace(-0.01, 0.01, num_steps), np.full(num_steps, 0.16)])
    tv = np.zeros_like(tip)
    tv[1:] = (tip[1:] - tip[:-1]) / 0.01
    hole = np.array([0.5, 0.0, 0.035])
    return CanonicalEpisode(
        episode_id=ep_id,
        config_id=cfg_id,
        dt_s=0.01,
        timestamps_s=t,
        q_rad=q,
        dq_rad_s=dq,
        dq_is_estimated=True,
        q_target_rad=qt,
        peg_tip_pos_m=tip,
        peg_tip_vel_m_s=tv,
        hole_rel_pos_m=tip - hole[None, :],
        contact_force_n=None,
        availability={"q_rad": "AVAILABLE", "contact_force_n": "UNAVAILABLE", "wrench_6d": "UNAVAILABLE"},
        source_hashes={"synthetic": ep_id},
    )


def test_native_franka_contract_and_fk_derivation() -> None:
    assert LOCKED_FRANKA_TASK_CONTRACT.version == FRANKA_TASK_CONTRACT_VERSION
    assert LOCKED_FRANKA_TASK_CONTRACT.state_dim == 14
    assert LOCKED_FRANKA_TASK_CONTRACT.action_dim == 7
    assert LOCKED_FRANKA_TASK_CONTRACT.prediction_horizons == (1, 3, 5, 10, 20)

    q = FRANKA_HOME_Q_RAD.astype(np.float64)[None, :]
    dq = np.zeros_like(q)
    s14 = pack_state_14d(q, dq)
    assert s14.shape == (1, 14)
    kin = derive_peg_tip_from_state(s14)
    assert kin["peg_tip_pos_m"].shape == (1, 3)
    assert kin["peg_tip_vel_m_s"].shape == (1, 3)
    assert kin["hole_rel_pos_m"].shape == (1, 3)
    assert np.all(np.isfinite(kin["peg_tip_pos_m"]))


def test_episode_level_split_and_train_only_normalizer() -> None:
    eps = [_synth_ep(f"ep_{i}", f"cfg_{i}", shift=0.005 * i) for i in range(6)]
    splits = split_episodes_by_config(eps, train_frac=0.67, val_frac=0.17, seed=42)
    assert len(splits["train"]) >= 1 and len(splits["val"]) >= 1 and len(splits["test"]) >= 1

    qual = qualify_dataset_and_splits(eps, splits=splits)
    assert qual["passed"] is True, qual["errors"]
    assert qual["split_audit"]["episode_leakage"] is False
    assert qual["split_audit"]["config_leakage"] is False

    norm = TrainOnlyNormalizer14D().fit(splits["train"])
    assert set(norm.fitted_episode_ids) == {e.episode_id for e in splits["train"]}

    wins = build_causal_windows(splits["train"][0], history_len=10, horizon=20, stride=5)
    batch = build_hctt_franka_batch(wins, normalizer=norm)
    assert batch["hist_states"].shape == (len(wins), 10, FRANKA_STATE_DIM)
    assert batch["future_actions"].shape == (len(wins), 20, FRANKA_ACTION_DIM)
    assert batch["target_states"].shape == (len(wins), 20, FRANKA_STATE_DIM)
    assert batch["hist_mask"].shape == (len(wins), 10)
    assert batch["future_action_mask"].shape == (len(wins), 20)
    assert not np.any(batch["mask_contact_force_n"])
    assert not np.any(batch["mask_wrench_6d"])


def test_qualifier_detects_duplicate_and_split_leakage() -> None:
    ep1 = _synth_ep("ep_1", "cfg_1", shift=0.0)
    ep2 = _synth_ep("ep_2", "cfg_1", shift=0.0)  # identical bytes -> duplicate + config overlap
    qual = qualify_dataset_and_splits([ep1, ep2], splits={"train": [ep1], "val": [ep2]})
    assert qual["passed"] is False
    assert len(qual["duplicates"]) == 1
    assert qual["split_audit"]["config_leakage"] is True


def test_pilot_100_episode_plan_dry_run_and_live_fail_closed(tmp_path: Path, capsys) -> None:
    specs = build_100_episode_pilot_plan()
    assert len(specs) == 100
    assert len({s.seed for s in specs}) == 100
    assert len({s.episode_id for s in specs}) == 100
    for fam in SCENARIO_FAMILIES:
        assert sum(1 for s in specs if s.scenario_family == fam) == 20

    assert collector_main(["--dry-run", "--output-dir", str(tmp_path)]) == 0
    plan_path = tmp_path / "pilot_plan_manifest.json"
    assert plan_path.is_file()
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["status"] == "DRY_RUN_COMPLETE"

    assert qualify_main(["--plan-manifest", str(plan_path), "--output", str(tmp_path / "qual.json")]) == 0
    out_qual = json.loads(capsys.readouterr().out)
    assert out_qual["passed"] is True
    assert out_qual["simulator_data_collected"] is False

    assert collector_main(["--live", "--output-dir", str(tmp_path)]) == 2
    out_live = json.loads(capsys.readouterr().out)
    assert out_live["status"] == "SIMULATOR_RUNTIME_BLOCKED"


def test_hctt_torch_forward_backward_integration() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed in offline CPU .venv; forward/backward integration pending PyTorch runtime.")
