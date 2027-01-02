"""Phase 1 tests for probe1_unified_embodied_v1.0 canonical data contract & adapter."""

from __future__ import annotations

import json

import numpy as np
import pytest

from probe1_world_model.franka_task_contract import (
    FRANKA_ACTION_DIM,
    FRANKA_STATE_DIM,
    LOCKED_FRANKA_TASK_CONTRACT,
)
from probe1_world_model.unified_embodied_contract import (
    UNIFIED_CONTRACT_VERSION,
    UNIFIED_COORDINATE_FRAME,
    UNIFIED_UNITS,
    WALL_FILTER_NAMES,
    EmbodimentSpec,
    UnifiedEpisodeRecord,
    UnifiedModalityMasks,
    UnifiedPrivilegedSidecar,
    adapt_franka_step_to_unified,
    batch_observable_steps,
    deserialize_unified_observable_json,
    serialize_unified_observable_json,
)


def _franka_embodiment() -> EmbodimentSpec:
    return EmbodimentSpec(
        embodiment_id="franka_panda_7dof",
        dof=7,
        joint_names=tuple(f"panda_joint{i + 1}" for i in range(7)),
        end_effector_frame="panda_hand",
    )


def _valid_raw_step() -> dict:
    return {
        "control_step_idx": 0,
        "timestamp_ns": 10_000_000,
        "control_dt_s": 0.01,
        "q_rad": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8],
        "dq_rad_s": [0.0] * 7,
        "q_target_rad": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8],
        "peg_tip_position_m": [0.48, 0.0, 0.05],
        "peg_root_quat_wxyz": [0.0, 1.0, 0.0, 0.0],
        "per_filter_vectors_n": [
            [-9.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        "per_filter_friction_vectors_n": [
            [0.0, -3.0, -0.5],
            [0.0, 0.0, 0.0],
            [-0.2, 0.0, 0.5],
            [0.0, 0.0, 0.0],
        ],
        # Deliberately huge net_forces_w to verify zero double counting / substitution
        "net_forces_w": [999.0, 999.0, 999.0],
        "contact_state": "LOAD_BEARING_CONTACT",
    }


def test_01_roundtrip_serialization_and_metadata() -> None:
    step = adapt_franka_step_to_unified(_valid_raw_step())
    rec = UnifiedEpisodeRecord(
        contract_version=UNIFIED_CONTRACT_VERSION,
        episode_id="ep_test_01",
        embodiment=_franka_embodiment(),
        units=dict(UNIFIED_UNITS),
        coordinate_frame=UNIFIED_COORDINATE_FRAME,
        filter_names=WALL_FILTER_NAMES,
        observable_steps=(step,),
        privileged_sidecar=UnifiedPrivilegedSidecar(static_friction=0.50, dynamic_friction=0.45),
    )
    encoded = serialize_unified_observable_json(rec)
    assert "static_friction" not in encoded
    assert "privileged_sidecar" not in encoded
    decoded = deserialize_unified_observable_json(encoded)
    assert decoded.contract_version == UNIFIED_CONTRACT_VERSION
    assert decoded.coordinate_frame == "world"
    assert decoded.units == UNIFIED_UNITS
    assert decoded.privileged_sidecar is None
    assert decoded.observable_steps[0].masks.wrench_6d is False
    assert decoded.observable_steps[0].contact_resultant_force_w == pytest.approx([-9.7, -4.0, 0.0])


def test_02_valid_normal_friction_and_resultant_no_double_count() -> None:
    step = adapt_franka_step_to_unified(_valid_raw_step())
    assert step.contact_normal_force_w == pytest.approx([-9.5, -1.0, 0.0])
    assert step.contact_friction_force_w == pytest.approx([-0.2, -3.0, 0.0])
    assert step.contact_resultant_force_w == pytest.approx([-9.7, -4.0, 0.0])
    assert step.masks.contact_normal_force_w is True
    assert step.masks.contact_friction_force_w is True
    assert step.masks.contact_resultant_force_w is True
    assert step.masks.wrench_6d is False
    assert step.wrench_6d is None


def test_03_missing_normal_never_fabricates_zero() -> None:
    raw = _valid_raw_step()
    raw.pop("per_filter_vectors_n")
    step = adapt_franka_step_to_unified(raw)
    assert step.contact_normal_force_w is None
    assert step.contact_resultant_force_w is None
    assert step.masks.contact_normal_force_w is False
    assert step.masks.contact_friction_force_w is True
    assert step.masks.contact_resultant_force_w is False


def test_04_missing_friction_never_fabricates_zero() -> None:
    raw = _valid_raw_step()
    raw.pop("per_filter_friction_vectors_n")
    step = adapt_franka_step_to_unified(raw)
    assert step.contact_friction_force_w is None
    assert step.contact_resultant_force_w is None
    assert step.masks.contact_normal_force_w is True
    assert step.masks.contact_friction_force_w is False
    assert step.masks.contact_resultant_force_w is False


def test_05_and_06_mask_invariants_and_wrench_6d_always_false() -> None:
    with pytest.raises(ValueError):
        UnifiedModalityMasks(
            joint_pos=True,
            joint_vel=True,
            action=True,
            ee_pose=False,
            contact_normal_force_w=True,
            contact_friction_force_w=False,
            contact_resultant_force_w=True,
            wrench_6d=False,
        )
    with pytest.raises(ValueError):
        UnifiedModalityMasks(
            joint_pos=True,
            joint_vel=True,
            action=True,
            ee_pose=False,
            contact_normal_force_w=False,
            contact_friction_force_w=False,
            contact_resultant_force_w=False,
            wrench_6d=True,
        )
    raw = _valid_raw_step()
    raw["wrench_6d"] = [0.0] * 6
    with pytest.raises(ValueError, match="wrench_6d"):
        adapt_franka_step_to_unified(raw)


def test_07_batching_preserves_nan_and_false_masks() -> None:
    raw_missing = _valid_raw_step()
    raw_missing.pop("per_filter_friction_vectors_n")
    s1 = adapt_franka_step_to_unified(_valid_raw_step())
    s2 = adapt_franka_step_to_unified(raw_missing)
    b = batch_observable_steps([s1, s2])
    assert b["contact_normal_force_w"].dtype == np.float32
    assert b["timestamp_ns"].dtype == np.int64
    assert bool(b["mask_friction"][0]) is True
    assert bool(b["mask_friction"][1]) is False
    assert np.all(np.isnan(b["contact_friction_force_w"][1]))
    assert np.all(np.isnan(b["contact_resultant_force_w"][1]))
    assert np.all(b["mask_wrench_6d"] == False)  # noqa: E712


def test_08_privileged_fields_rejected_from_observable() -> None:
    for bad_key in ("static_friction", "dynamic_friction", "mu_static", "bristle_state", "contact_offset_m"):
        raw = _valid_raw_step()
        raw[bad_key] = 0.5
        with pytest.raises(ValueError, match="Privileged fields forbidden"):
            adapt_franka_step_to_unified(raw)


def test_09_to_12_backward_compat_and_malformed_rejection() -> None:
    assert LOCKED_FRANKA_TASK_CONTRACT.state_dim == FRANKA_STATE_DIM == 14
    assert LOCKED_FRANKA_TASK_CONTRACT.action_dim == FRANKA_ACTION_DIM == 7

    bad_q = _valid_raw_step()
    bad_q["q_rad"] = [0.0] * 6
    with pytest.raises(ValueError):
        adapt_franka_step_to_unified(bad_q)

    bad_nan = _valid_raw_step()
    bad_nan["per_filter_vectors_n"][0][0] = float("nan")
    with pytest.raises(ValueError):
        adapt_franka_step_to_unified(bad_nan)

    # Tampered SHA-256 rejected on deserialize
    step = adapt_franka_step_to_unified(_valid_raw_step())
    rec = UnifiedEpisodeRecord(
        contract_version=UNIFIED_CONTRACT_VERSION,
        episode_id="ep_tamper",
        embodiment=_franka_embodiment(),
        units=dict(UNIFIED_UNITS),
        coordinate_frame=UNIFIED_COORDINATE_FRAME,
        filter_names=WALL_FILTER_NAMES,
        observable_steps=(step,),
    )
    obj = json.loads(serialize_unified_observable_json(rec))
    obj["episode_id"] = "tampered"
    with pytest.raises(ValueError, match="observable_sha256"):
        deserialize_unified_observable_json(json.dumps(obj))
