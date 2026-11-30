"""HOROS PROBE-1 — Stage 3.7C.7 / P62.1 Variable-Contact World Model (HCTT-N) Test Suite.

Verifies:
1. Contact token schema, serialization, non-privileged extraction, and privileged leakage rejection.
2. Permutation equivariance (per-contact tokens) and permutation invariance (pooled token).
3. Variable contact counts N in {3, 4, 5} with contact masking.
4. Multi-rate physical data interface (1000 Hz -> 200 Hz -> 100 Hz), peak force & slip onset preservation.
5. Strict zero future leakage verification under future signal mutations.
6. Active physical probing separation:
   - Path 1: Tangential micro-probing (friction, compliance, partial slip, stability margin)
   - Path 2: Controlled micro-lift (mass, inertia, load distribution)
7. HCTT-N world model forward inference generating all 12 prediction heads with valid shapes.
8. Permutation invariance of global physical heads and equivariance of per-contact heads.
9. Governance invariants locked (TRAINING_PERMITTED = 0, EXECUTION_AUTHORIZED = 0).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from world_model_vnext import (
    ActivePhysicalProbingEstimator,
    CONTACT_TOKEN_DIM,
    ContactFrame,
    ContactStatus,
    ContactToken,
    ContractViolationError,
    HCTTNConfig,
    HCTTNWorldModel,
    MAX_SUPPORTED_CONTACTS,
    MultiRateTemporalAdapter,
    PermutationAwareContactEncoder,
    TRAINING_PERMITTED,
    assert_no_privileged_contact_data,
    assert_zero_future_leakage,
    extract_contact_tokens_from_raw_state,
)
from world_model_vnext.runner import EXECUTION_AUTHORIZED


# ==============================================================================
# 1. Contact Token Schema & Non-Privileged Boundaries
# ==============================================================================

def test_p62_01_contact_token_serialization():
    token = ContactToken(
        finger_id=0,
        normal_force=2.5,
        shear_force=(0.4, -0.3),
        deformation=0.025,
        slip_velocity=(0.001, 0.0),
        status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0),
        action_history=(0.0, 0.0, 0.05),
        sensor_confidence=0.95,
    )
    vec = token.to_vector()
    assert len(vec) == CONTACT_TOKEN_DIM
    assert np.all(np.isfinite(vec))
    assert vec[0] == pytest.approx(2.5)
    assert vec[7] == 1.0  # STICKING is index 1 -> one-hot offset 6 + 1 = 7
    assert vec[17] == pytest.approx(0.95)


def test_p62_02_privileged_leakage_rejection():
    privileged_payload = {
        "forces": np.zeros((3, 3)),
        "ground_truth_friction": 0.85,
    }
    with pytest.raises(ContractViolationError, match="Privileged simulation parameters detected"):
        assert_no_privileged_contact_data(privileged_payload)


def test_p62_03_extract_contact_tokens_from_raw():
    fn = np.array([2.0, 0.01, 3.5])
    fs = np.array([[0.2, 0.1], [0.0, 0.0], [1.2, 0.8]])
    v_slip = np.array([[0.0001, 0.0], [0.0, 0.0], [0.02, 0.01]])

    tokens = extract_contact_tokens_from_raw_state(fn, fs, v_slip)
    assert len(tokens) == 3
    assert tokens[0].status == ContactStatus.STICKING
    assert tokens[1].status == ContactStatus.UNCONTACTED
    assert tokens[2].status == ContactStatus.GROSS_SLIP

    frame = ContactFrame(timestep=0, tokens=tokens, max_fingers=5)
    tensor_feats, mask = frame.to_tensor()
    assert tensor_feats.shape == (5, CONTACT_TOKEN_DIM)
    assert mask.shape == (5,)
    assert mask[:3].all()
    assert not mask[3:].any()


# ==============================================================================
# 2. Permutation Invariance & Equivariance of Contact Encoder
# ==============================================================================

def test_p62_04_contact_encoder_permutation_equivariance_and_invariance():
    torch.manual_seed(42)
    encoder = PermutationAwareContactEncoder(token_dim=CONTACT_TOKEN_DIM, d_model=64)
    encoder.eval()

    B, N = 2, 4
    tokens = torch.randn(B, N, CONTACT_TOKEN_DIM)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])

    with torch.no_grad():
        per_contact, pooled = encoder(tokens, mask)

    assert per_contact.shape == (B, N, 64)
    assert pooled.shape == (B, 64)

    # Permutation: swap contact 0 and 1 for sample 0
    perm = [1, 0, 2, 3]
    tokens_perm = tokens[:, perm, :]
    mask_perm = mask[:, perm]

    with torch.no_grad():
        per_contact_perm, pooled_perm = encoder(tokens_perm, mask_perm)

    # 1. Permutation Equivariance: per-contact outputs must be permuted by same order
    expected_per_contact = per_contact[:, perm, :]
    assert torch.allclose(per_contact_perm, expected_per_contact, atol=1e-5), \
        "Per-contact tokens must be permutation equivariant"

    # 2. Permutation Invariance: pooled representation must be identical
    assert torch.allclose(pooled_perm, pooled, atol=1e-5), \
        "Pooled contact token must be strictly permutation invariant"


# ==============================================================================
# 3. Variable Contact Counts N in {3, 4, 5}
# ==============================================================================

@pytest.mark.parametrize("n_contacts", [3, 4, 5])
def test_p62_05_variable_contact_counts(n_contacts: int):
    encoder = PermutationAwareContactEncoder(token_dim=CONTACT_TOKEN_DIM, d_model=32)
    encoder.eval()

    tokens = torch.randn(1, MAX_SUPPORTED_CONTACTS, CONTACT_TOKEN_DIM)
    mask = torch.zeros(1, MAX_SUPPORTED_CONTACTS, dtype=torch.bool)
    mask[0, :n_contacts] = True

    with torch.no_grad():
        per_contact, pooled = encoder(tokens, mask)

    assert per_contact.shape == (1, MAX_SUPPORTED_CONTACTS, 32)
    assert pooled.shape == (1, 32)
    # Inactive padding contacts must have zero representation
    assert torch.all(per_contact[0, n_contacts:] == 0.0)


# ==============================================================================
# 4. Multi-Rate Resampling & Zero Future Leakage
# ==============================================================================

def test_p62_06_multirate_peak_force_and_slip_preservation():
    adapter = MultiRateTemporalAdapter(physics_rate_hz=1000, controller_rate_hz=200, model_rate_hz=100)
    T_phys = 100  # 100 ms -> 10 model steps

    forces = np.zeros((T_phys, 4, 3), dtype=np.float32)
    slip_vels = np.zeros((T_phys, 4, 2), dtype=np.float32)
    states = np.zeros((T_phys, 23), dtype=np.float32)

    # Inject transient 2 ms force spike on finger 0 at t = 24..25 ms (window 20..30 ms -> model step 2)
    forces[24:26, 0, 0] = 15.0
    # Inject micro-slip on finger 1 at t = 25 ms
    slip_vels[25, 1, 0] = 0.015

    res = adapter.downsample_1khz_to_100hz(forces, slip_vels, states)
    peak_fn = res["peak_normal_forces_100hz"]
    slip_flags = res["slip_onset_flags_100hz"]

    assert peak_fn.shape == (10, 4)
    # The transient spike occurred in model step 2 (20-30 ms window)
    assert peak_fn[2, 0] == pytest.approx(15.0)
    # Plain decimation at step 2 endpoint (t = 29 ms) would have missed it (0.0)
    assert res["forces_100hz"][2, 0, 0] == pytest.approx(0.0)
    # Slip onset flag caught the transient micro-slip
    assert slip_flags[2, 1] is True or slip_flags[2, 1] == 1


def test_p62_07_zero_future_leakage_guarantee():
    adapter = MultiRateTemporalAdapter()
    T_phys = 200
    np.random.seed(123)
    forces = np.random.randn(T_phys, 4, 3).astype(np.float32)
    slips = np.random.randn(T_phys, 4, 2).astype(np.float32)
    states = np.random.randn(T_phys, 23).astype(np.float32)

    # Check that cutoff at step 10 has zero leakage from future steps > 10
    assert assert_zero_future_leakage(adapter, forces, slips, states, cutoff_step_100hz=10) is True


# ==============================================================================
# 5. Active Physical Probing Separation
# ==============================================================================

def test_p62_08_active_probing_path1_tangential():
    estimator = ActivePhysicalProbingEstimator()
    fn = np.array([5.0, 5.0, 0.0, 0.0])
    fs = np.array([[2.5, 0.0], [4.5, 0.0], [0.0, 0.0], [0.0, 0.0]])
    disp = np.array([[0.01, 0.0], [0.02, 0.0], [0.0, 0.0], [0.0, 0.0]])
    mask = np.array([True, True, False, False])

    res = estimator.estimate_tangential_path(fn, fs, disp, mask)
    assert len(res.friction_coefficients) == 4
    # Finger 1 has higher ratio ||Fs|| / Fn -> higher slip ratio, lower stability margin
    assert res.stability_margins[0] > res.stability_margins[1]
    assert res.min_stability_margin == pytest.approx(res.stability_margins[1])
    assert res.local_compliances[0] > 0.0


def test_p62_09_active_probing_path2_microlift():
    estimator = ActivePhysicalProbingEstimator()
    # 3 active fingers holding an object in equilibrium: total Fz = 9.80665 N -> m = 1.0 kg
    fz = np.array([3.27, 3.27, 3.27, 0.0, 0.0])
    az = np.zeros(5)
    mask = np.array([True, True, True, False, False])

    res = estimator.estimate_microlift_path(fz, az, mask)
    assert res.lift_identifiable is True
    assert res.estimated_mass_kg == pytest.approx(1.0, rel=0.05)
    assert res.mass_uncertainty_kg < 0.2
    assert len(res.load_distribution) == 5
    assert sum(res.load_distribution) == pytest.approx(1.0)


# ==============================================================================
# 6. HCTT-N World Model Forward Inference & Invariants
# ==============================================================================

def test_p62_10_hctt_n_forward_all_12_heads():
    torch.manual_seed(100)
    config = HCTTNConfig(d_model=64, num_heads=4, num_layers=2, history_horizon=5, max_future_horizon=4)
    model = HCTTNWorldModel(config)
    model.eval()

    B, T_hist, H_fut, N = 2, 5, 4, MAX_SUPPORTED_CONTACTS
    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
    contact_mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    future_actions = torch.randn(B, H_fut, 12)

    with torch.no_grad():
        preds = model(
            hist_states=hist_states,
            hist_actions=hist_actions,
            hist_contact_tokens=hist_tokens,
            contact_mask=contact_mask,
            future_actions=future_actions,
        )

    # Verify all 12 heads exist and have expected shapes
    assert preds["delta_state"].shape == (B, H_fut, 23)
    assert preds["net_wrench"].shape == (B, H_fut, 6)
    assert preds["contact_forces"].shape == (B, H_fut, N, 3)
    assert preds["contact_mode_probs"].shape == (B, H_fut, N, 5)
    assert preds["time_to_slip"].shape == (B, N)
    assert preds["contact_loss_prob"].shape == (B, N)
    assert preds["dynamic_mass"].shape == (B, 2)
    assert preds["friction_estimates"].shape == (B, N, 2)
    assert preds["compliance_estimates"].shape == (B, N)
    assert preds["stability_margin"].shape == (B, 1)
    assert preds["recovery_feasibility"].shape == (B, 4)
    assert preds["trust_score"].shape == (B, 1)

    for k, v in preds.items():
        assert torch.isfinite(v).all(), f"Prediction head '{k}' contains non-finite values"


def test_p62_11_hctt_n_permutation_invariance_and_equivariance():
    torch.manual_seed(200)
    config = HCTTNConfig(d_model=64, num_heads=4, num_layers=2, history_horizon=3, max_future_horizon=2)
    model = HCTTNWorldModel(config)
    model.eval()

    B, T_hist, H_fut, N = 1, 3, 2, MAX_SUPPORTED_CONTACTS
    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
    # Permute 3 active contacts: 0, 1, 2
    contact_mask = torch.tensor([[True, True, True, False, False]])
    future_actions = torch.randn(B, H_fut, 12)

    with torch.no_grad():
        out1 = model(hist_states, hist_actions, hist_tokens, contact_mask, future_actions)

    perm = [2, 0, 1, 3, 4]
    hist_tokens_perm = hist_tokens[:, :, perm, :]
    contact_mask_perm = contact_mask[:, perm]

    with torch.no_grad():
        out2 = model(hist_states, hist_actions, hist_tokens_perm, contact_mask_perm, future_actions)

    # Global invariant heads must match
    assert torch.allclose(out1["dynamic_mass"], out2["dynamic_mass"], atol=1e-5)
    assert torch.allclose(out1["stability_margin"], out2["stability_margin"], atol=1e-5)
    assert torch.allclose(out1["trust_score"], out2["trust_score"], atol=1e-5)
    assert torch.allclose(out1["net_wrench"], out2["net_wrench"], atol=1e-5)
    assert torch.allclose(out1["recovery_feasibility"], out2["recovery_feasibility"], atol=1e-5)

    # Per-contact equivariant heads must permute identically
    assert torch.allclose(out2["time_to_slip"], out1["time_to_slip"][:, perm], atol=1e-5)
    assert torch.allclose(out2["friction_estimates"], out1["friction_estimates"][:, perm, :], atol=1e-5)
    assert torch.allclose(out2["compliance_estimates"], out1["compliance_estimates"][:, perm], atol=1e-5)
    assert torch.allclose(out2["contact_forces"], out1["contact_forces"][:, :, perm, :], atol=1e-5)


def test_p62_12_governance_invariants_locked():
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
