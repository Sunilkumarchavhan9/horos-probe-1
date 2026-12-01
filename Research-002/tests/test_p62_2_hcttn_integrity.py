"""HOROS PROBE-1 — P62.2 HCTT-N Implementation Integrity & Physical Identification Tests.

Verifies:
1. RoPE attention integration inside causal decoder layers (no unused RoPE / no TransformerEncoder).
2. Full-model future action causality and history causality (zero leakage).
3. Permutation invariance (global heads) and equivariance (per-contact heads) with probing features.
4. Dynamic contact making/breaking, slip mode switching, time-varying 3D contact masks, all-uncontacted safety.
5. Dual active probing pathways (Path 1 tangential -> per-contact, Path 2 micro-lift -> global) + fallback priors.
6. Physical friction identifiability (sticking lower bound vs incipient slip identification vs low-Fn rejection).
7. Incremental compliance estimation (kc = ||dFs|| / ||d_delta||), near-zero guard, measured vs commanded source.
8. Multi-axis diagonal inertia (Ixx, Iyy, Izz), condition number gating (<= 50.0), min contacts (>= 3), valid g_eff.
9. Contact geometry schema v1.1.0 (21D with 3D object-relative coords) + legacy 18D (v1.0.0) compatibility.
10. Privileged key rejection and governance locks (TRAINING_PERMITTED = 0, EXECUTION_AUTHORIZED = 0).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from world_model_vnext import (
    ActivePhysicalProbingEstimator,
    CONTACT_TOKEN_DIM,
    CONTACT_TOKEN_DIM_V1,
    CONTACT_TOKEN_DIM_V2,
    ContactFrame,
    ContactStatus,
    ContactToken,
    ContractViolationError,
    HCTTNConfig,
    HCTTNWorldModel,
    MAX_SUPPORTED_CONTACTS,
    PermutationAwareContactEncoder,
    SCHEMA_VERSION,
    TRAINING_PERMITTED,
    assert_no_privileged_contact_data,
    extract_contact_tokens_from_raw_state,
)
from world_model_vnext.hctt import CausalRoPESelfAttention, HCTTDecoderLayer
from world_model_vnext.runner import EXECUTION_AUTHORIZED


def _make_model(d_model: int = 64, num_heads: int = 4, num_layers: int = 2) -> HCTTNWorldModel:
    torch.manual_seed(42)
    cfg = HCTTNConfig(
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        history_horizon=6,
        max_future_horizon=6,
    )
    model = HCTTNWorldModel(cfg)
    model.eval()
    return model


# ==============================================================================
# 1. RoPE Attention Verification
# ==============================================================================

def test_p62_2_01_rope_attention_actually_invoked_and_rotates_qk():
    model = _make_model()
    assert not hasattr(model, "transformer"), "nn.TransformerEncoder bypasses RoPE and must not be used"
    assert len(model.layers) == model.config.num_layers
    for layer in model.layers:
        assert isinstance(layer, HCTTDecoderLayer)
        assert isinstance(layer.attn, CausalRoPESelfAttention)
        assert layer.attn.rope is model.rope

    rope_calls = []
    orig_rope = model.rope.forward

    def spy_rope(q: torch.Tensor, k: torch.Tensor):
        q_rot, k_rot = orig_rope(q, k)
        rope_calls.append((q.detach().clone(), k.detach().clone(), q_rot.detach().clone(), k_rot.detach().clone()))
        return q_rot, k_rot

    model.rope.forward = spy_rope
    try:
        B, T_hist, H_fut, N = 1, 5, 4, MAX_SUPPORTED_CONTACTS
        hist_states = torch.randn(B, T_hist, 23)
        hist_actions = torch.randn(B, T_hist, 12)
        hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
        mask = torch.tensor([[True, True, True, False, False]])
        future_actions = torch.randn(B, H_fut, 12)

        with torch.no_grad():
            _ = model(hist_states, hist_actions, hist_tokens, mask, future_actions)
    finally:
        model.rope.forward = orig_rope

    assert len(rope_calls) == model.config.num_layers
    for q, k, q_rot, k_rot in rope_calls:
        assert q.shape == (1, model.config.num_heads, T_hist + H_fut, model.config.d_model // model.config.num_heads)
        # Position 0 angle is 0 -> unchanged; positions >= 1 must be rotated
        assert torch.allclose(q_rot[:, :, 0, :], q[:, :, 0, :], atol=1e-6)
        assert not torch.allclose(q_rot[:, :, 1:, :], q[:, :, 1:, :], atol=1e-5)
        assert not torch.allclose(k_rot[:, :, 1:, :], k[:, :, 1:, :], atol=1e-5)
        # RoPE is an orthogonal rotation -> preserves L2 norm
        assert torch.allclose(torch.linalg.norm(q_rot, dim=-1), torch.linalg.norm(q, dim=-1), atol=1e-5)


# ==============================================================================
# 2. Full-Model Causality (Future Actions & History)
# ==============================================================================

def test_p62_2_02_full_model_future_action_and_history_causality():
    torch.manual_seed(7)
    model = _make_model()
    B, T_hist, H_fut, N = 2, 6, 6, MAX_SUPPORTED_CONTACTS

    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
    future_actions = torch.randn(B, H_fut, 12)
    path1 = torch.randn(B, N, 5)
    path2 = torch.randn(B, 5)

    with torch.no_grad():
        base = model(hist_states, hist_actions, hist_tokens, mask, future_actions, path1, path2)

    # Mutate future actions starting at horizon index h_mut = 3
    h_mut = 3
    mut_future_actions = future_actions.clone()
    mut_future_actions[:, h_mut:, :] += 25.0

    with torch.no_grad():
        mut = model(hist_states, hist_actions, hist_tokens, mask, mut_future_actions, path1, path2)

    # Earlier horizons < h_mut MUST be identical (strict causality)
    for key in ["delta_state", "net_wrench", "contact_forces", "contact_mode_probs"]:
        assert torch.allclose(base[key][:, :h_mut], mut[key][:, :h_mut], atol=1e-6), \
            f"Future action mutation leaked backward into horizon < {h_mut} for '{key}'"

    # Anchor heads at time t must also be completely invariant to future action changes
    for key in [
        "time_to_slip", "contact_loss_prob", "dynamic_mass",
        "friction_estimates", "compliance_estimates",
        "stability_margin", "recovery_feasibility", "trust_score",
    ]:
        assert torch.allclose(base[key], mut[key], atol=1e-6), \
            f"Future action mutation leaked into anchor head '{key}'"

    # Non-trivial conditioning: horizon >= h_mut MUST respond to changed future actions
    assert not torch.allclose(base["delta_state"][:, h_mut:], mut["delta_state"][:, h_mut:], atol=1e-4)
    assert not torch.allclose(base["net_wrench"][:, h_mut:], mut["net_wrench"][:, h_mut:], atol=1e-4)

    # History causality: mutating history step >= t_mut must NOT leak into encoded_hist[:, :t_mut]
    t_mut = 3
    mut_hist_states = hist_states.clone()
    mut_hist_tokens = hist_tokens.clone()
    mut_hist_states[:, t_mut:, :] += 50.0
    mut_hist_tokens[:, t_mut:, :, :] -= 10.0

    with torch.no_grad():
        eh_base, _, _ = model.encode_temporal_backbone(hist_states, hist_actions, hist_tokens, mask, future_actions)
        eh_mut, _, _ = model.encode_temporal_backbone(mut_hist_states, hist_actions, mut_hist_tokens, mask, future_actions)

    assert torch.allclose(eh_base[:, :t_mut], eh_mut[:, :t_mut], atol=1e-6), \
        "Future sensor/state mutation leaked backward into earlier history representations"


# ==============================================================================
# 3. Contact Permutation Invariance & Equivariance (with 21D + Probing)
# ==============================================================================

@pytest.mark.parametrize("n_active", [3, 4, 5])
def test_p62_2_03_permutation_invariance_and_equivariance_with_probing(n_active: int):
    torch.manual_seed(11 + n_active)
    model = _make_model()
    B, T_hist, H_fut, N = 1, 4, 3, MAX_SUPPORTED_CONTACTS

    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[0, :n_active] = True
    future_actions = torch.randn(B, H_fut, 12)
    path1 = torch.randn(B, N, 5)
    path2 = torch.randn(B, 5)

    with torch.no_grad():
        out1 = model(hist_states, hist_actions, hist_tokens, mask, future_actions, path1, path2)

    perm = [2, 0, 1, 4, 3] if n_active >= 4 else [1, 2, 0, 3, 4]
    with torch.no_grad():
        out2 = model(
            hist_states,
            hist_actions,
            hist_tokens[:, :, perm, :],
            mask[:, perm],
            future_actions,
            path1[:, perm, :],
            path2,
        )

    for g_head in ["delta_state", "net_wrench", "dynamic_mass", "stability_margin", "recovery_feasibility", "trust_score"]:
        assert torch.allclose(out1[g_head], out2[g_head], atol=1e-5), f"Global head '{g_head}' broke permutation invariance"

    assert torch.allclose(out2["contact_forces"], out1["contact_forces"][:, :, perm, :], atol=1e-5)
    assert torch.allclose(out2["contact_mode_probs"], out1["contact_mode_probs"][:, :, perm, :], atol=1e-5)
    assert torch.allclose(out2["time_to_slip"], out1["time_to_slip"][:, perm], atol=1e-5)
    assert torch.allclose(out2["contact_loss_prob"], out1["contact_loss_prob"][:, perm], atol=1e-5)
    assert torch.allclose(out2["friction_estimates"], out1["friction_estimates"][:, perm, :], atol=1e-5)
    assert torch.allclose(out2["compliance_estimates"], out1["compliance_estimates"][:, perm], atol=1e-5)


# ==============================================================================
# 4. Dynamic Contact Modeling (Making, Breaking, Slip Switching, Time-Varying Masks)
# ==============================================================================

def test_p62_2_04_dynamic_contact_making_breaking_and_slip_switching():
    torch.manual_seed(99)
    model = _make_model()
    B, T_hist, H_fut, N = 2, 5, 4, MAX_SUPPORTED_CONTACTS

    # Time-varying 3D contact masks:
    # Sample 0: starts with 3 contacts -> finger 3 makes contact at t=2 -> finger 1 breaks at t=4 (ending with {0,2,3})
    # Sample 1: transitions down to 0 active contacts at t=4 (all-uncontacted drop/loss edge case)
    mask_3d = torch.zeros(B, T_hist, N, dtype=torch.bool)
    mask_3d[0, 0:2, :3] = True
    mask_3d[0, 2:4, :4] = True
    mask_3d[0, 4, [0, 2, 3]] = True

    mask_3d[1, 0:3, :5] = True
    mask_3d[1, 3, :3] = True
    # mask_3d[1, 4, :] remains all False!

    # Populate realistic contact tokens with mode transitions (STICKING -> INCIPIENT_SLIP -> BREAKING)
    tokens = torch.zeros(B, T_hist, N, CONTACT_TOKEN_DIM)
    for t in range(T_hist):
        for f in range(N):
            status = ContactStatus.STICKING
            if t == 2 and f == 0:
                status = ContactStatus.INCIPIENT_SLIP
            elif t == 3 and f == 1:
                status = ContactStatus.BREAKING
            elif not mask_3d[0, t, f]:
                status = ContactStatus.UNCONTACTED
            tok = ContactToken(
                finger_id=f,
                normal_force=3.0 if mask_3d[0, t, f] else 0.0,
                shear_force=(0.8, 0.2) if mask_3d[0, t, f] else (0.0, 0.0),
                deformation=0.05,
                slip_velocity=(0.004, 0.0) if status == ContactStatus.INCIPIENT_SLIP else (0.0, 0.0),
                status=status,
                surface_normal=(0.0, 0.0, 1.0),
                action_history=(0.0, 0.0, 0.01),
                sensor_confidence=0.98,
                contact_position=(10.0 * (f + 1), -5.0 * f, 2.0),
            )
            tokens[0, t, f] = torch.from_numpy(tok.to_vector())
    tokens[1] = torch.randn(T_hist, N, CONTACT_TOKEN_DIM)

    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    future_actions = torch.randn(B, H_fut, 12)

    with torch.no_grad():
        out = model(hist_states, hist_actions, tokens, mask_3d, future_actions)

    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Dynamic mask produced non-finite values in '{k}'"

    # Sample 0 at anchor t=4 has inactive fingers [1, 4] -> must be zeroed
    for f_off in [1, 4]:
        assert torch.all(out["contact_forces"][0, :, f_off, :] == 0.0)
        assert out["time_to_slip"][0, f_off] == 0.0
        assert out["contact_loss_prob"][0, f_off] == 0.0
        assert torch.all(out["friction_estimates"][0, f_off, :] == 0.0)
        assert out["compliance_estimates"][0, f_off] == 0.0

    # Sample 1 has 0 active contacts at t=4 -> all per-contact heads at anchor must be zero and finite
    assert torch.all(out["contact_forces"][1] == 0.0)
    assert torch.all(out["friction_estimates"][1] == 0.0)

    # Permute 3D mask & tokens jointly on sample 0
    perm = [3, 2, 0, 4, 1]
    with torch.no_grad():
        out_perm = model(
            hist_states[:1],
            hist_actions[:1],
            tokens[:1, :, perm, :],
            mask_3d[:1, :, perm],
            future_actions[:1],
        )
    assert torch.allclose(out_perm["dynamic_mass"], out["dynamic_mass"][:1], atol=1e-5)
    assert torch.allclose(out_perm["friction_estimates"], out["friction_estimates"][:1, perm, :], atol=1e-5)


# ==============================================================================
# 5. Probing Pathways Integration & Missing-Feature Fallback Defaults
# ==============================================================================

def test_p62_2_05_probing_path1_and_path2_integration_and_fallbacks():
    torch.manual_seed(33)
    model = _make_model()
    B, T_hist, H_fut, N = 1, 4, 3, MAX_SUPPORTED_CONTACTS

    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    hist_tokens = torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM)
    mask = torch.tensor([[True, True, True, False, False]])
    future_actions = torch.randn(B, H_fut, 12)

    with torch.no_grad():
        default_out = model(hist_states, hist_actions, hist_tokens, mask, future_actions, None, None)
        explicit_default = model(
            hist_states,
            hist_actions,
            hist_tokens,
            mask,
            future_actions,
            model.default_path1_prior.view(1, 1, 5).expand(B, N, 5),
            model.default_path2_prior.view(1, 5).expand(B, 5),
        )

    for k in default_out:
        assert torch.allclose(default_out[k], explicit_default[k], atol=1e-6)

    # Mutate Path 1 on active contacts -> must modulate per-contact predictions
    path1_mod = torch.tensor([[[0.8, 0.05, 12.0, 0.2, 0.8]] * N], dtype=torch.float32)
    with torch.no_grad():
        p1_out = model(hist_states, hist_actions, hist_tokens, mask, future_actions, path1_mod, None)

    for head in ["friction_estimates", "compliance_estimates", "contact_loss_prob", "time_to_slip"]:
        assert not torch.allclose(default_out[head][:, :3], p1_out[head][:, :3], atol=1e-4), \
            f"Path 1 probing did not modulate '{head}'"

    # Mutating inactive contact slots in Path 1 must have ZERO effect
    path1_inactive_noise = path1_mod.clone()
    path1_inactive_noise[:, 3:, :] += 99.0
    with torch.no_grad():
        p1_masked_out = model(hist_states, hist_actions, hist_tokens, mask, future_actions, path1_inactive_noise, None)
    for k in p1_out:
        assert torch.allclose(p1_out[k], p1_masked_out[k], atol=1e-6)

    # Mutate Path 2 -> must modulate global and trajectory heads
    path2_mod = torch.tensor([[2.4, 0.03, 0.015, 0.020, 0.012]], dtype=torch.float32)
    with torch.no_grad():
        p2_out = model(hist_states, hist_actions, hist_tokens, mask, future_actions, None, path2_mod)

    for head in ["dynamic_mass", "net_wrench", "delta_state", "trust_score"]:
        assert not torch.allclose(default_out[head], p2_out[head], atol=1e-4), \
            f"Path 2 probing did not modulate '{head}'"

    # Shape contracts
    with pytest.raises(ContractViolationError):
        _ = model(hist_states, hist_actions, hist_tokens, mask, future_actions, torch.zeros(B, N, 3), None)
    with pytest.raises(ContractViolationError):
        _ = model(hist_states, hist_actions, hist_tokens, mask, future_actions, None, torch.zeros(B, 2))


# ==============================================================================
# 6. Friction Identifiability (Sticking Lower Bound vs Incipient Slip)
# ==============================================================================

def test_p62_2_06_friction_sticking_lower_bound_vs_incipient_slip():
    est = ActivePhysicalProbingEstimator()
    # Finger 0: sticking with ||Fs|| / Fn = 2.0 / 5.0 = 0.40 (lower bound only!)
    # Finger 1: incipient slip with ||Fs|| / Fn = 3.25 / 5.0 = 0.65 (directly reveals mu_hat = 0.65)
    # Finger 2: low normal force Fn = 0.05 < 0.1 N (unidentifiable)
    fn = np.array([5.0, 5.0, 0.05, 0.0])
    fs = np.array([[2.0, 0.0], [3.25, 0.0], [0.02, 0.0], [0.0, 0.0]])
    disp = np.array([[0.05, 0.0], [0.10, 0.0], [0.01, 0.0], [0.0, 0.0]])
    v_slip = np.array([[0.0002, 0.0], [0.004, 0.0], [0.0, 0.0], [0.0, 0.0]])
    mask = np.array([True, True, True, False])

    res = est.estimate_tangential_path(fn, fs, disp, mask, slip_velocities=v_slip)
    assert res.friction_identifiability == [
        "STICKING_LOWER_BOUND",
        "INCIPIENT_SLIP_IDENTIFIABLE",
        "UNIDENTIFIABLE",
        "UNIDENTIFIABLE",
    ]
    # Lower bound on sticking contact matches ||Fs|| / Fn (no artificial / 0.85)
    assert res.friction_lower_bounds[0] == pytest.approx(0.40, abs=1e-5)
    assert res.friction_coefficients[0] == pytest.approx(0.40, abs=1e-5)
    # Incipient slip directly identifies mu = 0.65 with much lower uncertainty than sticking
    assert res.friction_coefficients[1] == pytest.approx(0.65, abs=1e-5)
    assert res.friction_uncertainties[0] > res.friction_uncertainties[1]
    assert res.friction_uncertainties[0] >= 0.25
    # Low Fn contact marked unidentifiable with uncertainty 1.0
    assert res.friction_coefficients[2] == 0.0
    assert res.friction_uncertainties[2] == 1.0
    # Finger 0 (sticking at 0.40 / 0.65) has higher stability margin than Finger 1 (at slip onset)
    assert res.stability_margins[0] > res.stability_margins[1]


# ==============================================================================
# 7. Incremental Compliance Estimation & Measured vs Commanded Separation
# ==============================================================================

def test_p62_2_07_incremental_compliance_and_near_zero_guard():
    est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.5)
    fn = np.array([4.0, 4.0, 4.0])
    prev_fs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    cur_fs = np.array([[2.5, 0.0], [1.002, 0.0], [1.0, 0.0]])  # finger 0: dFs = 1.5 N; finger 1: dFs = 0.002 N (too small)
    cmd_disp = np.array([[0.50, 0.0], [0.20, 0.0], [0.0, 0.0]])
    prev_def = np.array([0.10, 0.10, 0.10])
    cur_def = np.array([0.40, 0.10, 0.10 + 1e-6])  # finger 0: d_delta = 0.30 mm -> kc = 1.5/0.30 = 5.0 N/mm
    mask = np.array([True, True, True])

    res_measured = est.estimate_tangential_path(
        normal_forces=fn,
        shear_forces=cur_fs,
        displacements=cmd_disp,
        contact_mask=mask,
        prev_shear_forces=prev_fs,
        measured_deformations=cur_def,
        prev_measured_deformations=prev_def,
    )
    assert res_measured.deformation_source == "MEASURED_DEFORMATION"
    assert res_measured.compliance_identifiable[0] == True
    assert res_measured.local_compliances[0] == pytest.approx(5.0, abs=1e-4)
    # Near-zero dFs (finger 1) and near-zero d_delta (finger 2) fail safely without NaN/div0
    assert res_measured.compliance_identifiable[1] == False
    assert res_measured.compliance_identifiable[2] == False
    assert res_measured.local_compliances[1] == pytest.approx(2.5)
    assert res_measured.local_compliances[2] == pytest.approx(2.5)
    assert res_measured.compliance_uncertainties[1] == 1.0
    assert res_measured.compliance_uncertainties[2] == 1.0

    # Commanded displacement fallback reports distinct source and higher uncertainty
    res_cmd = est.estimate_tangential_path(
        normal_forces=fn[:1],
        shear_forces=cur_fs[:1],
        displacements=cmd_disp[:1],
        contact_mask=mask[:1],
        prev_shear_forces=prev_fs[:1],
    )
    assert res_cmd.deformation_source == "COMMANDED_DISPLACEMENT_FALLBACK"
    assert res_cmd.compliance_uncertainties[0] > res_measured.compliance_uncertainties[0]


# ==============================================================================
# 8. Mass & Multi-Axis Rotational Inertia with Condition Gating
# ==============================================================================

def test_p62_2_08_multiaxis_inertia_and_condition_gating():
    est = ActivePhysicalProbingEstimator()
    # Asymmetric 3D grasp points in meters (well-conditioned 3D span)
    arms = np.array([
        [0.10, 0.02, 0.01],
        [-0.08, 0.05, -0.02],
        [0.02, -0.06, 0.04],
        [0.0, 0.0, 0.0],
    ])
    fz = np.array([4.0, 4.0, 2.0, 0.0])  # sum = 10.0 N
    az = np.array([0.19335, 0.19335, 0.19335, -99.0])  # inactive slot noise must be ignored -> g_eff = 10.0 -> m = 1.0 kg
    mask = np.array([True, True, True, False])

    res = est.estimate_microlift_path(fz, az, mask, lever_arms=arms)
    assert res.lift_identifiable is True
    assert res.identifiability_condition_number <= 50.0
    assert res.estimated_mass_kg == pytest.approx(1.0, rel=1e-4)

    # Verify exact axis-specific Ixx, Iyy, Izz (must NOT be identical isotropic values)
    m_i = np.array([0.4, 0.4, 0.2])
    expected_Ixx = np.sum(m_i * (arms[:3, 1] ** 2 + arms[:3, 2] ** 2))
    expected_Iyy = np.sum(m_i * (arms[:3, 0] ** 2 + arms[:3, 2] ** 2))
    expected_Izz = np.sum(m_i * (arms[:3, 0] ** 2 + arms[:3, 1] ** 2))
    assert res.dynamic_inertia_diag[0] == pytest.approx(expected_Ixx, rel=1e-4)
    assert res.dynamic_inertia_diag[1] == pytest.approx(expected_Iyy, rel=1e-4)
    assert res.dynamic_inertia_diag[2] == pytest.approx(expected_Izz, rel=1e-4)
    assert len(set(np.round(res.dynamic_inertia_diag, 8))) == 3

    # Gate 1: Ill-conditioned (nearly collinear) lever arms -> cond > 50 -> unidentifiable
    bad_arms = np.array([
        [0.10, 0.0, 0.0],
        [0.20, 1e-5, 0.0],
        [0.30, 0.0, 1e-5],
    ])
    bad_cond = est.estimate_microlift_path(np.array([4.0, 4.0, 2.0]), np.zeros(3), np.array([True, True, True]), lever_arms=bad_arms)
    assert bad_cond.lift_identifiable is False
    assert bad_cond.identifiability_condition_number > 50.0

    # Gate 2: Fewer than 3 active contacts -> unidentifiable
    two_contacts = est.estimate_microlift_path(np.array([5.0, 5.0, 0.0]), np.zeros(3), np.array([True, True, False]))
    assert two_contacts.lift_identifiable is False

    # Gate 3: Free-fall / near-zero effective gravity |g + az| < 1.0 -> unidentifiable
    freefall = est.estimate_microlift_path(np.array([4.0, 4.0, 2.0]), np.full(3, -9.5), np.array([True, True, True]), lever_arms=arms[:3])
    assert freefall.lift_identifiable is False


# ==============================================================================
# 9. Contact Geometry Schema v1.1.0 & Backwards Compatibility (21D / 18D)
# ==============================================================================

def test_p62_2_09_contact_geometry_schema_v1_1_and_v1_0_compat():
    assert SCHEMA_VERSION == "1.1.0"
    assert CONTACT_TOKEN_DIM_V1 == 18
    assert CONTACT_TOKEN_DIM_V2 == 21
    assert CONTACT_TOKEN_DIM == 21

    tok = ContactToken(
        finger_id=1,
        normal_force=3.2,
        shear_force=(0.5, -0.2),
        deformation=0.04,
        slip_velocity=(0.002, 0.001),
        status=ContactStatus.INCIPIENT_SLIP,
        surface_normal=(0.0, 1.0, 0.0),
        action_history=(0.1, 0.0, -0.05),
        sensor_confidence=0.92,
        contact_position=(12.5, -18.0, 4.2),
    )

    vec_v2 = tok.to_vector()
    assert vec_v2.shape == (21,)
    assert np.allclose(vec_v2[18:21], [12.5, -18.0, 4.2])
    roundtrip_v2 = ContactToken.from_vector(vec_v2, finger_id=1)
    assert roundtrip_v2.contact_position == pytest.approx((12.5, -18.0, 4.2))
    assert roundtrip_v2.status == ContactStatus.INCIPIENT_SLIP

    vec_v1 = tok.to_vector(schema_version="1.0.0")
    assert vec_v1.shape == (18,)
    roundtrip_v1 = ContactToken.from_vector(vec_v1, finger_id=1)
    assert roundtrip_v1.contact_position == (0.0, 0.0, 0.0)

    # Raw extraction with positions
    pos = np.array([[10.0, 0.0, 5.0], [-10.0, 5.0, 2.0], [0.0, -10.0, 3.0]])
    tokens = extract_contact_tokens_from_raw_state(
        normal_forces=np.array([2.0, 3.0, 1.5]),
        shear_forces=np.zeros((3, 2)),
        slip_velocities=np.zeros((3, 2)),
        contact_positions=pos,
    )
    frame_v2 = ContactFrame(timestep=0, tokens=tokens)
    t_v2, m_v2 = frame_v2.to_tensor()
    assert t_v2.shape == (5, 21)
    assert m_v2[:3].all()

    frame_v1 = ContactFrame(timestep=0, tokens=tokens, schema_version="1.0.0")
    t_v1, _ = frame_v1.to_tensor()
    assert t_v1.shape == (5, 18)

    # Model configured for 21D seamlessly accepts both 21D and legacy 18D contact tokens
    model = _make_model()
    B, T_hist, H_fut, N = 1, 3, 2, 5
    hist_states = torch.randn(B, T_hist, 23)
    hist_actions = torch.randn(B, T_hist, 12)
    mask = torch.tensor([[True, True, True, False, False]])
    future_actions = torch.randn(B, H_fut, 12)

    with torch.no_grad():
        out_v2 = model(hist_states, hist_actions, t_v2.unsqueeze(0).unsqueeze(0).expand(B, T_hist, N, 21), mask, future_actions)
        out_v1 = model(hist_states, hist_actions, t_v1.unsqueeze(0).unsqueeze(0).expand(B, T_hist, N, 18), mask, future_actions)

    assert all(torch.isfinite(v).all() for v in out_v2.values())
    assert all(torch.isfinite(v).all() for v in out_v1.values())
    # Contact geometry actually influences predictions when non-zero
    assert not torch.allclose(out_v2["contact_forces"], out_v1["contact_forces"], atol=1e-6)

    # Invalid dimension must fail closed
    enc = PermutationAwareContactEncoder(token_dim=21, d_model=32)
    with pytest.raises(ContractViolationError):
        _ = enc(torch.randn(1, 5, 15), mask)


# ==============================================================================
# 10. Non-Privileged Guard & Zero Training Governance Locks
# ==============================================================================

def test_p62_2_10_non_privileged_and_governance_locks():
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0

    with pytest.raises(ContractViolationError):
        assert_no_privileged_contact_data({"true_mass": 1.2})

    model = _make_model()
    B, T_hist, H_fut, N = 1, 3, 2, 5
    for bad_meta in ({"true_friction_coefficient": 0.7}, {"mu_true": 0.7}):
        with pytest.raises(ContractViolationError):
            _ = model(
                torch.randn(B, T_hist, 23),
                torch.randn(B, T_hist, 12),
                torch.randn(B, T_hist, N, CONTACT_TOKEN_DIM),
                torch.tensor([[True, True, True, False, False]]),
                torch.randn(B, H_fut, 12),
                metadata=bad_meta,
            )
