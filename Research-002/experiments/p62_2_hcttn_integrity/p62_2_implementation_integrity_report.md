# HOROS PROBE-1 — P62.2 Implementation Integrity Report

## 1. Executive Summary

Stage P62.2 corrects architectural, mathematical, and schema integrity gaps identified in the initial P62.1 `HCTT-N` implementation while keeping all research governance locks intact (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, zero weight updates, frozen HCTT-256 untouched, and physical holdout datasets quarantined).

## 2. Remediated Defects & Root Causes

| ID | Module | P62.1 Defect | P62.2 Remediation |
|---|---|---|---|
| **A** | `world_model_vnext/hctt_n.py` | `self.rope` initialized but bypassed because `nn.TransformerEncoder` replaced `HCTTDecoderLayer`. | Replaced `nn.TransformerEncoder` with `HCTTDecoderLayer` stack using `CausalRoPESelfAttention`, actively rotating Q/K with `self.rope` under explicit `(B, L, L)` lower-triangular causal masking. |
| **B** | `world_model_vnext/hctt_n.py` | `self.path1_proj` and `self.path2_proj` instantiated but disconnected from `forward()` and all 12 heads. | Connected `path1_proj` into per-contact equivariant representation (`contact_path1_fusion`) and `path2_proj` into global anchor & future representations (`global_path2_fusion`, `future_path2_fusion`), with explicit `default_path1_prior` / `default_path2_prior` fallbacks when `None`. |
| **C** | `world_model_vnext/active_probing.py` | `estimate_tangential_path` assigned `max_ratio / 0.85` globally regardless of slip state. | Distinguished `STICKING_LOWER_BOUND` ($v_{\text{slip}} < 0.001$ m/s, reporting $\mu_{\text{bound}} = \|F_s\| / F_n$ with conservatively high $\sigma_\mu$), `INCIPIENT_SLIP_IDENTIFIABLE` ($0.001 \le v_{\text{slip}} \le 0.01$ m/s, $\hat{\mu} = \|F_s\| / F_n$), `GROSS_SLIP`, and `UNIDENTIFIABLE` ($F_n < 0.1$ N). |
| **D** | `world_model_vnext/active_probing.py` | Compliance used raw snapshot `fs_mag / disp_mag` without distinguishing measured pad deformation vs commanded motion. | Implemented incremental formulation $k_c = \|\Delta \mathbf{F}_s\| / \|\Delta \delta\|$ (N/mm), added `measured_deformations` / `prev_measured_deformations` vs commanded displacement fallback distinction, and guarded $\|\Delta \delta\| < 10^{-4}$ mm / $\|\Delta \mathbf{F}_s\| < 0.01$ N safely. |
| **E** | `world_model_vnext/active_probing.py` | `estimate_microlift_path` added scalar $r_i^2$ identically to all 3 diagonal inertia entries, ignored inactive slots in `mean(az)`, and failed to gate on $\kappa$ or contact count. | Implemented multi-axis inertia $I_{xx}=\sum m_i(y_i^2+z_i^2)$, $I_{yy}=\sum m_i(x_i^2+z_i^2)$, $I_{zz}=\sum m_i(x_i^2+y_i^2)$, masked `az` over active contacts, gated `lift_identifiable` on $N_{\text{active}} \ge 3$, $g_{\text{eff}} \ge 1.0$ m/s$^2$, and $\kappa \le 50.0$. |
| **F** | `world_model_vnext/contact_tokens.py`, `contact_encoder.py` | Contact tokens lacked 3D object-relative coordinates required for torque/inertia geometry. | Upgraded schema to `SCHEMA_VERSION = "1.1.0"` (21D vector adding $(x, y, z)$ in mm at indices 18..20) while preserving `1.0.0` (18D) backward compatibility in both `ContactToken`/`ContactFrame` and `PermutationAwareContactEncoder`. |
| **G** | `world_model_vnext/contact_encoder.py` | All-masked contact slices caused `MultiheadAttention` `NaN` in softmax over all `-inf` keys. | Added all-padded row guard in `ContactSetAttentionBlock` and zeroed `global_proj` output when zero contacts are active. |

## 3. Governance & Non-Privileged Guarantees

- `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain enforced at import, instantiation, and execution boundaries.
- `HCTTNWorldModel.forward` enforces both `assert_no_privileged_keys_in_inputs` and `assert_no_privileged_contact_data` whenever optional `metadata` is supplied.
- Frozen HCTT-256 (`world_model_vnext/hctt.py`) logic and historical P62.1/Stage 3 artifacts were preserved unmodified.
