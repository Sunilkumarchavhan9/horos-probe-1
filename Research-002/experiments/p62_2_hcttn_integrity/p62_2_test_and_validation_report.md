# HOROS PROBE-1 — P62.2 Test and Validation Report

## 1. Execution Environment

- **Runtime:** WSL2 Linux (`Python 3.10.12`, `pytest 9.2.0`, `torch 2.14.1+cpu`)
- **Branch:** `feat/probe1-p622-hcttn-integrity` (branched from `origin/main` at `acd7e75`)
- **Governance State:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` (0 training steps executed)

## 2. Test Runs & Exact Results

| Suite | Command | Result | Duration |
|---|---|---|---|
| **P62.2 Integrity Suite** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p62_2_hcttn_integrity.py -v` | **12 passed** | 1.58s |
| **P62.1 + P62.2 Combined** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p62_variable_contact_world_model.py Research-002/tests/test_p62_2_hcttn_integrity.py -v` | **26 passed** (0 warnings) | 2.05s |
| **HCTT-256 & P61.1 Regression** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p43_stage34_hctt_pipeline.py Research-002/tests/test_p61_1_postmerge_review_remediation.py -v` | **17 passed** | 127.05s |

## 3. Verified P62.2 Test Matrix

| Test Function | Verified Property | Status |
|---|---|---|
| `test_p62_2_01_rope_attention_actually_invoked_and_rotates_qk` | Confirms `nn.TransformerEncoder` removed; `self.rope.forward` called per `HCTTDecoderLayer`; Q/K rotated orthogonally for positions $\ge 1$. | PASSED |
| `test_p62_2_02_full_model_future_action_and_history_causality` | Mutating future actions $h \ge 3$ preserves horizons $< 3$ and anchor heads while changing $\ge 3$; mutating history $\ge 3$ preserves `encoded_hist[:, :3]`. | PASSED |
| `test_p62_2_03_permutation_invariance_and_equivariance_with_probing[3..5]` | Joint permutation across tokens, mask, and Path 1 probing preserves global head invariance and per-contact head equivariance for $N \in \{3, 4, 5\}$. | PASSED |
| `test_p62_2_04_dynamic_contact_making_breaking_and_slip_switching` | Time-varying 3D contact masks, contact making/breaking, mode switches, 0-contact terminal guard, and 3D permutation equivariance. | PASSED |
| `test_p62_2_05_probing_path1_and_path2_integration_and_fallbacks` | Fallback priors match `None` inputs; Path 1 modulates contact heads without inactive leakage; Path 2 modulates global/trajectory heads; shape errors fail closed. | PASSED |
| `test_p62_2_06_friction_sticking_lower_bound_vs_incipient_slip` | Distinguishes `STICKING_LOWER_BOUND` ($\sigma_\mu \ge 0.25$), `INCIPIENT_SLIP_IDENTIFIABLE` ($\hat{\mu} = \|F_s\|/F_n$), and `UNIDENTIFIABLE` ($F_n < 0.1$ N). | PASSED |
| `test_p62_2_07_incremental_compliance_and_near_zero_guard` | Verifies $k_c = \|\Delta \mathbf{F}_s\| / \|\Delta \delta\|$, near-zero excitation fallback, and `MEASURED_DEFORMATION` vs `COMMANDED_DISPLACEMENT_FALLBACK`. | PASSED |
| `test_p62_2_08_multiaxis_inertia_and_condition_gating` | Verifies exact axis-specific $(I_{xx}, I_{yy}, I_{zz})$, $\kappa > 50$ rejection, $< 3$ contact rejection, and $\|g + a_z\| < 1.0$ m/s$^2$ rejection. | PASSED |
| `test_p62_2_09_contact_geometry_schema_v1_1_and_v1_0_compat` | Verifies Schema `v1.1.0` (21D) and Schema `v1.0.0` (18D) serialization, `ContactFrame` tensors, and dual-version encoder/model compatibility. | PASSED |
| `test_p62_2_10_non_privileged_and_governance_locks` | Verifies rejection of privileged metadata keys (`true_friction_coefficient`, `mu_true`, `true_mass`) and locked flags (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`). | PASSED |
