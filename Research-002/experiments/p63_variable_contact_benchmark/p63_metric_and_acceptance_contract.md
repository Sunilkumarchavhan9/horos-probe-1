# HOROS PROBE-1 — P63.0 Metric & Acceptance Contract

## 1. Input & Output Schemas

- **Model Inputs (`HCTTNWorldModel.forward`):**
  - `hist_states`: `(B, T_hist=10, state_dim)`
  - `hist_actions`: `(B, T_hist=10, action_dim)`
  - `hist_contact_tokens`: `(B, T_hist=10, N_max, 18 or 21)`
  - `contact_mask`: `(B, N_max)` or `(B, T_hist, N_max)` boolean mask
  - `future_actions`: `(B, H_fut=20, action_dim)`
  - Optional non-privileged probing priors: `probing_path1_features` `(B, N_max, 5)`, `probing_path2_features` `(B, 5)`
  - Strict anti-leakage: `assert_no_privileged_keys_in_inputs` and `assert_no_privileged_contact_data` reject ground-truth `mu_true`, `object_mass`, `contact_modes`, `clearance`, etc.
- **Model Outputs (12 Decoupled Physical Heads):**
  - Global invariant: `delta_state (B, H_fut, state_dim)`, `net_wrench (B, H_fut, 6)`, `dynamic_mass (B, 2)`, `stability_margin (B, 1)`, `recovery_feasibility (B, 4)`, `trust_score (B, 1)`
  - Per-contact equivariant (masked to zero where `~c_mask`): `contact_forces (B, H_fut, N_max, 3)`, `contact_mode_probs (B, H_fut, N_max, 5)`, `time_to_slip (B, N_max)`, `contact_loss_prob (B, N_max)`, `friction_estimates (B, N_max, 2)`, `compliance_estimates (B, N_max)`

## 2. Prediction Horizon Definitions

- **HCTT-N Evaluation Horizons (100 Hz):** $H \in \{1, 3, 5, 10, 20\}$ (10 ms to 200 ms).
- **Broader Closed-Loop Horizons:** $H \in \{10, 25, 50\}$ (`05-benchmark-design.md`) remain scoped to closed-loop trajectory rollouts and are not required for single-window `HCTTNConfig(max_future_horizon=20)` evaluation.

## 3. Metrics & Acceptance Gates

| Track | Metric | Formula / Computation | Locked Target | Status |
|---|---|---|---|---|
| Track A | Permutation Equivariance Error | $\max \|\hat{y}_{\pi(i)} - \pi(\hat{y})_i\|_\infty$ | $< 10^{-5}$ | Locked |
| Track A | Permutation Invariance Error | $\max \|\hat{g}(\pi(C)) - \hat{g}(C)\|_\infty$ | $< 10^{-5}$ | Locked |
| Track B | Multi-Horizon MSE Reduction | $(\text{MSE}_{B3}(H) - \text{MSE}_{\text{HCTT}}(H)) / \text{MSE}_{B3}(H)$ | $\ge 40.0\%$ | Locked |
| Track B | Contact-Mode Macro-F1 (Modes 0..4) | Mean F1 across operational modes 0..4 | `0.85` locked (vs `0.80/0.85` flagged) | Flagged for sign-off |
| Track C | Transient Impact Peak Capture | 100 Hz `peak_forces_100hz` vs 1 kHz $>1\text{ ms}$ peak | $100\%$ | Locked |
| Track C | Anti-Causal Leakage | Bitwise diff under future action perturbation | $0.0$ | Locked |
| Track D | Friction $\mu$ $R^2$ | Episode/segment $R^2$ | $\ge 0.60$ | Locked |
| Track D | Mass $m$ $R^2$ | Segment $R^2$ (proposed $|\ddot{x}| > 0.05\text{ m/s}^2$) | $\ge 0.60$ | Conditioning flagged |
| Track E | OOD Discrimination AUROC | Mann-Whitney U AUROC (nominal vs nonstationary) | $\ge 0.85$ | Locked |
| Track E | Conformal Coverage | Empirical coverage at $1 - \alpha = 0.90$ | $\ge 90.0\%$ | Locked |

## 4. Failure Classification & Evaluation Report Schema

- **Failure Classes:** `SCHEMA_VIOLATION`, `PRIVILEGED_LEAKAGE`, `QUARANTINE_BREACH`, `ANTI_CAUSAL_LEAKAGE`, `SYMMETRY_VIOLATION`, `UNIDENTIFIABLE_INPUT`, `CALIBRATION_UNDERCOVERAGE`, `NUMERICAL_NONFINITE`.
- **Evaluation Report Schema (JSON):** Must record `benchmark_id`, `manifest_sha256`, `model_checkpoint_sha256`, `governance_state` (`TRAINING_PERMITTED`, `EXECUTION_AUTHORIZED`), `per_track_metrics`, `baseline_comparisons` (`B1`–`B4`), `bootstrap_95ci`, `failure_counts`, and `external_gates_status` (`E1`–`E4`).
