# HOROS PROBE-1 — HCTT-N Model Interface Specification
## Non-Privileged Model Inputs and 12 Physical Prediction Heads

### 1. Model Input Signatures

The model strictly accepts non-privileged sensory inputs:

| Input Tensor | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `hist_states` | $(B, T_{\text{hist}}, 23)$ | `float32` | 10-step history kinematics (EEF pose, velocities, joint angles) |
| `hist_actions` | $(B, T_{\text{hist}}, 12)$ | `float32` | 10-step history of executed control commands |
| `hist_contact_tokens` | $(B, T_{\text{hist}}, N_{\max}, 18)$ | `float32` | 10-step history of 18D contact tokens ($N_{\max} = 5$) |
| `contact_mask` | $(B, N_{\max})$ | `bool` | Active contact mask ($N \in \{3, 4, 5\}$) |
| `future_actions` | $(B, H_{\text{fut}}, 12)$ | `float32` | Proposed future action trajectory ($H_{\text{fut}} \le 20$) |
| `probing_path1_features` | $(B, N_{\max}, 5)$ | `float32` | Optional Path 1 probing features ($\mu, \sigma_\mu, k_c, \text{slip}, S_m$) |
| `probing_path2_features` | $(B, 5)$ | `float32` | Optional Path 2 probing features ($\hat{m}, \sigma_m, \mathbf{I}_{\text{diag}}$) |

### 2. 12 Physical World Model Output Heads

| # | Head Name | Shape | Invariance / Equivariance | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `delta_state` | $(B, H_{\text{fut}}, 23)$ | Invariant | Predicted delta kinematics residual |
| 2 | `net_wrench` | $(B, H_{\text{fut}}, 6)$ | Invariant | Predicted net 6-axis external wrench |
| 3 | `contact_forces` | $(B, H_{\text{fut}}, N_{\max}, 3)$ | Equivariant | Predicted normal and shear forces per finger |
| 4 | `contact_mode_probs` | $(B, H_{\text{fut}}, N_{\max}, 5)$ | Equivariant | Softmax probability across 5 contact modes |
| 5 | `time_to_slip` | $(B, N_{\max})$ | Equivariant | Estimated continuous time-to-slip in seconds |
| 6 | `contact_loss_prob` | $(B, N_{\max})$ | Equivariant | Probability of contact breaking $P(\text{loss}) \in [0, 1]$ |
| 7 | `dynamic_mass` | $(B, 2)$ | Invariant | Inferred mass $\hat{m}$ and epistemic uncertainty $\sigma_m$ |
| 8 | `friction_estimates` | $(B, N_{\max}, 2)$ | Equivariant | Inferred friction $\hat{\mu}_i$ and uncertainty $\sigma_{\mu i}$ |
| 9 | `compliance_estimates`| $(B, N_{\max})$ | Equivariant | Inferred local contact stiffness $k_{ci}$ |
| 10 | `stability_margin` | $(B, 1)$ | Invariant | Overall grasp stability margin $S_{\text{margin}} \in [0, 1]$ |
| 11 | `recovery_feasibility`| $(B, 4)$ | Invariant | Feasibility scores for reflex recovery strategies |
| 12 | `trust_score` | $(B, 1)$ | Invariant | Epistemic prediction confidence score $\Omega \in [0, 1]$ |
