# HOROS PROBE-1 — HCTT-256 Experiment 3A Unit-Invariance Review

**Final Disposition:** `UNIT_INVARIANT_DESIGN_READY`  
**Review Target:** `hctt256_exp3a_state_dynamics_scaling_design.md` & `hctt256_exp3a_config_proposal.json`  
**Updated Proposal:** `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_config_proposal_v2.json`  
**Governance:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` (Design-Only Review)

---

## 1. Diagnosis of the Critical Unit-Sensitivity Defect in Proposal v1

Proposal v1 (`min_state_channel_std = 0.1`, `max_state_channel_std = 5.0`) applies **dimensionful global absolute bounds** across heterogeneous physical units (`mm`, `m/s`, `mm/s`, `deg`, `N`, `N·m`). Using `train`-only statistics (`700` Stage 3 training episodes):
- `compliant_prelift` slip velocities (`ch16..19`, `m/s`, `raw_std = 0.003341`) are clamped up by **`29.9x`** to `0.1`, whereas in `mm/s` (`3.341`) they would not be clamped.
- `peg_in_hole` torques (`ch12..14`, `N·m`, `raw_std = 0.0234..0.0528`) are clamped up to `0.1`, whereas in `N·mm` (`23.4..52.8`) they would not be clamped.
- `peg_in_hole` velocities (`ch03..05`, `mm/s`, `raw_std = 9.16..21.44`) are clamped down to `5.0`, whereas in `m/s` (`0.0092..0.0214`) they would hit the `0.1` lower bound instead.

Therefore, Proposal v1 **is sensitive to arbitrary unit choices** and must be replaced by a dimensionless, unit-invariant formulation.

---

## 2. Verified Physical Units & Groupings (From Environment & Dataset Code)

Verified directly against `counterfactual_rollout.py:78–108`, `compliant_prelift_env.py`, and `peg_in_hole_env.py`:

### `compliant_prelift` (23D, `n_steps = 7,000` train)
1. **`length_mm`** (`[0:12]` `finger_pos`, `[20:23]` `obj_pos`, 15 ch, unit `mm`): Active median `std = 0.251840 mm`.
   - Active channels: `ch00,03,07,10` (`0.348707`), `ch02,05,08,11` (`0.251840`), `ch22` (`0.056783`).
   - Static zero channels (`min = max = 0.0`, `std = 0.0`): `ch01, ch04, ch06, ch09, ch20, ch21`.
2. **`force_N`** (`[12:16]` `finger_fn`, 4 ch, unit `N`): Active median `std = 1.354369 N` (`1.3540..1.3545`).
3. **`velocity_mps`** (`[16:20]` `delta_dot_t`, 4 ch, unit `m/s`): Active median `std = 0.003341 m/s` (genuine small-amplitude slip dynamics, `[0.0, 0.008] m/s`).

### `peg_in_hole` (15D, `n_steps = 10,500` train)
1. **`length_mm`** (`[0:3]` `peg_pos`, 3 ch, unit `mm`): Active median `std = 0.695341 mm` (`ch00=0.6953`, `ch01=0.6601`, `ch02=7.9567`).
2. **`velocity_mmps`** (`[3:6]` `peg_vel`, 3 ch, unit `mm/s`): Active median `std = 9.280185 mm/s` (`ch03=9.2802`, `ch04=9.1623`, `ch05=21.4402`).
3. **`angle_deg`** (`[6:9]` `peg_rot`, 3 ch, unit `deg`): Active median `std = 0.865092 deg` (`ch06=0.8651`; `ch07, ch08` are static `0.0`).
4. **`force_N`** (`[9:12]` `wrench[0:3]`, 3 ch, unit `N`): Active median `std = 0.852231 N` (`1.1059, 0.8522, 0.4450`).
5. **`torque_Nm`** (`[12:15]` `wrench[3:6]`, 3 ch, unit `N·m`): Active median `std = 0.036527 N·m` (`0.0234, 0.0365, 0.0528`).

---

## 3. Near-Zero-Variance Channels & State/Wrench Duplication

- **Near-Zero-Variance Investigation:**
  - `ch01,04,06,09,20,21` (`compliant_prelift`) and `ch07,08` (`peg_in_hole`) have `min = max = 0.0` (`std = 0.0`) across all training steps: they are **true simulator-invariant static zeros**, not sensor quantization.
  - `ch16..19` (`delta_dot_t`, `std = 0.003341 m/s`) and `ch12..14` (`torque`, `std = 0.023..0.053 N·m`) are **genuine small-amplitude dynamics**, only appearing "small" because of `m/s` and `N·m` units.
- **State/Wrench Duplication (`peg_in_hole`):**
  - `peg_in_hole` state channels `[9:15]` (`[Fx, Fy, Fz, Tx, Ty, Tz]`) are **exact physical duplicates** of the 6-axis `wrenches` target evaluated by `wrench_dynamics`. Under `0.5 * L_state + 0.5 * L_wrench`, `peg_in_hole` wrench channels receive supervision from both heads. (Preserved in Exp 3A to isolate the state-scaling variable; flagged for future cleanup.)

---

## 4. Unit-Invariant Formulation & Mathematical Proof

For each compatible physical group $G$, define the training-only group reference scale using the **active median standard deviation** (median over channels in $G$ with $\sigma_j > 10^{-9}$, avoiding collapse when static zero channels exceed 50% of a group, as in `angle_deg`):
$$\sigma_{\text{ref}}(G) = \operatorname{median}\big\{\sigma_j : j \in G,\; \sigma_j > \epsilon\big\}$$
Define the dimensionless relative scale and bounded effective scale (`lower_ratio = 0.25`, `upper_ratio = 4.0`):
$$r_i = \frac{\sigma_i}{\sigma_{\text{ref}}(G)}, \qquad s_i = \sigma_{\text{ref}}(G) \cdot \operatorname{clip}(r_i,\; 0.25,\; 4.0)$$

### Proof of Exact Unit Invariance
Suppose group $G$ undergoes a positive unit conversion $\alpha > 0$ (e.g., `mm` $\to$ `m`, $\alpha = 10^{-3}$):
1. $\hat{y}_i' = \alpha \hat{y}_i$, $y_i' = \alpha y_i$, and $\sigma_i' = \alpha \sigma_i$.
2. $\sigma_{\text{ref}}'(G) = \operatorname{median}\{\alpha \sigma_j\} = \alpha \sigma_{\text{ref}}(G)$.
3. $r_i' = \sigma_i' / \sigma_{\text{ref}}'(G) = r_i$ (dimensionless, invariant to $\alpha$).
4. $s_i' = \sigma_{\text{ref}}'(G) \cdot \operatorname{clip}(r_i', 0.25, 4.0) = \alpha s_i$.
5. Normalized residual:
   $$\frac{\hat{y}_i' - y_i'}{s_i'} = \frac{\alpha(\hat{y}_i - y_i)}{\alpha s_i} = \frac{\hat{y}_i - y_i}{s_i}$$
Thus, the normalized MSE, normalized NLL (up to a constant $-2\log\alpha$ shift in raw log-variance), and gradients with respect to network parameters are **mathematically invariant** to any positive unit rescaling of any physical group.

---

## 5. Group Contributions & Proposal v1 vs. v2 Comparison

- **How Physical Groups Contribute to `L_state`:** Under Proposal v2, every active channel has $s_i \approx \sigma_i$ (within $[0.25, 4.0] \times \sigma_{\text{ref}}(G)$), so each active channel contributes $\mathcal{O}(1)$ normalized squared error regardless of unit, and `L_state` is a dimension-weighted average proportional to each group's channel count (`compliant_prelift`: 15 length, 4 force, 4 velocity; `peg_in_hole`: 3 length, 3 velocity, 3 angle, 3 force, 3 torque). Static zero channels have their weight capped at $16\times$ their group's reference weight instead of $10^6\times$ (Exp 2).
- **Analytical Comparison (Train-Only Stats):**
  - `compliant_prelift` `velocity_mps`: `eff_v1 = 0.1000` (distorted `29.9x`) $\to$ `eff_v2 = 0.003341` (exact unit-invariant scale).
  - `peg_in_hole` `velocity_mmps`: `eff_v1 = 5.0000` (clamped) $\to$ `eff_v2 = [9.280, 9.162, 21.440]` (all within `[0.25, 4.0]` of group ref `9.280`, preserving `1:1` physical velocity balance).
  - `peg_in_hole` `length_mm` `ch02` (`z=7.957 mm`, `rel=11.44`): `eff_v1 = 5.0000` $\to$ `eff_v2 = 2.7814` (bounded at `4.0 * 0.6953`, preventing `131x` suppression).
  - `peg_in_hole` `torque_Nm`: `eff_v1 = 0.1000` (clamped) $\to$ `eff_v2 = [0.0234, 0.0365, 0.0528]` (exact).

---

## 6. Experimental Controls & Governance

- **Preserved:** Parent `v1/best.pt` (`66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`), Stage 3 `700/100` split, seed `3402026`, HCTT-256 architecture, `oversample_smaller` sampler, and all non-state-dynamics objective components.
- **Changed:** Only `normalization.state_channel_scaling_policy` in `hctt256_exp3a_config_proposal_v2.json`.
- **Governance:** Design-only review; zero training, backward passes, checkpoint mutations, or protected-split access occurred.
