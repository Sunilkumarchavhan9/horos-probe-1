# HCTT-256 Experiment 2: Objective Correctness, Gradient Stability & Pre-Training Audit

**Status:** `HCTT256_EXPERIMENT2_OBJECTIVE_CORRECTNESS_AUDIT_COMPLETE_PENDING_HUMAN_AUTHORIZATION`  
**Objective Version:** `hctt256_objective_v2.1`  
**Normalization Schema:** `hctt256_train_only_norm_v1.1`  
**Task Sampler:** `hctt256_task_balanced_sampler_v1.0` (`oversample_smaller`, 1:1 task update ratio)

---

## 1. Discovered Issues & Fixes (`v2.0 -> v2.1`)

1. **Log-variance clamp gradient blocking (Workstream A):**
   - `hctt.py` clamped `pred_state_logvar`/`pred_wrench_logvar` to `[-10, 6]`, and `losses_v2.py` clamped again to `[-4, 4]`, zeroing gradients for any raw prediction outside `[-4, 4]` (critical when initializing from v1 `best.pt`, whose `logvar -> -10`).
   - **Fix:** `HCTTWorldModel.forward()` now exposes `raw_state_logvar` and `raw_wrench_logvar` while leaving all v1 output tensors (`pred_state_logvar`, `pred_wrench_logvar`, `pred_uncertainty_total`) bit-for-bit identical. `losses_v2.py` evaluates NLL on `clamp(v_norm, -4, 4)` and adds a differentiable out-of-bounds quadratic recovery penalty $\lambda_{\text{oob}}(\text{ReLU}(v_{\min} - v)^2 + \text{ReLU}(v - v_{\max})^2)$ ($\lambda_{\text{oob}} = 0.25$) directly on the raw normalized log-variance.

2. **Variance prior optimum derivation (Workstream B):**
   - For standardized residual $\tilde{e}^2$ and standardized log-variance $v$, the variance-dependent objective is:
     $$\mathcal{L}(v) = \frac{w_{\text{nll}}}{2}\left(\tilde{e}^2 e^{-v} + v\right) + w_{\text{prior}}(v - m_{\text{prior}})^2$$
   - Setting $\partial \mathcal{L} / \partial v = \frac{w_{\text{nll}}}{2}(1 - \tilde{e}^2 e^{-v}) + 2 w_{\text{prior}}(v - m_{\text{prior}}) = 0$:
     - **Zero residual ($\tilde{e}^2 = 0$), dynamics uncertainty term only:** $v^* = m_{\text{prior}} - \frac{w_{\text{nll}}}{4 w_{\text{prior}}}$. With $m_{\text{prior}} = 0.0, w_{\text{nll}} = 0.50, w_{\text{prior}} = 0.05$, the zero-residual optimum **for the dynamics NLL + prior term** is **$v^* = -2.5$** (not `0.0`!), corresponding to standardized std $e^{-1.25} \approx 0.287$, safely inside $[-4, 4]$. Note that the complete Experiment 2 objective also includes separate uncertainty-alignment terms (`state_uncertainty`, `wrench_uncertainty`), which can shift the combined optimum when active.
     - **Unit standardized residual ($\tilde{e}^2 = 1$):** Both terms vanish at **$v^* = 0.0$** ($\sigma_{\text{norm}} = 1.0$).
     - **Large residual ($\tilde{e}^2 \gg 1$):** $\tilde{e}^2 e^{-v}$ dominates and pushes $v$ upward toward $\log(\tilde{e}^2)$ until bounded by $v_{\max} = 4.0$.

3. **Unit consistency of standardized likelihoods (Workstream C):**
   - Standardizing residuals by $\sigma_{\text{train}}$ requires transforming physical-unit log-variance into the same standardized coordinate system:
     $$v_{\text{norm}} = v_{\text{phys}} - 2 \log(\sigma_{\text{train}})$$
   - Rescaling any physical channel by $c > 0$ transforms $\sigma_{\text{train}} \mapsto c\sigma_{\text{train}}$ and $v_{\text{phys}} \mapsto v_{\text{phys}} + 2\log(c)$, leaving both $\tilde{e}$ and $v_{\text{norm}}$ invariant.

4. **Separated uncertainty & limited `prediction_reliability` semantics (Workstream D):**
   - Removed reliance on mixed-unit `pred_uncertainty_total`. `losses_v2.py` evaluates `state_uncertainty` and `wrench_uncertainty` separately in normalized coordinates, and renames the trust term to `prediction_reliability` (`exp(-err)` target), explicitly noting that it measures predicted residual reliability—not calibrated epistemic uncertainty or OOD detection.

5. **Task-balanced optimizer schedule (Workstream E):**
   - `build_task_balanced_batches(..., strategy="oversample_smaller")` balances `compliant_prelift` (`219` batches) and `peg_in_hole` (`329` batches) to `329` batches per task (`658` optimizer steps/epoch, exact `1.0` task update ratio) using deterministic shuffling from `seed + epoch`, adding `110` oversampled batches for `compliant_prelift` without dropping any `peg_in_hole` data or touching `val`.

6. **Train-only provenance binding (Workstream F) & strict class-weight cap (Workstream G):**
   - `TaskChannelStats` and `TrainOnlyNormalizationStats` bind `source_split == "train"`, `train_split_sha256`, `sample_ids_sha256`, dimensions, episode/timestep counts, and `stats_sha256`.
   - `compute_train_only_class_weights()` uses water-filling projection onto `[0, cap]` with mean `1.0` across present classes, guaranteeing `max(weights) <= cap` strictly.

---

## 2. Corrected Objective Equations (`hctt256_objective_v2.1`)

$$\mathcal{L}_{\text{total}}^{(v2.1)} = 0.50\,\mathcal{L}_{\text{state}} + 0.50\,\mathcal{L}_{\text{wrench}} + 1.00\,\mathcal{L}_{\text{mode}} + 0.50\,\mathcal{L}_{\mu} + 0.50\,\mathcal{L}_{\text{mass}} + 0.10\,\mathcal{L}_{\text{state\_unc}} + 0.10\,\mathcal{L}_{\text{wrench\_unc}} + 0.10\,\mathcal{L}_{\text{rel}}$$

with $\mathcal{L}_{\text{distill}} = 0.0$ (`active = False`, absent teacher representations).

---

## 3. Remaining Scientific Limitations & Blockers

- `peg_in_hole` mass is constant (`0.35 kg`), so mass supervision is gated off for `peg_in_hole` and remains testable only on `compliant_prelift`.
- Experiment 2 remains unapproved (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `approval_status = "UNAPPROVED_CANDIDATE"`).
- No production dataset was loaded or trained during this audit.
