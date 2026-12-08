# HCTT-256 Experiment 2: Objective Redesign & Training Preparation

**Status:** `HCTT256_EXPERIMENT2_IMPLEMENTATION_READY_PENDING_HUMAN_AUTHORIZATION`  
**Parent Checkpoint:** `best.pt` (Epoch 39, `best_val_loss = 2.0123`, `sha256 = 66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`)

---

## 1. Preserved First-Run Findings (Source of Truth)

- **Dynamics (`val`):** `compliant_prelift` `H_1=0.00485, H_5=0.00095, H_20=0.00538` (`H_1 wrench=0.00785`); `peg_in_hole` `H_1=5.39013, H_5=6.65307, H_20=9.59977` (`H_1 wrench=0.08839`).
- **System ID:** Aggregate Friction $R^2=0.3331$, Mass $R^2=0.5749$ (inflated by constant `0.35 kg` mass in `peg_in_hole`); `compliant_prelift` Friction $R^2=0.4797$, Mass $R^2=0.4447$, Regime B mass $R^2=-4.2039$.
- **Contact Modes:** Aggregate Macro-F1 `0.8331`; `peg_in_hole` Macro-F1 `0.6649` (`FirstContact=0.5887`, `Sliding=0.4954`, `Impact=0.3056`).
- **Uncertainty & OOD:** Aggregate OOD AUROC `0.6667` (`prelift=0.5747`, `peg_in_hole=0.7559`), uncertainty-error Pearson $r=0.7725$, `ECE=0.1042`, conformal coverage `UNCALIBRATED_PRETRAINING`.
- **Objective Imbalance:** In `peg_in_hole`, `l_sim_dynamics` accounted for `99.16%` vs `0.58%` (`mode_focal`) and `0.26%` (`sys_id`). In `compliant_prelift`, `l_sim_dynamics = -3.9648` due to log-variance collapsing toward `-10`. `L_distill = 0.0` (`distillation_active = false`).

---

## 2. Candidate Objective (`losses_v2.py` / `hctt256_objective_v2.0`)

$$
\mathcal{L}_{\text{total}}^{(v2)} = 0.50\,\mathcal{L}_{\text{state}}^{(t)} + 0.50\,\mathcal{L}_{\text{wrench}}^{(t)} + 1.00\,\mathcal{L}_{\text{mode}} + 1.00\,\mathcal{L}_{\text{sys\_id}}^{(t)} + 0.25\,\mathcal{L}_{\text{unc}}
$$

1. **Separated & Standardized Channel Dynamics (Workstreams A & B):**
   - State and wrench errors are standardized per channel using **train-only** statistics ($\sigma_{t,c} \ge 10^{-3}$), preventing `peg_in_hole` raw state scale from drowning out `compliant_prelift`, wrench, mode, and sys-ID terms.
   - Heteroscedastic Gaussian NLL uses $\log\sigma^2 \in [-4.0, 4.0]$ plus a standardized Gaussian prior $0.05\,(\log\sigma^2 - 0)^2$ (prior $\sigma=1$ in standardized units), preventing the pathological `-10` variance collapse while preserving uncertainty meaning. Deterministic ablation is supported via `deterministic_mode=True`.
2. **Variance-Gated System Identification (Workstream C):**
   - `mu` and `mass` are normalized using train-only `mu_std` and `mass_std`, and `L_mass` / `L_mu` are **gated off** when target `std < 1e-4` (e.g. constant `0.35 kg` mass in `peg_in_hole`), eliminating task-identity shortcuts.
3. **Train-Only Capped Effective-Number Contact Weighting (Workstream D):**
   - Uses $w_c \propto (1-\beta)/(1-\beta^{n_c})$ ($\beta=0.999$, cap `10.0`) from **train-split** counts only, boosting `FirstContact`, `Sliding`, and `Impact` while handling zero-support classes (`Jamming`, `Release`) safely.
4. **Error-Aware Uncertainty & Trust Supervision (Workstream E):**
   - Aligns step-1 predictive uncertainty with detached normalized step-1 error and supervises `epistemic_trust_head` toward $\exp(-\text{err}_1)$ without privileged label leakage.

---

## 3. Experiment 2 Evaluation Protocol (Future Authorized Run)

Compare **Frozen HCTT-256 v1**, **Candidate HCTT-256 v2**, and **Frozen B1–B3** on identical approved `val` episode IDs and valid window counts across `H in {1, 3, 5, 10, 20}`, reporting raw physical-unit MSE/RMSE alongside normalized losses, 5-class Macro-F1 + present-class Macro-F1, per-class P/R/F1, within-task friction/mass $R^2$ (undefined when target variance is zero), MAE/RMSE/bias/Pearson/Spearman, OOD AUROC, uncertainty-error correlation, ECE, Brier score, and episode-level cluster bootstrap CIs. Conformal calibration remains strictly separate (`calib` split).

---

## 4. Risks & Limitations

- `peg_in_hole` mass is constant (`0.35 kg`) in Stage 3 data, so within-task mass identification can only be learned and evaluated on `compliant_prelift`.
- `L_distill` remains `0.0` (no teacher representations).
- Offline passive Stage 3 trajectories still have limited friction/mass excitation compared to future authorized `P1` active probing (P64).
