# P64.0.1 — Experiment Preregistration Protocol

**Status:** `PROPOSED_PENDING_HUMAN_APPROVAL` (Not registered; `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`)  
**Scope:** `CompliantPreLiftContactEnv` (`23D` state, `5D` action, `100 Hz`, `H_hist = 10` where supported). `peg_in_hole` (`15D/6D`) is kept separate.

---

## 1. Central Research Question & Two-Phase Episode Structure

> *"Can a robot discover silent changes in friction and mass through safe physical interaction, identify those physical properties separately, and predict whether a future manipulation action will cause failure before the first observable slip?"*

1. **Phase 1 — Probe (`t_probe` to `t_dec`):** Nominal contact begins; a silent $\mu$ or mass shift may occur; the assigned arm executes (`P0` passive hold or `P1` sub-threshold tangential shear + vertical load). At `t_dec`, an **append-only record** (`episode_id`, `scenario_id`, `physics_config_sha256`, observation/action history, `P(Y=1)`, `mu_hat`, `mass_hat`, uncertainty, `t_dec`, threshold comparison, model/config hashes) is written **before** Phase 2 begins.
2. **Phase 2 — Held-Out Challenge (`t > t_dec`):** A pre-registered challenge action is applied. Binary label $Y = 1$ if `t_slip` occurs during the challenge.

- **Observable Slip Definition (`VERIFIED` in `horos_pre_failure_prediction_experiment_design.md`):**
  $$t_{\text{slip}} = \min\{t : \max|\text{next\_states}[t, 16:20]| \ge 1.0 \times 10^{-4}\text{ m/s}\}$$
- **Strict Forecasting Invariant:** $t_{\text{dec}} < t_{\text{slip}}$. Any forecast using $t \ge t_{\text{slip}}$ is post-slip detection and is discarded from pre-slip claims.

---

## 2. Experimental Arms (Matched Information Sets)

| Arm | Pre-`t_dec` Actions | Legal Inputs at `t_dec` | Role |
|---|---|---|---|
| **P0** Passive Observation | Nominal clamp & hold (no tangential/lift excitation) | `states[0..t_dec]`, `actions[0..t_dec]`, `wrenches[0..t_dec]` | Tests whether silent parameter shifts are already observable (`AUROC <= 0.60` expected) |
| **P1** Safe Active Physical Probe | Pre-registered sub-threshold tangential shear + vertical load | Same `0..t_dec` causal history including probe response | Only arm that can support `H1`–`H8` |
| **R** Reactive Slip Detector | Any policy | First sample with `slip >= 1.0e-4 m/s` (`t_slip`) | Zero-lead-time detection reference |
| **B** Frozen `B1`–`B4` | Matched to `P0` or `P1` | Current state & action only (frozen weights, no updates) | Tests existing uncertainty/conformal signals |
| **L** Linear Temporal Baseline | Matched to `P0` or `P1` | Logistic/ridge on last $L \in \{1, 5, 10\}$ frames at `t_dec` | Minimum learned baseline `P1` must beat |

---

## 3. Formal Hypotheses (`H1`–`H8`) & Safety Constraints (`PROPOSED`)

- **H1:** `P1` achieves $\ge +0.10$ AUROC over `P0` on the silent-change challenge (`P0` AUROC $\le 0.60$).
- **H2:** `P1` exceeds linear temporal baseline `L` trained on identical `P1` traces.
- **H3:** Friction identification at `t_dec` achieves $R^2 \ge 0.60$.
- **H4:** Mass identification at `t_dec` achieves $R^2 \ge 0.60$ (not `T2 Fz/g` plateau; separated from $\mu$).
- **H5:** Pre-slip forecast $\text{ECE} \le 0.10$.
- **H6:** All scored predictions satisfy $t_{\text{dec}} < t_{\text{slip}}$.
- **H7:** Probe contamination (`PROBE_CONTAMINATED`, crossing `1.0e-4 m/s` during `t_probe..t_dec`) $\le 10\%$ (`0` slip on nominal safety-calib set; normal force $\le 20\text{ N}$/finger, shear $\le 15\text{ N}$).
- **H8:** False-alarm rate $\le 0.50$ (does not win by refusing nearly all challenges).

**Metrics & Statistical Evaluation:** Report AUROC, AUPRC, precision, recall, false-alarm rate, Brier score, ECE, risk-coverage, friction $R^2$, mass $R^2$, and lead time `t_slip - t_dec` (steps & ms), using **episode/cluster-level stratified bootstrap** (`statistical_bootstrap.py`, `n_bootstrap = 10_000`, `LCB95` = `5th` percentile) and reporting `n_unique_source_clusters`. Any violated hypothesis `H1`–`H8` on the test split rejects the claim.
