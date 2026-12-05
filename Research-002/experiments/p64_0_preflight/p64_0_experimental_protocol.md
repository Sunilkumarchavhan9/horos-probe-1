# P64.0 — Active-Probing Experimental Qualification Protocol

**Status:** `PROPOSED` (Not registered; `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`)  
**Primary Source:** `Research-002/experiments/research_novelty_gate/horos_pre_failure_prediction_experiment_design.md`

---

## 1. Hypotheses

- **Research Hypothesis ($H_1$):** On a factorial `(mu, mass)` grid where parameter changes occur silently (`slip < 1.0e-4 m/s`), a safe action-conditioned probe (`P1`) enables pre-slip identification (`mu` $R^2 \ge 0.60$, `mass` $R^2 \ge 0.60$ independently) and calibrated failure forecasting (`ECE <= 0.10`) strictly before `t_slip`, outperforming passive observation (`P0`) by $\ge 0.10$ AUROC and outperforming the linear temporal baseline (`L`) and frozen `B1`–`B4`.
- **Null Hypothesis ($H_0$):** Either `P0` already predicts the change (`AUROC > 0.60`, invalidating the silent-change premise), or `P1` fails to exceed `P0` by `0.10` AUROC, fails to beat `L`, fails separate `mu`/`mass` $R^2 \ge 0.60$, violates calibration (`ECE > 0.10`), or relies on post-slip detection (`t_dec >= t_slip`).

---

## 2. Experimental Arms, Controlled Variables & Safety Limits

- **Arms:** `P0` (passive clamp/hold), `P1` (safe active probe: sub-threshold tangential shear + vertical load), `R` (reactive slip detector at `t_slip`), `B` (frozen `B1`–`B4` at `t_dec`), `L` (linear ridge/logistic on last $L \in \{1, 5, 10\}$ frames at `t_dec`). **No HCTT arm until simpler baselines pass.**
- **Observable Slip Definition (`VERIFIED` in repo):** `t_slip` = smallest post-action index `t` where `max |next_states[t, 16:20]| >= 1.0e-4` m/s. Any forecast logged at `t_dec >= t_slip` is detection, not forecasting, and is discarded from pre-slip claims.
- **Safety Predicate (Preserved):** Probe admissible only if nominal calibration produces `0` samples with slip `>= 1.0e-4` m/s, normal force `<= 20 N` per finger, and shear `<= 15 N`. Trials crossing `1.0e-4` m/s during probing are marked `PROBE_CONTAMINATED` (must be `<= 10%`).

---

## 3. Factorial Design, Splits & Leakage Prevention

- **Simulator Factorial Grid:** $\ge 4$ friction levels × $\ge 4$ mass levels (crossed); profiles include constant, step change, and ramp; silent change occurs and probe runs while slip is `0`, followed by a held-out challenge action (`t > t_dec`) generating binary label `Y`.
- **Schema & Separation:** Model-visible inputs (`states[0..t_dec]`, `actions[0..t_dec]`, `wrenches[0..t_dec]`) strictly exclude `t > t_dec`, `mu_true`, `object_mass`, `t_slip`, and privileged audit fields (`target_loader.py` / `contracts.py`).
- **Splits:** Seed-disjoint `train / val / test` splits where `test` includes held-out `(mu, mass)` levels unseen during training.

---

## 4. Statistical, Calibration & Rejection Criteria

- **Metrics:** AUROC, AUPRC, lead time `t_slip - t_dec` (steps & ms), false-alarm rate, task intervention outcome, separate `mu` & `mass` $R^2$ / Spearman $\rho$ (at `t_dec`, **never** `T2 Fz/g`), ECE, Brier score, risk-coverage, and episode-level stratified cluster bootstrap `LCB95` (`statistical_bootstrap.py`).
- **Pre-Registered Rejection Criteria (Any One Sufficient):**
  1. `P0` AUROC `> 0.60` on silent changes.
  2. `P1` fails to beat `P0` by `>= 0.10` AUROC or fails to beat `L`.
  3. `P1` friction $R^2 < 0.60$ or mass $R^2 < 0.60$, or estimates are interchangeable under label swap.
  4. Any claimed lead time uses `t_dec >= t_slip`.
  5. `ECE > 0.10` or risk-coverage fails to dominate constant baseline.
  6. False-alarm rate `> 0.50` (refusing all challenges).
  7. `PROBE_CONTAMINATED > 10%`.
