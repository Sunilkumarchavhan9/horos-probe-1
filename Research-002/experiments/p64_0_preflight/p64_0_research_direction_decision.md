# P64.0 — Research Direction Conflict Resolution

**Base Commit:** `88023e60f36e84a31650c33b8fac44e1a5bcd64c` (`origin/main`)  
**Sources:** `Research-002/00-research-charter.md`, `Research-002/experiments/research_novelty_gate/horos_research_direction_recommendation.md`, `horos_pre_failure_prediction_experiment_design.md`, `Research-002/experiments/p63_4_research_decisions/p63_4_signed_decision_register.md`

---

## 1. The Conflict

- **Position A (P63.4 `D-01` Recommendation):** Prioritize `HCTT-256` as the first experimental baseline because `1,500` schema-compatible episodes (`stage3_production` + `prelift_long`), frozen `B1`–`B4` checkpoints, and `HCTTReadOnlyEvaluator` already exist (`IMPLEMENTED`).
- **Position B (2026-11-19 Research Novelty Gate):** Reject training HCTT on existing/registered data first (`Direction 3`). Recommend **Direction 1**: qualify a safe, action-conditioned physical probe (`P1`) against passive observation (`P0`), reactive slip detection (`R`), frozen `B1`–`B4`, and a linear temporal baseline (`L`) **before** any transformer (`HCTT`) is trained (`PROPOSED`).

---

## 2. Scientific Comparison

| Dimension | Position A: HCTT-256 First (`D-01`) | Position B: Safe Active Probe Qualification First (Novelty Gate) |
|---|---|---|
| **Research Novelty** | **Low** — direct overlap with ContactWorld (`arXiv:2606.13877`), OmniVTA (`2603.19201`), DexTouch-WM (`2609.20649`), DexTacWAM (`2609.24976`) | **Targeted / Narrow** — tests whether a safe sub-slip probe identifies a *silent* friction/mass shift and predicts challenge failure strictly before `t_slip` |
| **Dataset Availability** | `1,500` existing episodes (`1,000` Stage 3 + `500` `prelift_long`) `VERIFIED` | **Insufficient** — existing traces lack the factorial `(mu, mass)` × `(probe -> challenge)` two-phase split (`BLOCKED` until designed/generated) |
| **Scientific Feasibility** | High for offline MSE/F1 regression; **cannot** isolate active probing vs. passive observation | High in simulator (sim already controls $\mu$, mass, and slip `>= 1e-4` m/s), **requires** probe controller & two-phase episode design |
| **Existing Implementations** | `hctt.py`, `losses.py`, `runner.py`, `evaluator.py`, `statistical_bootstrap.py` (`IMPLEMENTED`) | Protocol written (`horos_pre_failure_prediction_experiment_design.md`); probe controller & linear baseline `L` not yet coded (`PROPOSED`) |
| **Required Simulator Capabilities** | Existing Stage 3.3/3.5 data sufficient for offline HCTT-256 regression (`VERIFIED`) | Independent `mu` & mass factorial levels (4+ each), step/ramp profiles, `t_probe..t_dec` safety cap (`<=20N`, `<=15N`), held-out challenge (`UNRESOLVED`) |
| **Baseline Availability** | Frozen `B1`–`B4`, persistence, constant-velocity (`VERIFIED`) | Frozen `B1`–`B4`, reactive `R`; linear temporal baseline `L` & passive `P0` / probe `P1` must be built (`PROPOSED`) |
| **Evaluation Requirements** | `HCTTReadOnlyEvaluator` + `LCB95` (`IMPLEMENTED`) + `N=240` blind holdout (`BLOCKED`) | Pre-slip `t_dec < t_slip` append-only log, `PROBE_CONTAMINATED <= 10%`, AUROC/AUPRC, separate $\mu$ & mass $R^2 \ge 0.60$, ECE $\le 0.10$ |
| **Risks** | Training a 6-layer transformer on non-probing data yields a weak novelty paper ("lower sim MSE") without falsifying simpler baselines | Probe may fail to separate $\mu$ and mass without causing slip (`>10%` contamination), or `P0` may already exceed `0.60` AUROC |
| **Compute Requirements** | Moderate (6-layer transformer training + ensembles/seeds) | Very low (analytical / RLS / ridge / logistic / MLP baselines first) |
| **Expected Contribution** | Infrastructure benchmark of HCTT-256 vs `B1`–`B4` | Clean falsifiable answer on whether safe active probing provides pre-slip failure forecasting |

---

## 3. Recommended Research Sequence (`REQUIRES_HUMAN_APPROVAL`)

1. **Reconciled Sequence (Recommended):** Execute **Direction 1 (Safe Active Probe Qualification)** *using* the **HCTT-256** `23D/5D` (`compliant_prelift`) / `15D/6D` (`peg_in_hole`) interface and `HCTTReadOnlyEvaluator` statistical infrastructure, **starting with simpler baselines (`Static Heuristic -> RLS/Kalman -> Linear L -> MLP -> TCN/GRU -> Calibrated Uncertainty`) before any HCTT-256 transformer training**.
2. **Why:** This preserves every verified piece of P63 engineering (`dataset.py`, `target_loader.py`, `statistical_bootstrap.py`, `evaluator.py`) while respecting the Novelty Gate's scientific discipline: **never train a 6-layer transformer until simpler baselines (`P0`, `L`, `B1`–`B4`) establish a falsifiable gap**.
3. **Human Decision Required:** Whether to register the active-probe qualification protocol (`horos_pre_failure_prediction_experiment_design.md`) alongside or prior to authorizing `D-01` (`HCTT-256` baseline training). Neither option is approved here (`D-01..D-07 = PENDING_HUMAN_SIGN_OFF`).
