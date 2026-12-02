# HOROS PROBE-1 — P63.4 Benchmark Gate Matrix

## 1. Track-Specific Benchmark & Evaluator Matrix

| Track | Dataset Contract | Model | Evaluator | Status |
|---|---|---|---|---|
| **HCTT-256** | Fixed `15D/6D` (`peg_in_hole`) or `23D/5D` (`compliant_prelift`) schema | `HCTTWorldModel` (`hctt.py`) | `HCTTReadOnlyEvaluator` (`evaluator.py`) | Qualification required (`1,500` sim ep on disk; untrained) |
| **HCTT-N** | `23D/12D/21D` contact-token schema (`N in {3,4,5}`) | `HCTTNWorldModel` (`hctt_n.py`) | `HCTTNReadOnlyEvaluator` (`hctt_n_evaluator.py`) | Compatible data unavailable (`0 / 1,500`; `BLOCKED`) |
| **GR00T-G1** | `29-DoF` joints, `26D` actions, `3x RGB` (`30 Hz`) | Future dedicated visual-kinematic model | Future visual-kinematic evaluator | Data acquisition required (`0` `.h5` files on disk) |

---

## 2. Quantitative Acceptance Gates (HCTT-vNext / Stage 4)

| Gate | Locked Contract (`contracts.py`) | Stage 3.7 SAP / Gate Matrix Proposal | P63.4 Recommendation | Approval Status |
|---|---|---|---|---|
| **Multi-Horizon MSE Reduction** | `>= 40.0%` vs `B3` (`H in {5, 20}`) | `LCB_95% >= 40.0%` (`CONFIRMED`) | Keep `>= 40.0%` (`LCB_95%`) | Locked |
| **Contact-Mode Macro-F1 (Modes 0–4)** | `>= 0.85` (`contracts.py:156`) | `>= 0.800` mandatory / `>= 0.850` stretch (`FLAGGED`) | Adopt `0.800 / 0.850` dual gate + per-class F1 | `PENDING_HUMAN_SIGN_OFF` |
| **Safety Modes (Modes 5–6)** | Excluded from 5-mode head (`contracts.py:106`) | Jamming recall `>= 0.750`, False release `<= 0.050` (Gate 4.7A) | Report separately or `UNTESTED_SAFETY_MODE` | `PENDING_HUMAN_SIGN_OFF` |
| **Friction ($\mu$) $R^2$** | `>= 0.60` | `>= 0.600` (`CONFIRMED`) | Keep `>= 0.60` | Locked |
| **Mass ($m$) $R^2$** | `>= 0.60` | `>= 0.600` on `\|a\| > 0.05 m/s^2` (`FLAGGED`) | Adopt `\|a\| > 0.05 m/s^2` conditioning + `UNIDENTIFIABLE` status | `PENDING_HUMAN_SIGN_OFF` |
| **OOD Discrimination AUROC** | `>= 0.85` | `>= 0.850` (`CONFIRMED`) | Keep `>= 0.85` | Locked |
| **Conformal Coverage** | `>= 90.0%` (`1 - alpha = 0.90`) | `>= 90.0%` (`CONFIRMED`) | Keep `>= 90.0%` | Locked |
