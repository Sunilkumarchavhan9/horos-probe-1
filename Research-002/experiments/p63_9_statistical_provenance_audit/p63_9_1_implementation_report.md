# P63.9.1 — Bootstrap Adversarial Test Strengthening Report

**Base Commit:** `c36cf74b20c777a497911e48e2dc0186d7d90536` (`origin/main`, includes PR #74)  
**Branch:** `research/probe1-p6391-bootstrap-adversarial-tests`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF` | `HCTT-N = NOT_FROZEN` | `GR00T-G1 = BLOCKED`

---

## 1. Original Test Weakness & Root Cause

In P63.9 (`Research-002/tests/test_p63_9_statistical_provenance_adversarial.py`), `test_8_to_12_unequal_lengths_rare_absent_strata_repro_quantiles` constructed two unequal-length episodes:
- `ep_short` (4 steps): `[0, 1, 2, 3]` -> `[0, 1, 2, 3]` (100% accurate on modes 0–3, mode 4 absent -> `macro_f1_all_5 = 0.8`)
- `ep_long` (40 steps): `[0, 1, 2, 3] * 10` -> `[0, 1, 2, 3] * 10` (100% accurate on modes 0–3, mode 4 absent -> `macro_f1_all_5 = 0.8`)

Because both episodes had identical diagonal accuracy (`1.0` on modes 0–3, `0.0` on mode 4), every bootstrap resample (`[ep_short, ep_short]`, `[ep_short, ep_long]`, `[ep_long, ep_long]`) produced the exact constant score `0.8`. A broken bootstrap returning a constant `0.8` or skipping episode resampling could therefore pass.

---

## 2. Strengthened Adversarial Fixture & Independent Point-Estimate Calculation

`_make_unequal_heterogeneous_records()` constructs three unequal-length episodes in `stratum_a` (total `40` timesteps, mode 4 absent):
1. `ep_short` (`4` steps): perfect on modes `0..3` (`TP = [1, 1, 1, 1, 0]`, `FP = 0`, `FN = 0`, episode `macro_f1_all_5 = 0.8000`).
2. `ep_mid` (`12` steps): symmetric swaps `0<->1` and `2<->3` (`TP = [2, 2, 2, 2, 0]`, `FP = [1, 1, 1, 1, 0]`, `FN = [1, 1, 1, 1, 0]`, episode `macro_f1_all_5 = 8/15 ≈ 0.533333`).
3. `ep_long` (`24` steps): asymmetric errors (`3` mode-1 predicted as `0`; `2` mode-3 predicted as `2`; `TP = [6, 3, 6, 4, 0]`, `FP = [3, 0, 2, 0, 0]`, `FN = [0, 3, 0, 2, 0]`).

**Independent Pooled Point-Estimate Calculation (Aggregate $5 \times 5$ CM over `40` steps):**
- Mode 0: `TP = 9, FP = 4, FN = 1` $\implies \text{F1}_0 = 18 / 23$
- Mode 1: `TP = 6, FP = 1, FN = 4` $\implies \text{F1}_1 = 12 / 17$
- Mode 2: `TP = 9, FP = 3, FN = 1` $\implies \text{F1}_2 = 18 / 22 = 9 / 11$
- Mode 3: `TP = 7, FP = 1, FN = 3` $\implies \text{F1}_3 = 14 / 18 = 7 / 9$
- Mode 4: `TP = 0, FP = 0, FN = 0` $\implies \text{F1}_4 = 0.0$
$$\text{point\_estimate} = \frac{1}{5}\left(\frac{18}{23} + \frac{12}{17} + \frac{9}{11} + \frac{7}{9}\right) \approx 0.616895$$

---

## 3. Nonconstant Replicate & Negative Detection Evidence

- `_assert_bootstrap_invariants(...)` verifies exact point-estimate parity (`0.616895`), bit-identical reproducibility for `seed=17`, **nonconstant replicate distribution** (`len(unique_scores) >= 4`, `std > 0.01`, `ci95_lower < ci95_upper`), and exact linear `5th`-percentile `lcb95`.
- `test_adversarial_detection_of_broken_bootstrap_implementations` verifies that:
  1. `_broken_constant` (constant `point_estimate` replicates) **fails** `_assert_bootstrap_invariants`.
  2. `_broken_unweighted_episode_mean` (averaging per-episode F1s instead of aggregate CM) **fails** `_assert_bootstrap_invariants`.
  3. Timestep-level resampling scrambles cluster boundaries (`> 50` distinct scores vs `<= 10` discrete multiset cluster scores under whole-episode resampling).

---

## 4. Test Commands, Changed Files & Limitations

- **Compile Check:** `python -c "import py_compile; py_compile.compile(r'C:\projects\horos-probe-1\Research-002\tests\test_p63_9_statistical_provenance_adversarial.py', doraise=True); print('COMPILE_OK')"` -> `COMPILE_OK`
- **Pytest (WSL2, synthetic-only):** `PYTHONPATH=/mnt/c/projects/horos-probe-1/Research-002/src python3 -m pytest Research-002/tests/test_p63_9_statistical_provenance_adversarial.py Research-002/tests/test_p63_8_benchmark_report_integration.py Research-002/tests/test_p63_7_evaluator_integration.py Research-002/tests/test_p63_6_statistical_stress.py Research-002/tests/test_p63_5_episode_bootstrap.py Research-002/tests/test_p63_1_hcttn_evaluator.py Research-002/tests/test_p63_1_1_evaluator_review_fixes.py -v` -> **`62 passed in 7.46s`**.
- **Changed Files:** `Research-002/tests/test_p63_9_statistical_provenance_adversarial.py`, `Research-002/experiments/p63_9_statistical_provenance_audit/p63_9_1_implementation_report.md` (zero production evaluator/code/threshold/dataset/checkpoint changes).
- **Limitations:** Synthetic tests validate estimator and resampling logic only; they do **not** establish real-world episode independence or validate any real-data benchmark performance.
