# P63.7 — HCTT-256 Experimental Readiness Matrix

**Base Commit:** `d356ce9` (`origin/main`)  
**Track Scope:** **HCTT-256 only** (`HCTT-N` and `GR00T-G1` are excluded and tracked separately).  
**Important:** Infrastructure readiness does **not** imply demonstrated model performance.

| # | Prerequisite | Status | Evidence / Gap |
|---|---|---|---|
| 1 | Dataset schema qualification | **`VERIFIED`** | `1,000` Stage 3 (`15D/6D`, `23D/5D`) + `500` `prelift_long` (`23D/5D`) verified at `dt_s=0.01 s` (P63.4.1 / P63.4.2). |
| 2 | Temporal-window qualification | **`VERIFIED`** | Corrected P63.4.3 bounds (`max(0, T - F - 8)`, `H_max = T - 9`): Peg-in-Hole (`1,000` full H20), PreLift Long (`6,000` full H20), Stage 3 PreLift (`0` full H20; `H <= 10`). |
| 3 | Split provenance | **`VERIFIED`** | `stage34_episode_split_manifest.json` & `stage35_final_split_manifest.json` non-holdout partitions verified (`0` overlaps, `final_holdout/` untouched). |
| 4 | Train/val/calib separation | **`VERIFIED`** | `stage3_production` (`700/100/100/100`) & `prelift_long` (`348/76/76` non-holdout) disjoint by `sample_id` and `seed`. |
| 5 | Episode independence evidence | **`VERIFIED_WITH_ASSUMPTIONS`** | Non-holdout `0` shared seeds verified; future cohorts require `source_cluster_id` (`seed`) verification. |
| 6 | Model architecture specification | **`VERIFIED`** | `LOCKED_HCTT_CONFIG` (`contracts.py:34-68`, `hctt.py`, `d_model=256`, 6 layers, 8 heads). |
| 7 | Loss-function specification | **`VERIFIED_WITH_ASSUMPTIONS`** | `HCTTMultiObjectiveLoss` (`losses.py`) implemented; 4-term default vs 3-term ablation awaits `D-04` sign-off. |
| 8 | Baseline evaluator | **`VERIFIED`** | `evaluate_persistence_and_const_vel_baselines` and frozen `B1`–`B4` paths in `evaluator.py`. |
| 9 | Statistical evaluator | **`IMPLEMENTATION_REQUIRED`** | `evaluate_mode_bootstrap` exists on `HCTTReadOnlyEvaluator`, but `evaluate_hctt` / `evaluate_final_holdout` do not yet auto-wire it into the benchmark report. |
| 10 | Safety & operational-mode metrics | **`VERIFIED_WITH_ASSUMPTIONS`** | `macro_f1_all_5` & `per_class` implemented; `0.800`/`0.850` `LCB95` dual gate awaits `D-02` sign-off. |
| 11 | System-identification metrics | **`VERIFIED_WITH_ASSUMPTIONS`** | Friction & mass `R^2` implemented in `evaluator.py`; `|a| > 0.05 m/s^2` dynamic conditioning awaits `D-03` sign-off & wiring. |
| 12 | Uncertainty & calibration metrics | **`VERIFIED`** | ECE, Brier score, AUROC, AURC, and conformal coverage implemented in `evaluator.py`. |
| 13 | Reproducibility configuration | **`VERIFIED`** | Deterministic seeds in `runner.py`, `splits.py`, and `statistical_bootstrap.py`. |
| 14 | Experiment manifest | **`EVIDENCE_REQUIRED`** | Pre-training Stage 4 experiment manifest is not yet generated (training unauthorized). |
| 15 | Checkpoint provenance requirements | **`VERIFIED`** | `checkpoint_sha256` & `verify_signed_evaluation_manifest` enforced in `evaluator.py`. |
| 16 | Evaluation report specification | **`IMPLEMENTATION_REQUIRED`** | `verify_redacted_benchmark_output` / `evaluate_hctt` report schema needs update to include `evaluate_mode_bootstrap` output once wired. |
| 17 | Human authorization & blind holdout | **`BLOCKED_BY_HUMAN_AUTHORIZATION`** | `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`, `FINAL_HOLDOUT_EVALUATION = BLOCKED`, `D-01`–`D-07 = PENDING_HUMAN_SIGN_OFF`. |
