# HOROS PROBE-1 — P63.4.1 HCTT-256 Dataset Qualification Audit

**Branch:** `research/probe1-p6341-review-and-hctt256-qualification`  
**Base (`origin/main`):** `9911c02`  
**Machine-Readable Report:** `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_dataset_qualification.json`  
**Governance Note:** `hctt_256_compatible = true` establishes **schema compatibility only**, NOT permission to train (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `final_holdout_accessed = false`).

## 1. `stage3_production/` Qualification Results
- **Episode counts & tasks:** `1,000` episodes (`500` `peg_in_hole`, `500` `compliant_prelift`).
- **Dimensions & sampling:** `peg_in_hole` = `15D` state, `6D` action, `dt_s = 0.01 s` (`100.0 Hz`); `compliant_prelift` = `23D` state, `5D` action, `dt_s = 0.01 s` (`100.0 Hz`).
- **Window counts (`H_hist=10`, `H_fut=20`, `min_future_steps=1`):**
  - `masked_sliding` (left-padded): `15,000` `peg_in_hole` (`30` steps/ep) + `10,000` `compliant_prelift` (`20` steps/ep).
  - `strict_unpadded` (`H_hist=10`): `10,500` `peg_in_hole` + `5,500` `compliant_prelift`.
- **Split membership & disjointness (`stage34_episode_split_manifest.json`):** `train=700`, `val=100`, `calib=100`, `test=100`; `verify_split_manifest_disjointness` passed (`sha256: 6b34cd67029bb1fae6692b82a74571801797f7b84a89130955f6e8f3c7633c2d`).
- **Privileged target separation & `AuditTargetLoader`:** `1,000 / 1,000` (`missing = 0`) joined cleanly by opaque `sample_id`.

## 2. `prelift_long/` Qualification Results
- **Episode counts & task:** `500` `compliant_prelift` episodes (`T = 40` steps/ep).
- **Dimensions & sampling:** `23D` state, `5D` action, `dt_s = 0.01 s` (`100.0 Hz`).
- **Window counts:** `20,000` (`masked_sliding`) / `15,500` (`strict_unpadded`).
- **`AuditTargetLoader` join:** `500 / 500` (`missing = 0`) joined cleanly; `stage35_final_split_manifest.json` (`sha256: 3a12c74d894e062bfc530f10d93eab38fc08616fed6803733f3182114c2e4d64`).

## 3. Gaps & Assumptions Blocking Reproducible Evaluation
1. **Horizon-20 Window Length in Stage 3.3 Prelift:** Stage 3.3 `compliant_prelift` episodes are `T = 20` steps (`10,000 / 500 = 20`), which cannot support unpadded `H = 20` future rollouts (`prelift_long/` at `T = 40` is required for `H = 20` Prelift).
2. **Quarantined Holdout:** `stage35_production/final_holdout/` was not accessed; a new private blind holdout (`N = 240`) is required before Stage 4.3 evaluation (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`).
3. **Evaluator `LCB95`:** `HCTTReadOnlyEvaluator` computes point estimates only and lacks episode-level stratified cluster bootstrap `LCB95`.
