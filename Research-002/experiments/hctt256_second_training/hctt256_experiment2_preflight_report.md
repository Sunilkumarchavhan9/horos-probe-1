# HCTT-256 Experiment 2 Preflight & Correctness Audit Report

**Status:** `HCTT256_EXPERIMENT2_OBJECTIVE_CORRECTNESS_AUDIT_COMPLETE_PENDING_HUMAN_AUTHORIZATION`  
**Branch:** `research/probe1-hctt256-exp2-correctness-audit`  
**Base Commit:** `ddf30b8877a39bd754146cef3b322d22dca6d27f`

## 1. Implementation Changes (`v2.0 -> v2.1`)
- [hctt.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/hctt.py): Exposed `raw_state_logvar` and `raw_wrench_logvar` while leaving all v1 output tensors and `state_dict` keys identical.
- [losses_v2.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/losses_v2.py): Implemented bounded NLL + differentiable OOB recovery penalty ($\lambda_{\text{oob}}=0.25$), exact standardized variance prior ($v^*=-2.5$ at zero residual, $v^*=0.0$ at unit residual), unit-consistent $v_{\text{norm}} = v_{\text{phys}} - 2\log(\sigma_{\text{train}})$, separated `state_uncertainty` / `wrench_uncertainty` / `prediction_reliability`, strengthened train-only provenance (`train_split_sha256`, `sample_ids_sha256`, `stats_sha256`), water-filling class-weight cap (`max(weights) <= cap`), and 9-component breakdown.
- [trainer.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/trainer.py): Added `build_task_balanced_batches` (`hctt256_task_balanced_sampler_v1.0`, `oversample_smaller` 1:1 ratio), `compute_train_only_normalization_bundle`, and `objective_version="v2"` trainer/checkpoint integration while preserving v1 `config_sha256` (`7dcf97249f3ffeaa9855588e9148e14162a6a5d0a7fdaa53debf3770f1f5e11f`) and `v1` behavior bit-for-bit.

## 2. Fingerprints & Governance
- `candidate_config_sha256`: `8a15bdee37b872f636d087f329c766ab51fe882c9f666a623b7032663cd83ecc`
- `objective_v2_sha256`: `ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95`
- `normalization_schema_version`: `hctt256_train_only_norm_v1.1`
- `task_sampler_version`: `hctt256_task_balanced_sampler_v1.0`
- Governance: `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `approval_status = "UNAPPROVED_CANDIDATE"`.

## 3. Exact Test Results
- **Command:** `$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'; python -m pytest -p no:cacheprovider ...`
- **Result:** **`55 passed in 25.97s`** (0 failed, 0 skipped; synthetic tensors & mocked dataset objects only; zero production data loaded).

## 4. Remaining Blockers Before Training
- Separate human sign-off and scoped authorization artifact for `hctt256_stage3_exp2_objective_v2_1`.
