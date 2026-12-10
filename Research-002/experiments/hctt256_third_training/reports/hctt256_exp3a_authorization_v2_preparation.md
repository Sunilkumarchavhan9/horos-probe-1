# HOROS PROBE-1 — HCTT-256 Experiment 3A Authorization Version 02 Preparation

**Final Disposition:** `PENDING_HUMAN_APPROVAL`  
**Branch:** `research/probe1-exp3a-authorization-v02`  
**Base Commit:** `d6cadf2c741a7b4d2ac60c55de581d836fa096c9`  
**Authorization ID:** `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02`  
**Experiment ID:** `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`  
**Normalization Schema:** `hctt256_train_only_norm_v1.4_unit_invariant_state`

---

## 1. Phase 1 — Unique Authorization Version (`-02`)

1. **`Research-002/src/world_model_vnext/scoped_training_auth_v2.py`:**
   - Updated `SCOPED_EXP3A_AUTHORIZATION_ID` from `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01` to `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02`.
   - Experiment 2 authorization (`SCOPED_V2_AUTHORIZATION_ID`) and all fail-closed checks remain unchanged.
   - No wildcard IDs or generic authorization bypasses were introduced.
2. **`Research-002/tests/test_hctt256_exp3a_unit_scaling_and_auth.py`:**
   - Verified `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01` is rejected for the v1.4 configuration.
   - Verified `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02` is accepted only with the exact matching v1.4 schema and fingerprints.
   - Verified Experiment 2 authorization cannot authorize Experiment 3A, and Experiment 3A (`-02`) authorization cannot authorize Experiment 2.
   - **Targeted Synthetic Test Suite:** `56 passed, 13 warnings in 7.23s` (0 failures, 0 skipped).

---

## 2. Phase 2 — Pending Authorization Artifact (`-02`)

Generated and validated outside Git via `generate_pending_authorization_exp3a()` and `validate_pending_authorization_exp3a_structure()`:

- **External Artifact Path:** `%USERPROFILE%\.horos\authorizations\hctt256_exp3a_unit_scaling_02.pending.json`
- **Artifact File SHA-256:** `01d12ca406a45bcd7634523605f20e4b8e75f4e80f3386eb32c108d7eb14902e`
- **Approval Status:** `PENDING_HUMAN_APPROVAL` (`consumed: false`, `approver_identity: null`, `single_run_only: true`)
- **`spec_sha256`:** `59d8f2de4ea9112debc3eb42f83466ea29c6c38d3276e2f92d6897bcddfbb89b`
- **`integrity_sha256`:** `6bdf6c45aa1cb49d4da2bb4cc1022fb6306feae34bb05c6c4b4ad674f5729b69`
- **Old `-01` Artifact:** Preserved untouched outside Git (`%USERPROFILE%\.horos\authorizations\hctt256_exp3a_unit_scaling_01.pending.json`, SHA-256 `54c77cdc203afea8a5a23e9c3bad5b372bae623be1eb98c431d5791cd253b5ee`).

### Bound & Verified Fingerprints

| Artifact / Field | Verified SHA-256 / Value |
| :--- | :--- |
| Frozen Config File | `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen_v2.json` |
| Raw Config SHA-256 | `b99cca1bdecae2f4fd3e55303e99fee6b7e46b58b660a42062c82c92d79096f2` |
| Canonical `candidate_config_sha256` | `ae1634ff2fcc71ad64b0a3dfaa5cf095d4419047b43111300c9bf99b2bf99175` |
| Resolved Runtime Config SHA-256 | `a7561aaea5c9e954a444ae1e2a3baad53a22545c0d238930c9f2eb7102efb7b5` |
| Objective SHA-256 | `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b` |
| Parent Checkpoint SHA-256 (`v1/best.pt`) | `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221` |
| Train Split SHA-256 | `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05` |
| Validation Split SHA-256 | `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` |
| Training Schedule | `seed=3402026`, `max_epochs=40`, `batch_size=32`, `lr=3e-4` |
| Output Directory | `Research-002/experiments/hctt256_third_training/runs/exp3a_v2` |
| Checkpoint Directory | `Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2` |

---

## 3. Phase 3 — Read-Only Preflight Verification

Executed:

```powershell
python Research-002/scripts/train_hctt256.py --config Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen_v2.json --initialize-from Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt --device auto --preflight-only
```

- **`preflight_ok`:** `true`
- **`initialization_status`:** `parent_initialized` (`is_random_init_smoke_test: false`)
- **Resolved Compute Device:** `cuda` (`NVIDIA GeForce RTX 4050 Laptop GPU`)
- **Architecture:** HCTT-256 (`5,440,353` parameters, `d_model=256`, `num_layers=6`, `num_heads=8`)
- **Splits Loaded (Read-Only):** `700` train episodes (`17,500` windows), `100` val episodes (`2,500` windows); calibration/test/holdout untouched.
- **No-Gradient Validation Smoke Check:**
  - `compliant_prelift`: total loss `2.389781` (`state_dynamics`: `57.22%`, `wrench_dynamics`: `31.01%`, `mode_focal`: `3.85%`, `sys_id_friction`: `2.51%`, `sys_id_mass`: `2.30%`, `wrench_uncertainty`: `2.65%`)
  - `peg_in_hole`: total loss `7.701852` (`state_dynamics`: `47.80%`, `wrench_dynamics`: `43.10%`, `sys_id_friction`: `8.21%`, `mode_focal`: `0.44%`)
- Full preflight diagnostics saved to `Research-002/experiments/hctt256_third_training/diagnostics/hctt256_exp3a_authorization_v2_preflight.json`.

---

## 4. Phase 4 — Human Approval Gate & Governance

- Stopped after preflight (`PENDING_HUMAN_APPROVAL`).
- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Zero training, backward passes, optimizer updates, authorization approvals/consumptions, production checkpoint modifications, or calibration/test/holdout accesses were executed.
