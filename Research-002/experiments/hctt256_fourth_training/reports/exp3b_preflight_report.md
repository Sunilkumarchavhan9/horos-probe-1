# HOROS PROBE-1 — HCTT-256 Experiment 3B Read-Only Preflight Report

**Authorization Status:** `PENDING_HUMAN_APPROVAL` (`consumed: false`, NOT approved, NOT consumed)  
**Branch:** `research/probe1-exp3b-conservative-lr`  
**Experiment ID:** `hctt256_stage3_exp3b_conservative_lr_v1`  
**Authorization ID:** `AUTH-HCTT256-STAGE3-EXP3B-CONSERVATIVE-LR-01`

---

## 1. Configuration & Fingerprint Integrity

| Artifact / Field | Verified SHA-256 / Value |
| :--- | :--- |
| Frozen Config File | `Research-002/experiments/hctt256_fourth_training/design/exp3b_frozen_config.json` |
| Raw File SHA-256 | `b973b3e4f3ad686eeff0c83887c6d770acfc294c351188c19b77473ff69d2de1` |
| Canonical `candidate_config_sha256` | `ad40688d7c919c67fb728c6dfd1a133cd503f0bf8b42969cf861b2d8abad73b1` |
| Resolved Runtime SHA-256 | `c8284a18a43a46513e250e455bba812ae40f39c4b405fc1c4f574ebdd7f05e3b` |
| Objective SHA-256 (preserved from Exp 3A) | `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b` |
| Parent Checkpoint (`v1/best.pt`) SHA-256 | `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221` |
| Train Split SHA-256 (`700` episodes) | `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05` |
| Validation Split SHA-256 (`100` episodes) | `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` |
| External Pending Auth Artifact | `%USERPROFILE%\.horos\authorizations\hctt256_exp3b_conservative_lr_01.pending.json` |
| Pending Auth File SHA-256 | `b5c690eae5221ada2624bceba1ef54ebad436674489254d530b06bc1b0ee0b24` |

---

## 2. Read-Only Preflight Results (`--preflight-only`)

Executed:
```powershell
python Research-002/scripts/train_hctt256.py --config Research-002/experiments/hctt256_fourth_training/design/exp3b_frozen_config.json --initialize-from Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt --device auto --preflight-only
```

- **`preflight_ok`:** `true`
- **`initialization_status`:** `parent_initialized` (`is_random_init_smoke_test: false`)
- **Resolved Device:** `cuda` (NVIDIA GeForce RTX 4050 Laptop GPU)
- **Architecture:** HCTT-256 (`5,440,353` parameters)
- **No-Gradient Smoke Losses (Val):**
  - `compliant_prelift`: `2.389781` (`state_dynamics`: `57.22%`, `wrench_dynamics`: `31.01%`)
  - `peg_in_hole`: `7.701852` (`state_dynamics`: `47.80%`, `wrench_dynamics`: `43.10%`)
- **Scheduler & LR Logging Verification:**
  - Single AdamW parameter group (`weight_decay=0.01`, fresh moments).
  - Epoch 1 starts at `3.0e-5`, warms up linearly over 5 epochs (`3.0e-5 -> 3.4e-5 -> 3.8e-5 -> 4.2e-5 -> 4.6e-5 -> 5.0e-5` at Epoch 6), and cosine-decays to `5.0e-6` through Epoch 40.
  - Both `lr_used_this_epoch` and `lr_for_next_epoch` are logged unambiguously.
  - Targeted unit tests (`test_exp3b_lr_schedule.py` + Exp 3A/Exp 2 suites): `61 passed, 13 warnings in 6.61s`.

---

## 3. Governance Status

- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Zero training, backpropagation, optimizer updates, checkpoint modifications, authorization approvals/consumptions, or protected-split accesses occurred.
