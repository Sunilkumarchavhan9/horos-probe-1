# HOROS PROBE-1 — HCTT-256 Scoped Offline Training Authorization Report

**Status:** `READY_FOR_SCOPED_HUMAN_TRAINING_APPROVAL`  
**Branch:** `research/probe1-hctt256-scoped-training-auth`  
**Base Commit:** `cc863eccb62ac8199c1f75c98fa77e226407270a` (`origin/main`, PR #83)

## 1. Current Governance Architecture

- Global constants in [runner.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/runner.py) remain locked:
  - `TRAINING_PERMITTED = 0`
  - `EXECUTION_AUTHORIZED = 0`
- `HCTTTrainingRunner` (`runner.py`) remains strictly blocked for gradient updates, and all simulator/probing/holdout gates (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`, `FINAL_HOLDOUT_EVALUATION = BLOCKED`, `P64-EXEC = PENDING_HUMAN_SIGN_OFF`) remain untouched.

## 2. Scoped Offline Authorization Design

Implemented in [scoped_training_auth.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/scoped_training_auth.py) and wired into [trainer.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/trainer.py) and [train_hctt256.py](file:///C:/projects/horos-probe-1/Research-002/scripts/train_hctt256.py):
- Authorizes **strictly one** offline experiment (`hctt256_stage3_first_training_v1`, model `HOROS-WM-vNext-alpha`) without unlocking global `TRAINING_PERMITTED` or `EXECUTION_AUTHORIZED`.
- Cryptographically binds authorization via `spec_sha256` and `integrity_sha256` to:
  - `config_sha256`: `7dcf97249f3ffeaa9855588e9148e14162a6a5d0a7fdaa53debf3770f1f5e11f`
  - `train_split_sha256`: `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05` (`700` episodes)
  - `val_split_sha256`: `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` (`100` episodes, read-only)
  - `max_epochs = 40`, `batch_size = 32`, `seed = 3402026`
  - `permitted_entry_point`: `Research-002/scripts/train_hctt256.py`
  - `single_run_only = true`, `expires_at_utc`, and `approver_identity`.
- Strictly prohibits simulator steps/rollouts, active probing, controller execution, dataset/seed generation, `calib`/`test`/`final_holdout` access, and hardware deployment.

## 3. Authorization Artifact Location

- [hctt256_scoped_training_authorization.json](file:///C:/projects/horos-probe-1/Research-002/experiments/hctt256_first_training/hctt256_scoped_training_authorization.json)
- Initial `approval_status`: `PENDING_HUMAN_APPROVAL` (not signed, approved, activated, or consumed).

## 4. Exact Steps for Human Approval

1. Review [hctt256_scoped_training_authorization.json](file:///C:/projects/horos-probe-1/Research-002/experiments/hctt256_first_training/hctt256_scoped_training_authorization.json) and verify `spec_sha256`.
2. Update `"approval_status": "APPROVED"` and `"approver_identity": "<human-reviewer-id>"` in a reviewed approval commit or local signed copy, and recompute `"integrity_sha256"` using `compute_integrity_sha256(artifact)`.
3. Keep `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` in `runner.py`.

## 5. Exact Command for Future Authorized Run

```powershell
python Research-002/scripts/train_hctt256.py `
  --config Research-002/experiments/hctt256_first_training/hctt256_training_config.json `
  --auth-artifact Research-002/experiments/hctt256_first_training/hctt256_scoped_training_authorization.json
```
