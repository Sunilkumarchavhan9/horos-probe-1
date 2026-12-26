# HOROS PROBE-1 — Phase 1.6 Franka Dataset Factory & HCTT-256 Task Integration Report

**Final Verdict:** **`CONTRACT_AND_COLLECTOR_COMPLETE`** *(live 100-episode collection is **`SIMULATOR_RUNTIME_BLOCKED`**; PyTorch forward/backward check skipped because `torch` is not installed in `.venv`)*  
**Branch:** `research/probe1-p16-franka-dataset-factory` (branched from `origin/main` @ `c7fe9b3ad0ef349a675987bb2aaaaac38796f2d1`)

---

## 1. Components Implemented (Zero Breaking Changes to Existing Contracts)

- **Native Franka task contract (`franka_7dof_joint_state_v1.0`):** `Research-003/src/probe1_world_model/franka_task_contract.py`
  - `state_dim=14` (`q_rad[7]`, `dq_rad_s[7]`), `action_dim=7` (`q_target_rad[7]`), `history_horizon=10`, `prediction_horizons=(1, 3, 5, 10, 20)`.
  - Optional signals (`contact_force_n`, `wrench_6d`, `applied_joint_efforts_nm`, `contact_mode`) explicitly masked; never fabricated.
  - `derive_peg_tip_from_state()`, train-only `TrainOnlyNormalizer14D`, leakage-free `split_episodes_by_config()`, and `build_hctt_franka_batch()`.
  - `Research-002/src/world_model_vnext/contracts.py`, `hctt.py`, `runner.py` (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`), and scoped authorization files remain **completely untouched**.
- **100-episode pilot collector CLI:** `Research-003/src/probe1_world_model/pilot_collector.py`
  - 5 scenario families × 20 episodes = **100 deterministic episodes** (`plan_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`).
  - `--dry-run` verified (`DRY_EXIT=0`); `--live` fails closed (`LIVE_EXIT=2`, `SIMULATOR_RUNTIME_BLOCKED`).
- **Dataset qualification CLI:** `Research-003/src/probe1_world_model/qualify_dataset.py`
  - Checks duplicates, episode/config leakage across splits, SHA-256 provenance, finiteness, timestamps, and joint limits.
  - Plan qualification verified (`QUAL_EXIT=0`, `100` unique seeds, `100` unique IDs, `simulator_data_collected: false`).
- **Reports & Manifests:** `Research-003/reports/phase1_6/pilot_plan_manifest.json`, `pilot_plan_qualification.json`.

---

## 2. Executed Test Results

| Command | Result | Exit Code |
| --- | --- | ---: |
| `python -m probe1_world_model.pilot_collector --dry-run` | `DRY_RUN_COMPLETE` (`100` episodes) | `0` |
| `python -m probe1_world_model.qualify_dataset --plan-manifest ...` | `passed: true` (`100` unique seeds/IDs) | `0` |
| `python -m probe1_world_model.pilot_collector --live` | `SIMULATOR_RUNTIME_BLOCKED` (Isaac Sim 5.1.0 / Lab 2.3.2 absent) | `2` |
| `pytest Research-003/tests/test_phase16_franka_factory.py -v` | **`4 passed, 1 skipped in 0.21s`** *(skip: `torch` absent)* | `0` |
| `pytest Research-003/tests` | **`378 passed, 14 skipped in 34.70s`** | `0` |

---

## 3. Remaining Blockers

1. **Isaac Sim 5.1.0 / Isaac Lab 2.3.2 runtime absent locally:** 100-episode live collection cannot run here (no cloud/Modal jobs launched).
2. **`torch` absent in offline CPU `.venv`:** HCTT-256 PyTorch forward/backward integration test honestly skipped until run in a PyTorch environment.
3. **Training authorization unchanged:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`.
