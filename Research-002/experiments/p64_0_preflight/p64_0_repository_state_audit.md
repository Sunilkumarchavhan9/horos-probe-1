# P64.0 — Repository State Audit

**Base Commit:** `88023e60f36e84a31650c33b8fac44e1a5bcd64c` (`origin/main`, includes PR #75 / P63.9.1)  
**Branch:** `research/probe1-p640-preflight`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF`

---

## 1. Epistemic Tagging Legend

| Tag | Meaning |
|---|---|
| `VERIFIED` | Directly verified in repository files, manifests, or executed checks |
| `IMPLEMENTED` | Coded in `Research-002/src/` and covered by unit/synthetic tests (not yet trained/evaluated on real runs) |
| `PROPOSED` | Documented in design/novelty/decision specs, not implemented or registered |
| `UNRESOLVED` | Competing options or open scientific/engineering questions awaiting resolution |
| `BLOCKED` | Blocked by missing data, missing simulator/hardware, or governance lock |
| `REQUIRES_HUMAN_APPROVAL` | Requires explicit founder/research-lead sign-off |

---

## 2. Implemented vs. Proposed/Blocked Infrastructure Matrix

| Component | Path(s) | Status | Notes |
|---|---|---|---|
| Research Charter & Prior-Work Audit | `Research-002/00-research-charter.md` | `VERIFIED` | Audits 10 recent world-model papers (`arXiv:2603.19201` through `2605.29032`); no novelty claim approved |
| Research Novelty Gate & Pre-Failure Design | `Research-002/experiments/research_novelty_gate/horos_research_direction_recommendation.md`, `horos_pre_failure_prediction_experiment_design.md` | `PROPOSED` | Ranks safe active probe (Direction 1) above passive/HCTT (Direction 3); not registered or authorized |
| Locked HCTT-256 Spec & Manifest | `Research-002/experiments/world_model_vnext/horos_world_model_vnext_spec.md`, `horos_vnext_locked_training_spec.md`, `Research-002/manifests/horos_world_model_vnext_manifest.json` | `VERIFIED` | 6 layers, `d_model=256`, 8 heads, `H_hist=10`, `H_fut in {1,3,5,10,20}`, `training_permitted=0` |
| HCTT-256 Model & Loss & Runner | `Research-002/src/world_model_vnext/hctt.py`, `losses.py`, `runner.py` | `IMPLEMENTED` | `HCTTTrainingRunner` enforces `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0` |
| Frozen B1–B4 Baselines | `Research-002/checkpoints/phase3_4/{compliant_prelift,peg_in_hole}/{M0_passive,M4_acmm}/b1..b4` | `VERIFIED` | Frozen Phase 3.4 checkpoints and conformal calibration files exist for both tasks |
| HCTT-256 Dataset & Target Separation | `Research-002/src/world_model_vnext/dataset.py`, `target_loader.py`, `splits.py` | `IMPLEMENTED` | `1,500` non-holdout episodes (`1,000` Stage 3 + `500` `prelift_long`); `final_holdout/` sealed |
| Read-Only Evaluator & Redacted Report | `Research-002/src/world_model_vnext/evaluator.py`, `contracts.py` | `IMPLEMENTED` | `evaluate_hctt` emits `contact_mode_bootstrap` (`22` keys) validated by `verify_redacted_benchmark_output` |
| Episode-Level Cluster Bootstrap | `Research-002/src/world_model_vnext/statistical_bootstrap.py` | `IMPLEMENTED` | Stratified cluster bootstrap (`LCB95 = 5th` percentile, `B=10,000`), verified on `62` synthetic tests (P63.9.1) |
| HCTT-N Model, Evaluator & Adapter | `Research-002/src/world_model_vnext/hctt_n.py`, `hctt_n_evaluator.py`, `hcttn_dataset.py`, `hcttn_benchmark.py` | `BLOCKED` | Code exists, but 12D action contract is `NOT_FROZEN` (`D-06`) and `0` compatible multi-$N$ episodes exist |
| GR00T-G1 Track | `Research-002/src/world_model_vnext/datasets/groot_teleop_g1.py` | `BLOCKED` | `0` local `.h5` files; `tactile_sensor_arrays=false`, `wrist_force_torque=false` (`D-07`) |
| Stage 4 Experiment Manifest Template | `Research-002/experiments/p63_8_benchmark_report_integration/p63_8_experiment_manifest_specification.md` | `PROPOSED` | Template specification only; no experiment run created |
| Decisions `D-01`–`D-07` | `Research-002/experiments/p63_7_evaluator_integration_audit/p63_7_human_decision_register.md` | `REQUIRES_HUMAN_APPROVAL` | All 7 decisions remain `PENDING_HUMAN_SIGN_OFF` |
