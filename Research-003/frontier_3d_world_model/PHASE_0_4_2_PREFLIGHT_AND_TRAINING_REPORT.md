# HOROS PROBE-1 — Phase 0.4.2 Preflight, Collection & Training Report

**Branch:** `research/probe1-phase0-4-2-real-dynamics-training`
**Base `main` Commit:** `dee42c1` (Phase 0.4.1 merged)
**Cloud Activity:** **ZERO** (no Modal image builds, no L40S provisioning, no paid jobs, no NVIDIA EULA acceptance).

---

## 1. Repository Reuse Map

| Module | Reuse Role in Phase 0.4.2 |
|---|---|
| `world_model_interface.py` | `WorldModelInput`, `WorldModelPrediction`, `PersistenceZeroDeltaBaseline`, `MLPDynamicsPredictor`, `GRUDynamicsPredictor`, `HCTT256BaselineWrapper` |
| `experiment01_protocol.py` | `PhysicalContextSpec`, `Experiment01StepRecord`, `build_leakage_free_exp01_splits`, `evaluate_world_model_predictions`, `Experiment01Manifest` |
| `data_storage.py` & `dataset_schema.py` | `save_episode_hdf5`, `EpisodeManifestRecord` |
| `modal_sim_app.py` & `modal_sim_infra.py` | `ModalSimInfraConfig` (`L40S`), `HumanApprovalGate`, `NvidiaEulaAcceptanceRecord`, `persist_and_verify_modal_artifacts` |

---

## 2. Phase 0.4.2A — Runtime Qualification Preflight Report

| Capability | Status | Details |
|---|---|---|
| CPU schemas, split firewall, training/eval pipeline | **Locally Verified** | Verified via `pytest Research-003/tests` |
| Modal `L40S` app, detached manifest, EULA gate | **Previously Tested (Mocked), Not Live-Qualified** | Mocked SDK tests pass; zero remote runs |
| Isaac Sim `5.1.0` / Isaac Lab `v2.3.2` / Vulkan / RTX / Franka / RGB-D | **Requires Remote Execution (`BLOCKED_BY_APPROVAL`)** | Local Windows RTX 4050 (`6141 MiB`) insufficient |
| `wrench_6d` & `tactile_sensor` | **Not Implemented** | Explicitly `NOT_IMPLEMENTED`; never fabricated |

**Next Approved Live Qualification Command (Operator-Triggered Only):**
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase042-qual-01 `
  --job-kind phase03g_qualification `
  --max-duration-seconds 900 `
  --max-spend-usd 1.00 `
  --execute `
  --accept-nvidia-eula `
  --eula-accepted-at "<ISO-8601-UTC>" `
  --approve-remote-image-build `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "<YOUR_NAME>"
```
*Estimated runtime compute cost for 900s cap: `~$0.575` USD (cold image build excluded; not a hard Modal billing cap).*

---

## 3. Phase 0.4.2B–E Honest Implementation Status

- **Implemented & Unit-Tested (`trajectory_collector.py`, `dynamics_trainer.py`):**
  - Controlled `pilot` (`12` configs) & `full` (`60` configs) physical variation matrix (`build_physical_variation_matrix`) covering mass, friction, alignment, and failure regimes.
  - 10-point `validate_exp01_dataset_quality()` firewall.
  - Real gradient-based `train_dynamics_model()` (AdamW, cosine LR, gradient clipping, early stopping, `best.npz`/`last.npz` checkpoints, SHA-256 provenance, resume-from-checkpoint, `TrainOnlyNormalizer`).
  - `HCTT256Exp01Adapter` (15D conversion with explicit `information_lost` provenance).
- **Blocked Pending Authorized Live Simulation:**
  - Real Isaac Sim trajectory collection (`collect_franka_peginhole_trajectories` fails closed without live Isaac Sim) and real-trajectory benchmark evaluation.
  - Synthetic unit-test fixtures in `test_phase042_dynamics_training.py` verify optimizer/trainer correctness only and are **not** physical benchmark evidence.
