# HOROS PROBE-1 — P63.3 Dataset Qualification Report

## 1. Executive Verdict

**Verified Fact:** No single dataset currently on disk satisfies either (a) HCTT-N's canonical 23D-state / 12D-action / 21D `ContactToken` variable-contact schema, or (b) a unified multimodal humanoid physical world model (3D RGB-D + whole-body proprioception + tactile/F-T). Furthermore, **zero `.h5` files** from NVIDIA `PhysicalAI-Robotics-GR00T-Teleop-G1` exist locally; only the loader and manifest exist in the repository.

---

## 2. Dataset-by-Dataset Qualification

### 2.1 `Research-002/datasets/phase3_4/` & `phase3_7_2/` (12 Archives)
- **Source & License:** Internal Research-002 pure-Python simulator (`CompliantPreLiftContactEnv`, `PegInHoleEnv`), repository-owned.
- **Local Presence:** **Present** (12 `.npz` files + `manifests/phase34_dataset_manifest.json` + `datasets/phase3_7_2/phase37_2_dataset_manifest.json`).
- **Type & Embodiment:** Pure-Python simulated benchmark (`360` Phase 3.4 episodes + `340` Phase 3.7.2 episodes = `700` episodes). Not real robot data.
- **Sampling & Schema:** Task-specific sampling rates verified in `episode_metadata_json` and `run_stage35_pipeline.py`: `compliant_prelift` uses `dt_s = 0.01 s` (**100.0 Hz**, 23D state, 5D action, 6D wrench); `peg_in_hole` uses `dt_s = 0.02 s` (**50.0 Hz**, 15D state, 6D action, 6D wrench). Global 1D `modes`, `rewards`, `episode_seeds` co-located in `.npz`.
- **Missing Modalities:** No RGB-D cameras, no base pose/velocity, no 21D `ContactToken`s, no per-contact forces/modes, no 12D actions, no 3D object pose trajectories.
- **Compatibility:** Compatible with frozen `B1`–`B4` baselines; **incompatible** with `HCTTWorldModel` (co-located privileged keys) and **incompatible** with `HCTTNWorldModel` (`ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS`).

### 2.2 `Research-002/experiments/stage3_preflight/pilot/accepted/` (Stage 3.2 Pilot)
- **Source & License:** Internal Research-002 pure-Python simulator.
- **Local Presence:** **Present** (40 `.npz` + 40 `.privileged.json` + manifests = 86 files).
- **Schema & Sampling:** `compliant_prelift` (23D/5D, `dt_s = 0.01 s`, **100.0 Hz**) and `peg_in_hole` (15D/6D, `dt_s = 0.01 s`, **100.0 Hz** per `PEG_CONTROL_DT_S`), 6D wrench, separated `.privileged.json`.
- **Compatibility:** Legacy `HCTTWorldModel` pilot only; **incompatible** with `HCTTNWorldModel` (5D/6D actions, no 21D `ContactToken`s).

### 2.3 `Research-002/experiments/stage3_production/` (Stage 3.3 Production)
- **Source & License:** Internal Research-002 pure-Python simulator.
- **Local Presence:** **Present** (`1,000` `.npz` in `training/` + `1,000` `.privileged.json` in `audit/`).
- **Schema, Sampling & Splits:** `500` `peg_in_hole` (15D state, 6D action, `T=30`, `dt_s = 0.01 s` / **100.0 Hz** per `PEG_CONTROL_DT_S` in `stage3_production_adapter.py` and `TASK_INTERFACES` in `contracts.py`) + `500` `compliant_prelift` (23D state, 5D action, `T=30`, `dt_s = 0.01 s` / **100.0 Hz**), 6D wrench. Split manifest `stage34_episode_split_manifest.json` partitions `700/100/100/100` (`overlap_count=0`).
- **Missing Modalities:** No 12D actions, no 21D `ContactToken`s, no per-contact forces/modes, no RGB-D, no whole-body base pose.
- **Compatibility:** **Compatible with `HCTTWorldModel` (`hctt.py`)**; **0 / 1,000 compatible with `HCTTNWorldModel`** (confirmed by `p63_2_data_compatibility_audit.json`).

### 2.4 `Research-002/experiments/stage35_production/prelift_long/` (Stage 3.5 Long Prelift)
- **Source & License:** Internal Research-002 pure-Python simulator.
- **Local Presence:** **Present** (`500` `.npz` + `.privileged.json`, `T=40`, `dt=0.01 s`, 100 Hz).
- **Schema:** `compliant_prelift` (23D state, 5D action, 6D wrench).
- **Compatibility:** **Compatible with `HCTTWorldModel` (`hctt.py`)** (`H=20` strict windows); **0 / 500 compatible with `HCTTNWorldModel`** (`ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS`).

### 2.5 `Research-002/experiments/stage35_production/final_holdout/` (Quarantined)
- **Status:** **`COMPROMISED_PUBLIC_EXPOSURE`** (`120` episodes). Permanently quarantined and **not accessed** in this audit.

### 2.6 `nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1` (`datasets/groot_teleop_g1.py`)
- **Source & License:** HuggingFace `nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1`, pinned commit `a78f30b2c89d81d227448378d3885e7836171ef9`, `CC-BY-4.0`.
- **Local Presence:** **NOT ACQUIRED LOCALLY (0 `.h5` files on disk)**. Only the loader and manifest (`total_episodes: 1000` metadata) exist.
- **Declared Schema:** Unitree G1 Humanoid; 29-DoF joint positions + 29-DoF joint velocities at 100 Hz; 3 RGB cameras (`head_rgb`, `wrist_left_rgb`, `wrist_right_rgb`, `224x224x3`) at 30 Hz; 26D action chunks (14 arm joint deltas + 12 hand targets, 32 steps).
- **Missing Modalities:** `tactile_sensor_arrays: available=false`, `wrist_force_torque: available=false`, no depth (RGB-D), no explicit object pose trajectories, no base pose/velocity declared in loader.
- **Compatibility:** **Incompatible** with both `HCTTWorldModel` and `HCTTNWorldModel` (no tactile/F-T, different embodiment 29-DoF vs 23D/15D, 26D action vs 5D/6D/12D, 30 Hz RGB vs 100 Hz proprio). Useful only for **visual-kinematic pretraining** once acquired.

### 2.7 `Research-002/calibration/ati_nano17_10k_baseline.npz`
- **Source & Presence:** Real ATI Nano17 hardware bench sensor noise baseline (**present** on disk, 10,000 samples). Not a trajectory dataset.

---

## 3. Acquisition & Generation Requirements

1. **For HCTT-N (`HCTTNWorldModel`):** Requires either (a) generating a new physics-grounded variable-contact (`N in {3,4,5}`) multi-finger dataset with canonical 12D actions, 21D `ContactToken` v1.1.0, and separated per-contact supervision (requires formal authorization), OR (b) an explicit, physics-faithful embodiment decision rather than padding 5D/6D legacy actions.
2. **For Humanoid Visual-Spatial World Model:** Requires acquiring `GR00T-Teleop-G1` HDF5 files locally (External Gate E1) AND integrating a tactile/F-T-equipped humanoid simulator (Isaac Sim / PhysX 5 / MuJoCo, External Gate E2) because GR00T lacks tactile and wrist F/T measurements.
