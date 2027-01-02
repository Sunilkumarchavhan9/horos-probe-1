# HOROS PROBE-1 — Phase 2 Predictive Learning Implementation & Training Authorization Brief

**Date:** 2027-01-02
**Repository:** `Sunilkumarchavhan9/horos-probe-1`
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Secured Phase 2 Commit:** `d900763f5aed2cd07666e62628f9667276e509df`
**Remote Synced HEAD:** `ce5fe4d087b6d621a1fc2ad4dac25d04417175b0`
**Status:** `PREDICTIVE_PIPELINE_READY_AWAITING_TRAINING_AUTHORIZATION`

---

## 1. Governance Flags (Active — Fail-Closed)

| Flag | Value | Enforcement |
|---|---|---|
| `TRAINING_PERMITTED` | `0` | `assert_training_authorized()` raises `PermissionError` |
| `PERSISTENCE_ENABLED` | `0` | `assert_persistence_authorized()` raises `PermissionError` |
| `EXECUTION_AUTHORIZED` | `0` | `assert_training_authorized()` raises `PermissionError` |

- **No training run has been executed.**
- **No checkpoint has been written to disk outside pytest `tmp_path`.**
- **No synthetic test result is claimed as real-world predictive performance.**
- **Live Franka contact qualification remains strictly separate** (`0/14` safety parameters approved).

---

## 2. Stage 1 — Phase 2 Secured on Remote

- Committed and pushed **only** the 4 Phase 2 files (`d900763f5aed2cd07666e62628f9667276e509df`, `4 files changed, 483 insertions(+)`):
  - `Research-003/src/probe1_world_model/unified_hctt_bridge.py`
  - `Research-003/tests/test_phase2_unified_hctt_bridge.py`
  - `Research-003/configs/phase2_predictive_experiment_config_inactive.json`
  - `Research-003/reports/architecture_consolidation/PROBE1_PHASE2_BRIDGE_AND_READINESS_REPORT.md`
- Merged upstream PR #209 sync commit `ec41d817` cleanly (`--no-edit`, no force push).
- Verified remote HEAD: `ce5fe4d087b6d621a1fc2ad4dac25d04417175b0`. Tracked working tree clean; earlier unrelated untracked files untouched.

---

## 3. Real Dataset Audit & SHA-256 Manifest

- **Manifest SHA-256:** `62138832113e46075ec2c4667256e262570b0920a2fd6a38b355e1373ced4350`
- **Total verified real Isaac Sim episodes:** `5` (`2,000` control steps at `100 Hz`, `1,855` strictly causal windows with `H_hist=10, H_fut=20`)
- **Episode-level split:** `train = 3 episodes (1,113 windows)`, `val = 1 episode (371 windows)`, `test = 1 episode (371 windows)`, `split_clean = True`

| Split | Episode ID | Steps | Windows | Nonzero Aggregate Contact | `wrench_6d` | Per-Filter Friction | Source SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| train | `phase043-modal-smoke-22_ep_pilot_0000` | 400 | 371 | 0 | 0 | False | `d306a0f84aa980bc648b604fb428d74f39c03ee95da0ab56f33a7142eabdbf60` |
| train | `phase043-modal-smoke-24_ep_pilot_0000` | 400 | 371 | 0 | 0 | False | `762c2ed600c003dda43004602521b426e2b8cbc59cff124c2f5d91b00c7ba33e` |
| train | `phase043-modal-smoke-26_ep_pilot_0000` | 400 | 371 | 0 | 0 | False | `0d4c0248a541028f3285d4e07947f54a4ea1beca5cc355f09e58240de5f97983` |
| val | `p16_nominal_approach_00` | 400 | 371 | 15 | 0 | False | `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53` |
| test | `p16_nominal_approach_01` | 400 | 371 | 79 | 0 | False | `8ac24f9f90a71f1be1940003cc40950fc52aa17d258204fe635f07755fd6d424` |

**Scientific Limitation:** Five episodes from a single nominal Franka approach task validate pipeline correctness, loss convergence, and within-regime held-out generalization only — **not** general multi-embodiment or contact-rich foundation-model capability. Per-filter friction and `wrench_6d` remain strictly masked `False` (never fabricated).

---

## 4. Real Held-Out Baseline Results (Read-Only, Zero Training)

### Validation (`p16_nominal_approach_00`, 371 windows)
| Horizon | Persistence `q_rmse_rad` | Const-Vel `q_rmse_rad` | `dq_rmse_rad_s` (both) |
|---|---:|---:|---:|
| `h1` | `0.001119` | `0.000039` | `0.005568` |
| `h3` | `0.003359` | `0.000261` | `0.015444` |
| `h5` | `0.005596` | `0.000656` | `0.023842` |
| `h10` | `0.011152` | `0.002168` | `0.038010` |
| `h20` | `0.021883` | `0.005949` | `0.044264` |

### Held-Out Test (`p16_nominal_approach_01`, 371 windows, 79 nonzero contact frames)
| Horizon | Persistence `q_rmse_rad` | Const-Vel `q_rmse_rad` | `dq_rmse_rad_s` (both) |
|---|---:|---:|---:|
| `h1` | `0.001546` | `0.000102` | `0.021002` |
| `h3` | `0.004623` | `0.000508` | `0.028821` |
| `h5` | `0.007678` | `0.001040` | `0.035486` |
| `h10` | `0.015180` | `0.002936` | `0.050849` |
| `h20` | `0.029404` | `0.008561` | `0.074030` |

---

## 5. New Implementation Files & SHA-256 Hashes

| File | SHA-256 |
|---|---|
| `Research-003/src/probe1_world_model/predictive_dataset_pipeline.py` | `551DF5B9EB20ADC29AB389B8D1071E3D7547EB437977BAE7D86A014EEB7B726F` |
| `Research-003/configs/phase2_training_config_inactive.json` | `E1676DEAB7EC1F3487021C0028E23B3838827D515E5D70712C56FDDC9D345D7F` |
| `Research-003/tests/test_phase2_predictive_pipeline.py` | `A9DE674603F8FE80721B9EEFC9EE06B8775683C07CBFACF86115DB05E1DBD101` |

---

## 6. Test Verification Results

| Suite | Result |
|---|---|
| Focused Phase 1 + Phase 2 + Predictive Pipeline | **`18 passed in 3.32s`** |
| Full `Research-003` regression | **`736 passed, 8 skipped in 45.77s`** (`+5` over `731 passed, 8 skipped`, `0` failed) |

---

## 7. Training Authorization Brief (Before Any Training Run)

| Item | Value |
|---|---|
| Experiment ID | `probe1-phase2-franka-hctt256-real5ep-01` |
| Model & Param Count | `FrankaHCTTWorldModel` (`d_model=256, num_layers=4, num_heads=4, d_head=64, ffn_mult=4`) — **`3,508,764` params** |
| Dataset | 5 verified real episodes (`manifest_sha256: 62138832113e46075ec2c4667256e262570b0920a2fd6a38b355e1373ced4350`) |
| Split | `train=1,113` / `val=371` / `test=371` causal windows (episode-disjoint) |
| Config File | `Research-003/configs/phase2_training_config_inactive.json` |
| Hyperparameters | `AdamW`, `lr=3e-4`, `wd=1e-4`, `grad_clip=1.0`, `batch_size=32`, `epochs=40`, `seed=3402026` |
| Compute Requirements | Local CPU (no GPU required) or optional 1× T4 |
| Estimated Runtime | ~4 min on local CPU (~30 s on T4) |
| Estimated Cost | **$0.00 USD local** (~$0.005 USD optional T4) |
| Output Location | `Research-003/experiments/phase2_franka_hctt256_real5ep_01/` |
| Required Flags | Explicit owner authorization to set `TRAINING_PERMITTED=1`, `PERSISTENCE_ENABLED=1`, `EXECUTION_AUTHORIZED=1` for this single run |

---

## 8. Next Concrete Blockers & Acceptance Criteria

1. **Training Authorization Blocker:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`.
   - *Acceptance criteria:* Owner authorizes `probe1-phase2-franka-hctt256-real5ep-01`, run completes deterministically, checkpoint SHA-256 recorded, and held-out `p16_nominal_approach_01` metrics (RMSE, Gaussian NLL, 1-sigma/2-sigma coverage) are compared directly against the persistence & constant-velocity baselines above.
2. **Real Contact & Multi-Embodiment Data Blocker:** `0/14` controlled-contact safety parameters approved; no live Franka episode yet with separated AC.37P5/AC.37P6 normal+friction telemetry.
   - *Acceptance criteria:* Separate owner approval of the 14 parameters and single authorized live Franka episode before expanding contact-conditioned world-model training.
