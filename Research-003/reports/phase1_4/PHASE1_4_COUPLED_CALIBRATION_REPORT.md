# HOROS PROBE-1 — Phase 1.4 Coupled Calibration Report (Effective Approximation)

**Verdict:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**  
**Model Identity (IMPORTANT):** Model D calibrates `CoupledFrankaPlant` (`probe1_3d.coupled_franka_plant`) — an **effective coupled approximation**. It does **NOT** calibrate the Phase 1.1 Lagrangian model `FrankaRigidBodyDynamics` (`probe1_3d.franka_rigid_body_dynamics`).  
**Script:** `Research-003/scripts/calibrate_coupled_franka_plant.py` (`EXIT=0`)  
**Output Dir:** `Research-003/experiments/phase1_4_coupled_calibration/`  
**Plot Dir:** `Research-003/reports/phase1_4/coupled/`

## 1. Output SHA-256 Hashes

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `coupled_plant_params.json` | `2,560` | `bb5c0f1bb21c9fea76b724fec39fac734cc6136fe4f9496e2aea6968677996f4` |
| `coupled_loso_results.json` | `34,020` | `e664e187d8cf1e750f42e148cbcdb5782a7fee10cc4ab5479f67cc29837e3a16` |
| `dataset_manifest.json` | `1,844` | `cada1c33ca19a7c37ff09bd296c44289c8c12a4d66c098a3539c099debe5d43c` |
| `model_comparison.csv` | `2,132` | `aa51f0d2885b7a20322c0d34f44572fe54e0cec5583a15570bc5dce211c09b92` |

## 2. Protocol & Fit Summary

- **Strict separation verified:** Model C (`fit_diagonal_baseline`) fits strictly on the 2 training episodes per fold; Model D initializes from that **fold-specific** Model C fit (never from the 3-run `calibrated_plant_params.json`).
- **Full 3-run effective coupled fit:** `Jacobian cond = 5,306.45` (`n_fev = 46`, `success = True`), `cor_06 = +14.9738` (near `+15`), `cor_26 = -15.0000` (bound-hit).
- **Closed-loop Smoke-25 replay (controller untouched):** `min_xy = 0.108 mm`, `final_xy = 5.925 mm`, `peak_xy = 159.95 mm`, `sat [J0, J2, J6] = [51, 8, 4]`, `far_field_decays = 0`, `fine_steps_below_0_2925mm = 1`.
