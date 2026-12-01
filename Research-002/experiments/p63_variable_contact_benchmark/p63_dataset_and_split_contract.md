# HOROS PROBE-1 — P63.0 Dataset & Split Contract

## 1. Audited Workspace Data Availability

| Asset | Path / Location | Status | Notes |
|---|---|---|---|
| Frozen Baselines (`B1`–`B4`) | `Research-002/checkpoints/phase3_4/` | **Available** | 37 files preserved immutable |
| Stage 3 Production Dataset | `Research-002/experiments/stage3_production/` | **Available** | 1,000 scenarios (500 Prelift, 500 Peg-in-Hole), HMAC-protected `.npz` + `.privileged.json` |
| Stage 3.5 Long Prelift | `Research-002/experiments/stage35_production/prelift_long/` | **Available** | 500 Prelift $T=40$ ($\Delta t = 0.01\text{ s}$) scenarios |
| Stage 3.5 Final Holdout | `Research-002/experiments/stage35_production/final_holdout/` | **QUARANTINED** | 120 episodes (`COMPROMISED_PUBLIC_EXPOSURE`); permanently barred from blind evaluation |
| Replacement Private Holdout ($N=240$) | N/A | **NOT AUTHORIZED** | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` |
| `GrootTeleopG1Dataset` / Isaac Sim / Hardware | N/A | **Unavailable** | Gated behind External Validation Gates `E1`–`E4` |

## 2. Episode & Window Schema

- Each episode is identified by a unique `episode_id`, deterministic `seed`, `task` (`compliant_prelift`, `peg_in_hole`, or `variable_contact_n`), `n_contacts` ($N \in \{3, 4, 5\}$), `dt_s` (`0.01` at 100 Hz, with optional `0.001` 1000 Hz transient log), and `stratum`.
- Sliding windows strictly enforce $T_{\text{hist}} = 10$ observable steps ($[t-9, \dots, t]$) predicting $H_{\text{fut}} = 20$ future steps ($[t+1, \dots, t+20]$) with zero padding leakage (`valid_mask`) and zero privileged keys.

## 3. Scenario Stratification & Split Separation

- **Stratification Axes:**
  - Contact topology: $N \in \{3, 4, 5\}$ and dynamic contact making/breaking.
  - Physical regime: `ID_Nominal`, `OOD_LowMu`, `OOD_HighMass`, `OOD_Nonstationary` (`Regime A` friction step, `Regime B` mass influx), and `Peg_ID` / `Peg_OOD` (jamming/clearance stress).
- **Split Separation:** Strict episode-level disjointness across `train`, `val`, `calib`, and `test` partitions verified by `sample_id` and `seed` set-disjointness checks. No compromised Stage 3.5 holdout IDs or digests may appear in any split.
- **Deterministic Manifests:** Every benchmark run must emit a canonical JSON manifest sorted by `episode_id` with an explicit `manifest_sha256` digest.
