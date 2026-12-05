# P64.0 — Track-Specific Dataset & Simulator Readiness

**Base Commit:** `88023e60f36e84a31650c33b8fac44e1a5bcd64c` (`origin/main`)  
**Sources:** P63.4.1–P63.4.3 qualification artifacts, `contracts.py`, `dataset.py`, `splits.py`, `target_loader.py`, `hctt_n.py`

---

## 1. Track 1 — HCTT-256 (`VERIFIED` Data Schema / `BLOCKED` Training & Holdout)

| Dataset | Task | State / Action / Wrench | `dt_s` | Episodes | $T$ | `F=1` Partial Windows | `F=20` Full $H=20$ Windows | $H_{\max} = T - 9$ | Supported Horizons |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `stage3_production/training` | `peg_in_hole` | `15D / 6D / 6D` | `0.01 s` | 500 | 30 | 10,500 | 1,000 | 21 | `[1, 3, 5, 10, 20]` |
| `stage3_production/training` | `compliant_prelift` | `23D / 5D / 6D` | `0.01 s` | 500 | 20 | 5,500 | **0** | 11 | `[1, 3, 5, 10]` ($H=20$ unsupported) |
| `stage35_production/prelift_long/training` | `compliant_prelift` | `23D / 5D / 6D` | `0.01 s` | 500 | 40 | 15,500 | 6,000 | 31 | `[1, 3, 5, 10, 20]` |

- **Split & Provenance (`VERIFIED`):**
  - `stage34_episode_split_manifest.json`: `700 train / 100 val / 100 calib / 100 test`, `1,000/1,000` `AuditTargetLoader` joins.
  - `stage35_final_split_manifest.json` (`prelift_long` non-holdout): `348 train / 76 val / 76 calib / 0 quarantined`, `500/500` `AuditTargetLoader` joins, `0` duplicate IDs, `0` Stage 3 ID/seed overlap. `final_holdout/` untouched (`BLOCKED`).
- **Frozen Baselines (`VERIFIED`):** `B1`–`B4` checkpoints exist under `Research-002/checkpoints/phase3_4/{compliant_prelift,peg_in_hole}/{M0_passive,M4_acmm}/`.
- **Missing for Direction 1 (Active Probe Qualification):** Existing `1,500` episodes do **not** contain two-phase `(probe -> held-out challenge)` splits or a 4×4+ independent `(mu, mass)` factorial grid (`PROPOSED` / `UNRESOLVED`).
- **Missing for Stage 4 Final Eval:** New `N = 240` blind holdout (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`).

---

## 2. Track 2 — HCTT-N (`BLOCKED`)

- **Interface:** `23D` state, candidate `12D` action (`NOT_FROZEN`, `D-06`), `21D` `ContactToken`, variable contact topologies $N \in \{3, 4, 5\}$ (`hctt_n.py`, `hctt_n_evaluator.py`).
- **Data & Simulator:** `0 / 1,500` compatible episodes; no embodied multi-finger simulator produces `12D` actions or `21D` per-contact tokens. Padding `5D`/`6D` actions is prohibited.

---

## 3. Track 3 — GR00T-G1 (`BLOCKED`)

- **Interface:** `29-DoF` humanoid, `26D` action spec, `30 Hz` RGB + `100 Hz` proprioception (`datasets/groot_teleop_g1.py`).
- **Missing Modalities:** `0` local `.h5` files; `tactile_sensor_arrays = false`, `wrist_force_torque = false`. Visual-kinematic `E1` data cannot substitute for physical contact/wrench supervision (`D-07`).
