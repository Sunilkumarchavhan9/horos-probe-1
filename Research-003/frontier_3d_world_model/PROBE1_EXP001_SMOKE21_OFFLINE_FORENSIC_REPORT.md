# PROBE-1 EXP-001 — Smoke-21 Offline Forensic Analysis Report

**Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** *(after owner review of the minimal proposed remediation & evidence-based horizon proposal below; no source code or controller parameters changed in this offline audit)*  
*(Offline forensic analysis only; no Modal jobs, live Isaac Sim, paid compute, training, or Pilot-03 executed.)*

---

## 1. Artifact Integrity & Provenance

- **Source Execution:** `phase043-modal-smoke-20` / `fc-01MABR4TA6RERQX5YB3M6QVFA1`
- **Branch / Commit:** `research/probe1-exp001-smoke04-remediation` / `2705443091845ebd8d39a7ce61c312928af89cbb`
- **Verified SHA-256 (Unmodified Artifacts):**
  - `collection_manifest.json`: `fbac750339861d1cb2a882f217a125f0e7c11b6c4dc6e6ed531cab456580a1a9` (matches)
  - `episodes/ep_pilot_0000.h5`: `ca325a500a4e858bd8bd834f789ed211466ec846429d55bdc30c90860237fc9e` (matches, `all_finite = True`)
- **Provenance & Validation:** `manifest_audit.sha256_verified=true`, `quality_passed=true`, `provenance_verified=true`. Single-configuration `split_audit` warning (`Need at least 3 distinct config_ids for train/val/test split, got 1`) remains documented as a multi-config benchmark requirement, not a single-episode smoke defect.

---

## 2. Final Trajectory Reconstruction (Frames `35..49`)

*Disclosure: `op`, `err`, `ex`, `ey`, `vsim`, `vfd_y`, `|vxy|`, and `mqe` (`max|q_target-q|`) are **directly recorded** from HDF5. `pvc_y` (`_prev_v_cmd_xy`), `vcmd_y`, `|ac|`, `dz`, `st`, and `clip` are **offline-reconstructed** via deterministic controller replay.*

| `f` | `t` | `op` (rec) | `err` (mm) | `ex` (mm) | `ey` (mm) | `|vxy|` | `vsim_y` (rec) | `vfd_y` (rec) | `pvc_y` (rep) | `vcmd_y` (rep) | `|ac|` (rep) | `dz` (rep) | `mqe` (rec) | State (rep) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `35` | `1.80` | `0` | `32.63` | `+0.63` | `-32.63` | `0.0249` | `-0.0235` | `-0.0235` | `-0.1467` | `-0.1467` | `0.00` | `0.0000` | `0.0319` | `XY_APPROACH` |
| `38` | `1.95` | `0` | `28.05` | `+1.61` | `-28.00` | `0.0372` | `-0.0363` | `-0.0363` | `-0.1465` | `-0.1463` | `0.41` | `0.0000` | `0.0319` | `XY_APPROACH` |
| `40` | `2.05` | `0` | `24.18` | `+1.96` | `-24.10` | `0.0419` | `-0.0417` | `-0.0418` | `-0.1461` | `-0.1461` | `0.02` | `0.0000` | `0.0320` | `XY_APPROACH` |
| `42` | `2.15` | `0` | `19.64` | `+1.32` | `-19.59` | `0.0495` | `-0.0487` | `-0.0489` | `-0.1463` | `-0.1307` | `1.59` | `0.0000` | `0.0319` | `XY_APPROACH` |
| `44` | `2.25` | `0` | `14.30` | `+0.89` | `-14.27` | `0.0578` | `-0.0578` | `-0.0580` | `-0.1102` | `-0.0878` | `2.24` | `0.0000` | `0.0314` | `XY_APPROACH` |
| `45` | `2.30` | `0` | `11.29` | `+0.97` | `-11.25` | `0.0629` | `-0.0629` | `-0.0632` | `-0.0878` | `-0.0635` | `2.44` | `0.0000` | `0.0312` | `XY_APPROACH` |
| `46` | `2.35` | `0` | `8.03` | `+1.15` | `-7.95` | `0.0691` | `-0.0691` | `-0.0693` | `-0.0635` | `-0.0368` | `2.68` | `0.0000` | `0.0308` | `XY_APPROACH` |
| `47` | `2.40` | `0` | `4.50` | `+1.28` | `-4.31` | `0.0763` | `-0.0763` | `-0.0764` | `-0.0368` | `-0.0072` | `2.96` | `0.0000` | `0.0281` | `XY_APPROACH` |
| `48` | `2.45` | `1` | **`1.29`** | `+1.25` | `-0.31` | **`0.0840`** | **`-0.0839`** | `-0.0840` | `-0.0072` | **`+0.0000`** | `0.73` | **`0.0000`** | `0.0235` | `SAFE_HOVER` |
| `49` | `2.50` | `4` | `4.21` | `+1.04` | `+4.09` | **`0.0919`** | **`-0.0917`** | `-0.0880` | `+0.0000` | `+0.0000` | `0.00` | `0.0000` | `0.0170` | `TERMINAL` |

---

## 3. Fine-Alignment Failure & Y-Reversal Analysis

- **Y-Direction Reversals (`|v_sim_y| > 0.005 m/s`):** All `4` reversals occurred during **initial approach** (`f=03`, `f=10`, `f=17`, `f=33`). **Zero** reversals occurred during final convergence (`f=34..49`).
- **Confirmed Primary Cause — Stored `q_ref` PD Lead / Joint Tracking Lag (~0.35–0.45 s):**
  - Between `f=42` and `f=48`, the sign-aware braking controller smoothly reduced `vcmd_y` from **`-0.1307 m/s` to `0.0000 m/s`** with **zero** acceleration saturation (`|ac| <= 2.96 < 3.5 m/s²`) and **zero** clipping (`clip=[]`).
  - However, because `mqe` (`max|q_target - q|`) remained elevated (`0.0319 -> 0.0281 -> 0.0235 -> 0.0170 rad`), physical `vsim_y` **continued accelerating** from **`-0.0487 m/s` (`f=42`) to `-0.0917 m/s` (`f=49`)** even after `vcmd_y` reached `0.0000 m/s` at `f=48`.
- **Confirmed Secondary Cause — `250`-Step (`2.50 s`) Horizon Ended at Crossing:** At `f=48` (`t = 2.45 s`), the peg tip crossed `1.29 mm` (`ey = -0.31 mm`) for the first time with `|vxy| = 0.0840 m/s`, leaving only `1` frame before `TERMINAL` (`f=49`).

---

## 4. Braking Controller & 5. `SAFE_HOVER` Gate Audit

- **Sign-Aware Braking:** Verified working cleanly across `f=35..49` — monotonic deceleration `-0.1467 -> -0.0072 -> +0.0000 m/s`, zero wrong-sign continuation, zero acceleration saturation (`|ac| <= 2.96 m/s²`), zero sign chatter.
- **`SAFE_HOVER` Lateral-Speed Gate (`0.03 m/s`, `0.005 m/s` hysteresis):** Worked **exactly as intended** — held `dz = 0.0` at `f=48` because `|vxy| = 0.0840 m/s > 0.03 m/s`. Hysteresis was **not** the blocker (the arm never dropped below `0.03 m/s` while inside `<= 4.00 mm`).

---

## 6. Shutdown & Execution Audit (`collection_progress.json`)

- `hdf5_serialization_complete`: `t = 10.391 s` (completed **before** `simulation_shutdown` started at `t = 10.401 s`).
- `simulation_shutdown_timeout`: `t = 25.422 s` (`15.007 s` bounded timeout on `sim.stop()/simulation_app.close()`).
- `episode_validation_complete` / `manifest_creation_complete` / `artifact_persistence`: `t = 25.528–25.730 s` (`returncode = 0`, `verification_status = PASS`).
- **Assessment:** Artifact serialization and persistence completed safely, **but** `shutdown_timed_out = true` means simulator shutdown itself is **not** a clean exit (`sim.stop()/simulation_app.close()` continues to hang past `15.0 s`).

---

## 7. Confirmed Root Cause vs. Hypotheses

- **Confirmed:**
  1. Sign-aware braking eliminated Smoke-17's wrong-sign velocity continuation.
  2. Physical `vsim_y` lagged `vcmd_y` by ~0.35–0.45 s due to stored `q_ref` PD lead (`0.0319 -> 0.0170 rad`), carrying the peg tip past `1.29 mm` at `|vxy| = 0.0840–0.0919 m/s`.
  3. The `250`-step (`2.50 s`) horizon ended at `t = 2.50 s` right after entering `SAFE_HOVER` at `f=48`.
- **Unverified Hypothesis:** Whether simply extending the episode horizon (e.g. `250 -> 400` steps = `4.00 s`) allows the stored PD lead to bleed down and settle `< 0.2925 mm` inside `SAFE_HOVER` in live PhysX without additional damping.

---

## 8. Minimal Proposed Remediation (Not Yet Applied)

1. **Evidence-based horizon extension proposal (for owner review):** Increase diagnostic horizon from `250` to `400` steps (`4.00 s`) on the next single live preflight so the arm has `~1.5 s` after reaching `1.29 mm` (`t = 2.45 s`) to bleed off `0.0917 m/s` and settle under `0.03 m/s` / `0.2925 mm`.
2. **Optional isolated follow-up (if `400` steps still overshoots):** Damp `q_ref` toward `q_curr` during active braking (`|v_cmd| < |vel_xy|`) so stored PD lead cannot accelerate the arm while `v_cmd -> 0`.
3. **All frozen invariants preserved unchanged** (`kp=7.5`, `kv=0.35`, `k_null=1.5`, sign-aware braking, `0.03 m/s` hover gate, `3.5 m/s²`, geometry, thresholds, peg-tip Jacobian, GRU SHA-256 `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`).

---

## 9. Regression Validation & Recommendation

- `test_smoke19_remediation.py`: **`5 passed in 2.02s`** (exit code `0`)
- Full `Research-003/tests` suite: **`349 passed, 3 skipped in 16.99s`** (exit code `0`)
- `git diff --check`: clean (exit code `0`)
- **Recommendation:** **`GO_FOR_LIVE_PREFLIGHT`** — Ready for owner review and separate live preflight (e.g., `400`-step bounded diagnostic). Stopped; no live jobs launched.
