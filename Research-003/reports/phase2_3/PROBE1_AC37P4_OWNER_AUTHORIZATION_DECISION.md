# HOROS PROBE-1 — AC.37P4 Owner Authorization Decision

**Date:** 2027-01-02  
**Final Status:** **`AWAITING_OWNER_AUTHORIZATION`**  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`  
**Live Activity / Spend:** Zero Modal launches, zero GPU allocations, zero live RPC, zero commits/pushes, **`$0.00` spent**.

## 1. Corrected Classification (Replaces Prior `BLOCKED_BY_SENSOR_MEASUREMENT_FAILURE`)
No live sensor measurement failed — **no live measurement was executed**.
| Dimension | Status | Evidence |
|---|---|---|
| Pre-launch validation | **PASS** | Git HEAD `03f72619...`, all source/config SHA-256 hashes verified, `7 / 7` AC.37P4 reports inspected |
| Offline sensor validation | **PASS** | `contact_sensor_ac37p3.py` (`2F1C9AD7...`), full `Research-003` suite `703 passed, 8 skipped in 67.26s` |
| Live sensor measurement | **NOT EXECUTED** | Zero live `force_matrix_w` / `friction_forces_w` runs performed |
| Owner authorization | **NOT GRANTED** | Manifest `phase23ac37p3_sensor_only_auth_manifest_inactive.json` (`8ED8BE25...`) remains `"authorized": false` |

## 2. Exact Proposed Single-Run Authorization Scope
- **Diagnostic ID:** `phase23ac37p3-sensor-fixture-01`
- **Scope:** **`SENSOR_FIXTURE_ONLY`** (`0` Franka robot control, `0` peg insertion, `0` training, `0` checkpoint creation, `0` dataset persistence)
- **Modal Image:** `im-wL9XuJayzChwRHFFcTmd43` *(existing image only — no rebuild, no fallback)*
- **GPU:** `1 × NVIDIA L40S`
- **Runtime / Timeouts:** `300 s` max duration, `180 s` startup, `15.0 s` shutdown (owner-thread Strategy B, `call_sim_ctx_stop=False`)
- **Retries:** `0`
- **Client-side Spend Guard:** **`$0.25 USD`** *(est. `< $0.05 USD`; not a hard server-side billing cap)*
- **Artifact Capture:** Pre-shutdown atomic write + `fsync()` + canonical SHA-256 before `sim_app.close()` (ephemeral `/tmp` → returned via RPC; zero dataset writes)

## 3. Expected Scientific Evidence Upon Execution
1. Live verification of Isaac Lab `2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`) `track_friction_forces=True` and `friction_forces_w` availability under Isaac Sim `5.1.0`.
2. Raw `500 Hz` normal (`force_matrix_w`) + friction (`friction_forces_w`) + resultant linear force vectors across the 4 named wall filters (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`).
3. Analytical agreement checks for the 6 isolated rigid-body fixture cases (no contact, static normal load, external normal load, tangential friction, separation, multi-wall attribution).
4. Verified `returncode = 0`, `0` active Modal containers, and independently verified pre-close artifact SHA-256.

## 4. Exact Remaining Blocker
Explicit owner approval authorizing this single `SENSOR_FIXTURE_ONLY` execution bound to manifest SHA-256 `8ED8BE258556CA9E3DE4372DCFF435E051EFA98EF52BBD376B6DC9E2FD6A12E7`.

Stopping here. Do not execute until explicitly authorized.
