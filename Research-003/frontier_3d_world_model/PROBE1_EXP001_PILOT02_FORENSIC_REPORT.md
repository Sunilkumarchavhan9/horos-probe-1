# PROBE-1-EXP-001 — Pilot-02 Forensic Analysis Report

**Dataset Analyzed:** `phase043-modal-pilot-02` (`12 / 12` episodes, `validate_probe1_dataset.py` → `VALID`, `8` train / `2` val / `2` test, `20 Hz` observations / `100 Hz` control subactions, `0.50 s` per episode).  
**Analysis Budget:** `$0.00` (offline read-only inspection; original HDF5s and SHA-256 manifests unmodified).

---

## 1. Per-Episode Trajectory Diagnostics (`ep_pilot_0000` – `ep_pilot_0011`)

All 12 episodes were inspected directly from `Research-003/experiments/phase043_modal_pilot_02_artifacts/episodes/*.h5`. Hole center is `(0.500, 0.000, 0.035)` m.

| Episode | Mass (kg) | Friction $(\mu_s, \mu_d)$ | Target Align (m) | `ee0_x -> ee1_x` (m) | `obj_z` (m) | `obj_xy_err` (m) | `|F|` Range (N) | Modes (`t=0.05..0.50s`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `ep_pilot_0000` | 0.25 | (0.30, 0.25) | (0.000, 0.0) | 0.3367 → 0.1922 | 0.2230 → 0.0459 | 0.1661 → 0.4043 | 36,974 – 37,638 | `[4]*10` |
| `ep_pilot_0001` | 0.25 | (0.30, 0.25) | (0.004, 0.0) | 0.3370 → 0.1885 | 0.2233 → 0.0476 | 0.1614 → 0.4046 | 36,959 – 37,593 | `[4]*10` |
| `ep_pilot_0002` | 0.25 | (0.50, 0.45) | (0.000, 0.0) | 0.3370 → 0.1924 | 0.2233 → 0.0479 | 0.1655 → 0.4045 | 36,921 – 37,643 | `[4]*10` |
| `ep_pilot_0003` | 0.25 | (0.50, 0.45) | (0.004, 0.0) | 0.3369 → 0.1897 | 0.2229 → 0.0454 | 0.1617 → 0.4044 | 36,912 – 37,573 | `[4]*10` |
| `ep_pilot_0004` | 0.35 | (0.30, 0.25) | (0.000, 0.0) | 0.3370 → 0.1924 | 0.2232 → 0.0423 | 0.1655 → 0.4038 | 38,359 – 39,050 | `[4]*10` |
| `ep_pilot_0005` | 0.35 | (0.30, 0.25) | (0.004, 0.0) | 0.3370 → 0.1905 | 0.2230 → 0.0403 | 0.1617 → 0.4036 | 38,317 – 39,057 | `[4]*10` |
| `ep_pilot_0006` | 0.35 | (0.50, 0.45) | (0.000, 0.0) | 0.3370 → 0.1923 | 0.2233 → 0.0471 | 0.1656 → 0.4045 | 38,303 – 39,001 | `[4]*10` |
| `ep_pilot_0007` | 0.35 | (0.50, 0.45) | (0.004, 0.0) | 0.3371 → 0.1906 | 0.2233 → 0.0434 | 0.1614 → 0.4039 | 38,291 – 38,972 | `[4]*10` |
| `ep_pilot_0008` | 0.50 | (0.30, 0.25) | (0.000, 0.0) | 0.3370 → 0.1939 | 0.2230 → 0.0382 | 0.1655 → 0.4030 | 40,050 – 40,827 | `[4]*10` |
| `ep_pilot_0009` | 0.50 | (0.30, 0.25) | (0.004, 0.0) | 0.3372 → 0.1918 | 0.2233 → 0.0358 | 0.1612 → 0.4031 | 40,004 – 40,761 | `[4]*10` |
| `ep_pilot_0010` | 0.50 | (0.50, 0.45) | (0.000, 0.0) | 0.3371 → 0.1937 | 0.2231 → 0.0404 | 0.1653 → 0.4036 | 40,034 – 40,780 | `[4]*10` |
| `ep_pilot_0011` | 0.50 | (0.50, 0.45) | (0.004, 0.0) | 0.3371 → 0.1922 | 0.2230 → 0.0372 | 0.1613 → 0.4032 | 39,973 – 40,713 | `[4]*10` |

**Cross-Configuration Comparison:**
- Across all 12 configs, `|F|` scales monotonically with peg mass (`~37.2 kN` @ `0.25 kg`, `~38.6 kN` @ `0.35 kg`, `~40.3 kN` @ `0.50 kg`) **starting at `t = 0.05s` while `obj_z ≈ 0.223 m` (18.8 cm above the hole)**.
- Every episode had `ce = [1]*10` and `modes = [4]*10` (`recovery`), and moved **away** from the hole (`obj_xy_err`: `0.161–0.166 m` → `0.403–0.405 m`; `max|dq| ≈ 2.10–2.15 rad/s`).

---

## 2. Root-Cause & Hypothesis Assessment

1. **Contact forces are being interpreted incorrectly — CONFIRMED PRIMARY ROOT CAUSE:**
   - `trajectory_collector.py` reads `scene["peg_contact_sensor"].data.net_forces_w[0, 0]` (unfiltered total contact/reaction force on the `Peg` body, which reflects `panda_hand` / `FixedJoint` / peg coupling forces of `37–41 kN` in free air) instead of `force_matrix_w` (forces filtered against `HoleFixture/wall_*` defined in `build_contact_sensor_filter_paths()`).
2. **The controller does not generate a meaningful approach trajectory — CONFIRMED SECONDARY CONSEQUENCE:**
   - Because `|F| ≈ 37–41 kN > 25.0 N` at step 0, `FrankaPegInHoleController.compute_safe_action()` immediately triggers `stage = "recovery"` (`operational_mode = 4`) on every single step, never executing `approach` (`0`), `alignment` (`1`), `contact` (`2`), or `insertion` (`3`).
3. **The episode terminates before insertion can occur — CONFIRMED:**
   - Even without the `recovery` trap, `50` control steps (`0.50 s`) is too short to travel `0.166 m` horizontally + `0.188 m` vertically from Franka home `(0.337, 0.0, 0.356)` to `(0.500, 0.0, 0.035)` under bounded `dx_ee` steps (`<= 0.004–0.005 m` per 10 ms).
4. **High-contact termination threshold (`25.0 N`) too aggressive — NOT THE CAUSE:**
   - `25.0 N` is reasonable for true peg-hole jamming; the failure was feeding a `~38 kN` unfiltered non-hole reaction force into a `25.0 N` hole-contact threshold.
5. **Peg/hole geometry or alignment incorrect — REFUTED:**
   - `verify_effective_simulator_config()` passed on all 12 episodes (`peg_radius=0.010 m`, `hole_radius=0.01045 m`, `FixedJoint` alignment verified).

---

## 3. Temporal-Horizon Analysis (`10` Observation Frames / Episode)

A causal window requires `history_len + horizon` observation frames:

| Configuration | Required Frames | Usable Windows / Ep (on 10-frame Pilot-02) | Total Windows (`8 / 2 / 2` Split) |
|---|---:|---:|---:|
| **Frozen Baseline** (`history_len=10, horizon=10`) | 20 | **0** | **0 / 0 / 0** (Cannot train) |
| **Short Diagnostic** (`history_len=4, horizon=4`) | 8 | 3 | 24 / 6 / 6 (36 total) |
| **Longer Episode (`20` frames = `100` ctrl steps = `1.0 s`)** | 20 | 1 | 8 / 2 / 2 |
| **Recommended Episode (`40` frames = `200` ctrl steps = `2.0 s`)** | 20 | 21 | 168 / 42 / 42 (252 total) |

---

## 4. Dataset Usefulness Assessment (`pilot-02`)

- **One-step / Multi-step physical dynamics prediction (`H=1..4`):** Technically runnable only with a non-frozen short diagnostic window (`history_len=4, horizon=4`), **but scientifically unrepresentative** because all 12 episodes are stuck in `recovery` mode retracting away from the hole.
- **Contact-state prediction:** **Not supported** (`ce = [1]*10` everywhere due to unfiltered `net_forces_w` artifact; zero pre-contact vs contact transitions).
- **Failure / Success-vs-Failure classification:** **Not supported** (`12/12` `FAILED` `high_contact_jam`, `0` `SUCCESS`).
- **Online context adaptation:** Technically runnable on short windows, **but scientifically meaningless** until trajectories exhibit genuine approach, hole contact, and insertion dynamics.
- **Explicit Recommendation:** **Do NOT run baseline world-model training on `pilot-02`.** Fix the contact sensor (`force_matrix_w`) and episode horizon first, then collect a valid pilot where both `approach`/`contact`/`insertion` and `SUCCESS`/`FAILED` outcomes occur.

---

## 5. Proposed Revised EXP-001 Collection Specification

1. **Contact Sensor Fix (`trajectory_collector.py`):** Read `force_matrix_w` (filtered against `HoleFixture/wall_*` via `filter_prim_paths_expr`) for peg-to-hole contact, falling back to `net_forces_w` only if `force_matrix_w` is unavailable **and** explicitly flagged; verify `|F| ≈ 0.0 N` in free air (`obj_z > 0.08 m`).
2. **Episode Horizon (`EpisodeCollectionSpec`):** Increase `num_steps` from `50` (`0.50 s`, `10` frames) to **`200`–`250` control steps** (`2.0–2.5 s` at `100 Hz` → **`40–50` observation frames at `20 Hz`**), enabling `history_len=10, horizon=10` (`21–31` windows/ep) without changing the frozen GRU config.
3. **Start Pose & Approach:** Start Franka closer above the hole (or allow `2.0–2.5 s` approach) so `approach (0)` → `alignment (1)` → `contact (2)` → `insertion (3)` transitions occur naturally and produce both `SUCCESS` (`insertion_completed` on nominal alignment) and `FAILED` (`contact_without_insertion` / `high_contact_jam` on misaligned/high-friction configs).
4. **Proposed Metrics for Next Pilot (`pilot-03`):** Outcome diversity (`SUCCESS` + `FAILED`), non-zero contact transition rate (`0 → 1` at hole entry), `mode` coverage (`0, 1, 2, 3, 4`), free-air `|F| < 0.5 N`, and `>= 20` `20 Hz` frames per episode.
