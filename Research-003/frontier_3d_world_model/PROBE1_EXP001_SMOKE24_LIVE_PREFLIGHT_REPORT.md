# PROBE-1 EXP-001 — Smoke-24 Live Preflight Audit Report

**Recommendation:** **`GO_FOR_OWNER_AUTHORIZATION`**  
*(Offline preflight audit and telemetry-only instrumentation; no Modal job launched, no live Isaac Sim, no paid compute, no training, and no Pilot-03 executed.)*

---

## 1. Repository Integrity

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation`
- **Base HEAD:** `e5e5836eac9d02c78e06e8e6bede646ee53709f3` (Smoke-23 report)
- **Preserved Unrelated Working-Tree Changes:** `M Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE16B_CONTROL_BANDWIDTH_REPORT.md` (1 leading space on line 1) and untracked `Research-002/experiments/...` / `Research-003/experiments/...` directories.

---

## 2. `q_ref_braking_decay = 0.80` Implementation Mathematics

- **Execution Frequency:** Applied **once** per controller update at `100 Hz` (`dt = 0.01 s`).
- **Parameter Type:** **Per-step multiplier** (`0.80^N` over `N` consecutive braking steps), attenuated **relative to `q_current`**:
  `lag = self._q_ref - q_curr_arr -> lag = lag * 0.80 -> self._q_ref = q_curr_arr + clip(lag, -0.03, +0.03)`
- **Expected Attenuation Schedule at `100 Hz`:**

| Elapsed Duration | Steps (`N`) | Remaining Fraction (`0.80^N`) | Percent Attenuated |
|---:|---:|---:|---:|
| `50 ms` | `5` | `0.3277` | `67.23%` |
| `100 ms` | `10` | `0.1074` | `89.26%` |
| `150 ms` | `15` | `0.0352` | `96.48%` |
| `250 ms` | `25` | `0.0038` | `99.62%` |

- **Continuity & Bounds:** At maximum lag (`0.03 rad`), one step reduces lag by `0.006 rad` (`0.60 rad/s` equivalent rate, well within `FRANKA_MAX_JOINT_VEL_RAD_S = 2.175 rad/s`). All position, velocity, acceleration, and `±0.03 rad` lag limits remain strictly enforced.

---

## 3. Activation-Condition & Safety Audit

- **Complete Condition:** `xy_damping_active and (||vel_xy|| > 0.005) and (dot(v_cmd, vel_xy) < 0.8 * ||vel_xy||² or ||v_cmd|| < 0.8 * ||vel_xy||)`.
- **Verified Behavior:**
  - Inactive on step 0 (`first_step_init`), during `TERMINAL` / non-XY states (`xy_damping_inactive`), at low speed (`low_speed`), and during normal acceleration (`not_braking`).
  - No stale state across episodes (`reset()` clears `_q_ref`, `_prev_v_cmd_xy`, `_hover_descending`, `last_step_result`).
  - `nullspace_posture_gain_s1 = 1.5` and all frozen safety thresholds/geometry/Jacobian remain unchanged.

---

## 4. Telemetry-Only Persistence Additions

Added directly measured per-frame fields to `ControllerStepResult` (`franka_peginhole_controller.py`) and `episodes/<episode_id>_telemetry.json` sidecar (`trajectory_collector.py`, linked via `telemetry_path` in `collection_manifest.json`) — **zero controller behavior changes**:
- `q_ref_before_decay[7]`
- `q_ref_after_decay[7]`
- `q_ref_decay_active` (`bool`)
- `q_ref_decay_factor_applied` (`float`, `0.80` when active else `1.0`)
- `q_ref_decay_reason` (`str`)

---

## 5. Offline Regression Results

- **New Tests:** [test_smoke24_preflight.py](file:///c:/projects/horos-probe-1/Research-003/tests/test_smoke24_preflight.py) (`2 passed`).
- **Focused Smoke-18/19/22/23/24 Suites:** **`15 passed in 7.77s`** (exit code `0`).
- **Full `Research-003/tests` Suite:** **`356 passed, 3 skipped in 20.94s`** (exit code `0`).
- **`git diff --check`:** clean (exit code `0`).
- *Note:* Synthetic PD-lag plant results from Smoke-23 (`min = 0.149 mm`, `final = 3.400 mm`, decaying peaks `-6.51 -> +2.65 -> -1.89 mm`) do **not** establish live Isaac Sim performance.

---

## 6. Live Configuration, Cost Estimate & Shutdown Risk (Dry-Run Verified)

- **Job ID / Kind:** `phase043-modal-smoke-24` / `phase043_smoke_collection`
- **Episode Horizon:** `400` steps (`4.00 s`, directly comparable to Smoke-22)
- **GPU / Containers / Retries:** `1× NVIDIA L40S` (`32768 MiB` RAM) / `max_containers=1` / `retries=0`
- **Pinned Image:** `im-wL9XuJayzChwRHFFcTmd43`
- **Only Behavioral Change vs. Smoke-22:** `q_ref_braking_decay = 0.80` enabled (from committed Smoke-23).
- **Dry-Run (`phase043-modal-smoke-24`, no `--execute`):** `status=DRY_RUN_ONLY`, `gpu_provisioned=false`, `credits_spent=0.0`, `estimated_runtime_compute_cost_usd=$0.5852` (typical `~36 s` metered cost `~$0.03` based on Smoke-22).
- **Billing Disclosure:** **`max_spend_usd=$5.00` is a client-side estimate guard only and is NOT a guaranteed hard Modal billing cap.**
- **Shutdown Risk:** Known `15.007 s` bounded shutdown timeout may recur after HDF5/telemetry serialization finishes (`returncode = 0` in prior runs).

---

## 7. Recommendation

**`GO_FOR_OWNER_AUTHORIZATION`** — Ready for separate explicit owner authorization before launching `phase043-modal-smoke-24` (`400` steps). Stopped; no Modal job, live Isaac Sim, training, or Pilot-03 launched.
