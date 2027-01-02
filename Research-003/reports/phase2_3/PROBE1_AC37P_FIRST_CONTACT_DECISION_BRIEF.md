# HOROS PROBE-1 — AC.37P First-Contact Decision Brief

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_OWNER_PARAMETER_DECISIONS`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`  
**Live Activity / Spend:** Zero Modal launches, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

---

## 1. Executive Readiness Assessment
- **Infrastructure & Lifecycle:** **READY.** `AC.36` verified live on Modal `1 × NVIDIA L40S` (`im-wL9XuJayzChwRHFFcTmd43`, Isaac Sim `5.1.0`, owner-thread Strategy B `sim_app.close()` exited in `< 1.0 s`, `returncode=0`, `0` active containers, est. `~$0.0072 USD`).
- **Pre-Shutdown Artifact Capture:** **READY (offline verified).** `phase23ac37_pre_shutdown_capture.py` (`69A6FB6D...`) guarantees atomic write, `flush()`, `os.fsync()`, canonical SHA-256, and outer-supervisor marker **before** `sim_app.close()`.
- **Controller & Safety Guards:** **READY (offline verified).** `franka_contact_touch_diagnostic_ac32s.py` (`118BAA04...`) enforces `AC33R-D1`–`D3`. Full `Research-003` regression: **`696 passed, 8 skipped in 50.95s`**.
- **Only Remaining Blocker:** **0 / 14 owner-approved engineering parameters** in `phase23ac37_first_contact_review_01.json` (`8022CA3A...`).

---

## 2. Fourteen-Parameter Decision Matrix (`franka_contact_touch_diagnostic_ac32s.py`)

**Classification Key:**
- **A** = Mandatory owner safety/control decision before first contact run.
- **B** = Can be anchored directly to verified geometry / sensor / timing specs (still requires owner sign-off).
- **C** = Requires additional engineering/empirical evidence (not resolved offline).
- **D** = Measurable/refinable during a separately authorized experiment without weakening safety guards.

| # | Parameter Key | Unit | Class | Source Validator | Verified Geometry / Telemetry Evidence | Safety Implication | Confidence / Uncertainty | Approval |
|---|---|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `N` | **A, C** | `_require_positive_float` | AC.31 no-contact noise floor = `0.0 N` (`0/1,300`); **under-load** floor untested; `ep01` nonzero starts `> 0.5 N` (`69` frames ≥ `0.5 N`) | Too low: false contact; too high: missed touch | Low-medium (under-load untested) | `UNAPPROVED` |
| 2 | `abort_force_threshold_n` | `N` | **A, C** | `> contact_force_threshold_n` | Historical `ep01` spikes: `496.85 N` (at `-0.0989 m/s`), `52.165 N` (`-0.0395 m/s`), `38.337 N` (`-0.0229 m/s`). **`496.85 N` is NOT a safe limit.** | Too high: excessive impulse/damage | Medium (no hardware load-cell rating in repo) | `UNAPPROVED` |
| 3 | `descent_velocity_m_s` | `m/s` | **A, C** | `_require_positive_float` | Direct velocity-force link observed in `ep01` (`-0.0989 → 496.85 N` vs `-0.0229 → 38.34 N`) | Directly governs impact energy | Medium (3 historical points) | `UNAPPROVED` |
| 4 | `max_descent_velocity_m_s` | `m/s` | **A** | `>= descent_velocity_m_s` | Upper clamp preventing velocity overshoot above commanded descent | Prevents velocity runaway | High (structural clamp) | `UNAPPROVED` |
| 5 | `descent_acceleration_limit_m_s2` | `m/s^2` | **A, D** | `_require_positive_float` | Controls ramp smoothness into `descent_velocity_m_s` | Limits jerk/transient at descent start | Medium | `UNAPPROVED` |
| 6 | `descent_step_limit_m` | `m` | **A** | `_require_positive_float` | Hard per-tick displacement cap independent of `dt` (legacy `0.001 m` at `100 Hz` = `0.10 m/s`!) | Prevents large single-step jump | High (exact arithmetic) | `UNAPPROVED` |
| 7 | `max_descent_duration_s` | `s` | **A** | `_require_positive_float` | Primary time-based descent timeout (`AC.32S` invariant across frequencies) | Prevents indefinite descent | High | `UNAPPROVED` |
| 8 | `max_descent_steps` | `steps` | **A** | `_require_positive_int` | Secondary step-count cap at authoritative `100 Hz` (`0.010 s/step`) | Hard upper bound on run length | High | `UNAPPROVED` |
| 9 | `contact_hold_duration_s` | `s` | **A, D** | `_require_positive_float` | Time-based dwell after contact detection to sample `500 Hz` steady force | Bounds loading duration | Medium | `UNAPPROVED` |
| 10 | `retract_velocity_m_s` | `m/s` | **A** | `_require_positive_float` | Controlled upward separation after hold or abort | Prevents violent snap-back | High | `UNAPPROVED` |
| 11 | `retract_clearance_m` | `m` | **B** | `_require_nonneg_float` | Rim altitude `z = 0.035 m`; AC.31 safe hover `0.040 m`, fine hover `0.008 m` | Safe post-touch separation | High (verified geometry) | `UNAPPROVED` |
| 12 | `max_below_rim_m` | `m` | **A, B** | `_require_nonneg_float` | Verified hole rim `z = 0.035 m`, radial clearance `0.45 mm` (`10.45 mm - 10.00 mm`) | Caps maximum penetration below rim | High (verified geometry) | `UNAPPROVED` |
| 13 | `descent_requires_fine_alignment` | `bool` | **A, B** | `_require_bool` | AC.31 achieved `min radial_err = 0.865 mm`, whereas `fine_alignment_threshold_m = 0.2925 mm` (`0.65 × 0.45 mm`)! **Important tension:** if `True`, AC.31's `0.865 mm` min error would block descent unless alignment improves! | Prevents off-center rim strike if `True` | High (exact geometry finding) | `UNAPPROVED` |
| 14 | `max_dt_jump_ratio` | `ratio` | **B** | `> 1.0` | Authoritative `control_dt_s = 0.010 s` (`100 Hz`), `physics_dt_s = 0.002 s` (`500 Hz`) | Rejects simulator timestep spikes | High (verified timing) | `UNAPPROVED` |

---

## 3. Evidence-Supported Notes (No Values Invented or Approved)
- **Critical Finding on #13 (`descent_requires_fine_alignment`):** Because `hole_radius_m - peg_radius_m = 0.00045 m` (`0.45 mm`), `fine_alignment_threshold_m` is **`0.0002925 m` (`0.2925 mm`)**. AC.31's best live radial error was **`0.865 mm`**, which is **3× larger** than `fine_alignment_threshold_m`. If the owner sets `descent_requires_fine_alignment = True`, the first contact run will intentionally strike/stop cleanly at alignment (no descent) — if the scientific goal is specifically to touch the **rim**, setting `False` (with bounded slow descent) or verifying alignment convergence first must be an explicit owner decision.
- **Critical Finding on #1–#3 (Force & Velocity):** The repo contains no hardware load-cell rating or live under-load force calibration. Any initial choice for `contact_force_threshold_n`, `abort_force_threshold_n`, and `descent_velocity_m_s` must be explicitly chosen conservatively by the owner.

---

## 4. Unresolved Engineering Questions
1. Should the first live contact test target **rim touch** (`descent_requires_fine_alignment = False` or looser gate) to validate `force_matrix_w` under load?
2. Which exact Python entrypoint will wire `capture_before_shutdown()` (`phase23ac37_pre_shutdown_capture.py`) into the Modal live run? *(Currently implemented and tested standalone, not yet wired into `phase23p_single_episode_collector.py`.)*

---

## 5. Smallest Scientifically Meaningful First Contact Experiment
- **One controlled episode** using `AC.32S` + `AC.37` pre-shutdown capture + `AC.36` owner-thread Strategy B shutdown (`im-wL9XuJayzChwRHFFcTmd43`, `1 × L40S`, `500 Hz` physics / `100 Hz` control / `20 Hz` obs, `retries=0`, `$1.00` client-side spend guard).
- **Required measurements:** actual contact detection, `500 Hz` `force_matrix_w` (4 wall filters), peak force, per-axis force, contact duration, force-time integral, peg-tip position & orientation, contact timing, controller response, and retraction outcome.
- **Success criteria:** pre-close artifact SHA-256 valid + `returncode=0` + `0` active containers + complete `5/5` substep records per control step + sustained contact force correlated with peg-rim proximity + safe retraction to approved clearance.
- **Failure criteria:** missing/corrupt/non-finite `500 Hz` telemetry, invalid orientation, force ≥ approved abort limit, depth > approved limit, timeout, nonzero exit, or leaked container.

---

## 6. Reproducibility & Verified Hashes
| Component | SHA-256 |
|---|---|
| `franka_contact_touch_diagnostic_ac32s.py` | `118BAA048377605A014EE4261D6786A2691AF7F579DB9A67A6AFFB411AA64029` |
| `phase21_episode_collector.py` | `AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C` |
| `phase23ac37_pre_shutdown_capture.py` | `69A6FB6D8D5E382E7555893B0392EC64744CC97D9F3794C5FDEF0D7F172B57BF` |
| `phase23ac37_first_contact_review_01.json` | `8022CA3A764E71EA09555FAAD4C1AFA562145CD22742F16EB4B2AF2907201956` |

- **Simulator / Image:** Isaac Sim `5.1.0`, `im-wL9XuJayzChwRHFFcTmd43` (`1 × L40S`)
- **Geometry:** `peg_radius_m = 0.010 m`, `hole_radius_m = 0.01045 m`, `hole_rim_altitude_m = 0.035 m`
- **Limits:** `900 s` max runtime, `300 s` startup, `15.0 s` shutdown, `retries=0`, `$1.00` client-side spend guard

---

## 7. Exact Remaining Blockers & Recommended Next Action
1. **Owner supplies explicit values for all 14 parameters** (including resolving the `descent_requires_fine_alignment` tension above).
2. Wire `capture_before_shutdown()` into the single-use live contact runner wrapper.
3. Freeze the final executable config SHA-256 and issue a **separate single-run owner authorization** before launching.
