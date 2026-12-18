# PROBE-1 EXP-001 — Smoke-10 Live Validation Report

**Validation Decision:** **PASS**  
**Job ID:** `phase043-modal-smoke-10`  
**FunctionCall ID:** `fc-01MA4ZYYRX179GZCFRP4RFFKGD`  
**Commit:** `286f47b` (`research/probe1-exp001-smoke04-remediation`)  
**Modal Image:** `im-wL9XuJayzChwRHFFcTmd43` (with local `Research-003` mounted at `/workspace/horos-probe-1/Research-003`)  
**Mode:** Physics-only (`headless=True`, `enable_cameras=False`, `ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`)  

---

## 1. Execution & Persistence Summary

| Field | Observed Value |
|---|---|
| `returncode` | `0` |
| `elapsed_seconds` | `27.137` |
| `timed_out` | `false` |
| `episodes_collected` | `1` |
| `collection_status` | `COMPLETE` |
| `dataset_valid` | `true` |
| `artifact_persistence.verification_status` | `PASS` |
| `collection_manifest.json` SHA-256 | `ff952559b4f15fa24eba774be695457b2565498961052d68873707132fa8bdd1` |
| `collection_manifest.json` size | `3943` bytes |
| `shutdown_duration_seconds` | `15.007` (`shutdown_timed_out: true`, bounded cleanly after persistence) |

---

## 2. Diagnostic Episode Trajectory (`ep_pilot_0000.h5`)

- **Episode Outcome:** `FAILED`
- **Termination Reason:** `horizon_reached_no_insertion` (honest outcome for a `0.50 s` / `50`-step episode; zero false `high_contact_jam`)
- **Filtered Peg-Wall Contact Force (`|F|`):** `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` N
- **Max Joint Velocity (`max|dq|`):** `1.7210 rad/s` (bounded within Franka `2.175 rad/s` limit)
- **Controller Modes:** `[0, 0, 0, 1, 1, 1, 1, 1, 1, 4]` (`approach` -> `alignment` -> `terminal`; zero false `recovery`)

### Frame-by-Frame Progression (`20 Hz`, `10` frames over `0.50 s`)

- `ee_x` (m): `[0.3414, 0.3435, 0.3458, 0.3503, 0.3591, 0.3731, 0.3924, 0.4159, 0.4404, 0.4640]` (monotonic `+X` motion toward `+0.500 m`)
- `ee_z` (m): `[0.3638, 0.3635, 0.3614, 0.3576, 0.3521, 0.3458, 0.3394, 0.3334, 0.3278, 0.3228]` (monotonic `-Z` descent toward hole)
- `obj_x` (m): `[0.3405, 0.3433, 0.3456, 0.3499, 0.3583, 0.3722, 0.3921, 0.4167, 0.4433, 0.4692]`
- `err_xy` (m): `[0.1586, 0.1565, 0.1543, 0.1498, 0.1411, 0.1271, 0.1076, 0.0844, 0.0621, 0.0449]` (radial error reduced monotonically from `15.86 cm` to `4.49 cm`)

---

## 3. Acceptance Criteria Evaluation (A–E)

| Criterion | Result | Evidence |
|---|---|---|
| **A. Contact sensing** | **PASS** | Free-air filtered peg-wall contact force `|F| = 0.0 N` across all 10 frames (no false `37–41 kN` gripper coupling force). |
| **B. End-effector movement** | **PASS** | `ee_x` moved monotonically `+X` (`0.3414 m -> 0.4640 m` toward `+0.500 m`); `obj_x` moved `0.3405 m -> 0.4692 m`; `err_xy` decreased monotonically `15.86 cm -> 4.49 cm`. |
| **C. Controller stability** | **PASS** | `max|dq| = 1.7210 rad/s` (within `2.175 rad/s`), smooth `-Z` descent (`0.3638 m -> 0.3228 m`), zero gravity droop, zero singularity rejections. |
| **D. Operational behavior** | **PASS** | `modes = [0, 0, 0, 1, 1, 1, 1, 1, 1, 4]` (`approach` -> `alignment` -> `terminal`), `termination_reason = horizon_reached_no_insertion`, zero false `high_contact_jam` or `recovery`. |
| **E. Reproducibility** | **PASS** | Commit `286f47b`, image `im-wL9XuJayzChwRHFFcTmd43`, job `phase043-modal-smoke-10`, `fc-01MA4ZYYRX179GZCFRP4RFFKGD`, manifest SHA-256 `ff952559b4f15fa24eba774be695457b2565498961052d68873707132fa8bdd1`. |

---

## 4. Next Recommended Action (Requires Owner Authorization)

Because `smoke-10` closed `11.37 cm` of the `15.86 cm` radial gap in `0.50 s` (`50` control steps), we recommend authorizing a controlled **Pilot-03** run with an episode horizon of **`200–250` control steps (`2.0–2.5 s` at `100 Hz` / `40–50` observation frames at `20 Hz`)** so the peg completes approach to `(0.500, 0.000, 0.035)` and exercises contact, insertion, and recovery transitions for the frozen `10+10` GRU world-model baseline.
