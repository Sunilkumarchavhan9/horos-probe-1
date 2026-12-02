# P63.7 — HCTT-N and GR00T-G1 Track Blockers

**Base Commit:** `d356ce9` (`origin/main`)  
**Status:** Both tracks remain **`BLOCKED`** and strictly separated from HCTT-256.

---

## 1. HCTT-N Track (`BLOCKED`)

- **12D Action Contract:** Remains **`NOT_FROZEN`** (`D-06 = PENDING_HUMAN_SIGN_OFF`). Channels `6..10` (`[0.0, 25.0] N` preload, `[0.0, 1.0]` preferred vs `[-1.0, +1.0]` with post-inverse `contact_mask`) and Channel `11` (`[-10.0, +10.0] mm/s` tangential micro-probe velocity) are candidate specifications only.
- **Dataset Evidence:** `0 / 1,500` existing Stage 3 / Stage 3.5 episodes have `12D` actions or `21D` variable-contact topology labels; HCTT-256 datasets (`5D`/`6D` actions) cannot be padded or repurposed for HCTT-N.
- **Authorization:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`. No multi-$N$ simulator or dataset generation is authorized.

---

## 2. GR00T-G1 Track (`BLOCKED`)

- **Modality & Data Acquisition Requirements:** Requires `E1` visual-kinematic HDF5 acquisition (`29-DoF` / `26D` proprioception at `100 Hz` + `30 Hz` RGB, plus timestamp synchronization and base pose/depth reconciliation) followed by `E2` tactile humanoid simulation/hardware.
- **Missing Local Data Evidence:** `0` local `.h5` files exist in the repository; `tactile_sensor_arrays = false` and `wrist_force_torque = false`.
- **Prohibition on Synthetic RGB-Derived Tactile/Force Signals:** RGB frames do **not** observe subsurface compliance, normal preload forces, micro-slip, or contact-patch wrench distributions. Treating RGB-inferred pseudo-forces as ground-truth tactile/force measurements fabricates unobservable physics and invalidates contact-dynamics evaluation.
