# HOROS PROBE-1 — P63.4 Track Selection & 12D Action Specification

## 1. Track Selection Recommendation (`D-01`)

- **Selected First Experimental Track:** **Track A — `HCTT-256`** (`HCTTWorldModel` + `HCTTReadOnlyEvaluator`).
  - **Justification:** `1,500` non-holdout simulated episodes (`stage3_production` + `prelift_long`) already match its `23D/5D` and `15D/6D` contracts, and frozen `B1`–`B4` baselines exist in `Research-002/checkpoints/phase3_4/`.
  - **Scope Disclaimer:** `HCTT-256` is a single-gripper contact-dynamics baseline in pure-Python simulation, **not** a full humanoid world model.
- **Independent Track B (`HCTT-N`):** Blocked until a 12D/21D variable-contact dataset is authorized and generated.
- **Independent Track C (`GR00T-G1`):** Blocked until local HDF5 acquisition (`E1`) and tactile humanoid simulation (`E2`).

---

## 2. Proposed Canonical 12D Action Contract for `HCTT-N` (`D-06`)

To unblock future `HCTT-N` data generation without fabricating mappings from 5D/6D legacy actions, any future `HCTT-N` simulator must implement an explicit 12D action vector at `100 Hz` (`dt = 0.01 s`) in the `OBJECT_ORIGIN` / EEF-aligned control frame (`HCTT-N` remains **`BLOCKED`** until signed off and simulated):

| Channel | Name & Physical Meaning | Units | Frame | Range / Norm | Actuator Interpretation | Contact-Slot Relation | Missing/Invalid Behavior |
|---|---|---|---|---|---|---|---|
| `0..2` | Wrist/palm linear delta `[dx, dy, dz]` | `m/step` (`mm` scaled) | `OBJECT_ORIGIN` | `[-0.01, 0.01]` (`[-1, 1]`) | Cartesian impedance target | Shared palm/wrist motion | Reject non-finite (`ContractViolationError`) |
| `3..5` | Wrist/palm angular delta `[drx, dry, drz]` | `rad/step` | `OBJECT_ORIGIN` | `[-0.05, 0.05]` (`[-1, 1]`) | Cartesian orientation target | Shared rotational excitation (Path 2) | Reject non-finite |
| `6..10` | Per-slot normal preload / closure delta `[u_0..u_4]` | `N` or `mm` normalized | Contact-slot local | `[-1, 1]` | Finger `0..4` normal actuator | Maps 1-to-1 to `contact_mask[:, i]` (`0` if inactive) | Inactive slots masked `0.0` |
| `11` | Coordinated tangential micro-probe / grasp squeeze | normalized | `OBJECT_ORIGIN` | `[-1, 1]` | Tangential dither / grip | Drives Path 1 tangential loading | Reject non-finite |
