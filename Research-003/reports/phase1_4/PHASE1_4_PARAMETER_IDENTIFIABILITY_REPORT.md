# HOROS PROBE-1 — Phase 1.4 Parameter Identifiability Report (Isolated Run)

**Verdict:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**

- **Full 3-run effective coupled Jacobian cond #:** `5,306.45` (`cor_06 = +14.97`, `cor_26 = -15.00` bound-hit).
- **Per-fold coupled cond #:** Exp A = `1,134.08`, Exp B = `952.84`, Exp C = `8,007.13`.
- **Model C diagonal degenerate fold:** Exp C (`smoke24 + smoke26`) yields `cond ~ 6.5e11–7.5e11` on `J0/J2/J6`.
- **Still unidentifiable without live Isaac Lab capture:** `FRANKA_PANDA_CFG` (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`), `panda_hand` USD inertia, PhysX solver iterations, and live `applied_torque`/`computed_torque`.
