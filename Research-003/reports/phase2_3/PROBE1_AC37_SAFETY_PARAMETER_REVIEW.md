# HOROS PROBE-1 — AC.37 Safety Parameter Review (Workstream A)

**Date:** 2027-01-02  
**Config:** `Research-003/configs/phase23ac37_first_contact_review_01.json` (SHA-256 `8022CA3A764E71EA09555FAAD4C1AFA562145CD22742F16EB4B2AF2907201956`)  
**Approval Status:** **`0 / 14` APPROVED** *(zero values invented; zero defaults substituted)*

| # | Parameter | Unit | Value | Evidence Basis | Safety Implication / Uncertainty | Owner Action |
|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `N` | `null` | AC.37P4/P6 verified `0.0 N` no-contact floor & `±0.001 N` static noise; `ep01` nonzero `> 0.5 N` | Too low: false contact; too high: missed touch | Supply explicit value |
| 2 | `abort_force_threshold_n` | `N` | `null` | `ep01` spikes (`496.85 N`, `52.165 N`, `38.337 N`) — **not** safe limits; no hardware load-cell rating in repo | Too high: unsafe impulse | Supply explicit value |
| 3 | `descent_velocity_m_s` | `m/s` | `null` | `ep01`: `-0.0989 m/s → 496.85 N`, `-0.0395 → 52.165 N`, `-0.0229 → 38.337 N` | Directly governs impact energy | Supply explicit value |
| 4 | `max_descent_velocity_m_s` | `m/s` | `null` | Must satisfy `>= descent_velocity_m_s` | Prevents velocity overshoot | Supply explicit value |
| 5 | `descent_acceleration_limit_m_s2` | `m/s^2` | `null` | Smooths onset ramp into descent | Bounds initial jerk | Supply explicit value |
| 6 | `descent_step_limit_m` | `m` | `null` | Hard per-tick displacement cap independent of `dt` (legacy `0.001 m` @ `100 Hz` = `0.10 m/s`) | Prevents step jump | Supply explicit value |
| 7 | `max_descent_duration_s` | `s` | `null` | Primary time-based descent timeout (`AC.32S`) | Prevents indefinite descent | Supply explicit value |
| 8 | `max_descent_steps` | `steps` | `null` | Secondary step cap at `100 Hz` (`0.010 s/step`) | Hard run-length cap | Supply explicit value |
| 9 | `contact_hold_duration_s` | `s` | `null` | Dwell after contact to collect steady `500 Hz` normal + friction | Bounds loading duration | Supply explicit value |
| 10 | `retract_velocity_m_s` | `m/s` | `null` | Controlled upward separation | Prevents violent snap-back | Supply explicit value |
| 11 | `retract_clearance_m` | `m` | `null` | Rim `z = 0.035 m`; AC.31 safe hover `0.040 m`, fine hover `0.008 m` | Post-touch separation | Supply explicit value |
| 12 | `max_below_rim_m` | `m` | `null` | Rim `z = 0.035 m`, radial clearance `0.45 mm` | Caps penetration below rim | Supply explicit value |
| 13 | `descent_requires_fine_alignment` | `bool` | `null` | AC.31 min radial err `0.865 mm` vs `fine_alignment_threshold_m = 0.2925 mm` (`2.96×` above!) | Recommended policy: `true` (note rim-touch tension!) | Supply explicit bool |
| 14 | `max_dt_jump_ratio` | `ratio` | `null` | Authoritative `control_dt_s = 0.010 s`, `physics_dt_s = 0.002 s` (`> 1.0`) | Rejects timestep spikes | Supply explicit value |
