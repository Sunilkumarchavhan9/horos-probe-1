# HOROS PROBE-1 — AC.37P1 Force and Velocity Bound Report

**Date:** 2027-01-02  
**Status:** **`REQUIRES_ENGINEERING_APPROVAL`** *(no safe numerical limit invented or inferred from historical spikes)*

## Simulator Contact Physics (`isaac_live_scene.py`, `isaac_peginhole_env.py`)
- `static_friction` = `0.50` | `dynamic_friction` = `0.45` | `restitution` = `0.05`
- `contact_offset_m` = `0.001 m` | `rest_offset_m` = `0.0 m`
- Physics rate = **`500 Hz` (`0.002 s`)**, control rate = **`100 Hz` (`0.010 s`)**, decimation = `5`
- Force source = PhysX `force_matrix_w` on 4 hole walls (**6-axis wrist F/T sensor NOT attached**, `isaac_live_scene.py:796`)

## Historical `ep01` Observations (NOT Safe Limits)
| Event | Pre-Impact Vertical Velocity | Measured Peak Force |
|---|---|---|
| Steps `210–212` | `-0.098906 m/s` | `496.850404 N` |
| Steps `237–239` | `-0.039473 m/s` | `52.165 N` |
| Steps `384–386` | `-0.022908 m/s` | `38.337 N` |

## Separated Bound Categories
- **A. Simulator-specific contact-force limits:** No empirical under-load calibration exists yet (`AC.31` had `0 / 1,300` nonzero samples). **`REQUIRES_ENGINEERING_APPROVAL`**.
- **B. Hardware sensor / load-cell limits:** No wrist F/T sensor is attached in sim and no physical Franka load-cell datasheet limit is encoded in the repo. **`REQUIRES_ENGINEERING_APPROVAL`**.
- **C. Research measurement validity limits:** Complete `5 / 5` finite `500 Hz` substep readings across all 4 wall filters in world frame (`N`), correlated in time with peg-rim proximity/contact state.
