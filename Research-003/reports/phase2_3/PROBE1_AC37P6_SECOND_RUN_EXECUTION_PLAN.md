# HOROS PROBE-1 — AC.37P6 Second Run Execution Plan

**Date:** 2027-01-02  
**Run ID:** `phase23ac37p6-four-wall-sensor-02` *(NOT launched — awaiting fresh owner authorization)*

- **Image:** `im-wL9XuJayzChwRHFFcTmd43` (`Isaac Sim 5.1.0.0`, `Isaac Lab v2.3.2` / `0.54.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`)
- **Fixture Script SHA-256:** `354A14C157F8B0E406234D508BDDA5BA697F70B1A8160CF6BBB3AE01D452B571`
- **GPU / Rate:** `1 × NVIDIA L40S` (`$2.30 / hr` baseline)
- **Max runtime:** `300 s` → worst-case estimate **`$0.1917 USD`** (`<= $1.00 USD` client-side spend guard; expected `~35 s` ≈ `~$0.022 USD`)
- **Retries:** `0` | **Shutdown:** owner-thread Strategy B (`call_sim_ctx_stop=False`, `15.0 s` alarm) + pre-shutdown artifact `fsync()` & SHA-256
- **Scope:** `FOUR_WALL_SENSOR_FIXTURE_ONLY` (`8` rigid-body cases at `500 Hz`, `0` Franka, `0` peg insertion, `0` training, `0` persistence)
