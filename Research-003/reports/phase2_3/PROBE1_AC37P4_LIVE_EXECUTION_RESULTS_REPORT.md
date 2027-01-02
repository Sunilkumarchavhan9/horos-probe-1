# HOROS PROBE-1 — AC.37P4 Live Sensor-Only Execution Results Report

**Date:** 2027-01-02  
**Experiment ID:** `phase23ac37p3-sensor-fixture-01`  
**Modal App ID:** `ap-tQTcUk8eYNn5LBvOrAwWzT` (`horos-probe1-ac37p4-sensor-01`)  
**Image ID:** `im-wL9XuJayzChwRHFFcTmd43` *(zero rebuild, zero fallback, zero retries)*  
**GPU / Driver / Stack:** `NVIDIA L40S` (`46068 MiB`), Driver `620.70.10`, Vulkan, Isaac Sim **`5.1.0.0`**, Isaac Lab **`0.54.2`** (`37ddf626871758333d6ed89cf64ad702aef127d0`)  
**Scope:** **`SENSOR_FIXTURE_ONLY`** (`franka_loaded=false`, `peg_insertion_executed=false`, `training_occurred=false`, `persistence_occurred=false`, `checkpoint_created=false`)  
**Final Verdict:** **`SENSOR_QUALIFICATION_PASSED`** *(with documented 4-wall & `_app_control_on_stop_handle_fn` shutdown findings below)*

## 1. Live Analytical vs Measured Force Validation (`500 Hz`, `Δt = 2,000,000 ns`)
| Case (Steps) | Analytical Expectation | Live Measured Mean (final 20%) | Error | Result |
|---|---|---|---|---|
| `case_01_no_contact` (40) | `[0, 0, 0]` N | `normal=[0, 0, 0]`, `friction=[0, 0, 0]` | `0.000000 N` | **PASS** |
| `case_02_static_normal_contact` (150) | `F_n = +9.810000 N` (`+Z`) | `normal=[0, 0, +9.81016] N` | `+0.00016 N` (`0.0016%`) | **PASS** |
| `case_03_controlled_normal_loading` (100) | `F_n = +19.810000 N` (`+Z`) | `normal=[0, 0, +19.809964] N` | `-0.000036 N` (`0.00018%`) | **PASS** |
| `case_04_controlled_tangential_friction` (100) | `F_n = +19.81 N`, `F_f = -μ_d·F_n = -8.914500 N` (`-X`) | `normal=[0, 0, +19.809997] N`, `friction=[-8.914499, -0.000398, 0] N` | `+0.000001 N` (`0.00001%`) | **PASS** |
| `case_05_separation_after_contact` (40) | `[0, 0, 0]` N | `normal=[0, 0, 0]`, `friction=[0, 0, 0]` | `0.000000 N` | **PASS** |

- **Streams confirmed present & valid:** `force_matrix_w` (`[1, 1, 1, 3]`), `friction_forces_w` (`[1, 1, 1, 3]`), `net_forces_w` (`[1, 1, 3]`), world frame, Newtons (`N`).
- **500 Hz integrity:** `all_dts_exact_500hz = true` and `timestamps_strictly_monotonic = true` across all `5` cases (`430` physics substeps).
- **Resultant linear force:** `F_resultant_world = F_normal_world + F_friction_world` confirmed exact in `case_04` (`[-8.914499, -0.000398, 19.809997] N`).

## 2. Artifact Integrity, Spend & Cleanup
- **Pre-shutdown capture (AC.37 fix) VERIFIED LIVE:** `artifact_exists = true`, `artifact_size_bytes = 5408`, **`artifact_sha256_verified = true`**
- **Canonical `payload_sha256`:** `680485423d764dbacef77a86cbaf43191c883b426747b3856c30bcb58adb0f4e`
- **Process exit code:** `0` (`wall_duration_s = 28.9 s`, `total_duration_before_close_s = 13.477 s`)
- **Estimated compute cost:** `~$0.0185 USD` (well under `$0.25` spend guard; Modal invoice authoritative)
- **Container cleanup:** `0` active containers; app `ap-tQTcUk8eYNn5LBvOrAwWzT` **`stopped`**, `Tasks: 0`.
- **Single-use authorization:** **EXPIRED**. **AC.38 NOT started.**

## 3. Bonus Root-Cause Discovery for `AC33R-D4`
During `sim_app.close()`, our `15.0 s` `SIGALRM` caught the **exact live traceback**:
`simulation_context.py:252 -> _app_control_on_stop_handle_fn() -> self.render() -> torch.cuda.set_device(self.device) -> TimeoutError: sim_app.close() exceeded 15.0s shutdown timeout`.
Kit still exited cleanly with `returncode = 0`, and pre-shutdown serialization preserved **100%** of the telemetry artifact.

## 4. Remaining Scientific Limitations
1. Single-filter (`[1, 1, 1, 3]`) fixture validated normal + friction + resultant; 4-wall multi-filter attribution (`[1, 1, 4, 3]`) remains to be checked on the peg-in-hole fixture.
2. `isaac_live_scene.py` still needs `track_friction_forces=True` and `friction_forces_w` wired in before Franka contact experiments.
3. All `14` Franka contact parameters remain `null` / `UNAPPROVED`.
