# P64.0.1 — Simulator Requirements (`CompliantPreLiftContactEnv`)

**Inspected Source:** `Research-002/src/environment/compliant_prelift_env.py`  
**Status:** Mix of `VERIFIED` / `IMPLEMENTED` capabilities and `PROPOSED` extensions (zero simulator edits authorized in P64.0.1).

---

## 1. Already Implemented Simulator Capabilities (`VERIFIED` / `IMPLEMENTED`)

- `CompliantPreLiftContactEnv` (`23D` state, `5D` action, `dt_s = 0.01 s` / `100 Hz`).
- Exact `23D` state layout (`0:12` `finger_pos` mm, `12:16` `finger_fn` N, `16:20` `slip_velocity` m/s, `20:23` `obj_pos` mm).
- Non-privileged `_get_obs()` invariant: true `mu_true` is never exposed in observation dicts.
- Existing verified friction values in `COMPLIANT_PRELIFT_REGIME_SPECS` & `protocol_ood_strata_seeds_6100_6124`: `[0.12, 0.18, 0.22, 0.24, 0.40, 0.50, 0.60]`.
- Existing verified object mass values: `0.350 kg` (nominal/initial), `[0.55, 0.70] kg` (`ood_high_mass`), and Regime B ramp (`+0.25 kg/s` -> `0.475 kg` at `0.50 s`, `0.600 kg` at `1.00 s`).
- Deterministic Regime A step transition (`0.60 -> 0.24` at step 15) and Regime B mass ramp (`+0.25 kg/s`).

---

## 2. Missing Simulator Capabilities Required for P64.0.1 (`PROPOSED`)

1. **Independent $(\mu, \text{mass})$ Factorial Generator (`>= 4 x 4`):** Cross at least 4 friction levels (from verified simulator range `[0.12, 0.18, 0.22, 0.24, 0.40, 0.50, 0.60]`, e.g., `{0.18, 0.24, 0.40, 0.60}`) independently with at least 4 mass levels (from verified simulator range `[0.350, 0.475, 0.550, 0.700] kg`), supporting **constant**, **step-change**, and **ramp** friction profiles.
2. **Two-Phase Episode Controller (`Probe -> Append-Only Log -> Held-Out Challenge`):**
   - Execute `P0` (passive hold) or `P1` (sub-threshold tangential shear + vertical load) during `[t_probe, t_dec]`.
   - Enforce safety caps (`normal <= 20 N/finger`, `shear <= 15 N`) and flag `probe_contaminated = True` if `max |next_states[t, 16:20]| >= 1.0e-4` m/s during probing.
   - Flush append-only decision record at `t_dec` **before** dispatching the held-out challenge action.
3. **Provenance & Cluster Metadata Emission:** Emit `scenario_id`, `generator_cluster_id`, `simulator_version`, `physics_config_sha256`, and `initial_condition_metadata` per episode.
