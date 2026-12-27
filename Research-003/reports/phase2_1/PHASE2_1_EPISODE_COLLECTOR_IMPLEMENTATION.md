# HOROS PROBE-1 — Phase 2.1 Episode Collector Implementation

- **Collector Status:** `IMPLEMENTED` / `UNIT_TESTED` / `EPISODE_COLLECTOR_READY` (pending live container binding)
- **Live Episode Status:** `BLOCKED` (`EXECUTION_NOT_AUTHORIZED`, `LIVE_EPISODE_COLLECTED: false`)
- **Dataset Qualified (Live):** `false` (validator tested with explicitly labeled `SYNTHETIC_UNIT_TEST` fixtures only)

## Implementation (`Research-003/src/probe1_world_model/phase21_episode_collector.py`)
- Targets exactly `p16_nominal_approach_00` from the SHA-256-verified Phase 1.6 pilot manifest (`e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`).
- Fail-closed gates:
  1. Independently verifies manifest canonical SHA-256.
  2. Requires explicit `owner_authorized=True` (default `False`).
  3. Requires hardened runtime verdict `SIMULATOR_RUNTIME_READY`.
- Execution lifecycle:
  - `start()` → `reset_episode()` → 400 control steps (`step_control(step_idx, substeps=5)`) = 2,000 physics substeps at `500 Hz` / `100 Hz` control / `20 Hz` observation (`80` frames, exact 1:5 alignment) → guaranteed `shutdown()` in `finally`.
- Provenance & validation:
  - Computes canonical `payload_sha256` (`compute_canonical_payload_sha256`).
  - Validates via strengthened `validate_first_episode_payload()` (checks `episode_id`, counts, exact 1:5 observation step alignment, non-bool strictly monotonic `timestamp_ns`, 7-element finite required vectors, Franka joint limits, torque/collision violation flags, required `availability` enum metadata, no fabricated `UNAVAILABLE` values, and `payload_sha256` integrity).
- Governance:
  - `TRAINING_PERMITTED = 0`
  - `EXECUTION_AUTHORIZED = 0`
  - `data_collected` is strictly `False` for `SYNTHETIC_UNIT_TEST` runs.
