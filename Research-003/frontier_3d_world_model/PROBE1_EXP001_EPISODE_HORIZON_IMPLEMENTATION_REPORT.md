# PROBE-1 EXP-001 — Episode Horizon Implementation Report

## 1. Objective

Expose a configurable `--episode-steps` control-step horizon across the full execution stack while preserving `50` steps (`0.50 s` at `100 Hz`) as the default for existing smoke tests and supporting `200–250` steps (`2.0–2.5 s`) for `Pilot-03` and extended diagnostics.

---

## 2. End-to-End Propagation

1. **Core validation & variation matrix (`Research-003/src/probe1_3d/trajectory_collector.py`):**
   - Added `DEFAULT_EPISODE_STEPS = 50`, `MAX_EPISODE_STEPS = 1000`, and `validate_episode_steps(episode_steps)`.
   - Added `EpisodeCollectionSpec.__post_init__()` validation for `num_steps`.
   - Added `episode_steps: int = DEFAULT_EPISODE_STEPS` parameter to `build_physical_variation_matrix(...)`, propagating `num_steps=validated_steps` to every generated `EpisodeCollectionSpec`.
   - Added `num_control_steps`, `episode_duration_s`, and `control_hz` to per-episode `collection_manifest.json` records.

2. **Collection CLI & isolated workers (`Research-003/scripts/run_phase043_collection.py`):**
   - Added `--episode-steps` (`default=50`), validated via `validate_episode_steps`.
   - Passed `episode_steps=args.episode_steps` to `build_physical_variation_matrix(...)`.
   - Propagated `["--episode-steps", str(args.episode_steps)]` into every isolated worker command in `run_isolated_pilot_orchestration()`.
   - Recorded `episode_steps` in both dry-run JSON and `collection_manifest.json`.

3. **Modal job config & dispatcher (`Research-003/src/probe1_3d/modal_sim_infra.py`, `Research-003/scripts/modal_sim_app.py`):**
   - Added `episode_steps: Optional[int] = None` to `ModalJobConfig` with `[1, 1000]` validation.
   - Included `episode_steps` in `plan_or_validate_modal_job()` dry-run output (`50` default for `phase043_*` when omitted).
   - Added `--episode-steps` to `modal_sim_app.py` CLI and forwarded it through `spawn_kwargs`, `_execute_remote_worker`, and `build_modal_worker_command`.
