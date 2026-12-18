# PROBE-1 EXP-001 — Worker Shutdown Verification

**Inspected Artifacts:** `phase043-modal-smoke-10` (`collection_child.stderr.log`, `collection_supervisor_report.json`)  
**Code Path:** `IsaacLabEpisodeBackend.close()` (`trajectory_collector.py`), `run_phase043_collection.py`  

---

## 1. Observed Smoke-10 Shutdown Timeline

- `09.032s` – `09.042s`: `hdf5_serialization_start` -> `hdf5_serialization_complete` (HDF5 episode written and fsynced **before** shutdown).
- `09.047s`: `simulation_shutdown` entered (`sim.stop()` + `simulation_app.close()` in daemon thread `isaac-sim-close`, timeout `15.0s`).
- `24.068s`: `[HOROS][SHUTDOWN_TIMEOUT] bounded shutdown (sim.stop/simulation_app.close) timed out after 15.0s`.
- `24.116s` – `24.473s`: `episode_validation_complete` -> `manifest_creation_complete` -> `artifact_persistence` -> `process_complete`.
- `27.137s`: `collection_supervisor_report.json` recorded `returncode: 0`, `timed_out: false`, `collection_status: "COMPLETE"`, `dataset_valid: true`, and `run_phase043_collection.py` exited via `os._exit(0)` after flushing `stdout`/`stderr`.

---

## 2. Assessment for 12-Episode Pilot-03

- **Process-level isolation:** `run_isolated_pilot_orchestration()` spawns one fresh OS child process per unique `scene_hash`. When a child exits via `os._exit(0)`, the OS reclaims that child's process memory and GPU context, preventing in-process resource accumulation across the 12 configurations.
- **Honest limitation:** `os._exit(0)` bypasses Python `atexit` handlers and C++ static destructors rather than performing graceful Kit teardown; we rely on OS process termination and Modal's single-use container (`max_inputs=1`, `retries=0`), not on `os._exit` performing graceful cleanup.
- **Timing budget:** Each worker incurs up to ~`15s` bounded shutdown (~`27–35s` total per worker, ~`324–420s` for 12 workers), fitting within the `720s` subprocess timeout of a `900s` Modal lifecycle.
