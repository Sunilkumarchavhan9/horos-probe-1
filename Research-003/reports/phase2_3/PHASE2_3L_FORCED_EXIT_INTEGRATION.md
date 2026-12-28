# HOROS PROBE-1 — Phase 2.3L Forced-Exit Integration

- **Branch:** `research/probe1-p23-live-isaac-qualification`
- **Previous Live Evidence (Phase 2.3I / 2.3J):** `5/6` verdicts `true`, `25/25` physics substeps completed, bit-for-bit reproducible telemetry; `CLEAN_SHUTDOWN_VERIFIED = false` (`SimulationApp.close()` hangs at `15.0s` under Modal `4.19.0-gvisor`). **Never retroactively labeled fully qualified.**

## End-to-End Flag Propagation (`--allow-forced-exit`)
`Modal CLI (modal_sim_app.py main)` → `spawn_kwargs` → `run_probe1_smoke_test_remote_fn` → `_execute_remote_worker` → `build_modal_worker_command` → `phase23_live_qualification.py subprocess` → `extract_inline_qualification_report` → `classify_phase23_result`.
- Defaults strictly to `False`.
- Never calls `os._exit()` in the outer Modal parent process.
- Applies only to `phase23_live_qualification`.

## Distinct Validators & Classifications
| Validator / Outcome | Semantics |
|---|---|
| `validate_phase23_inline_report()` | Strict 6/6 graceful qualification (`QUALIFIED`, `CLEAN_SHUTDOWN_VERIFIED == True`, `shutdown_ok == True`). |
| `validate_phase23_forced_exit_report()` | Explicit opt-in partial diagnostic (`PHYSICS_QUALIFIED_WITH_FORCED_EXIT`, `BOUNDED_SHUTDOWN_FORCED_EXIT == True`, `CLEAN_SHUTDOWN_VERIFIED == False`, `shutdown_timed_out == True`, `25/25` substeps, `task_controller_invoked == False`). |
| `classify_phase23_result()` | Returns `QUALIFIED`, `PHYSICS_QUALIFIED_WITH_FORCED_EXIT` (only with `allow_forced_exit=True`), or `BLOCKED`. |

## Tests
- **Unit / mocked:** `test_build_modal_worker_command_propagates_allow_forced_exit_flag`, `test_classification_matrix_separates_qualified_forced_exit_and_blocked`.
- **Real isolated child subprocess (`os._exit(0)`):** `test_real_isolated_subprocess_forced_exit_preserves_report_and_parent_survives` (test runner survives intact, extracts complete JSON report + `last_stage`).

## NVIDIA Brev Status
- **`BLOCKED_ON_WSL_NOT_INSTALLED`** (`wsl --status` confirms WSL is not installed on this Windows host).
- **Minimum owner action:** Run `wsl --install` (with Ubuntu) or use an existing native Linux host, then install & authenticate `brev` CLI.
