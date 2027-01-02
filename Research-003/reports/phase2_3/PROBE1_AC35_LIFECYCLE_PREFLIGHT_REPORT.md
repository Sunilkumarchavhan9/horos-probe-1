# HOROS PROBE-1 — AC.35 Lifecycle Preflight Report

**Date:** 2027-01-02  
**Scope:** **LIFECYCLE-ONLY** *(no contact trajectory, no training, no checkpoint, no dataset persistence, no contact diagnostic, no model evaluation)*  
**Status:** **`READY_FOR_OWNER_LIFECYCLE_AUTHORIZATION`** *(NOT `READY_TO_EXECUTE`)*

## Preflight Gate Results
| Gate | Result | Notes |
|---|---|---|
| Git branch / HEAD | `PASS` | `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c` |
| Source & config SHA-256 manifest | `PASS` | All AC.32S, AC.33R1, AC.33R2 hashes match verbatim |
| AC.34 reports present | `PASS` | `9 / 9` reports verified |
| AC.33R1 `D1`–`D3` intact | `PASS` | Unchanged SHA-256s; `14 / 14` contact parameters remain `null` |
| Local Isaac Sim 5.1.0 | `MISSING` | Target is remote Modal `L40S` (`im-wL9XuJayzChwRHFFcTmd43`) |
| Local `modal` CLI/SDK | `MISSING` | Must run from the environment containing authenticated Modal CLI before live execution |
| Shutdown config (`15.0 s`, no blind bump) | `PASS` | Preserved; `shutdown_on_owner_thread=True` ready to test |
| Authorization manifest | `INACTIVE` | `PROBE1_AC35_EXECUTION_AUTHORIZATION_MANIFEST.json` (`authorized=false`, all controls `0`) |

## Future Lifecycle-Only Execution Procedure (Do NOT Run Without Owner Authorization)
1. Activate authenticated Modal CLI environment (not present in local `.venv-torch`).
2. Issue explicit owner approval binding `PROBE1_AC35_EXECUTION_AUTHORIZATION_MANIFEST.json`.
3. Execute neutral lifecycle-only run: `IsaacLabFrankaBackend(headless=True, shutdown_on_owner_thread=True, call_sim_ctx_stop=False, shutdown_timeout_seconds=15.0)` → `start()` → verify `owner_thread_id` → `shutdown()` (`0` contact steps).
4. Record `shutdown_ok`, `shutdown_timed_out`, `shutdown_mode`, `close_duration_seconds`, `cross_thread_teardown`, `worker_alive`, `returncode`, and confirm `modal container list` is empty.
