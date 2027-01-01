# HOROS PROBE-1 — AC.31B Final Pre-Launch Safety Review

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `f82eaa30ef743403d0d0f1b3af247e3bc4ec4fc0` *(AC.29–AC.31A local uncommitted, preserved)*  
**Final Status:** **`BLOCKED — ARTIFACT_TRANSPORT`**  
**Mode:** Strictly read-only except creating this report (zero source edits, zero Modal/GPU/Isaac Sim launches, `$0.00` spent, zero commits/pushes)

## 1. Frozen Candidate Verified
- Control steps: `260` | Physics substeps: `1,300` (`500 Hz`) | Image: `im-wL9XuJayzChwRHFFcTmd43`
- Configuration SHA-256: `c269b95a522ae0b5eb73f407f4e33277ffe1c4b79a4f7113ab4ba39ac2d02442`
- Compute: `1 × L40S`, `900 s` execution timeout, `300 s` startup timeout, `retries=0`, `$1.00` client-side estimate guard (`$0.5750` est. at `$2.30/hr`).
- Controls preserved: `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`.

## 2. Critical Blocker Found: **`BLOCKED — ARTIFACT_TRANSPORT`**
Independent end-to-end trace of the real Modal diagnostic execution path caught a **real gap** that would silently lose all raw `500 Hz` `telemetry_frames` on a live launch:

1. **`Research-003/src/probe1_world_model/phase23p_single_episode_collector.py:704-738`:**  
   The returned/printed `result` dict does **not** include `"telemetry_frames"` (it contains only summary metadata + `payload_sha256`).
2. **`Research-003/scripts/modal_sim_app.py:1503-1505`:**  
   `report_payload` is populated via `extract_inline_qualification_report(stdout_text)` — which parses `result` (no `"telemetry_frames"`).
3. **`Research-003/scripts/modal_sim_app.py` (AC.31A hook):**  
   `if diagnostic_mode and isinstance(report_payload, dict) and report_payload.get("telemetry_frames"):`  
   Because `report_payload` never has `"telemetry_frames"`, this branch evaluates to **`False` on every live Modal run**, leaving `diagnostic_artifact_bundle = None` and repeating AC.27's raw-frame loss.

## 3. All Other Safety Checks
| Area | Status | Evidence |
|---|---|---|
| Modal artifact transport (end-to-end) | **`BLOCKED`** | `report_payload` lacks `telemetry_frames` (see Section 2) |
| AC.29 RPC encoder/decoder & SHA-256 round-trip | `PASS` (unit-tested) | `12 passed` (AC.29+AC.31A), `633 passed, 8 skipped` (full suite) |
| Shutdown classification (`SHUTDOWN_INCOMPLETE`) | `PASS` | Fixed in `phase23ac8_qualification_spec.py` (AC.29) |
| Spend & timeout controls | `PASS` (with caveat) | `900 s` server-side timeout, `300 s` startup, `retries=0`, `$1.00` client-side estimate guard only |
| Training & dataset persistence isolation | `PASS` | `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `/datasets/` rejected |
| 7 qualification safety thresholds | `PENDING` (`None`) | All remain `REQUIRES_OWNER_APPROVAL` (separate from diagnostic) |

## 4. Exact Minimal Fix Required Before Launch (Do NOT Launch Until Fixed)
1. In `phase23p_single_episode_collector.py`, when `diagnostic_mode=True` and an explicit `--diagnostic-payload-out` temp path (e.g. `/tmp/<job_id>_diagnostic_payload.json`) is passed by `modal_sim_app.py`, write the full `payload` (containing `telemetry_frames`) to that ephemeral `/tmp` file inside the container (**not** `/datasets/`, **not** persistent volume).
2. In `modal_sim_app.py`, read that ephemeral `/tmp` file in the parent worker right after the subprocess exits and pass it to `encode_diagnostic_artifact_bundle()` so `result["diagnostic_artifact_bundle"]` actually carries all `260` control / `1,300` substep frames over Modal RPC.
3. Add a subprocess/end-to-end offline test proving `modal_sim_app.py`'s worker path produces a non-null `diagnostic_artifact_bundle` containing `telemetry_frames` even when stdout excludes them.

## 5. Final Status
**`BLOCKED — ARTIFACT_TRANSPORT`** *(stop before launching; `$0.00` spent).*
