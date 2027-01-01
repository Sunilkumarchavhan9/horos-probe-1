# HOROS PROBE-1 — AC.23 Conditional NGC Gate Correction & Regression Report

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Decision:** **`PATCH IMPLEMENTED — ALL TARGETED TESTS PASSED`**  
**Mode:** Local approved patch + regression tests only (**no** commit, **no** push, **no** Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
Implemented the minimal owner-approved AC.15 NGC conditional gate correction matching `modal_sim_app.py:243-249,297`. All targeted AC.15 tests (**`8 passed`**) and focused AC.9–AC.15 regression tests (**`59 passed`**) passed. `phase23p_single_episode_collector.py` remained byte-for-byte identical to its pre-patch baseline.

## 2. Exact Files Changed
1. `Research-003/src/probe1_world_model/phase23ac15_launch_gate.py` (`+37 / -16`)
   - Added `import os` and optional `use_ngc_runtime_secret: Optional[str] = None`.
   - `HOROS_USE_NGC_RUNTIME_SECRET` in `(None, "", "0")` → `ngc_secret_confirmed == "PASS"` (secret not attached by `modal_sim_app.py`).
   - `HOROS_USE_NGC_RUNTIME_SECRET == "1"` → requires `ngc_secret_confirmed is True`; `False` or `None` returns `"BLOCKED"` (fail closed).
   - Any other value → returns `"FAIL"` (fail closed).
2. `Research-003/tests/test_phase23ac15_launch_gate.py` (`+59 / -2`)
   - Updated `test_default_launch_gate_is_blocked_even_when_ac14_preflight_passes` to isolate `HOROS_USE_NGC_RUNTIME_SECRET` via `monkeypatch.delenv` and assert `ngc_secret_confirmed == "PASS"` while overall decision remains `"BLOCKED"`.
   - Added `test_ngc_env_unset_empty_and_zero_do_not_require_secret`, `test_ngc_env_one_requires_confirmed_secret`, and `test_ngc_env_invalid_value_fails_closed`.

## 3. Test Execution Results
- `python -m pytest Research-003/tests/test_phase23ac15_launch_gate.py -v` (using `.venv-torch`): **`8 passed in 5.36s`** (`0 failed`, `0 skipped`).
- Focused AC.9–AC.15 regression suite (`test_phase23ac9`–`test_phase23ac15`): **`59 passed in 5.32s`** (`0 failed`, `0 skipped`).
- Full `Research-003` suite: **not re-run** in this turn to keep turnaround fast (no unrelated files modified; prior full baseline `618 passed, 8 skipped`).
- Zero Modal network calls or secret accesses occurred.

## 4. Collector Preservation Verification
- `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py`
  - Pre-patch SHA-256: `889bcc1fae215171925c38b1e1eafe2207f5f392f02c148a2fbfd2bbdebddd60`
  - Post-patch SHA-256: `889bcc1fae215171925c38b1e1eafe2207f5f392f02c148a2fbfd2bbdebddd60`
  - **`MATCHES_BASELINE: True`** (untouched, including original 4 trailing spaces at line 792).

## 5. Execution Boundaries & Remaining Blockers
- Preserved: `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, all 7 safety thresholds `None / REQUIRES_OWNER_APPROVAL`, diagnostic config `phase23ac13-v21-telemetry-01` unchanged (`200` steps, `1000` substeps, `L40S`, `Isaac Sim 5.1.0`, `900 s` timeout, `300 s` startup timeout, `retries=0`, `$1.00` client-side estimate guard).
- **Remaining owner decisions before first live diagnostic:**
  1. NVIDIA Isaac Sim 5.1.0 EULA acceptance with authentic timestamped evidence.
  2. Approval of resource/billing risk (`1 × L40S`, `900 s` timeout, `$0.5750` est.).
  3. Path A (attempt existing image `im-wL9XuJayzChwRHFFcTmd43`) vs Path B (separate authorization for rebuild from `Dockerfile.isaaclab23`).
  4. Explicit owner launch authorization (`owner_authorized=True`, `execution_authorized=1`).

## 6. Final Conclusion
**`PATCH IMPLEMENTED — ALL TARGETED TESTS PASSED`**
