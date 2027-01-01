# HOROS PROBE-1 — AC.22 Dirty Worktree Investigation & AC.15 Patch Approval Readiness

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Decision:** **`READY FOR OWNER PATCH APPROVAL`**  
**Mode:** Read-only except creating this report (patch **NOT** applied, collector untouched, no source/test/config edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
- The uncommitted edit in `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py` is **only 4 trailing spaces on line 792** (no trailing newline). Zero functional, telemetry, controller, or diagnostic impact.
- The AC.21 proposed unified diff for `phase23ac15_launch_gate.py` is **technically sound and fail-closed**. One existing unit test assertion (`test_phase23ac15_launch_gate.py:30`) will intentionally flip from `"BLOCKED"` to `"PASS"` when `HOROS_USE_NGC_RUNTIME_SECRET` is unset, and must be updated alongside new scenario tests in AC.23.

## 2. Verified Branch, HEAD & Working-Tree State
- Branch: `research/probe1-p23-live-isaac-qualification` | HEAD: `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`
- Staged diff: **empty**
- Unstaged modified (1): `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py`
- Untracked (preserved untouched): `.venv-torch/`, `Research-003/experiments/`, `Research-003/reports/baseline_feasibility/`, `Research-003/reports/existing_work_audit/`, AC.19, AC.20, and AC.21 reports.

## 3. Collector File Diff Investigation (`phase23p_single_episode_collector.py`)
Exact unstaged diff:
```diff
diff --git a/Research-003/src/probe1_world_model/phase23p_single_episode_collector.py b/Research-003/src/probe1_world_model/phase23p_single_episode_collector.py
@@ -789,3 +789,4 @@ def main(argv: Optional[List[str]] = None) -> int:
 
 if __name__ == "__main__":
     raise SystemExit(main())
+    
\ No newline at end of file
```
- **Assessment:** Benign editor whitespace artifact at EOF. Zero changes to functions, schemas, controller provenance, or AC.12–AC.18 behavior. Left untouched per preservation rules.

## 4. Summary Table
| Item | Current State | Evidence | Action Required | Risk |
|---|---|---|---|---|
| `phase23p_single_episode_collector.py` | 4 trailing spaces at EOF (line 792) | `git diff` above | Leave untouched (or clean up only if owner requests) | None |
| AC.21 proposed diff (`phase23ac15_launch_gate.py`) | Ready (not applied) | Matches `modal_sim_app.py:243-249,297` | Apply in AC.23 after owner approval | Low |
| `test_phase23ac15_launch_gate.py:30` | Asserts `"BLOCKED"` when unset | Read lines 1–90 | Update to `"PASS"` + add 6 scenario tests in AC.23 | Low |
| Unrelated AC.15 gates (EULA, auth, image ID, SDK, boundaries) | Fail-closed | `phase23ac15_launch_gate.py:104-205` | None (unchanged) | None |
| 7 owner-approval safety thresholds | All `None / REQUIRES_OWNER_APPROVAL` | `phase23ac8_qualification_spec.py` | Owner decision before dataset qualification | None for diagnostic |

## 5. Independent Verification of AC.21 Proposed Diff
- Matches `modal_sim_app.py:243-249,297` (`secrets: []` unless `HOROS_USE_NGC_RUNTIME_SECRET == "1"`).
- Strict env validation: accepts only `None`, `""`, `"0"`, `"1"`; fails closed (`"FAIL"`, `decision="BLOCKED"`) on any invalid value.
- When `"1"` and secret missing/unconfirmed: returns `"BLOCKED"`, `decision="BLOCKED"` (fail-closed; matches existing AC.15 semantics).
- Zero impact on Modal app config, credential redaction, diagnostic parameters (`200` steps, `1000` substeps, `L40S`, `Isaac Sim 5.1.0`, `900 s` timeout, `300 s` startup timeout, `retries=0`, `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`), or pinned image `im-wL9XuJayzChwRHFFcTmd43`.

## 6. Targeted Test Plan for AC.23 (Not Executed Here)
Update `Research-003/tests/test_phase23ac15_launch_gate.py`:
1. Unset env var → `ngc_secret_confirmed == "PASS"` (overall still `BLOCKED` by EULA/auth/image/SDK).
2. Empty string `""` → `ngc_secret_confirmed == "PASS"`.
3. `"0"` → `ngc_secret_confirmed == "PASS"`.
4. `"1"` with `ngc_secret_confirmed=True` → `ngc_secret_confirmed == "PASS"`.
5. `"1"` with `ngc_secret_confirmed=False` or `None` → `ngc_secret_confirmed == "BLOCKED"`, `decision == "BLOCKED"`.
6. Invalid value (e.g. `"true"`) → `ngc_secret_confirmed == "FAIL"`, `decision == "BLOCKED"`.
7. Existing tests for missing EULA / auth / training=1 / persistence=1 remain unchanged and fail-closed.
- Zero real Modal calls (all unit tests pass pure keyword args / booleans).

## 7. Proposed AC.23 Implementation Sequence (Conditional on Owner Approval)
1. Apply exact AC.21 unified diff to `Research-003/src/probe1_world_model/phase23ac15_launch_gate.py`.
2. Update `test_phase23ac15_launch_gate.py:30` and add the 6 tests above.
3. Run focused AC.9–AC.15 tests + full `Research-003` regression suite + `git diff --check`.
4. Leave `phase23p_single_episode_collector.py` and all untracked files untouched.
5. Do **not** launch Modal or Isaac Sim without separate owner authorization.

## 8. Owner Decisions Required
1. Approve applying the AC.21 unified diff to `phase23ac15_launch_gate.py` in AC.23.
2. Separate decisions for live diagnostic launch: NVIDIA EULA acceptance, resource/cost risk (`900 s`, `$0.5750` est.), Path A (`im-wL9XuJayzChwRHFFcTmd43`) vs Path B (fresh rebuild), and explicit `owner_authorized=True` / `execution_authorized=1`.

## 9. Final Recommendation
**`READY FOR OWNER PATCH APPROVAL`**
