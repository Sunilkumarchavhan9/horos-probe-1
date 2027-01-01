# HOROS PROBE-1 — AC.26 Owner Authorization Evidence & Final Launch Gate

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Target Diagnostic:** `phase23ac13-v21-telemetry-01` (1 episode, `200` control steps, `1,000` physics substeps)  
**Final Decision:** **`NO-GO — OWNER ACTION REQUIRED`**  
**Mode:** Read-only verification except creating this report (no source/test/config edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Repository Verification
- Branch `research/probe1-p23-live-isaac-qualification` and HEAD `4532c122dcd4a2d0227c2ad4be09c948efe4c31f` unchanged since AC.25.
- AC.25 authorization package present; AC.24 baseline (`621 passed, 8 skipped, 0 failed`) unchanged.
- All existing user modifications (`phase23p_single_episode_collector.py`) and untracked files preserved untouched.

## 2. Owner Evidence Received
- **None.** No new owner-supplied EULA acceptance record, image path choice, spending-risk approval, or single-diagnostic execution authorization has been provided since AC.25.

## 3. Final Launch Gate Matrix
| Requirement | Evidence | Status | Owner Action |
|---|---|---|---|
| NVIDIA EULA (`5.1.0`) | `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` unset; no signed record | `PENDING_OWNER_ACTION` | Accept Isaac Sim 5.1.0 EULA & supply `--approver` + `--eula-accepted-at` |
| NGC policy | `HOROS_USE_NGC_RUNTIME_SECRET` unset; `secrets: []`; AC.23 patch tested | `VERIFIED` | None (default disabled mode confirmed) |
| Modal image Path A/B | Neither Path A (`im-wL9XuJayzChwRHFFcTmd43`) nor Path B (`Dockerfile.isaaclab23` rebuild) approved | `PENDING_OWNER_ACTION` | Explicitly approve Path A (or Path B separately) |
| L40S configuration | `1 × L40S`, `32768 MiB` RAM, `retries=0` verified in source | `PENDING_OWNER_ACTION` | Explicitly approve resource config |
| Spending risk | `--max-spend-usd 1.00` (client-side estimate guard only; `$0.5750` est. at `$2.30/hr`) | `PENDING_OWNER_ACTION` | Accept billing risk (optional Modal dashboard alert) |
| Timeout configuration | `900 s` execution timeout, `300 s` startup timeout (server-side enforced) | `PENDING_OWNER_ACTION` | Explicitly approve timeout settings |
| Single-run authorization | `owner_authorized=False`, `EXECUTION_AUTHORIZED=0` | `PENDING_OWNER_ACTION` | Grant explicit authorization for `phase23ac13-v21-telemetry-01` only |
| Training disabled | `TRAINING_PERMITTED=0` | `VERIFIED` | Keep `0` |
| Persistence disabled | `PERSISTENCE_ENABLED=0` | `VERIFIED` | Keep `0` |

## 4. Safety Thresholds & Technical Blockers
- All 7 owner-approval safety thresholds remain `None / REQUIRES_OWNER_APPROVAL` (required before dataset qualification, not modified).
- Existing image `im-wL9XuJayzChwRHFFcTmd43` remains `NOT_VERIFIED` read-only due to Modal SDK `1.7.1` limitation (confirmed on first authorized Path A run).

## 5. Exact Next Owner Action
Reply with one explicit authorization message supplying:
1. Confirmation that you accepted the **NVIDIA Isaac Sim 5.1.0 EULA** + your **`--approver`** identity + authentic ISO-8601 UTC **`--eula-accepted-at`** timestamp.
2. Approval of **Path A** (`im-wL9XuJayzChwRHFFcTmd43`), with Path B (fresh rebuild) kept strictly separate.
3. Approval of **`1 × L40S`**, **`900 s` timeout** (`300 s` startup), **`retries=0`**, and **`$1.00` client-side estimate guard / `$0.5750` est.** billing risk.
4. Explicit authorization to run **exactly one 200-step diagnostic**: `phase23ac13-v21-telemetry-01` (`TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).

## 6. Final Decision
**`NO-GO — OWNER ACTION REQUIRED`**
