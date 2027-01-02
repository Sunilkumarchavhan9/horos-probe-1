# HOROS PROBE-1 — AC.33R1 Implementation Report

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_AC34_PREFLIGHT_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Repository / Branch / HEAD (unchanged):** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Live Execution / Spending:** Zero Modal jobs, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

## Before / After SHA-256 Manifest
| File | Before SHA-256 | After SHA-256 |
|---|---|---|
| `franka_contact_touch_diagnostic_ac32s.py` | `6171e49f0624e147e5a0ea1ab6f287a73861ec0d45554563a0b82867274029dc` | `118baa048377605a014ee4261d6786a2691af7f579db9a67a6affb411aa64029` |
| `phase23ac33_offline_harness.py` | `25dc927794974872d92fe24fd4f814df5ccecf313507226b89a5ba12b4d4afab` | `2f6b447e4f2b42bbe61422e70eb182327b4008345dd1421cf4aef4eeb667e9b8` |
| `phase23ac32_contact_touch_01.json` | `b10f7eaf974e93ccc186ab907c58820e5f96d1cc8bafdd273ae5498f65731e94` | Unchanged |
| `phase23ac32r_contact_touch_candidate_01.json` | `1b4b417a68a40042a9fe6444f360e46f9a4f49202dd186b862aa50429316ab16` | Unchanged |
| `phase23ac32s_contact_touch_candidate_01.json` | `d045ec27498082b9f5fed0a2ac3b8107272148c270e91b425685761f4011bc16` | Unchanged |
| `phase23ac33_contact_touch_review_01.json` | `25096a4eca085d298a1e0fa8f354edf1efa9810fe7060a5363d20bd8f9ccae75` | Unchanged |

## Defect Closure Summary
- **`AC33R-D1`:** **CLOSED** (all 14 constructor defaults removed)
- **`AC33R-D2`:** **CLOSED** (mandatory `expected_substeps_per_control` + `substep_force_norms_n` with zero 100 Hz fallback)
- **`AC33R-D3`:** **CLOSED** (internal downward unit-quaternion peg-orientation guard in `step()`)
- **`AC33R-D4`:** **OPEN OPERATIONAL BLOCKER FOR AC.34** (main-thread vs daemon-thread teardown deadlock hypothesis identified in `phase21_episode_collector.py:1091–1129`)

## Regression Verification
- **Focused AC.32–AC.33R1 suites:** `42 passed in 6.17s` (`0` failed, `0` skipped)
- **Full `Research-003` regression suite:** `678 passed, 8 skipped in 53.94s` (`0` failed; `+6` vs AC.33R baseline `672 passed, 8 skipped`)
