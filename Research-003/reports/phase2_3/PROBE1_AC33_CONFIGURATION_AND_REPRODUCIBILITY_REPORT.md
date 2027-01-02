# HOROS PROBE-1 — AC.33 Configuration & Reproducibility Report

**Date:** 2027-01-01  
**Review Config:** `Research-003/configs/phase23ac33_contact_touch_review_01.json`  
**Canonical SHA-256:** `4f40b5097dc98e23f7748588a4f71c1f90518d00eeb33bbd84902891f3946b88`  
**Status:** **`READY_FOR_OWNER_REVIEW`** (`executable: false`, `owner_approved: false`)

## Preserved Prior SHA-256 Manifest
| Artifact | SHA-256 | Status |
|---|---|---|
| `franka_contact_touch_diagnostic_ac32.py` | `eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e` | Unchanged |
| `franka_contact_touch_diagnostic_ac32s.py` | `6171e49f0624e147e5a0ea1ab6f287a73861ec0d45554563a0b82867274029dc` | Unchanged |
| `phase23ac32_contact_touch_01.json` | `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3` | Unchanged |
| `phase23ac32r_contact_touch_candidate_01.json` | `af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7` | Unchanged |
| `phase23ac32s_contact_touch_candidate_01.json` | `17b1d7caaa2791d1da36692479a9c32a1b93f93e40e28f3cf711d41a894672e5` | Unchanged |
| `phase23ac33_offline_harness.py` (new) | `25dc927794974872d92fe24fd4f814df5ccecf313507226b89a5ba12b4d4afab` | New |
| `phase23ac33_contact_touch_review_01.json` (new) | `4f40b5097dc98e23f7748588a4f71c1f90518d00eeb33bbd84902891f3946b88` | New |

All 14 safety/motion/timing parameters remain explicitly `null` and fail closed under `validate_ac33_review_config()`.
