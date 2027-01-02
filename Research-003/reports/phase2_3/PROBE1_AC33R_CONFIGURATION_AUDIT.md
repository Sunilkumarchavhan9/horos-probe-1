# HOROS PROBE-1 — AC.33R Configuration & Authorization Audit

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`**

| File | Verified SHA-256 | Unapproved Params Gated | Restrictions Enforced |
|---|---|---|---|
| `phase23ac32_contact_touch_01.json` | `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3` | 8 listed as owner-approval required | `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0` |
| `phase23ac32r_contact_touch_candidate_01.json` | `af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7` | 8 marked `REQUIRES_ENGINEERING_APPROVAL` | Same |
| `phase23ac32s_contact_touch_candidate_01.json` | `17b1d7caaa2791d1da36692479a9c32a1b93f93e40e28f3cf711d41a894672e5` | 14 set to `null` | Same |
| `phase23ac33_contact_touch_review_01.json` | `4f40b5097dc98e23f7748588a4f71c1f90518d00eeb33bbd84902891f3946b88` | 14 set to `null`, `executable: false` | Same |

- **Zero accidental live execution paths:** `ALLOWED_CONTROLLER_VERSIONS` in `phase21_episode_collector.py` remains strictly `(V1, V2, V2.1)`.
- **All execution controls confirmed disabled:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`.
