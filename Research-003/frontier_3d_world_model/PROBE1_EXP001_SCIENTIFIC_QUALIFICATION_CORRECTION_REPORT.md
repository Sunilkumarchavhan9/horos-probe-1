# PROBE-1 EXP-001 — Scientific Qualification Correction Report

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-exp001-smoke04-remediation`  
**Module:** `Research-003/src/probe1_3d/scientific_qualification.py`  

---

## 1. Corrections Implemented

1. **Separated Qualification Profiles (`insertion_model_qualified` vs `recovery_model_qualified`):**
   - **Profile A — Insertion-Model Qualification (`insertion_qualification`):** Enforces `approach` coverage, `alignment` coverage, real measured contact (`real_contact_episodes > 0`), `insertion` stage coverage, positive peg-tip insertion depth, at least one `SUCCESS` outcome, config-disjoint `train`/`val`/`test` splits (`>= 3` unique configs), non-empty `train` and `val` causal windows (`history_len=10, horizon=10`), full contact-sensor availability, and zero free-air force violations.
   - **Profile B — Recovery-Model Qualification (`recovery_qualification`):** Enforces real contact or failure-triggering conditions, `recovery`-stage coverage (`recovery_labels > 0`), valid `recovery_outcome` labels, config-disjoint splits, and non-empty `train`/`val` causal windows.
   - An insertion-only dataset is **never** marked recovery-qualified (`recovery_model_qualified=False`), and a recovery-only dataset is **never** marked insertion-qualified (`insertion_model_qualified=False`).

2. **Eliminated Unenforced `pass` Branch:**
   - Replaced the `pass` placeholder in `evaluate_scientific_dataset_qualification()` with per-episode real contact detection, persistence checking, and controller-transition consistency checks.
