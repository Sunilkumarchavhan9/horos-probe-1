# HOROS PROBE-1 — AC.36R Spending Guard Verification

**Date:** 2027-01-02

- **Manifest client-side spend guard:** **`$0.25 USD`** (`estimated_cost_usd = $0.03 USD` at `~$2.30/hr` L40S rate).
- **CLI enforcement flag in `scripts/modal_sim_app.py`:** `--max-spend-usd` (lines `1716`, `1833`).
- **Critical caveat:** `--max-spend-usd` is a **client-side estimate guard**, **not** a hard server-side billing cap. Owner billing-risk acknowledgement is required before live execution.
- **Current spend:** **`$0.00`**.
