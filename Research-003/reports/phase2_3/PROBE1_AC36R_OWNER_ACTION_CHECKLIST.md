# HOROS PROBE-1 — AC.36R Owner Action Checklist

**Date:** 2027-01-02  
**Final Status:** **`BLOCKED_BY_ENVIRONMENT`**

## Actions Required From Owner
- [ ] **1. Approve installing `modal`** into an isolated `.venv-modal` environment (Python `3.12.10`):
  ```powershell
  python -m venv "C:\Users\sunil kumar chavhan\Documents\GitHub\horos-probe-1\.venv-modal"
  & "C:\Users\sunil kumar chavhan\Documents\GitHub\horos-probe-1\.venv-modal\Scripts\python.exe" -m pip install modal
  ```
- [ ] **2. Approve read-only Modal auth & image check** (`modal profile list`, `modal app list`, `modal container list`) using existing profile `[sunilkumarchavhan9]`.
- [ ] **3. Issue separate explicit single-run authorization** for `phase23ac35-isaac510-lifecycle-01` (manifest SHA-256 `DC49BF83635F075DCAFD56144C4FA1316370DB81160389600B6A127C43718D51`, `LIFECYCLE_ONLY`, `0` contact steps, `shutdown_on_owner_thread=True`, `call_sim_ctx_stop=False`, `15.0 s` shutdown timeout, `retries=0`, `$0.25` client-side spend guard).

**Controls preserved:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`. Zero installs, zero launches, zero spend.
