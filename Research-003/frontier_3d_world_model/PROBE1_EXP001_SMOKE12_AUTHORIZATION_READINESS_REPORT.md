# PROBE-1 EXP-001 — Smoke-12 Final Authorization Readiness Report

**Classification:** **`READY_FOR_OWNER_AUTHORIZATION`** *(Technical preflight, EULA record, and billing reconciliation complete; awaiting owner dashboard confirmation of Modal Workspace Budget / Spend Limit and explicit `--execute` authorization.)*

---

## 1. Repository & Frozen Baseline

1. **Branch & Latest Commit:** `research/probe1-exp001-smoke04-remediation` at `0565565` (`Merge branch 'main' into research/probe1-exp001-smoke04-remediation`; preflight report at `31337a8`, controller code-under-test at `098d8db`).
2. **Working Tree:** Clean on tracked files (untracked experiment artifacts preserved in `Research-002/experiments/` and `Research-003/experiments/`).
3. **Frozen GRU Baseline Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged).
4. **Regression Test Status:** `311 passed, 3 skipped in 24.84s` (full `Research-003/tests`); `22 passed in 4.77s` (controller & geometry suites).

---

## 2. Modal Workspace, Environment & Billing Reconciliation

- **Workspace:** `sunilkumarchavhan9` (`ac-Y08a87AVH4PrLHlAYvz4p1`)
- **Active Environment:** `main` (inactive environments: `epoch`, `sunilKumar-cahvhan9`)
- **Billing Cycle (`modal billing summary --for 2026-12 --json`):**
  - **Current Metered Cost:** `$2.86361763` (`ephemeral_apps: $2.86281039`, `network_egress: $0.00353512`, `volumes: $0.00008251`)
  - **Current Billed Cost (Out-of-Pocket):** `$0` (`credits: -$2.86000000`, `network_egress_allowance: -$0.00353512`, `free_storage: -$0.00008251`)
- **Discrepancy Reconciliation (`$2.89361781` vs `$2.86361763`, `Δ = -$0.03000018`):**
  - Both snapshots come from the same workspace (`sunilkumarchavhan9`), environment (`main`), and billing cycle (`2026-12`).
  - The hourly resource report (`modal billing report --start 2026-12-17 --end 2026-12-19 --resolution h --show-resources --json`, saved locally to `Research-003/experiments/smoke12_billing_report_2026-12-17_to_2026-12-19.json`) attributes Smoke-11 (`ap-kZYM0nctzJ2ah7dWiLAxqp`, `2026-12-18T17:00:00`) to **`$0.04261402`** (`L40S: $0.03701802`, `Memory: $0.00476212`, `CPU: $0.00083367`, `Network Egress: $0.00000021`).
  - Immediately after Smoke-11 (`17:18 UTC`), `billing summary` showed a provisional `+$0.0700` (`$2.82361742 -> $2.89361781`) before settling to `+$0.0400` (`$2.82361742 -> $2.86361763`), matching the finalized hourly report (`~$0.0426`).

---

## 3. Modal Spending Protection Status

Per Modal documentation (`https://modal.com/docs/guide/budgets`):
- **Workspace Budget:** Monthly cap on **total workspace usage before credits** (hard outer usage cap).
- **Workspace Spend Limit:** Monthly cap on **net out-of-pocket charges after credits**.

**CLI Limitation & Manual Verification Required:**
- `modal` CLI does not expose Workspace Budget, Workspace Spend Limit, or remaining credit balance programmatically.
- Authenticated dashboard (`https://modal.com/settings/usage`) is not accessible without owner browser sign-in.
- **Owner Manual Check:** Visit `https://modal.com/settings/usage` for workspace `sunilkumarchavhan9` and verify (1) current Workspace Budget & utilization, (2) current Workspace Spend Limit & `$0.00` out-of-pocket spend, and (3) remaining credit balance.

---

## 4. NVIDIA EULA Acceptance Verification

- **EULA Version:** `NVIDIA-Isaac-Sim-5.1.0-EULA`
- **Acceptance Timestamp:** `2026-12-17T18:51:02Z`
- **Acceptance Source:** `founder_explicit_authorization`
- **Approver:** `Sunil Kumar Chavhan`
- **Status:** Valid and matches `NvidiaEulaAcceptanceRecord` requirements in `modal_sim_infra.py` (subject to owner confirmation to reuse for Smoke-12).

---

## 5. Smoke-12 Configuration & Dry-Run Verification

- **Job ID / Kind:** `phase043-modal-smoke-12` / `phase043_smoke_collection`
- **Mode / Scope:** `smoke`, `1` episode, `250` control steps (`100 Hz`, `20 Hz` obs), `1` NVIDIA L40S, `physics-only` (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`), `max_containers = 1`, `retries = 0`
- **Pinned Image & Sync:** `im-wL9XuJayzChwRHFFcTmd43` (warm image reuse, no Docker build; `Research-003` synced via `.add_local_dir(...)`)
- **Dry-Run Result:** `DRY_RUN_ONLY`, `episode_steps = 250`, `gpu_provisioned = false`, `credits_spent = 0.0`, `estimated_runtime_compute_cost_usd = $0.5852` (900s ceiling; `--max-spend-usd 5.0` is an estimate guard only, not a hard billing cap).

---

## 6. Remaining Owner-Side Blockers & Exact Final Execution Command

1. Verify Workspace Budget and Workspace Spend Limit at `https://modal.com/settings/usage`.
2. Explicitly authorize `phase043-modal-smoke-12` and confirm reuse of EULA timestamp `2026-12-17T18:51:02Z` / approver `Sunil Kumar Chavhan`.

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-12 `
  --job-kind phase043_smoke_collection `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --episode-steps 250 `
  --max-duration-seconds 900 `
  --max-spend-usd 5.0 `
  --execute `
  --accept-nvidia-eula `
  --eula-accepted-at "<OWNER_CONFIRMED_EULA_UTC_TIMESTAMP>" `
  --eula-source founder_explicit_authorization `
  --approve-existing-image-use `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "<OWNER_CONFIRMED_APPROVER_NAME>"
```
