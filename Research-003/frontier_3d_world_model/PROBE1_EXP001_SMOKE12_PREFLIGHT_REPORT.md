# PROBE-1 EXP-001 — Smoke-12 Preflight Report

**Status:** **READY FOR OWNER AUTHORIZATION** (No paid job launched; `$0.00` spent)

---

## 1. Repository & Frozen Baseline

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation`
- **HEAD Commit:** `098d8db7798f8f8408da55204175f9ce85f86265` (clean working tree; no newer commits on `origin`)
- **Frozen GRU Baseline Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged)

---

## 2. Regression Test Results

- **Full Suite (`python -m pytest Research-003/tests -q`):** **`311 passed, 3 skipped in 24.84s`** (0 failures)
- **Targeted Controller & Geometry Suites (`test_smoke11_controller_remediation.py`, `test_controller_direction_and_jacobian.py`, `test_scientific_qualification_and_geometry.py`):** **`22 passed in 4.77s`**

---

## 3. Smoke-12 Configuration & Modal Dry-Run

- **Job ID / Kind:** `phase043-modal-smoke-12` / `phase043_smoke_collection`
- **Episode Count & Horizon:** `1` episode (`num_specs = 1` confirmed via `run_phase043_collection.py --mode smoke --episode-steps 250`), `250` control steps (`2.50 s` at `100 Hz`, `50` observation frames at `20 Hz`)
- **Compute & Isolation:** `1` NVIDIA L40S, `max_containers = 1`, `max_inputs = 1`, `retries = 0`, `physics-only` (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`), `max_duration_seconds = 900`
- **Pinned Image & Code Sync:** `im-wL9XuJayzChwRHFFcTmd43` (`uses_from_dockerfile = false`, no remote image build) with local `Research-003` mounted at `/workspace/horos-probe-1/Research-003` via `.add_local_dir(...)`
- **Modal Dry-Run Output:**
  - `status`: `DRY_RUN_ONLY`
  - `episode_steps`: `250`
  - `gpu_provisioned`: `false`
  - `credits_spent`: `0.0`

---

## 4. Financial Safety & Workspace Spending Protection

- **Estimated Lifecycle Ceiling (`900 s` warm image):** `$0.5852 USD` (`gpu_l40s = $0.4977`, `cpu = $0.0236`, `memory_32gib = $0.0639`; Smoke-11 actual metered cost was `~$0.07`, though Smoke-12 cost is not assumed identical).
- **Configured Estimate Guard:** `--max-spend-usd 5.0` (`is_hard_billing_cap = false` — client-side estimate guard only, **not** a hard per-job billing cap).
- **Modal Billing (`modal billing summary --json`):** `metered_cost = $2.86361763`, `billed_cost = $0` (covered by workspace credits).
- **Unresolved Blocker:** Modal CLI does not expose the Workspace Spend Limit setting programmatically; owner must confirm Workspace Spend Limit protection in the Modal dashboard and provide explicit authorization.

---

## 5. Exact Paid Execution Command (Awaiting Explicit Owner Authorization)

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
  --eula-accepted-at "<UTC_ISO8601_TIMESTAMP>" `
  --eula-source founder_explicit_authorization `
  --approve-existing-image-use `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "<APPROVER_NAME>"
```

---

## 6. Smoke-12 Scientific Acceptance Criteria

1. **State Sequence:** `XY_APPROACH -> SAFE_HOVER -> FINE_ALIGNMENT -> INSERTION`
2. **XY Approach:** Actual `peg_tip_pos_m` used; XY error decreases; `dz = 0.0` outside coarse threshold (`4.0 mm`).
3. **Safe Hover:** Peg reaches `z ≈ 0.043 m` without descending through hole entrance (`z = 0.035 m`) before fine alignment.
4. **Fine Alignment:** `radial_alignment_error_m <= 0.0002925 m` (`65%` of `0.45 mm` clearance) with valid contact sensor.
5. **Insertion & Physical Contact:** `insertion_allowed = true` only when all safety gates pass; filtered `contact_net_force_n` trace audited for first contact, peak force, and persistence; outside-fixture descent never labeled as insertion.
6. **Artifact Integrity:** `ep_pilot_0000.h5`, `collection_manifest.json`, detached SHA-256 manifest, controller telemetry, worker logs, supervisor report, GPU attestation, and clean bounded shutdown verified.
