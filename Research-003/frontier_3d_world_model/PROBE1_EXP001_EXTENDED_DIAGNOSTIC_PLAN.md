# PROBE-1 EXP-001 — Extended Diagnostic Plan (`phase043-modal-smoke-11`, 250 Steps)

## 1. Objective

Before launching the 12-episode `Pilot-03` collection, execute **one** nominal diagnostic episode (`phase043-modal-smoke-11`) at **250 control steps (`2.50 s` at `100 Hz` / `50` observation frames at `20 Hz`)** on Modal L40S using the pinned image `im-wL9XuJayzChwRHFFcTmd43`.

---

## 2. Verified Dry-Run & Cost Estimate

Dry-run command (`$0.00` spent):
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-11 `
  --job-kind phase043_smoke_collection `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --episode-steps 250 `
  --max-duration-seconds 900 `
  --max-spend-usd 5.0
```
- **Observed Dry-Run Output:** `status: "DRY_RUN_ONLY"`, `episode_steps: 250`, `gpu_provisioned: false`, `credits_spent: 0.0`, `estimated_runtime_compute_cost_usd: 0.5852` (ceiling for full `900s` lifecycle; actual ~35s runtime is ~$0.023), `configured_spend_estimate_limit_usd: 5.0`.

---

## 3. Required Pass Conditions

1. Free-air filtered contact force `|F| ≈ 0.0 N` during initial `approach`.
2. End-effector and peg move monotonically toward `(0.500, 0.000, 0.035)`.
3. Actual peg tip (`compute_peg_tip_pos_w`) reaches the hole entrance (`z = 0.035 m`).
4. Real filtered peg-wall contact (`|F| >= 0.5 N`) is observed when entering/contacting the fixture.
5. Controller transitions into `contact` and `insertion` without false `high_contact_jam` or `recovery`.
6. Peg-tip insertion depth is measured and logged in `geometry_summary`.
7. Termination reason and `episode_outcome` match physical geometry.
8. HDF5 (`ep_pilot_0000.h5`), `collection_manifest.json`, and detached SHA-256 manifest persist and verify cleanly.

---

## 4. Exact Next Owner-Authorization Command (Do Not Run Without Approval)

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-11 `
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
