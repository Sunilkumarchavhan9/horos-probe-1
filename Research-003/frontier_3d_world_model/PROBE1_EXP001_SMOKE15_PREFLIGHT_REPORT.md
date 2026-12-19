# PROBE-1 EXP-001 — Smoke-15 Preflight Report: Live Physics Validation of Corrected Peg-Tip Jacobian

**Preflight Classification:** **`READY_FOR_OWNER_AUTHORIZATION`**  
*(Preflight and dry-run only; no Modal job launched, no `--execute` passed, no GPU provisioned, no Pilot-03 or model training executed.)*

---

## 1. Repository, Commit & Frozen Baseline

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation`
- **Code-Under-Test Commit:** `5424b2f` (`5424b2f6006e50a2174e266cf28b4764d0b5b016`)
- **Base After Rebase:** `5522c41` (`Merge branch 'main' into research/probe1-exp001-smoke04-remediation`)
- **Smoke-14 Report:** [PROBE1_EXP001_SMOKE14_JACOBIAN_REMEDIATION_REPORT.md](file:///c:/projects/horos-probe-1/Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE14_JACOBIAN_REMEDIATION_REPORT.md) (`PASS_OFFLINE_JACOBIAN_VALIDATION`)
- **Smoke-13 Baseline Report & Artifact:** [PROBE1_EXP001_SMOKE13_DIAGNOSTIC_REPORT.md](file:///c:/projects/horos-probe-1/Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE13_DIAGNOSTIC_REPORT.md) / `Research-003/experiments/phase043_modal_smoke_13_artifacts/phase043-modal-smoke-13/episodes/ep_pilot_0000.h5`
- **Frozen GRU Baseline Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged; Smoke-14 diff touched only controller, collector, Jacobian tests, and Smoke-14 report)
- **Test Verification (at `5424b2f`):**
  - Full `Research-003/tests` suite: **`328 passed, 3 skipped in 18.75s`**
  - Focused Smoke-11 / Smoke-12 / Smoke-14 suites: **`28 passed in 3.92s`** (plus Smoke-14's 39-test Jacobian/controller/geometry verification)

---

## 2. Corrected Peg-Tip Jacobian & Controller Wiring Audit

1. **Peg-Tip Analytical Jacobian:** `compute_franka_7dof_peg_tip_fk_and_jacobian()` in `Research-003/src/probe1_3d/franka_peginhole_controller.py` is called directly inside `FrankaPegInHoleController.compute_safe_action()` (line 686) whenever `jacobian is None`.
2. **Scene-Spec Peg-Tip Offset Wiring:** `Research-003/src/probe1_3d/trajectory_collector.py` (lines 959–967) instantiates `FrankaPegInHoleController` with `tip_offset_local_m` computed directly from `scene_spec.peg_attachment.offset_pos_m` plus `0.5 * scene_spec.peg.length_m` (`(0.0, 0.0, 0.1634) m` for nominal Smoke-13/15 geometry).
3. **No `panda_link8` Fallback:** `compute_safe_action()` does not fall back to `compute_franka_7dof_fk_and_jacobian()` (`panda_link8` positional Jacobian); `trajectory_collector.py` (lines 1035–1048) calls `controller.compute_safe_action(...)` without overriding `jacobian`.

---

## 3. Safety-Gate & Threshold Audit

All established physical and safety thresholds remain intact in `FrankaPegInHoleController`:

| Parameter | Verified Value |
|---|---|
| Hole radius | `10.45 mm` (`0.01045 m`) |
| Peg radius | `10.00 mm` (`0.010 m`) |
| Available radial clearance | `0.45 mm` |
| Coarse XY alignment | `4.00 mm` (`0.004 m`) |
| Fine XY alignment | `0.2925 mm` (`0.45 mm * 0.65`) |
| Hover clearance | `8.00 mm` (`0.008 m`) |
| Hole entrance | `0.035 m` |
| Excessive contact force | `25 N` |

- Required state progression: `XY_APPROACH -> SAFE_HOVER -> FINE_ALIGNMENT`.
- Insertion remains gated on valid peg-tip geometry, fine radial alignment (`<= 0.2925 mm`), valid finite contact-sensor measurements, hover-plane clearance, and absence of recovery/excessive-force conditions.

---

## 4. Smoke-15 Configuration, Image Sync & Dry-Run Results

- **Job ID / Kind:** `phase043-modal-smoke-15` / `phase043_smoke_collection`
- **Mode / Scope:** `smoke`, `1` episode, `250` control steps (`100 Hz`), `20 Hz` observations, physics-only (`cameras` disabled, training disabled)
- **Pinned Modal Image:** `im-wL9XuJayzChwRHFFcTmd43` (Isaac Sim `5.1.0`, Isaac Lab `v2.3.2`, Python `3.11.11`, Torch `2.7.0`)
- **Source Synchronization:** Verified in `Research-003/scripts/modal_sim_app.py` (lines 262–266): `.add_local_dir(str(REPO_ROOT / "Research-003"), remote_path="/workspace/horos-probe-1/Research-003", ...)` layers the current local `Research-003` source onto `im-wL9XuJayzChwRHFFcTmd43` with `PYTHONPATH=/workspace/horos-probe-1/Research-003/src`. No Docker image rebuild is required.
- **Execution Isolation:** `max_containers = 1`, `min_containers = 0`, `buffer_containers = 0`, `retries = 0`, `single_use_containers = True`, `gpu = "L40S"`, `memory = 32768 MiB`, `timeout = 900 s`.
- **Dry-Run Command & Result:**
  ```powershell
  $env:PYTHONPATH = "Research-003/src"
  python Research-003/scripts/modal_sim_app.py `
    --job-id phase043-modal-smoke-15 `
    --job-kind phase043_smoke_collection `
    --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
    --episode-steps 250 `
    --max-duration-seconds 900 `
    --max-spend-usd 5.0
  ```
  - `status`: `DRY_RUN_ONLY`
  - `dry_run`: `true`
  - `gpu_provisioned`: `false`
  - `remote_image_built`: `false`
  - `isaac_sim_executed`: `false`
  - `credits_spent`: `0.0`
  - `episode_steps`: `250`
  - `output_dir`: `/vol/sim_outputs/datasets/phase043-modal-smoke-15`
  - `estimated_runtime_compute_cost_usd`: `$0.5852` (warm cached image max under `900 s` lifecycle deadline; `$5.00` `max_spend_usd` is an estimate guard only, **not** a hard Modal billing cap)
- **Remaining Owner Authorization Requirements:** Explicit owner authorization with `--execute`, NVIDIA EULA acceptance flags (`--accept-nvidia-eula`, `--eula-accepted-at`, `--eula-source`), `--approve-existing-image-use`, `--approve-gpu-provisioning`, `--approve-paid-job-execution`, `--approve-remote-artifact-write`, and `--approver`.

---

## 5. Live Diagnostic Acceptance Criteria (For Eventual Authorized Run)

When authorized and executed, the Smoke-15 HDF5 trajectory and manifest must verify:
1. Peg-tip XY error decreases monotonically toward the hole (`159.66 mm` baseline start).
2. Y-axis motion does not diverge after approaching the `4.00 mm` coarse threshold.
3. Controller remains stable around `SAFE_HOVER`, entered only after radial error crosses `< 4.00 mm`.
4. Predicted peg-tip velocity (`J_tip @ dq`) agrees reasonably with measured peg-tip motion, with no unexplained wrist-induced lateral drift.
5. Zero outer-fixture collision, zero false free-air contact force, and zero unauthorized insertions when fine-alignment/sensing conditions are unmet.
6. Quantified XY metrics recorded: initial/min/final XY error, peak lateral excursion, max Y velocity, sustained time within `4 mm`, direction reversals, and predicted vs. measured peg-tip velocity error.
7. Valid SHA-256 manifest integrity and bounded simulator shutdown.
