# PROBE-1 EXP-001 — Smoke-13 Preflight & XY Controller Validation Report

**Classification:** **`READY_FOR_OWNER_AUTHORIZATION`** *(XY controller math audited, synthetic settling/overshoot metrics corrected honestly, full regression suite verified, and Smoke-13 dry-run passed; awaiting explicit owner authorization and dashboard spend-limit confirmation.)*

---

## 1. Repository & Frozen Baseline

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-exp001-smoke04-remediation` (base `64d576a`)
- **Frozen GRU Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged)
- **Frozen Physical Safety Gates:** Coarse `0.004 m`, Fine `0.0002925 m`, Radial clearance `0.00045 m`, Hover clearance `0.008 m`, Hole entrance `0.035 m`, Recovery force threshold `25 N` (all unchanged).

---

## 2. XY Controller Mathematical Audit (`franka_peginhole_controller.py`)

Audited `_compute_damped_xy_command()` and resolved the parameter/documentation mismatch without altering the controller's numerical dynamics:
- **Actual Control Law (Velocity-Servo with Damping & Vector-Norm Limits):**
  $$v_{\text{des}} = k_{p,\text{vel}} \cdot e_{xy} - k_{v,\text{damp}} \cdot v_{xy}$$
  $$a_{\text{cmd}} = \frac{v_{\text{des}} - v_{xy}}{\Delta t}$$
- **Consistent Gain Names & Units:**
  - `kp_xy_vel_s1 = 7.5` (`[1/s]`, position-error-to-velocity gain; replaces the `75.0 / 10.0` ratio)
  - `kv_xy_damp = 0.35` (dimensionless velocity-feedback damping coefficient; replaces hardcoded `0.35`)
  - `xy_acceleration_limit_m_s2 = 3.5 m/s^2`, `xy_speed_limit_m_s = 0.22 m/s`, `xy_step_limit_m = 0.0025 m` (all vector-norm limited)
  - `velocity_ema_alpha = 0.6`, `q_ref_lag_limit_rad = 0.03`

---

## 3. Corrected Synthetic Second-Order Plant Metrics (`tau_v = 60 ms`)

*(Synthetic inertial control-system evaluation only; not an Isaac Sim physics validation. Sustained settling requires staying `<= 4.0 mm` for `>= 0.20 s` through the end of the rollout. Overshoot is signed travel past the hole along `u_init`.)*

| Scenario | Settled | Sustained Settling Time (s) | Final Err (mm) | Min Err (mm) | Max Err (mm) | Overshoot (mm) | Reversals | Peak Plant Speed (m/s) | Peak `v_cmd` (m/s) | Peak `a_cmd` (m/s²) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal (`0.3403, -0.0002`) | `True` | `1.35` | `0.1399` | `0.0019` | `159.6418` | `8.5987` | `1` | `0.22` | `0.22` | `3.5` |
| Nonzero init vel (`0.15, -0.05`) | `True` | `1.17` | `0.1520` | `0.1520` | `158.1551` | `8.5509` | `1` | `0.22` | `0.22` | `3.5` |
| Velocity noise (`σ=0.005 m/s`) | `True` | `1.35` | `0.1538` | `0.1538` | `159.6412` | `8.6814` | `1` | `0.22` | `0.22` | `3.5` |

Honest observation: under `60 ms` synthetic plant lag, the controller exhibits a single bounded `~8.6 mm` pass past the hole (`1` direction reversal) before settling at `1.35 s` to `~0.14–0.15 mm` (compared with Smoke-12's `171.45 mm` oscillation).

---

## 4. Regression Tests & Smoke-13 Dry-Run

- **Targeted Controller & Geometry Suites:** `34 passed in 6.01s`
- **Full Suite (`python -m pytest Research-003/tests -q`):** `323 passed, 3 skipped`
- **Smoke-13 Configuration:** `job_id = phase043-modal-smoke-13`, `job_kind = phase043_smoke_collection`, `mode = smoke`, `1` episode, `250` steps (`100 Hz`, `20 Hz` obs), `1` L40S, `1` container, `0` retries, physics-only (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`).
- **Pinned Image & Sync:** `im-wL9XuJayzChwRHFFcTmd43` (warm image reuse, no Docker build; local `Research-003` synced via `.add_local_dir(...)`).
- **Modal Dry-Run Output:** `DRY_RUN_ONLY`, `episode_steps = 250`, `gpu_provisioned = false`, `credits_spent = 0.0`, `estimated_runtime_compute_cost_usd = $0.5852` (900s ceiling; `--max-spend-usd 5.0` is an estimate guard, not a hard per-job billing cap).
- **Modal Billing (`modal billing summary --for 2026-12 --json`):** `metered_cost = $2.89361828`, `billed_cost = $0` (covered by credits). Dashboard spending protection (`https://modal.com/settings/usage`) requires owner confirmation.

---

## 5. Exact Paid Execution Command & Remaining Blockers

**Remaining Blockers:**
1. Owner confirmation of Modal Workspace Budget & Spend Limit at `https://modal.com/settings/usage`.
2. Explicit owner authorization and EULA timestamp/approver confirmation (`2026-12-17T18:51:02Z` / `Sunil Kumar Chavhan`).

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-13 `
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
