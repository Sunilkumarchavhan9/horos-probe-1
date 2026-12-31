# HOROS PROBE-1 — Phase 2.3AC.16 Launch Prerequisite Closure

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (verified):** `d897ec88910c5ff539fdc8850d94af2cd673ec09`  
**Decision:** **`PARTIALLY_VERIFIED`** *(immutable image ID identified in repo & `~/.modal.toml` exists; Modal SDK, NGC secret metadata, NVIDIA EULA acceptance, and owner authorization remain open)*  
**Live execution occurred:** **NO** (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`)

## 1. Prerequisite Status Table

| Requirement | Status | Evidence | Owner action |
|---|---|---|---|
| **NVIDIA EULA** | `NOT_ACCEPTED` | `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` are `NOT_SET`; no signed `NvidiaEulaAcceptanceRecord` supplied. Env vars alone never prove acceptance. | Accept NVIDIA Isaac Sim 5.1.0 / Omniverse License Agreement at https://docs.isaacsim.omniverse.nvidia.com/latest/common/license.html (or NGC portal), then supply `--accept-nvidia-eula --approver <OWNER_IDENTITY> --eula-accepted-at <ISO8601_UTC>`. |
| **Immutable Modal image** | `VERIFIED` *(repo-documented)* | Existing immutable pinned image **`im-wL9XuJayzChwRHFFcTmd43`** verified across Smoke-10 through Smoke-26 reports and tests (Isaac Sim `5.1.0`, Isaac Lab `v2.3.2`, Python `3.11.11`, Torch `2.7.0`, Driver `620.70.10`, L40S). Local `Research-003` is layered via `.add_local_dir(...)` — no rebuild required. | Pass `--pinned-image-id im-wL9XuJayzChwRHFFcTmd43` (or confirm it still exists in the Modal workspace after installing the Modal SDK). |
| **NGC secret** | `NOT_VERIFIED` | Referenced in code as `horos-ngc-credentials` (`NGC_API_KEY`, `NGC_ORG`); cannot query Modal workspace without Modal SDK installed. No secret values inspected or printed. | After installing Modal SDK, run `modal secret list` (metadata only) to confirm `horos-ngc-credentials` exists; if missing, create it securely via `modal secret create horos-ngc-credentials ...`. |
| **Modal SDK** | `MISSING` | `sys_modal_installed: False`, `modal_installed: False` in `.venv-torch`, `modal_cli: None`. Existing `.venv-torch` was **not** modified. (`.gitignore` does not ignore `.venv-*`, so no new venv was created inside the repo.) | Install Modal SDK in an isolated environment outside the repo (e.g. `python -m venv $HOME\.venvs\horos-modal` then `pip install modal`). |
| **Modal authentication** | `NOT_VERIFIED` | `~/.modal.toml` exists on disk (`modal_toml_exists: True`; contents **never** printed), but active workspace cannot be queried without the Modal SDK installed. | After installing Modal SDK, run `modal profile current` (or `modal token new` if expired) to verify the target workspace. |
| **Owner authorization** | `NOT_AUTHORIZED` | `owner_authorized=False`, `execution_authorized=0`, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`. | Provide explicit separate owner authorization to launch the single 200-step diagnostic `phase23ac13-v21-telemetry-01`. |

## 2. Diagnostic Manifest & Controller Integrity Checks
- **AC.13 config:** `Research-003/configs/phase23ac13_v21_telemetry_01.json` (unchanged)
  - Run ID: `phase23ac13-v21-telemetry-01`
  - Episode: `p16_nominal_approach_v2_00`
  - Controller: `probe1_controller_v2_1`
  - Steps: `200` control steps (`100 Hz`), `1000` physics substeps (`500 Hz`, `5` per control step)
  - Retries: `0`, Diagnostic only: `true`, Persistence: disabled (`0`), Training: disabled (`0`)
- **V2.1 controller SHA-256:** `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75` (`PASS`)
- **Arm B manifest SHA-256:** `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1` (`PASS`)
- **All 7 owner-approval safety thresholds:** remain `None` / `REQUIRES_OWNER_APPROVAL`

## 3. Re-Run of AC.14 / AC.15 With Identified Image ID
Supplying `pinned_modal_image_id="im-wL9XuJayzChwRHFFcTmd43"` (read-only offline check):
- **AC.14 preflight:** `READY_FOR_OWNER_AUTHORIZATION` (`PASS: 11`, `FAIL: 0`, `NOT_VERIFIED: 4` — live CUDA, Vulkan, Isaac Sim import, NGC secret)
- **AC.15 launch gate:** `BLOCKED` (`4` remaining blockers):
  1. Install Modal SDK and authenticate in the launch environment.
  2. Confirm Modal secret `horos-ngc-credentials` exists before launch.
  3. Supply an explicit `NvidiaEulaAcceptanceRecord` with owner identity and ISO-8601 UTC timestamp.
  4. Explicit separate owner authorization (`owner_authorized=True`, `execution_authorized=1`).

## 4. Safe Manual Commands for the Owner (No Secrets Exposed)
```powershell
# 1. Isolated Modal SDK venv outside repo
python -m venv "$env:USERPROFILE\.venvs\horos-modal"
& "$env:USERPROFILE\.venvs\horos-modal\Scripts\pip.exe" install modal

# 2. Verify active workspace and secret metadata (never prints secret values)
& "$env:USERPROFILE\.venvs\horos-modal\Scripts\modal.exe" profile current
& "$env:USERPROFILE\.venvs\horos-modal\Scripts\modal.exe" secret list

# 3. Only if horos-ngc-credentials is missing (owner enters real values interactively):
# modal secret create horos-ngc-credentials NGC_API_KEY=<value> NGC_ORG=<value>
```

## 5. Operations Requiring Separate Authorization
- Executing `Research-003/scripts/modal_sim_app.py --execute` on Modal L40S
- Provisioning any GPU or running Isaac Sim 5.1.0
- Writing remote datasets or running any training

## 6. Confirmation of Zero Live Execution
No Modal job was launched, no GPU was allocated, Isaac Sim was not started, no live episode ran, no remote datasets were written, no training occurred, and no secrets were exposed.
