# HOROS PROBE-1 — Phase 2.3AC.18 Final Runtime Evidence Closure

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (verified):** `20be7ab96c5230107ab2f2c62106ad3577f54698`  
**Final Status:** **`PARTIALLY_VERIFIED`** *(local Modal SDK & workspace auth verified; NGC runtime secret proven optional by default; pinned image remains `NOT_VERIFIED` read-only; NVIDIA EULA and owner authorization remain open)*  
**Live GPU / simulation launched:** **NO** (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `owner_authorized=False`)

## 1. Modal SDK & Authentication Verification (from AC.17)
- Isolated venv: `C:\Users\sunil kumar chavhan\.venvs\horos-modal` (Python `3.12.10`, Modal SDK `1.7.1`)
- Active profile & workspace: **`sunilkumarchavhan9`** (verified read-only)

## 2. Independent Read-Only Image Verification (`im-wL9XuJayzChwRHFFcTmd43`)
| Command | Result | Status |
|---|---|---|
| `modal.Image.from_id('im-wL9XuJayzChwRHFFcTmd43').hydrate()` (AC.17) | `ExecutionError: Images cannot currently be hydrated on demand; you can build an Image by running an App that uses it.` | `NOT_VERIFIED` |
| `modal image logs --all im-wL9XuJayzChwRHFFcTmd43` | `No build logs found for Image im-wL9XuJayzChwRHFFcTmd43.` | `NOT_VERIFIED` |
| `modal image names list --json` | `[]` | `NOT_VERIFIED` |

- **Conclusion:** Live existence of `im-wL9XuJayzChwRHFFcTmd43` in workspace `sunilkumarchavhan9` **cannot** be independently confirmed read-only via Modal CLI/SDK. No `image build`, `image pull`, `deploy`, `run`, or `shell` commands were executed.

## 3. NGC Secret Dependency Analysis (`horos-ngc-credentials`)
Exact trace of `HOROS_USE_NGC_RUNTIME_SECRET`:
- `Research-003/scripts/modal_sim_app.py:243-249`:
  ```python
  ngc_secret = (
      modal.Secret.from_name(MODAL_NGC_SECRET_NAME, required_keys=["NGC_API_KEY"])
      if os.environ.get("HOROS_USE_NGC_RUNTIME_SECRET") == "1"
      else None
  )
  ```
- `Research-003/scripts/modal_sim_app.py:297`: `"secrets": [ngc_secret] if ngc_secret is not None else []`
- `HOROS_USE_NGC_RUNTIME_SECRET` **defaults to unset / disabled** (empty `secrets` list).
- `Research-003/docker/Dockerfile.isaaclab23` installs `isaacsim[all,extscache]==5.1.0` from the public `https://pypi.nvidia.com` index (no private NGC registry pull).
- **Conclusion:** `horos-ngc-credentials` is **NOT** technically required for the default existing-image diagnostic path. *(AC.15 launch gate was left unchanged and conservatively checks `ngc_secret_confirmed`; owner may either create the secret or explicitly adjust that check when authorizing launch.)*

## 4. NVIDIA EULA Status & Exact Owner Action
- **Status:** **`NOT_ACCEPTED`** (no fabricated record created; `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` unset).
- **Owner action:** Review and accept the NVIDIA Isaac Sim 5.1.0 / Omniverse License Agreement at https://docs.isaacsim.omniverse.nvidia.com/latest/common/license.html (or NGC portal), then provide authentic `--accept-nvidia-eula --approver <OWNER_IDENTITY> --eula-accepted-at <ISO8601_UTC>`.

## 5. Diagnostic Manifest & Hash Verification
All files verified unchanged (`phase23ac13-v21-telemetry-01` / `p16_nominal_approach_v2_00` / `probe1_controller_v2_1` / `200` control steps / `1000` physics substeps / `100 Hz` control / `500 Hz` physics / `retries=0` / diagnostic-only / no persistence / no training):
- `franka_peginhole_controller_v2_1.py`: `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75`
- `phase23ac_arm_b_manifest.json`: `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1`
- `phase23ac13_v21_telemetry_01.json`: `998f178269421ad96ae4e89707feb75a01585db91d86ae418394e0b03b325449`

## 6. Execution Gates & Remaining Blockers
- `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `owner_authorized=False`
- All **7** owner-approval safety thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`.
- **Remaining owner actions before first live diagnostic:**
  1. Accept the NVIDIA Isaac Sim 5.1.0 EULA and provide authentic timestamped acceptance evidence.
  2. Explicitly authorize the single bounded 200-step diagnostic (`owner_authorized=True`, `execution_authorized=1`) using `im-wL9XuJayzChwRHFFcTmd43` (or approve a fresh image build if Modal rejects that image ID at runtime).
  3. Confirm whether to run without `horos-ngc-credentials` (`HOROS_USE_NGC_RUNTIME_SECRET` unset) or create the secret in workspace `sunilkumarchavhan9`.

## 7. Zero Live Execution Confirmation
No L40S GPU was allocated, no Modal job or container was launched, Isaac Sim was not started, no live episode ran, no datasets were written, no training occurred, and no credentials were exposed. No source code was modified (documentation/report only).
