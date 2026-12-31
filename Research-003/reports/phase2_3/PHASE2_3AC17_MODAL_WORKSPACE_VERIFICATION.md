# HOROS PROBE-1 — Phase 2.3AC.17 Modal SDK Bootstrap & Read-Only Workspace Verification

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (verified):** `3536284449bc16bc89145704ef63f929b15ce7e8`  
**Decision:** **`PARTIALLY_VERIFIED`** *(Modal SDK 1.7.1 installed and workspace authentication verified; `horos-ngc-credentials` secret confirmed **MISSING** in workspace; pinned image live existence `NOT_VERIFIED` without running an App; NVIDIA EULA and owner authorization remain open)*  
**GPU / remote execution occurred:** **NO** (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `owner_authorized=False`)

## 1. Local Isolated Modal SDK Environment
- **Environment path:** `C:\Users\sunil kumar chavhan\.venvs\horos-modal`
- **Python executable:** `C:\Users\sunil kumar chavhan\.venvs\horos-modal\Scripts\python.exe`
- **Python version:** `3.12.10` *(only Python 3.12 was installed locally; satisfies Modal SDK 1.7.1 requirement of Python >= 3.11; remote image remains Python `3.11.11`)*
- **Modal SDK version:** **`1.7.1`** (`import modal` succeeded; CLI `modal.exe` available)
- **Isolation check:** `.venv-torch/`, global Python packages, and repository dependency files were **not** modified.

## 2. Read-Only Workspace Verification Results
| Check | Status | Verified Result |
|---|---|---|
| `~/.modal.toml` accessible | `PASS` | Exists on disk (contents **never** printed) |
| `modal profile current` | `VERIFIED` | `sunilkumarchavhan9` |
| `modal profile list` | `VERIFIED` | Profile: `sunilkumarchavhan9`, Workspace: `sunilkumarchavhan9` (active) |
| `modal secret list` (`horos-ngc-credentials`) | **`MISSING`** | Empty secrets table in workspace `sunilkumarchavhan9` (no values read/printed) |
| `modal.Image.from_id('im-wL9XuJayzChwRHFFcTmd43').hydrate()` | **`NOT_VERIFIED`** | `ExecutionError: Images cannot currently be hydrated on demand; you can build an Image by running an App that uses it.` (No App/container/GPU started.) |
| Configured GPU type | `PASS` (config only) | `L40S` (`32768 MiB`, `3600 s` timeout) in `modal_sim_infra.py`; live GPU capacity not requested or claimed |
| NVIDIA EULA | `NOT_ACCEPTED` | Owner acceptance required; no fabricated record created |
| Owner launch authorization | `NOT_AUTHORIZED` | `owner_authorized=False`, `execution_authorized=0` |

## 3. Safe Manual Instructions for Remaining Blockers
1. **Create NGC secret (only if required by your live launch; never commit keys):**
   ```powershell
   & "$env:USERPROFILE\.venvs\horos-modal\Scripts\modal.exe" secret create horos-ngc-credentials NGC_API_KEY=<YOUR_KEY> NGC_ORG=<YOUR_ORG>
   ```
   *(Note: `modal_sim_app.py` only loads `horos-ngc-credentials` when `HOROS_USE_NGC_RUNTIME_SECRET=1`.)*
2. **Accept NVIDIA Isaac Sim 5.1.0 EULA** at https://docs.isaacsim.omniverse.nvidia.com/latest/common/license.html (or NGC portal), then provide authentic `--accept-nvidia-eula --approver <OWNER_IDENTITY> --eula-accepted-at <ISO8601_UTC>`.
3. **Confirm pinned image `im-wL9XuJayzChwRHFFcTmd43`** on the first owner-authorized Modal run (cannot be hydrated without running an App).
4. **Provide explicit separate owner launch authorization** (`owner_authorized=True`, `execution_authorized=1`) before launching the single 200-step diagnostic `phase23ac13-v21-telemetry-01`.

## 4. Safety & Execution Boundary Confirmation
- All **7** owner-approval safety thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`.
- AC.15 launch gate (`phase23ac15_launch_gate.py`) was **not** modified.
- **Zero** Modal jobs launched, **zero** L40S GPUs allocated, **zero** containers started, **zero** Isaac Sim runs, **zero** dataset writes, **zero** training, **zero** credentials printed.
- No source code changes were needed (report only; prior full suite baseline `618 passed, 8 skipped`, AC.9–AC.15 `56 passed`).
