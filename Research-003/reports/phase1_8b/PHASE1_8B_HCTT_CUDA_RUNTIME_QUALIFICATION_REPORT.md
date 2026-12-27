# HOROS PROBE-1 — Phase 1.8B HCTT-256 CUDA Runtime Qualification Report

## Explicit Verdicts

| Gate | Verdict | Evidence |
| --- | --- | --- |
| **CUDA Runtime** | **`PYTORCH_RUNTIME_BLOCKED`** | `.venv-torch` not yet created; packages were **not** installed without explicit owner approval. |
| **HCTT Forward/Backward** | **`PYTORCH_RUNTIME_BLOCKED`** | Full runner implemented (`hctt_cuda_qualification.py`), honestly skipped/blocked until `.venv-torch` is approved and installed. |
| **Checkpoint Round-Trip** | **`PYTORCH_RUNTIME_BLOCKED`** | Save/reload parameter & eval-output equality implemented, honestly skipped/blocked until `.venv-torch` is approved and installed. |
| **Preflight Readiness Gate** | **`HARDENED`** | `training_preflight.py` now requires `cuda_qualified`, `hctt_fwdbwd_qualified`, `checkpoint_qualified`, and `real_pilot_collected` — mere `torch` importability can never yield `TRAINING_PREFLIGHT_READY`. |

---

## 1. Pre-Install Environment Compatibility Report (No Packages Installed)

| Item | Value |
| --- | --- |
| Python | `3.12.10` (`py -3.12`) |
| GPU | `NVIDIA GeForce RTX 5070 Laptop GPU` (Blackwell, `8,151 MiB` VRAM, driver `621.47`) |
| Compatible PyTorch wheel | `torch==2.7.0`, `torchvision==0.22.0`, `torchaudio==2.7.0` from `https://download.pytorch.org/whl/cu128` (supports Blackwell `sm_120` & matches `Dockerfile.isaaclab23`) |
| Disk free on `C:\` | **`818.6 GB`** |
| Expected `.venv-torch` disk usage | **`~5–6 GB`** |
| Existing `.venv` | Untouched |

### Exact Owner-Approved Installation & Qualification Commands
```powershell
py -3.12 -m venv .venv-torch
.\.venv-torch\Scripts\Activate.ps1
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3
$env:PYTHONPATH = "Research-003/src"
python -m probe1_world_model.hctt_cuda_qualification
pytest Research-003/tests/test_phase18b_hctt_cuda_runtime.py -v
```

---

## 2. Schema Compatibility Note

`Research-002/src/world_model_vnext/hctt.py` builds task-specific projections strictly from `TASK_INTERFACES` (`compliant_prelift` 23/5, `peg_in_hole` 15/6). Without modifying locked `Research-002` contracts, `hctt_cuda_qualification.py` qualifies the **exact** unmodified `HCTTWorldModel` class on its built-in `peg_in_hole` (15/6) interface. Adding the native Phase 1.6 `franka_7dof_joint_state_v1.0` (14/7) projection requires a separately approved `TASK_INTERFACES` extension.

---

## 3. Actual Executed Test Results

| Command | Result | Exit Code |
| --- | --- | ---: |
| `pytest Research-003/tests/test_phase18b_hctt_cuda_runtime.py -v` | **`2 passed, 1 skipped in 0.21s`** *(skip: `torch` absent)* | `0` |
| `python -m probe1_world_model.hctt_cuda_qualification` | `PYTORCH_RUNTIME_BLOCKED` across all 3 gates | `2` |
| `pytest Research-003/tests` | **`389 passed, 17 skipped in 34.75s`** | `0` |

*Governance verified: `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`. Zero training, Modal, Isaac Sim, or cloud GPU jobs executed.*
