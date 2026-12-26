# HOROS PROBE-1 — Phase 1.7 Runtime, Data & Training Qualification Report

**Final Verdict:** **`RUNTIME_BLOCKED`** *(configuration & preflight validator complete and verified; live Isaac Sim 5.1.0 / Lab 2.3.2 and PyTorch `cu128` runtimes are not installed in this `.venv`)*  
**Branch:** `research/probe1-p17-first-learned-franka-wm` (from `origin/main` @ `c8c8f5edc8ea06303dec9df9b2446af336aca574`)

---

## 1. Local Workstation Hardware Probe (Actual Output)

| Resource | Measured Value | Compatibility |
| --- | --- | --- |
| GPU | `NVIDIA GeForce RTX 5070 Laptop GPU` | Suitable for small-batch PyTorch `cu128` (Blackwell `sm_120`); **under-sized** for headless Isaac Sim 5.1.0 RGB-D |
| Driver | `621.47` | Supports CUDA 12.8 |
| VRAM | `8,151 MiB` total / `6,737 MiB` free | Below `Dockerfile.isaaclab23` target (`RTX 4090 24 GB` / `L40S 48 GB`) |
| OS | `Windows 11 Home Single Language 10.0.26200` | `Dockerfile.isaaclab23` targets `Ubuntu 22.04 x86_64` |
| System RAM | `15.2 GB` total / `5.6 GB` free | Below comfortable Isaac Sim 5.1.0 envelope (`32 GB+`) |

---

## 2. Reproducible PyTorch `cu128` Setup (Owner-Approved Only — Not Executed Automatically)

```powershell
py -3.12 -m venv .venv-torch
.\.venv-torch\Scripts\Activate.ps1
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Training Configuration & Authorization Gate Status

- Config: `Research-003/configs/probe1_p17_franka_hctt256_training_config.json`
- Preflight CLI: `Research-003/src/probe1_world_model/training_preflight.py`
- Governance constants verified untouched in `Research-002/src/world_model_vnext/runner.py`:
  - **`TRAINING_PERMITTED = 0`**
  - **`EXECUTION_AUTHORIZED = 0`**
- Dataset manifest SHA-256 verified: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1` (`real_pilot_collected: false`).
- Zero training, Modal jobs, GPU provisioning, or live Isaac Sim executed.
