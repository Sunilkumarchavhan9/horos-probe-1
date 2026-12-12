# HOROS PROBE-1 — Isaac Sim 5.1.0 & Isaac Lab v2.3.2 Installation Runbook

**Target Host:** Ubuntu `22.04` LTS (`x86_64`, `glibc >= 2.35`), NVIDIA Driver `>= 580.65.06`, `>= 16 GiB` VRAM (`24 GiB+` recommended), `>= 32 GB` RAM, `>= 50 GB` free disk.  
**Status:** **NOT_YET_TESTED_ON_CLEAN_HOST** — Procedure aligned with official `IsaacLab v2.3.2` (`pip_installation.rst`), not yet executed on a clean Ubuntu 22.04 host.  
**Do NOT run on the local Windows/Python 3.12 development environment.**

---

## 1. Create Isolated Python 3.11 Environment

```bash
python3.11 -m venv ~/envs/probe1_isaaclab23
source ~/envs/probe1_isaaclab23/bin/activate
python -m pip install --upgrade pip
```

## 2. Install Pinned Isaac Sim 5.1.0 & CUDA PyTorch

```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

## 3. Clone & Install Pinned Isaac Lab v2.3.2 (`37ddf626871758333d6ed89cf64ad702aef127d0`)

At the pinned commit, the repository root has no `setup.py` or `setup.cfg`; install all extensions under `source/` using the official installer script:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
git checkout 37ddf626871758333d6ed89cf64ad702aef127d0
./isaaclab.sh --install
```

## 4. Install PROBE-1 Research-003 Dependencies & Validate

```bash
pip install numpy h5py pytest
export ISAACLAB_GIT_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0
cd /path/to/horos-probe-1
PYTHONPATH=Research-003/src python -m probe1_3d.runtime_preflight
PYTHONPATH=Research-003/src pytest Research-003/tests -v
```
`runtime_preflight` must report `"status": "READY_FOR_SMOKE_TEST"` before any smoke test is executed.
