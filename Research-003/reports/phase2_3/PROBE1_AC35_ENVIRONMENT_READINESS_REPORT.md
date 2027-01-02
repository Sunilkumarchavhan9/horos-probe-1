# HOROS PROBE-1 — AC.35 Environment Readiness Report

**Date:** 2027-01-02  
**Mode:** Read-only inspection (no GPU allocated, no Isaac Sim / Modal launched, no packages installed).

## Local Host Inspection
| Requirement | Observed Value | Classification |
|---|---|---|
| OS | Windows 11 Home Single Language `10.0.26300` | `AVAILABLE` |
| Python (`.venv-torch`) | `3.12.10` | `AVAILABLE` |
| PyTorch (`.venv-torch`) | Installed (`True`) | `AVAILABLE` |
| System RAM | `15.21 GB` total (`6.09 GB` free) | `AVAILABLE` (offline tests only; tight for local Isaac Sim) |
| Disk (`C:`) | `803.19 GB` free | `AVAILABLE` |
| GPU (local, no alloc) | `NVIDIA GeForce RTX 5070 Laptop GPU`, Driver `621.47`, `8151 MiB` total / `6867 MiB` free | `AVAILABLE` (8 GB VRAM insufficient for Isaac Sim 5.1.0 reference target) |
| Local Isaac Sim 5.1.0 | `C:\isaacsim` absent, `isaacsim` module `False` | `MISSING` |
| Local Isaac Lab | `C:\IsaacLab` absent, `isaaclab` module `False` | `MISSING` |
| Local `modal` SDK / CLI | `.venv-torch` `modal=False`; `modal` not on `PATH` | `MISSING` |

## Target Remote Execution Environment (Previously Verified Live, AC.27 / AC.31)
| Requirement | Target | Classification |
|---|---|---|
| Modal L40S GPU | `1 × NVIDIA L40S` (`45508 MiB`, Driver `620.70.10`) | `NOT_VERIFIED` *(last live check AC.31; no RPC called in AC.35)* |
| Pinned Image (Path A) | `im-wL9XuJayzChwRHFFcTmd43` (Isaac Sim 5.1.0) | `NOT_VERIFIED` *(requires live launch or Modal CLI auth)* |
| `HOROS_USE_NGC_RUNTIME_SECRET` | Unset / disabled (default path) | `AVAILABLE` |
| Execution Controls | `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0` | `AVAILABLE` |
