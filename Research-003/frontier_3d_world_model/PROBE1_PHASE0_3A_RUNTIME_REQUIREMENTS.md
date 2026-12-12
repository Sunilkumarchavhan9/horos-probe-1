# HOROS PROBE-1 — Phase 0.3A Runtime Requirements

**Target Stack:** Ubuntu `22.04` LTS (`x86_64`, `glibc >= 2.35`), Python `3.11.x`, Isaac Sim `5.1.0`, Isaac Lab `2.3.x` (`v2.3.2` @ `37ddf626871758333d6ed89cf64ad702aef127d0`).

---

## 1. Local Development Machine Audit (`runtime_preflight.py`)

| Parameter | Local Value (Verified) | Target Requirement | Status |
| :--- | :--- | :--- | :---: |
| Operating System | `Windows-11-10.0.26300-SP0` (`AMD64`) | Ubuntu `22.04` LTS (`x86_64`) | **BLOCKED** |
| Python Version | `3.12.10` | `3.11.x` (strictly required) | **BLOCKED** |
| GPU & VRAM | `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140 MiB` / `6141 MiB`) | `16 GB` min / `24 GB+` dual RGB-D target | **BLOCKED** |
| NVIDIA Driver / CUDA | Driver `617.42`, Torch CUDA `12.6` | Driver `>= 580.65.06` (Ubuntu 22.04) | **OK (Win)** |
| CPU Cores | `12` | `>= 8` cores recommended | **PASS** |
| Free Disk Space (`C:`) | `217.43 GB` (`447.4 GB` total) | `>= 50 GB` free for Isaac Sim + Lab | **PASS** |
| System RAM | *Unverified in sandboxed CIM/WMI* | `>= 32 GB` recommended | **UNVERIFIED** |
| `isaacsim` / `isaaclab` | Not installed (`null`) | `isaacsim==5.1.0`, `IsaacLab v2.3.2` | **BLOCKED** |

**Conclusion:** The local Windows RTX 4050 (`6141 MiB`) machine is strictly a CPU/unit-test & 1D-reference development host and **cannot** run the Isaac Lab 2.3 / Isaac Sim 5.1 dual RGB-D scene.
