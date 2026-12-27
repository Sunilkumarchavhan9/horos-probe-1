# HOROS PROBE-1 — Phase 1.9 Simulator Readiness Report (Isaac Sim 5.1.0 / Isaac Lab 2.3.2)

**Verdict:** **`REMOTE_GPU_REQUIRED_FOR_LIVE_COLLECTION`** *(local RTX 5070 Laptop GPU is ready for HCTT PyTorch workloads, **not** headless Isaac Sim 5.1.0 RGB-D collection)*

| Requirement | `Dockerfile.isaaclab23` Target | Local Workstation | Status |
| --- | --- | --- | :---: |
| OS | `Ubuntu 22.04 x86_64` | `Windows 11 Home 10.0.26200` (no WSL2) | **Mismatch** |
| GPU / VRAM | `RTX 4090 (24 GB)` or `L40S (48 GB)` | `RTX 5070 Laptop GPU (8 GB)` | **Under-sized** |
| System RAM | `32 GB+` recommended | `15.2 GB` total (`5.6 GB` free) | **Under-sized** |
| Disk Free | `~50–100 GB` container/cache | `818.6 GB` free on `C:\` | OK |
| Driver | `>= 580.65.06` | `621.47` | OK |
| Physics / Control / Obs Hz | `500 Hz / 100 Hz / 20 Hz` | Configured in `isaac_live_scene.py` | Ready |

*No Isaac Sim installation, cloud provisioning, or Modal job was executed during this audit.*
