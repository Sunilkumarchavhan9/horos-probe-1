# HOROS PROBE-1 — Phase 2.1 Runtime Qualification

- **Hardened Gate:** `IMPLEMENTED` / `UNIT_TESTED`
- **Live Simulator Runtime:** `REMOTE_GPU_REQUIRED` / `BLOCKED`
- **Machine-Readable Artifact:** `Research-003/reports/phase2_1/remote_runtime_qualification.json`

## Hardened Checks Implemented (`probe1_world_model/phase20_sim_runner.py`)
`evaluate_runtime_qualification()` and `probe_simulator_runtime()` (`probe1_p21_simulator_qualification_v1.1`) now strictly enforce:
- Exact OS & Linux distribution release (`ubuntu 22.04` via `/etc/os-release`)
- Exact Python version
- NVIDIA host driver version (`nvidia-smi`)
- CUDA runtime version (`torch.version.cuda`)
- Exact PyTorch version (`2.7.0`)
- GPU name & minimum VRAM (`>= 24,000 MiB`, configurable)
- System RAM (`>= 32.0 GB`, configurable; read via `/proc/meminfo` on Linux, `GlobalMemoryStatusEx` on Windows)
- Exact Isaac Sim version (`5.1.0` via package metadata / `__version__`) — bare importability is **rejected**
- Exact Isaac Lab version (`2.3.2` / `v2.3.2` via package metadata / `__version__`)
- Headless renderer availability indicator (Vulkan ICD manifest or `DISPLAY`)

## Observed Local Result
- **Verdict:** `REMOTE_GPU_REQUIRED`
- **OS:** Windows 11 (`10.0.26300`)
- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`8123.8 MiB` PyTorch / `8151 MiB` nvidia-smi, driver `621.47`)
- **RAM:** `15.21 GB` (`< 32.0 GB` target)
- **Isaac Sim 5.1.0:** Missing
- **Isaac Lab 2.3.2:** Missing
- **Headless startup/shutdown:** **NOT EXECUTED** (no qualified remote Isaac Sim runtime available).
