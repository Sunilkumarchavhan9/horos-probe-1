# HOROS PROBE-1 — Phase 2.0 Simulator Runtime Qualification

**Runtime Verdict:** **`REMOTE_GPU_REQUIRED`** / **`SIMULATOR_RUNTIME_BLOCKED`**  
**Branch:** `research/probe1-p20-first-franka-sim-experience` (from `9b46a248c34a33cf27ee4aebacae8c1f75abe263`)

- **Local workstation:** Windows 11, `NVIDIA GeForce RTX 5070 Laptop GPU` (`8,151 MiB` VRAM, compute capability `12.0`), `15.2 GB` RAM, `torch==2.7.0+cu128`.
- **Missing simulator requirements:** `Ubuntu 22.04 Linux`, `isaacsim==5.1.0`, `isaaclab==2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), target VRAM (`24 GB+` RTX 4090 / `48 GB` L40S), and `32 GB+` RAM.
- **Machine-readable output:** `Research-003/reports/phase2_0/simulator_qualification.json`.
- **No cloud GPU, Modal job, or Isaac Sim instance was provisioned or launched.**
