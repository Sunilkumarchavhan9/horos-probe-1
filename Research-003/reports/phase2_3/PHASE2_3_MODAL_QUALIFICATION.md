# HOROS PROBE-1 — Phase 2.3 Modal Qualification Plan

- **Verdict:** `OWNER_APPROVAL_REQUIRED`
- **Modal Resource Provisioned:** `false`
- **Workspace:** `sunilkumarchavhan9` (`modal 1.7.1`, `0` active apps)
- **Target GPU:** Modal `L40S` (`48 GB` VRAM, `32 GB+` RAM)
- **Volumes:**
  - `horos-probe1-kit-cache` → `/vol/kit_cache` (reuses `xdg_cache`)
  - `horos-probe1-sim-outputs` → `/vol/sim_outputs` (`smoke_test_reports`, `datasets`)
- **NVIDIA EULA:** Explicit human acceptance required at runtime (`ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` never pre-set).
- **Cleanup:** `min_containers=0`, `single_use_containers=True`, `retries=0`, deadline cancel with `terminate_containers=True`.
