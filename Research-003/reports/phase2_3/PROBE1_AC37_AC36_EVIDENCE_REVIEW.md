# HOROS PROBE-1 — AC.37 AC.36 Evidence Review

**Date:** 2027-01-02  
**Source Run:** `phase23ac35-isaac510-lifecycle-01` (Modal app `ap-StDVCEMnLollcUBYsrCE35`, `task-4588`)  
**D4 Classification:** **RESOLVED FOR THE TESTED OWNER-THREAD STRATEGY B PATH ONLY** *(not universal shutdown verification)*

## Independently Verified Live Facts
- **Image:** `im-wL9XuJayzChwRHFFcTmd43` *(zero rebuild)*
- **Simulator:** Isaac Sim `5.1.0` (`kit_20270102_073441.log`)
- **GPU / Driver:** `NVIDIA L40S` (`46068 MB`), Driver `620.70.10`, Vulkan
- **Wall duration:** `11.221 s` (~10.2 s startup + `< 1.0 s` close)
- **Shutdown timeout (`15.0 s`):** Not triggered
- **Return code:** `0`
- **Container cleanup:** `0` active containers; app `stopped`, `Tasks: 0`
- **Est. cost:** `~$0.0072 USD` (invoice authoritative)
- **Caveat preserved:** Post-close JSON returned `null` because `sim_app.close()` exited the inner Python process directly before post-close print executed.
