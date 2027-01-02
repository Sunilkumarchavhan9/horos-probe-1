# HOROS PROBE-1 — AC.36 Runtime Evidence (Live Executed)

**Date:** 2027-01-02  
**Modal App ID:** `ap-StDVCEMnLollcUBYsrCE35`  
**Task Log:** `task-4588.log`  
**Exact Launch Command:**
```powershell
& "C:\Users\sunil kumar chavhan\Documents\GitHub\horos-probe-1\.venv-modal\Scripts\modal.exe" run "C:\Users\sunil kumar chavhan\.gemini\antigravity\brain\80300707-e849-421e-b4b7-397c5e896b6c\scratch\ac36_lifecycle_only_run.py"
```

## Raw Observed Outcome
- `returncode`: `0`
- `wall_duration_s`: `11.221`
- `report`: `null` *(Kit/Isaac Sim `sim_app.close()` exited the process with code `0` directly on the main thread before post-close JSON print)*
- `gpu`: `NVIDIA L40S` (`46068 MB`, Driver `620.70.10`, Vulkan)
- `isaac_sim`: `5.1.0` (`kit_20270102_073441.log`)
- `os`: `Ubuntu 22.04.5 LTS` (Kernel `4.19.0-gvisor`)
- `contact_steps`: `0` | `training_occurred`: `False` | `persistence_occurred`: `False` | `checkpoint_created`: `False`
- `stderr_tail`: `cat: '/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor': No such file or directory` (benign container sysfs notice)
