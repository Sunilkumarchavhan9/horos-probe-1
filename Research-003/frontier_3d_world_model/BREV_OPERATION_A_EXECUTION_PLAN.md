# HOROS PROBE-1 — Brev Operation A Execution Plan

**Date:** 2026-12-16  
**Target Job ID:** `phase03g-brev-qual-01`  
**Status:** `PENDING_AUTH_AND_FOUNDER_APPROVAL` (`ZERO` instances created)

---

## 1. Preconditions Before Provisioning
1. Complete browser authentication in WSL2:
   ```bash
   wsl -d Ubuntu-22.04 -- /home/sunil_kumar/.local/bin/brev login
   wsl -d Ubuntu-22.04 -- /home/sunil_kumar/.local/bin/brev list orgs
   wsl -d Ubuntu-22.04 -- /home/sunil_kumar/.local/bin/brev list
   ```
2. Obtain explicit founder authorization for Brev `g6e.2xlarge` provisioning (`$2.69/hr`) and `NVIDIA-Isaac-Sim-5.1.0-EULA` acceptance.

## 2. Exact Next Command for Authorized Operation A Provisioning (DO NOT EXECUTE WITHOUT APPROVAL)
```bash
brev create horos-probe1-operation-a --type g6e.2xlarge --min-disk 150
```

## 3. On-Instance Qualification Sequence (After `brev shell horos-probe1-operation-a`)
1. Run `Research-003/scripts/brev_runtime_preflight.py --host-only --persistent-dir /home/ubuntu/workspace/horos_artifacts` (must return `READY_FOR_BREV_QUALIFICATION`).
2. Build `Research-003/docker/Dockerfile.isaaclab23` with explicit EULA build args.
3. Run `Research-003/scripts/run_phase03g_qualification.py --supervised --job-id phase03g-brev-qual-01 --execute ...` inside the container with `/home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs`.
4. Stop/delete the Brev instance (`brev stop horos-probe1-operation-a` or `brev delete horos-probe1-operation-a`) immediately after downloading artifacts.
