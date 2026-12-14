# HOROS PROBE-1 — Phase 0.3F Implementation Plan & Approval Checklist

## 1. Human Approval Checklist (Required Before Any Live Execution)
- [ ] `nvidia_eula_accepted` (explicit NVIDIA Isaac Sim EULA acceptance)
- [ ] `approve_remote_image_build` (Modal build of `Dockerfile.isaaclab23`)
- [ ] `approve_gpu_provisioning` (Modal `L40S`, `32768 MiB` RAM)
- [ ] `approve_paid_job_execution` (run `run_phase03f_qualification.py --execute`)
- [ ] `approve_remote_artifact_write` (commit report to `/vol/sim_outputs/smoke_test_reports`)

## 2. Approved Execution Command (Operator-Triggered Only via Modal)
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase03f-qual-live-01 `
  --job-kind phase03f_qualification `
  --execute `
  --accept-nvidia-eula `
  --approve-remote-image-build `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "SUNIL KUMAR CHAVHAN"
```

## 3. Next Milestone (Phase 0.3G)
After Phase 0.3F achieves `PASS` on Modal `L40S`, **Phase 0.3G** will validate live physical peg-to-hole insertion, `force_matrix_w` wall-contact activation/deactivation, and `workspace_rgbd` / `wrist_rgbd` peg-hole visibility.
