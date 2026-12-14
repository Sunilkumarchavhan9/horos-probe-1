# HOROS PROBE-1 — Phase 0.4.3 Live Physics Qualification & Trajectory Collection Report

**Branch:** `research/probe1-phase0-4-3-live-physics-trajectory-collection`
**Base `main` Commit:** `2860972` (Phase 0.4.2 merged)
**Cloud Activity:** **ZERO** (no Modal image builds, no L40S provisioning, no paid jobs, no NVIDIA EULA acceptance).

---

## 1. Repository Audit & Closed Gaps

1. **Scene Spec & Physical Variation Mapping (`franka_peginhole_controller.py`):**
   - Added `episode_spec_to_scene_spec()` mapping `PhysicalContextSpec` (`object_mass_kg`, `static_friction`, `dynamic_friction`, `peg_radius_m`, `peg_length_m`, `hole_radius_m`, `initial_alignment_offset_m`, `control_hz`) into `LivePegInHoleSceneSpec`.
   - Added `verify_effective_simulator_config()` to fail closed (`ValueError`) whenever effective simulator parameters differ from requested `PhysicalContextSpec`.
2. **Franka Peg-in-Hole Controller (`FrankaPegInHoleController`):**
   - Deterministic 7-DoF joint-space controller across `approach`, `alignment`, `contact`, `insertion`, `recovery`, and `terminal` stages, plus `evaluate_episode_outcome()` which labels success/failure strictly from observed peg/hole geometry and contact forces.
3. **Live Trajectory Collection Loop (`trajectory_collector.py`):**
   - Replaced `NotImplementedError` in `collect_franka_peginhole_trajectories()` with the full collection pipeline (`SimulationEpisodeBackend`, `IsaacLabEpisodeBackend`, `bundle_to_hdf5_payload()` -> `save_episode_hdf5()`, `build_leakage_free_exp01_splits()`, `validate_exp01_dataset_quality()`, `collection_manifest.json` + detached SHA-256 sidecar `collection_manifest.manifest.json`).
   - Preserves `wrench_6d=None` (`NOT_IMPLEMENTED`), `tactile_forces=None` (`NOT_IMPLEMENTED`), and `rgb`/`depth` marked `UNAVAILABLE` unless cameras are enabled and validated.
4. **Modal Job Dispatch & CLI (`modal_sim_infra.py`, `modal_sim_app.py`, `run_phase043_collection.py`):**
   - Added `phase043_smoke_collection` and `phase043_pilot_collection` job kinds gated behind all 5 `HumanApprovalGate` flags and `NvidiaEulaAcceptanceRecord`.

---

## 2. Strict Human Approval & Cost-Control Boundary

Live Isaac Sim `5.1.0` / Isaac Lab `v2.3.2` execution is **BLOCKED_BY_APPROVAL** (local Windows RTX 4050 `6141 MiB` VRAM cannot run the full dual-camera Ubuntu 22.04 scene).

Before executing any remote workload, explicit human approval is required for:

1. **Exact Operations:**
   - Step A: `phase03g_qualification` (11-point runtime/Vulkan/RTX/Franka/contact/RGB-D qualification)
   - Step B: `phase043_smoke_collection` (1-episode deterministic smoke collection + HDF5 integrity verification)
   - Step C: `phase043_pilot_collection` (12-configuration pilot collection)
2. **GPU Type & Memory:** `NVIDIA L40S` (48 GB VRAM), 32 GiB host RAM.
3. **Estimated Runtime & Compute Cost (Modal L40S ~$2.30/hr est.):**
   - Step A (`phase03g_qualification`, 900s cap): `~3-5 min` active runtime (`~$0.15 - $0.20` compute; max cap `$1.00`).
   - Step B (`phase043_smoke_collection`, 900s cap): `~3-5 min` active runtime (`~$0.15 - $0.20` compute).
   - Step C (`phase043_pilot_collection`, 1800s cap): `~10-20 min` active runtime (`~$0.40 - $0.80` compute).
4. **Image-Build Cost (Separate):** First cold build of `Dockerfile.isaaclab23` (CPU build + Isaac Sim 5.1.0 / Isaac Lab v2.3.2 pip/git layers) takes `~15-25 min` once and is cached in Modal image layers (`~$0.10 - $0.30` CPU/storage build cost estimate).
5. **Storage & Remote-Write Cost:** Persistent Modal Volumes `horos-probe1-sim-outputs` and `horos-probe1-kit-cache` (`< 10 GB` for pilot HDF5 + Kit shader cache, negligible monthly GB-month storage).
6. **NVIDIA EULA Requirement:** Running Isaac Sim 5.1.0 requires explicit personal acceptance of `NVIDIA-Isaac-Sim-5.1.0-EULA` (`--accept-nvidia-eula` + `--eula-accepted-at <ISO-8601-UTC>` + `--approver <NAME>`).

**Exact Operator Command (Dry-Run First, Then Approved Smoke Collection):**
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py --job-id phase043-smoke-01 --job-kind phase043_smoke_collection --max-duration-seconds 900 --max-spend-usd 1.00
```
