# HOROS PROBE-1 — Phase 0.1 Exit Review

**Status:** `PHASE_0_1_COMPLETE_READY_FOR_PHASE_0_2_DECISION`  
**Scope:** Literature verification, data modality audit, 3D Benchmark v0.1 design, baseline compute feasibility, and specification corrections. No training, no new authorizations, and no data collection were executed.

---

## 1. Phase 0.1 Checklist

| Requirement | Deliverable | Status |
| :--- | :--- | :---: |
| Verify 8 target papers/repos (`PointWorld`, `ContactWM`, `ContactWorld`, `ParticleFormer`, `PIN-WM`, `GWM`, `RoboWM-Bench`, `RoboWorld100`) | `PROBE1_LITERATURE_VERIFICATION_REGISTER.md` | **DONE** |
| Audit actual PROBE-1 Stage 3 train/val episodes & simulator assets (no calib/test access) | `PROBE1_DATA_MODALITY_AUDIT.json` | **DONE** |
| Design first 3D contact-rich benchmark (`peg_in_hole` + paired counterfactuals) | `PROBE1_3D_BENCHMARK_V0.1.md` | **DONE** |
| Assess local RTX 4050 (6 GB) vs. cloud GPU baseline feasibility | `PROBE1_BASELINE_COMPUTE_FEASIBILITY.md` | **DONE** |
| Correct statistical calibration, gap qualification, and RGB-D assumptions in merged docs | Updated `PROBE1_*.md` in `Research-003/frontier_3d_world_model/` | **DONE** |

---

## 2. Key Gate Findings

1. **Stage 3 Data Is Not RGB-D Compatible (`stage3_episodes_rgbd_compatible: false`):** Existing `stage3_production` `.npz` files contain only 23D/15D state vectors, 5D/6D actions, and 6-axis wrenches. There are zero RGB-D images, point clouds, camera matrices, or URDF/mesh assets in the repository.
2. **Local GPU (`RTX 4050 6 GB`) Scope:** Sufficient for HCTT-256 Exp 3B (frozen 1D baseline) and lightweight ContactWorld JEPA inference (`1.6M–5.4M` params), but **insufficient** for PointWorld (~1B PTv3), GWM (Mast3R + 3D VAE + DiT), or PIN-WM (2DGS + differentiable physics).
3. **Recommended Next Gate (Requires Separate Human Approval):**
   - **Option A (Hardware + Benchmark v0.1 Generation):** Provision >=24 GB / 40–80 GB GPU + Isaac Lab v2.3 / Isaac Sim 5.1 asset pipeline to generate Benchmark v0.1 `peg_in_hole` RGB-D + paired counterfactual episodes.
   - **Option B (Local 6 GB First Step):** Reproduce lightweight ContactWorld JEPA baseline on its public Zarr dataset locally while preparing Isaac Lab URDF/camera assets.
