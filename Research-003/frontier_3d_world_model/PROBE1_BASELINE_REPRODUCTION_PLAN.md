# HOROS PROBE-1 — Baseline Reproduction Plan

**Branch:** `research/probe1-frontier-3d-world-model`  
**Status:** Planning Specification Only (No Training Authorized)

---

## 1. Purpose

Establish verified, reproducible reference baselines on the PROBE-1 benchmarks **before** claiming any architectural improvement from the new 3D world model.

---

## 2. Baselines to Reproduce / Preserve

| Baseline | Modality | Role in Benchmark | Source / Reference |
| :--- | :--- | :--- | :--- |
| **HCTT-256 Exp 3B** (`exp3b_v1/best.pt`) | 1D state + 6-axis wrench | Frozen state-only reference baseline | Local frozen checkpoint (`7167d72c...`) |
| **HCTT-256 Exp 1** (`v1/best.pt`) | 1D state + 6-axis wrench | Frozen `v1` kinematics/sliding reference | Local frozen checkpoint (`66abf755...`) |
| **PointWorld** | RGB-D point cloud + FK point flows | Open-weights 3D point-flow world model | Official PointWorld repo / weights |
| **ParticleFormer** | Stereo/RGB-D point cloud Transformer | Multi-material 3D point cloud dynamics | Official ParticleFormer implementation |
| **ContactWorld (JEPA)** | Point cloud + tactile/force features | Contact-rich latent JEPA + CEM planner | Official ContactWorld implementation |
| **PIN-WM** | Gaussian Splatting + diff. rigid-body physics | Physics-informed $\mu$/mass ID + Sim2Real | Official PIN-WM implementation |
| **GWM** | 3D VAE + Latent Diffusion Transformer (DiT) | Scalable 3D Gaussian scene rollout | Official GWM implementation |

---

## 3. Reproduction Protocol

1. **Environment & Pinning:** Each external baseline is reproduced in an isolated environment with pinned commit SHA, dependency lockfile, and deterministic seed (`3402026`).
2. **Sanity Check on Published Task:** Verify published metric reproduction (within reported tolerance) on at least one official benchmark task before adapting to PROBE-1 splits.
3. **Fair Input / Evaluation Parity (Stage 3 vs. Benchmark v0.1):**
   - **Important Data Constraint:** As verified in `PROBE1_DATA_MODALITY_AUDIT.json`, existing Stage 3 episodes (`stage3_production`) contain only 1D/state-vector + 6-axis wrench trajectories (`stage3_episodes_rgbd_compatible: false`) and **cannot** be fed to RGB-D or point-cloud 3D baselines.
   - 3D baselines (PointWorld, ParticleFormer, ContactWorld, PIN-WM, GWM) will be evaluated **only** on Benchmark v0.1 (`PROBE1_3D_BENCHMARK_V0.1.md`) once RGB-D/point-cloud episodes are generated, while **HCTT-256 Exp 3B** (`exp3b_v1/best.pt`) remains the frozen 1D reference baseline on shared state/wrench/contact/sys-ID metrics.
4. **No Protected-Split Leakage:** Calibration, test, and blind holdout splits remain locked until a baseline passes read-only validation preflight and receives explicit human evaluation authorization.
