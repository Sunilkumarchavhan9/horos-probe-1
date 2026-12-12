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
3. **Fair Input / Evaluation Parity:**
   - All 3D baselines receive the exact same RGB-D/point-cloud + proprioception inputs on the identical Stage 3/4 episode splits.
   - Baselines without wrench heads are evaluated on 3D geometric rollout + task success; baselines with wrench/contact heads are evaluated on the full force-grounded suite.
4. **No Protected-Split Leakage:** Calibration, test, and blind holdout splits remain locked until a baseline passes read-only validation preflight and receives explicit human evaluation authorization.
