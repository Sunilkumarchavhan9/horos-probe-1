# HOROS PROBE-1 — Baseline Reproduction & Compute Feasibility

**Local Hardware Verified:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` / 6 GB VRAM).

---

## 1. Feasibility Matrix on Local RTX 4050 (6 GB VRAM)

| Model | Official Weights | Local Code / Env Feasibility | Expected VRAM | RTX 4050 (6 GB) Inference? | Training Hardware Required | Benchmark v0.1 Input Compatibility | Fairly Comparable Metrics |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| **HCTT-256 Exp 3B** *(Frozen 1D Ref)* | **Yes** (`exp3b_v1/best.pt`) | **Native** (verified `1,555 MiB` VRAM) | ~1.6 GB | **Yes** | RTX 4050 (6 GB) | 1D state + 6-axis wrench (no RGB-D) | Wrench MSE, Contact F1, $\mu$/$m$ $R^2$/RMSE, OOD AUROC |
| **ContactWorld (JEPA)** | **Yes** (Hugging Face, 100k-step) | Python + Zarr + JEPA (`1.6M–5.4M` params) | ~2–6 GB (inf.) / 8–16 GB (train) | **Yes (inference)** | 1× 16–24 GB GPU | Point cloud + 6-axis wrench/TacFF proxy | Latent rollout / CEM task success, contact-rich insertion |
| **PointWorld** | **Yes** (`nvidia/PointWorld_models`) | Requires `flash-attn` + PTv3 (`~1B` params for Large) | ~16–24 GB+ | **No (Large ~1B)**; needs smaller variant or >=16 GB cloud GPU | 1× A100/H100 (40–80 GB) or multi-GPU | RGB-D (`320x180`) + FK 3D point flow | 3D point displacement L2 / Chamfer (no wrench/sys-ID) |
| **ParticleFormer** | Check project site | Point-cloud Transformer + Chamfer/Hausdorff | ~8–16 GB (inf.) / 24 GB+ (train) | **Marginal** (small batch/point count only) | 1× 24 GB GPU (RTX 4090 / A6000) | Stereo/RGB-D point cloud + actions | 3D point cloud Chamfer / Hausdorff (no wrench/sys-ID) |
| **PIN-WM** | Check `XuAdventurer/PIN-WM` | 2DGS + differentiable rigid-body physics | ~16–24 GB | **No** (2DGS + diff-physics backprop) | 1× 24 GB GPU | Multi-view RGB + rigid pushing | $\mu$/mass sys-ID on rigid pushing (not articulated peg-in-hole) |
| **GWM** | Check `Gaussian-World-Model/gaussianwm` | Mast3R/Splatt3R + 3D VAE + DiT | ~16–24 GB (inf.) / 24–80 GB (train) | **No** | A100/H100 (40–80 GB) | Multi-view RGB -> 3D Gaussians + actions | 3D Gaussian visual rollout (no wrench/sys-ID) |
| **ContactWM** | **No** (not yet released) | Paper only (`arXiv:2612.12429`) | Not reported | **No** (no public weights/code) | Not reported | Pairwise contact tokens (humanoid) | Literature reference only until code release |

---

## 2. Reproduction & Compute Conclusions

1. **Immediate Local Baseline (`RTX 4050 6 GB`):** Only **HCTT-256 Exp 3B** (frozen 1D reference) and **ContactWorld (JEPA, `1.6M–5.4M` params)** inference fit comfortably within 6 GB VRAM.
2. **Cloud / Workstation GPU Requirement (`>=24 GB` / `40–80 GB`):** Running **PointWorld**, **ParticleFormer**, **PIN-WM**, and **GWM**—and generating/training on `320x180` / `640x480` RGB-D + Isaac Lab 5.x simulation—requires provisioning a >=24 GB GPU (RTX 4090 / A6000) or 40–80 GB A100/H100 node.
3. **No False Reproductions:** We will not claim to reproduce PointWorld, PIN-WM, GWM, ParticleFormer, or ContactWM results until their official protocols are executed on the exact required hardware.
