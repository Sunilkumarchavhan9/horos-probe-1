# HOROS PROBE-1 — Literature Verification Register (Phase 0.1)

**Scope:** Verified bibliography, code/checkpoint/dataset availability, modalities, capabilities, and author-stated limitations for the 8 target works. Capabilities are marked absent only when confirmed by the reviewed paper/implementation; unverified items are marked `Not reported / unverified`.

---

## 1. PointWorld
- **Title & Authors:** *PointWorld: Scaling 3D World Models for In-The-Wild Robotic Manipulation* — Wenlong Huang, Yu-Wei Chao, Arsalan Mousavian, Ming-Yu Liu, Dieter Fox, Kaichun Mo, Li Fei-Fei (Stanford & NVIDIA).
- **Publication / Links:** [arXiv:2601.03782](https://arxiv.org/abs/2601.03782) (Jan 2026) | Code: [NVlabs/PointWorld](https://github.com/NVlabs/PointWorld).
- **License:** Apache 2.0 (code); third-party backbones (DINOv3, PTv3/Pointcept) under respective licenses; checkpoints under NVIDIA Open Model License.
- **Checkpoints & Datasets:** Pretrained weights on Hugging Face (`nvidia/PointWorld_models`); datasets (`nvidia/PointWorld-DROID`, `nvidia/PointWorld-BEHAVIOR`, ~2M trajectories / 500h).
- **Modalities & 3D Rep:** Input: 1 or few RGB-D frames (standardized `320x180`) + robot FK action sequence; Output: dense per-point 3D displacements (3D point flows) via Point Transformer V3 (up to ~1B params) + frozen DINOv3.
- **Action Conditioning:** Robot actions mapped via forward kinematics into 3D point flows (embodiment-agnostic).
- **Contact/Force, Sys-ID, Uncertainty:** No explicit 6-axis wrench head, no explicit $\mu$/mass sys-ID, no conformal uncertainty reported.
- **Published Results & Compute:** ~0.1 s per batched forward pass on Ampere/Hopper GPUs; demonstrated MPC planning takes a few seconds without closed-loop replanning. Zero-shot rigid/articulated/deformable manipulation. Requires `flash-attn`; PTv3 ~1B backbone targets >=16–24 GB+ VRAM.
- **Stated Limitations:** Occlusion under single/few-view RGB-D; VRAM/latency scaling with point density; drift on OOD materials/dynamics.

## 2. ContactWM
- **Title & Authors:** *Contact as a Unified World-Model Interface for Humanoid Whole-Body Interaction* — Yifei Yang, Yueyue Hou, Cheng Xu, Zhexin Zhang, Zhixin Wu, Yangyang Xu, Jiannan Li, Shengfeng He.
- **Publication / Links:** [arXiv:2612.12429](https://arxiv.org/abs/2612.12429) (Dec 8, 2026).
- **License / Code / Checkpoints:** Official public GitHub repository and checkpoints not indexed/released at initial Dec 2026 preprint announcement.
- **Modalities & 3D Rep:** Robot + object + scene surface geometry queried via differentiable nearest-surface **pairwise contact tokens**.
- **Action Conditioning:** Imagined robot state rollouts with gradient propagation through contact tokens.
- **Contact/Force, Sys-ID, Uncertainty:** Anticipates contact pre-impact via geometric contact tokens; no 6-axis wrist wrench supervision, explicit $\mu$/mass sys-ID, or conformal uncertainty reported.
- **Published Results & Compute:** Higher sample efficiency than PPO on humanoid whole-body climbing/manipulation; exact VRAM not reported.

## 3. ContactWorld
- **Title & Authors:** *ContactWorld: What Representations Matter for Vision–Tactile Latent World Models in Contact-Rich Manipulation* — Zhiyuan Zhang*, Pokuang Zhou*, Kaidi Zhang, Adeesh Desai, Temitope Amosa, Davood Soleymanzadeh, Jiuzhou Lei, Minghui Zheng, Yu She (Purdue & Texas A&M).
- **Publication / Links:** [arXiv:2606.13877](https://arxiv.org/abs/2606.13877) (Jun 2026) | Code: [PokuangZhou/ContactWorld](https://github.com/PokuangZhou/ContactWorld) | Site: [contact-world.github.io](https://contact-world.github.io).
- **License / Checkpoints / Datasets:** Checkpoints on Hugging Face (100k-step budget); open-source Zarr datasets across 12 contact-rich tasks (6 modalities: wrist/front RGB, point clouds, tactile RGB/depth/TacFF). Check repo `LICENSE` for exact terms.
- **3D Rep & Action Conditioning:** JEPA latent world model over point clouds + TacFF + CEM planner.
- **Contact/Force, Sys-ID, Uncertainty:** Tactile force field (`TacFF`) grounding; no explicit $\mu$/mass sys-ID or conformal uncertainty reported.
- **Published Results & Compute:** PointCloud+TacFF models are compact (`1.6M–5.4M` params vs `14M+` for image-based) and outperform RGB baselines on insertion/disassembly/screwing.

## 4. ParticleFormer
- **Title & Authors:** *ParticleFormer: A 3D Point Cloud World Model for Multi-Object, Multi-Material Robotic Manipulation* — Suning Huang, Qianzhong Chen, Xiaohan Zhang, Jiankai Sun, Mac Schwager (Stanford & RAI Institute).
- **Publication / Links:** CoRL 2025, [arXiv:2506.23126](https://arxiv.org/abs/2506.23126) | Site: [suninghuang19.github.io/particleformer_page/](https://suninghuang19.github.io/particleformer_page/).
- **License / Code / Checkpoints:** Managed via authors' lab release; check project site for repo/weights/license.
- **Modalities & 3D Rep:** Input: stereo/RGB-D point clouds + robot actions; Output: multi-step 3D point-cloud trajectories via Transformer + Chamfer/Hausdorff loss for MPC.
- **Contact/Force, Sys-ID, Uncertainty:** Multi-material (rigid, deformable, granular) point dynamics; no 6-axis wrench head, $\mu$/mass sys-ID, or conformal uncertainty reported.

## 5. PIN-WM
- **Title & Authors:** *PIN-WM: Learning Physics-INformed World Models for Non-Prehensile Manipulation* — Wenxuan Li, Hang Zhao, Zhiyuan Yu, Yu Du, Qin Zou, Ruizhen Hu, Kai Xu.
- **Publication / Links:** RSS 2025, [arXiv:2504.16693](https://arxiv.org/abs/2504.16693) | Code: [XuAdventurer/PIN-WM](https://github.com/XuAdventurer/PIN-WM).
- **License:** MIT License.
- **Modalities & 3D Rep:** Multi-view visual trajectories + 2D Gaussian Splatting (2DGS) observational loss + differentiable rigid-body physics simulator.
- **Contact/Force, Sys-ID, Uncertainty:** **Yes** — identifies $\mu$, restitution, and mass/inertia from few-shot exploratory pushes; generates "Digital Cousins" (physics/rendering randomization) for Sim2Real. No conformal calibration reported.
- **Compute & Limitations:** Backprop through 2DGS + differentiable physics typically targets 16–24 GB VRAM; focused on rigid-body non-prehensile pushing/sliding/flipping rather than articulated peg-in-hole.

## 6. GWM
- **Title & Authors:** *GWM: Towards Scalable Gaussian World Models for Robotic Manipulation* — Guanxing Lu, Baoxiong Jia, Puhao Li, Yixin Chen, Ziwei Wang, Yansong Tang, Siyuan Huang (Tsinghua, BIGAI, NTU).
- **Publication / Links:** ICCV 2025, [arXiv:2508.17600](https://arxiv.org/abs/2508.17600) | Code: [Gaussian-World-Model/gaussianwm](https://github.com/Gaussian-World-Model/gaussianwm).
- **License:** MIT License.
- **Modalities & 3D Rep:** Multi-view images -> feed-forward 3D Gaussians (Mast3R/Splatt3R) -> 3D VAE + Latent Diffusion Transformer (DiT) action-conditioned 3D rollout.
- **Contact/Force, Sys-ID, Uncertainty:** Visual/geometric propagation for neural simulation & MBRL; no 6-axis wrench, $\mu$/mass sys-ID, or conformal uncertainty reported.
- **Compute & Limitations:** High VRAM footprint (3D reconstruction + 3D VAE + DiT denoising; training targets 24–80 GB GPUs).

## 7. RoboWM-Bench
- **Title & Authors:** *RoboWM-Bench: A Benchmark for Evaluating World Models in Robotic Manipulation* — Feng Jiang, Yang Chen, Jingkai Xu, Yuchen Liu, Haifeng Wang, Zhenhao Shen, Jasper Lu, Shu Chen, Shengze Huang, Yuanfei Wang, Ruihai Wu, et al. (PKU & Tsinghua).
- **Publication / Links:** [arXiv:2604.19092](https://arxiv.org/abs/2604.19092) | Code: [fffstrong/RoboWM-Bench](https://github.com/fffstrong/RoboWM-Bench) | Site: [robowm-bench.github.io/RoboWM-Bench](https://robowm-bench.github.io/RoboWM-Bench/).
- **Focus:** Embodiment-grounded evaluation converting generated human-hand/robot manipulation videos into executable actions validated inside Isaac Lab simulation for spatial reasoning, contact prediction, and physical executability.

## 8. RoboWorld100
- **Title & Authors:** *RoboWorld100: Learning and Evaluating Robot World Models from Diverse Play* — Haowen Gong*, Qiming Qiu*, Mazeyu Ji*, Zhongyuan Bao, Zijian Wu, Kaiyan Xiao, Zhe Cheng, Shengzhe Gan, Xinglei Yu, Fangneng Zhan, et al.
- **Publication / Links:** arXiv (Dec 2026) | Site: [roboworld100.github.io](https://roboworld100.github.io/) / [boardersmoved.github.io/roboworld100-page](https://boardersmoved.github.io/roboworld100-page/).
- **Focus:** Human-play data collection + action-conditioned world-model evaluation across 104 task-platform settings and 10 interaction categories (visual quality, action consistency, task-progress consistency).
