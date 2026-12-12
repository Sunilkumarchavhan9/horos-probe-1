# HOROS PROBE-1 — Frontier 3D World Model Research Gap Analysis

**Branch:** `research/probe1-frontier-3d-world-model`  
**Reference Baseline:** HCTT-256 Experiment 3B (`hctt256_stage3_exp3b_conservative_lr_v1`, `IMPROVED_OVER_EXP3A_BUT_REGRESSIONS_REMAIN`)  
**Policy:** Literature-grounded gap analysis only. No novelty claims without direct comparison to published methods.

---

## 1. Empirical Motivation from HCTT-256 Experiment 3B

Read-only Stage 3 validation of HCTT-256 Experiment 3B (`exp3b_v1/best.pt`, Epoch 35) established that even with unit-invariant state scaling and conservative fine-tuning (`3e-5 -> 5e-5 -> 5e-6`), a **1D proprioceptive/state-only Transformer** hits structural physical limits:
- **Contact-transition error concentration:** `H1` state MSE on contact transitions (`mode(t) != mode(t+1)`) is **385× higher** than steady contact in `compliant_prelift` (`0.088689` vs `0.000230`) and **7.1× higher** in `peg_in_hole` (`23.0725` vs `3.2661`), with `peg_in_hole` `H1` wrench MSE **39.6× higher** (`0.4838` vs `0.0122`).
- **Sliding vs. Impact/FirstContact confusion:** Without explicit 3D contact geometry or surface normals, `peg_in_hole` `Sliding` F1 remains `0.2851` (`v1: 0.4954`), with `83/359` `Sliding` steps misclassified as `Impact` and `63/359` as `FirstContact`.
- **Zero-variance property coupling:** Without geometric/inertial priors, `peg_in_hole` constant-mass (`0.35 kg`) RMSE drifted to `0.0613` (`r = 0.4502` with predicted friction).
- **No 3D perception or counterfactual intervention:** HCTT-256 has no RGB-D/point-cloud geometry, no persistent 3D object state, and no mechanism for counterfactual physical reasoning (e.g., *"what happens if friction $\mu$ doubles or peg clearance shrinks?"*).

---

## 2. Literature Comparison Across 8 Frontier Dimensions

| Method | RGB-D / Point-Cloud Perception | Persistent 3D Geometry | Articulated Robot & Object Rep. | Contact Geometry & Interaction Graphs | Force-Grounded Physical Dynamics | Action-Conditioned 3D Future Prediction | Counterfactual Physical Reasoning | Uncertainty & Physical-Property Est. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PointWorld** (2025/2026) | Partial RGB-D point clouds + Point Transformer V3 / DINOv3 | Per-point 3D displacement fields (single/multi-view) | Robot actions mapped via FK into 3D point flows (embodiment-agnostic) | Implicit via dense point proximity; no explicit contact-mode graph | Kinematics/displacement-driven; no explicit 6-axis wrench supervision | **Yes** — real-time (~0.1 s) dense 3D point flow rollout for MPC | Limited to action-conditioned rollouts; no latent $\mu$/mass intervention | No explicit $\mu$/mass sys-ID or calibrated conformal uncertainty |
| **ContactWM** (2026) | State + scene geometry queries (whole-body humanoid focus) | Mesh/surface geometry queries | Articulated humanoid links + object surfaces | **Yes** — pairwise contact tokens via differentiable nearest-surface queries | Implicit contact-anticipated dynamics; no 6-axis wrist wrench head | **Yes** — unified robot + object state prediction | Differentiable gradients through contact tokens | No explicit friction/mass sys-ID or conformal calibration |
| **ContactWorld** (2026) | Point clouds + tactile features (`TacFF`) | Latent JEPA representation of 3D + tactile state | Robot end-effector + manipulated object | Tactile + geometric contact encoding | Tactile-grounded contact-rich insertion/alignment | **Yes** — latent JEPA rollout + CEM planner | Action-conditioned latent rollouts only | No explicit physical-property ($\mu$, mass) head or conformal UQ |
| **ParticleFormer** (2025) | Stereo / RGB-D point clouds (no manual 3D mesh/GNN tuning) | Transformer over 3D point/particle clouds | Multi-material (rigid, deformable, flexible) particles | Implicit particle attention + Chamfer/Hausdorff loss | Purely geometric particle displacement; no wrench/force head | **Yes** — multi-step 3D point cloud rollout for MPC | Action-conditioned rollouts; no explicit physical parameter swap | No explicit $\mu$/mass estimation or calibrated uncertainty |
| **PIN-WM** (RSS 2025) | Multi-view / observational Gaussian Splatting | 3D Gaussian primitives + rigid-body state | Rigid bodies (non-prehensile pushing/sliding) | Differentiable rigid-body physics simulator contact | Differentiable physics parameters (friction, restitution) | **Yes** — physics-simulated 3D Gaussian rollout | **Partial** — "Digital Cousins" perturb $\mu$/mass for Sim2Real | **Yes** — identifies rigid-body $\mu$/restitution via few-shot interaction |
| **GWM** (ICCV 2025) | Multi-view / reconstructed 3D Gaussians | 3D VAE latent over Gaussian splats | Scene-level Gaussian primitives | Implicit visual/spatial diffusion | Visual-geometric propagation; no explicit wrench/force grounding | **Yes** — Latent Diffusion Transformer (DiT) 3D rollout | Action-conditioned visual simulation | No physical-property sys-ID or conformal calibration |
| **HCTT-256 Exp 3B** *(Local 1D Baseline)* | **None** (state/wrench vectors only) | **None** | Implicit in 23D/15D task state vectors | **None** (5-mode classification head only) | **Yes** — 6-axis wrench prediction + uncertainty | 1D state/wrench rollout (`H=1..20`) | **None** | **Partial** — $\mu$/mass + logvar + trust (uncalibrated) |

---

## 3. Genuine Research Gaps Identified

No single existing method in the table above simultaneously satisfies all requirements for **contact-rich, force-grounded, certifiable physical manipulation**:

1. **Gap 1 — Force-Grounded 3D Contact-Token Dynamics:** PointWorld, ParticleFormer, and GWM predict 3D geometry/point-flows without 6-axis wrench supervision or explicit contact-mode transitions (`Free / FirstContact / Sticking / Sliding / Impact`). Conversely, ContactWM models pairwise contact tokens without explicit 6-axis wrench grounding or system identification.
2. **Gap 2 — Articulated + Multi-Object Persistent 3D World State with Latent Physical Properties:** PIN-WM identifies rigid-body friction/mass via differentiable physics + Gaussian Splatting for non-prehensile pushing, but does not scale to articulated robot-object contact graphs with 6-axis wrench and multi-modal contact transitions (peg-in-hole insertion, compliant prelift).
3. **Gap 3 — Counterfactual Physical Reasoning Under Partial Observability:** Existing 3D world models condition on **actions** ($a_{t:t+H}$), not on **counterfactual physical parameter interventions** ($\text{do}(\mu \leftarrow \mu')$, $\text{do}(m \leftarrow m')$, $\text{do}(\text{clearance} \leftarrow c')$) decoupled from geometry.
4. **Gap 4 — Calibrated Uncertainty & Conformal Guarantees in 3D Rollouts:** None of PointWorld, ContactWM, ContactWorld, ParticleFormer, PIN-WM, or GWM provide split-conformal, out-of-distribution-aware physical error bounds verified on held-out contact-rich benchmarks.
