# HOROS PROBE-1 — 3D World Model Architecture Specification

**Branch:** `research/probe1-frontier-3d-world-model`  
**Status:** Planned Architecture Specification (Not Yet Implemented; HCTT-256 Exp 3B remains the frozen 1D reference baseline)

---

## 1. Design Principles

1. **3D-First, Embodiment-Aware:** Represent robot links, grasped tools, and environment objects in a unified 3D metric frame so contact geometry (clearances, surface normals, penetration/slip) is explicit rather than inferred from 1D state vectors.
2. **Force-Grounded:** Pair 3D geometric predictions with 6-axis wrench ($F_x, F_y, F_z, \tau_x, \tau_y, \tau_z$) and discrete contact-mode supervision (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`).
3. **Identifiable & Counterfactual:** Factorize latent state into **geometric/kinematic state** $z_t^{\text{geom}}$ and **time-invariant physical properties** $\theta = (\mu, m, k_c)$ so counterfactual interventions $\text{do}(\theta \leftarrow \theta')$ are structurally supported.
4. **Calibrated:** Retain explicit aleatoric log-variance, epistemic trust, and split-conformal quantile calibration buffers.

---

## 2. Modular Architecture

### Module A — RGB-D & Point-Cloud Perception Front-End
- **Inputs:** Multi-view or wrist + third-person RGB-D frames $(I_t, D_t)$, camera intrinsics/extrinsics, robot proprioception $(q_t, \dot{q}_t)$, and 6-axis wrist wrench $w_t \in \mathbb{R}^6$.
- **Geometric Lifting:** Back-project depth maps into metric 3D point clouds $P_t \in \mathbb{R}^{N \times 3}$ fused with DINOv2/v3 or lightweight geometric features, segmented into:
  - Robot link points $P_t^{\text{robot}}$ (aligned with URDF forward kinematics),
  - Manipulated object points $P_t^{\text{obj}}$,
  - Static environment/fixture points $P_t^{\text{env}}$.
- **Persistent 3D Scene Memory:** Maintain a canonical object-centric 3D token set (or sparse Gaussian/point tokens) across occlusion using SE(3) kinematic propagation + observation update.

### Module B — Articulated Robot & Object Representation
- **Robot:** Articulated kinematic chain tokens per link ($T_t^{\text{link}} \in \text{SE}(3)$ + link geometry summary) driven directly by future action commands $a_{t:t+H}$ via differentiable forward kinematics (inspired by PointWorld's FK-to-3D mapping).
- **Objects:** Rigid/articulated object slots with 6-DoF pose, linear/angular velocity, and local surface-patch tokens.

### Module C — Contact Geometry & Interaction Graph
- **Pairwise Contact Graph $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$:**
  - Nodes $\mathcal{V}_t$: Robot link/tool patches + object/fixture surface patches.
  - Edges $\mathcal{E}_t$: Constructed dynamically for pairs within contact radius $d_{\text{contact}}$, carrying signed distance $d_{ij}$, contact normal $\hat{n}_{ij}$, and relative tangential velocity $v_{ij}^{\parallel}$ (inspired by ContactWM pairwise contact tokens).
- **Force-Grounded Edge & Mode Readout:** Predicts per-step contact mode probabilities (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`) and 6-axis contact wrench $\hat{w}_{t+1:t+H}$ conditioned on edge geometry $(\hat{n}_{ij}, d_{ij}, v_{ij}^{\parallel})$ and friction $\hat{\mu}$.

### Module D — Action-Conditioned 3D Dynamics & Counterfactual Core
- **Factored Latent Rollout:**
  - Predicts 3D point/token displacements $\Delta P_{t+1:t+H}$ and articulated object/robot state trajectories $\hat{x}_{t+1:t+H}$ conditioned on future robot FK motion and latent physical parameters $\hat{\theta} = (\hat{\mu}, \hat{m}, \hat{k})$.
  - **Counterfactual Hook:** During inference/planning, $\hat{\theta}$ can be replaced with intervened values $\theta' = (\mu', m', k')$ while holding $z_t^{\text{geom}}$ and $a_{t:t+H}$ fixed, enabling counterfactual trajectory & wrench prediction without retraining.

### Module E — Uncertainty & Physical-Property Heads
- **Physical-Property Estimation:** $\hat{\mu}$ (friction), $\hat{m}$ (payload mass), and $\hat{k}_c$ (contact stiffness/compliance) supervised with variance-gated regression (preventing zero-variance task collapse observed in HCTT-256 Exp 3B).
- **Uncertainty & Calibration:** Per-channel aleatoric log-variance for 3D displacements and 6-axis wrench, epistemic ensemble/trust score, and post-training **split-conformal calibration** on a strictly isolated calibration split (targeting finite-sample marginal coverage $1-\alpha$ under exchangeability, or weighted/adaptive conformal assumptions under distribution shift).
