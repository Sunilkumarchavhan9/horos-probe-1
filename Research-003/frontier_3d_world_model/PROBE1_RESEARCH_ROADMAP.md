# HOROS PROBE-1 — 3D World Model Research Roadmap

**Branch:** `research/probe1-frontier-3d-world-model`  
**Governance:** Each execution phase requires explicit human review and authorization before training or data collection.

---

## Phase 0 — Literature Verification & Baseline Reproduction *(Current Transition)*
- Freeze HCTT-256 Experiment 3B (`exp3b_v1/best.pt`) as the 1D baseline.
- Reproduce PointWorld, ParticleFormer, ContactWorld, PIN-WM, and GWM on reference tasks and align evaluation harnesses.
- **Exit Gate:** Reproducible baseline table with pinned commits and SHA-256-verified evaluation reports.

## Phase 1 — 3D Perception & Persistent Geometry
- Build the RGB-D -> metric point-cloud lifting pipeline with URDF-aligned robot link segmentation and persistent object-slot memory.
- Validate 3D geometric consistency (`Chamfer`, `Hausdorff`, point-flow L2) on synthetic/Stage 3 validation episodes.
- **Exit Gate:** Read-only geometric reconstruction & rollout benchmark passes without protected-split access.

## Phase 2 — Contact Geometry Graph & Force-Grounded Dynamics
- Implement the pairwise contact interaction graph ($\mathcal{E}_t$: signed distance $d_{ij}$, normal $\hat{n}_{ij}$, tangential slip $v_{ij}^{\parallel}$).
- Supervise 6-axis wrench + 5-class contact mode (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`) jointly with 3D point/object motion.
- **Target:** Close the `385×` / `39.6×` contact-transition error gap and recover/exceed `v1` `peg_in_hole` `Sliding` F1 (`0.4954`).

## Phase 3 — Counterfactual Physical Reasoning & Conformal Calibration
- Implement factored latent physical parameters $\hat{\theta} = (\hat{\mu}, \hat{m}, \hat{k}_c)$ with variance-gated supervision and counterfactual intervention $\text{do}(\theta \leftarrow \theta')$.
- Execute split-conformal calibration on the isolated calibration split to move from `UNCALIBRATED_PRETRAINING` to empirical finite-sample marginal coverage ($1-\alpha$) under stated exchangeability/shift assumptions.

## Phase 4 — Closed-Loop MPC & Sim2Real Transfer
- Integrate real-time 3D + wrench rollouts into MPC/CEM planning and evaluate Sim2Real transfer against PIN-WM / PointWorld baselines.
