# HOROS PROBE-1 — World Model Research Specification

**Date:** 2026-12-15  
**Base `main` Commit:** `8e6ca62098a258ff4878bb142d386b703adcd55e` (PR #140 merged)  
**Branch:** `research/probe1-world-model-foundation`  
**Compute Status:** CPU-only design & unit verification (`$0.00` GPU credits consumed)

---

## 1. Mission & Scientific Scope
HOROS PROBE-1 is an action-conditioned physical world model for contact-rich robotic manipulation:
$$p_\theta(s_{t+1:t+H},\, f_{t+1:t+H},\, m_{t+1:t+H},\, y^{\text{fail}}_{t+1:t+H} \mid o_{t-k:t},\, a_{t:t+H-1},\, c)$$
It separates **physical outcome prediction** from **action selection / recovery policy**, ensuring that model predictions remain grounded in physical state transitions, contact events, and calibrated uncertainty before any downstream control or recovery planner acts on them.

---

## 2. Literature Comparison & Positioning
- **PointWorld / ParticleFormer (point-cloud / particle 3D dynamics):** Strong geometric object deformation/interaction modeling; requires high-quality RGB-D/point-cloud streams and higher inference compute.
- **ContactWorld / ContactWM (tactile + contact-rich world models):** Incorporates TacFF/tactile modalities; PROBE-1's current Franka peg-in-hole pipeline does **not** yet wire `wrench_6d` or `tactile_forces` (`NOT_IMPLEMENTED`), so PROBE-1 v0.1 conditions on proprioception, object pose/velocity, net contact force (when enabled), and optional RGB-D once Operation A passes on Brev.
- **PIN-WM (Physics-Informed World Models):** Embeds physical parameters/constraints; PROBE-1 explicitly conditions on `PhysicalContextSpec` (mass, friction, peg/hole geometry) during training and evaluates generalization to unseen physical configurations.
- **Dreamer / RSSM-style Latent World Models (Hafner et al., 2020–2023):** Strong long-horizon latent rollouts from pixels; PROBE-1 starts with explicit physical-state + uncertainty prediction on `Experiment01StepRecord` before scaling to multimodal latent/3D world models.

*(No frontier-level performance is claimed prior to real simulation data collection and held-out benchmark evaluation.)*

---

## 3. Separate Recovery Intelligence Component (Future Phase)
- **Boundary:** Physical world-model rollout ($p_\theta$) is strictly separate from recovery action selection ($\pi_{\text{rec}}(a_t \mid o_{t-k:t}, \hat{s}_{t+1:t+H}, \hat{p}_{\text{fail}})$).
- **Required Data (Currently Unavailable):** Recovery-labelled episodes pairing slip/jamming/misalignment onset with corrective recovery trajectories and post-recovery insertion outcome labels.
- **Governance:** Recovery capability must **not** be claimed until recovery-labelled trajectories are collected and evaluated against baseline policies.
