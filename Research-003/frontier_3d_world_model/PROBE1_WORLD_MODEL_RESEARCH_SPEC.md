# HOROS PROBE-1 — World Model Research Specification

**Date:** 2026-12-17  
**Base revision:** Main branch, PR #140 lineage  
**Compute Status:** CPU-only design & unit verification; no GPU execution authorized by this direction

> **Locked strategic direction:** Research-003 is an adaptive, action-conditioned 3D physical world model and simulation/training platform for humanoid robots and dexterous arms/hands. The current Franka Panda peg-in-hole pipeline remains the initial controlled benchmark, not the final embodiment scope. The existing robot-policy/controller and world-model training, simulation, multi-step prediction, candidate-action evaluation, and mistake-correction objectives are retained. The added central research objective is to detect changing physical dynamics, identify what changed, adapt the model's physical context online, and use the updated predictions to support replanning and recovery.
>
> The binding scope, hypotheses, embodiment progression, benchmark metrics, and execution controls are defined in [PROBE1_ADAPTIVE_PHYSICAL_WORLD_MODEL_CHARTER.md](./PROBE1_ADAPTIVE_PHYSICAL_WORLD_MODEL_CHARTER.md). That charter extends this specification; it does not imply that its future capabilities are already implemented or validated.

---

## 1. Mission & Scientific Scope

HOROS PROBE-1 is an action-conditioned physical world model for contact-rich robotic manipulation and, over the staged program, humanoid and dexterous robotic embodiments:

$$p_\\theta(s_{t+1:t+H},\\, f_{t+1:t+H},\\, m_{t+1:t+H},\\, y^{\\text{fail}}_{t+1:t+H} \\mid o_{t-k:t},\\, a_{t:t+H-1},\\, c)$$

It separates **physical outcome prediction** from **action selection / recovery policy**, ensuring that model predictions remain grounded in physical state transitions, contact events, and calibrated uncertainty before any downstream control or recovery planner acts on them.

The Research-003 extension adds **online physical-context adaptation**: detect prediction mismatch against new observations, infer supported changes in physical dynamics, update a bounded context/latent representation, and evaluate whether subsequent predictions and actions improve. The world model, adaptation module, planner, and low-level controller remain distinct interfaces.

The required end-to-end behavior is a seven-step closed loop: (1) understand the robot embodiment and surrounding physical scene; (2) simulate candidate actions and predict their consequences; (3) detect prediction-versus-observation mismatch; (4) identify what physical or operational conditions changed; (5) update bounded physical context without full-model retraining; (6) evaluate alternatives and support next-action/recovery selection through a separate planner/controller; and (7) verify the executed correction against the observed outcome. The binding details and staged acceptance criteria are in the adaptive world-model charter.

---

## 2. Literature Comparison & Positioning

- **PointWorld / ParticleFormer (point-cloud / particle 3D dynamics):** Strong geometric object deformation/interaction modeling; requires high-quality RGB-D/point-cloud streams and higher inference compute.
- **ContactWorld / ContactWM (tactile + contact-rich world models):** Incorporates TacFF/tactile modalities; PROBE-1's current Franka peg-in-hole pipeline does **not** yet wire wrench_6d or tactile_forces (**NOT_IMPLEMENTED**), so PROBE-1 v0.1 conditions on proprioception, object pose/velocity, net contact force (when enabled), and optional RGB-D once Operation A passes on Brev.
- **PIN-WM (Physics-Informed World Models):** Embeds physical parameters/constraints; PROBE-1 explicitly conditions on PhysicalContextSpec (mass, friction, peg/hole geometry) during training and evaluates generalization to unseen physical configurations.
- **Dreamer / RSSM-style Latent World Models (Hafner et al., 2020–2023):** Strong long-horizon latent rollouts from pixels; PROBE-1 starts with explicit physical-state + uncertainty prediction on Experiment01StepRecord before scaling to multimodal latent/3D world models.

(No frontier-level performance is claimed prior to real simulation data collection and held-out benchmark evaluation. The adaptive direction is a research hypothesis; it is not a claim that competing systems lack adaptation, recovery, or related capabilities.)

---

## 3. Separate Recovery Intelligence Component (Future Phase)

- **Boundary:** Physical world-model rollout ($p_\\theta$) is strictly separate from recovery action selection ($\\pi_{\\text{rec}}(a_t \\mid o_{t-k:t}, \\hat{s}_{t+1:t+H}, \\hat{p}_{\\text{fail}})$).
- **Required Data (Currently Unavailable):** Recovery-labelled episodes pairing slip/jamming/misalignment onset with corrective recovery trajectories and post-recovery insertion outcome labels.
- **Governance:** Recovery capability must **not** be claimed until recovery-labelled trajectories are collected and evaluated against baseline policies.

The future recovery component is now part of the locked end-to-end research direction, but remains deferred until the required labels, baselines, and closed-loop evaluation protocol exist. See the charter's staged execution sequence.
