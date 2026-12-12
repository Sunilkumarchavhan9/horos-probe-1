# HOROS PROBE-1 — 3D Benchmark Specification v0.1 (`peg_in_hole`)

**Status:** Specification Only (No simulator rollouts generated; existing Stage 3/4 datasets untouched)  
**Primary Task:** Contact-rich `peg_in_hole` insertion (addressing Exp 3B's `Sliding` F1, transition spike, and constant-mass limitations).

---

## 1. Initial Geometry, Coordinate Frames & Representations
- **World / Base Frame $\mathcal{W}$:** Metric SI (`meters`, `radians`, `N`, `N·m`), right-handed Z-up centered at the fixture/hole top center.
- **Robot Representation:** Articulated 7-DoF manipulator URDF (link meshes + collision primitives), joint angles $q_t \in \mathbb{R}^7$, joint velocities $\dot{q}_t \in \mathbb{R}^7$, end-effector pose $T_t^{\text{ee}} \in \text{SE}(3)$, and rigid peg attached at tool flange.
- **Object & Fixture Representation:** Cylindrical or chamfered square peg (length $L=60\text{ mm}$, diameter $D=20\text{ mm}$) and matching rigid hole fixture (depth $35\text{ mm}$), exported as watertight meshes (`.obj`/`.stl`) for geometric queries and point-cloud back-projection.

## 2. Camera Configuration & Observation Synchronization
- **Cameras (2 synchronized views):**
  1. **Wrist-mounted RGB-D:** `320 x 180` (compatible with PointWorld) + `640 x 480` native, capturing peg tip and hole rim during approach/insertion.
  2. **Workspace front-quarter RGB-D:** `320 x 180` / `640 x 480`, fixed extrinsic $T_{\text{cam}}^{\text{base}}$ and pinhole intrinsics $K$ logged per episode.
- **Frequency & Horizon Clock Alignment:**
  - **Control clock:** `100 Hz` ($\Delta t_{\text{ctrl}} = 0.01\text{ s}$).
  - **Observation clock:** `20 Hz` ($\Delta t_{\text{obs}} = 0.05\text{ s}$, exactly `5` control sub-steps per observation frame).
  - **Prediction Horizon $H$:** Defined in **observation frames**, $H \in \{1, 3, 5, 10, 20\}$ (corresponding to `0.05 s`, `0.15 s`, `0.25 s`, `0.50 s`, and `1.00 s` ahead).
  - **Action Alignment:** Each observation transition $k \to k+1$ is conditioned on the `5` intervening control sub-actions $a_{k,0:5} \in \mathbb{R}^{5 \times 6}$ executed between $t_k$ and $t_{k+1}$.

## 3. Action Sequence & Ground-Truth Audit Targets (Excluded from Model Inputs)
- **Action Format (Single Canonical Representation):** `action_representation = "ee_delta_pose_world_m_rad_per_10ms"`, a 6-DoF end-effector delta pose command $\Delta x = [\Delta p_x, \Delta p_y, \Delta p_z, \Delta \theta_x, \Delta \theta_y, \Delta \theta_z] \in \mathbb{R}^6$ per `10 ms` control sub-step, in **meters** (`m`) and **radians** (`rad`, XYZ Euler delta) expressed in the **world/base frame $\mathcal{W}$**. Over horizon $H$ observation frames, the action tensor has shape `(H, 5, 6)`.
- **Observable Inputs (Model-Accessible):** RGB-D frames $(I_t, D_t)$, $(K, T_{\text{cam}}^{\text{base}})$, $(q_t, \dot{q}_t)$, 6-axis wrist wrench $w_t \in \mathbb{R}^6$, and future actions $a_{t:t+H}$.
- **Privileged Simulator Ground Truth (Evaluation/Audit Only — NEVER Model Inputs):**
  - Ground-truth peg/hole 3D poses & dense 3D surface point trajectories,
  - Contact point locations $p_c \in \mathbb{R}^3$, surface normals $\hat{n}_c$, and 5-class contact modes (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`),
  - True physical parameters: friction $\mu$, peg/payload mass $m$ (varied, unlike Stage 3's constant `0.35 kg`!), and contact stiffness/compliance $k_c$.

## 4. Physical Variations, Failure/Recovery & Paired Counterfactuals
- **Ordinary Interaction Trajectories:**
  - Friction $\mu \in [0.15, 0.85]$, radial clearance $c \in [0.1\text{ mm}, 1.0\text{ mm}]$, peg mass $m \in [0.20\text{ kg}, 1.20\text{ kg}]$, initial lateral offset $\in [0, 3.0\text{ mm}]$, tilt $\in [0^\circ, 5^\circ]$.
  - Failure & recovery strata: `nominal_insertion`, `rim_impact_bounce`, `sliding_search_recovery`, `jamming_wedging_backoff`.
- **Paired Counterfactual Scenarios (Initialization Rules):**
  - Hold initial robot joint state $q_0$, end-effector/peg pose $T_0^{\text{peg}}$, and control action sequence $a_{0:T}$ fixed across paired episodes, grouped under a shared `counterfactual_pair_id`.
  - **Geometry-preserving interventions ($\mu$, $m$):** Share identical initial RGB-D observations $(I_0, D_0)$ when peg and hole geometry are unchanged.
  - **Geometry-altering interventions (clearance $c$):** Render each clearance variant ($c = 0.15\text{ mm}$ vs. $c = 0.60\text{ mm}$) **separately** so $(I_0, D_0)$ accurately reflects the intervened hole geometry.

## 5. Split Design & Evaluation Metrics
- **Splits (Seed-Isolated):** `train` (70%), `val` (10%), `calib` (10% — conformal calibration only), `test` (10% — locked single-use evaluation).
- **Metrics & Units:**
  - 3D Point/Surface Error: Chamfer Distance ($\text{mm}^2$), Hausdorff ($\text{mm}$), per-point L2 ($\text{mm}$) at $H=1,3,5,10,20$.
  - Force-Grounded Dynamics: 6-axis Wrench MSE ($\text{N}^2$, $(\text{N}\cdot\text{m})^2$) overall and stratified by contact transition vs. steady contact.
  - Contact Mode F1: Macro-F1, `FirstContact` F1, `Sliding` F1, `Impact` F1, ECE/Brier.
  - Physical Sys-ID: $\mu$, $m$, $k_c$ $R^2$ and RMSE.
  - Counterfactual Accuracy: $\Delta \hat{x}(\text{do}(\theta'))$ and $\Delta \hat{w}(\text{do}(\theta'))$ RMSE against paired counterfactual rollouts.
  - Uncertainty & Calibration: OOD AUROC, AURC, and empirical split-conformal coverage under exchangeability.
