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
- **Frequency & Synchronization:** Control/physics step `dt = 0.01 s` (`100 Hz`); synchronized observation logging at `20 Hz` (`50 ms` or `100 Hz` sub-sampled windows) with exact monotonic timestamps and zero-order hold verification.

## 3. Action Sequence & Ground-Truth Audit Targets (Excluded from Model Inputs)
- **Action Format:** 6-DoF end-effector delta pose / velocity command $a_t \in \mathbb{R}^6$ (`dx, dy, dz, droll, dpitch, dyaw`) over horizon $H \in \{1, 3, 5, 10, 20\}$.
- **Observable Inputs (Model-Accessible):** RGB-D frames $(I_t, D_t)$, $(K, T_{\text{cam}}^{\text{base}})$, $(q_t, \dot{q}_t)$, 6-axis wrist wrench $w_t \in \mathbb{R}^6$, and future actions $a_{t:t+H}$.
- **Privileged Simulator Ground Truth (Evaluation/Audit Only — NEVER Model Inputs):**
  - Ground-truth peg/hole 3D poses & dense 3D surface point trajectories,
  - Contact point locations $p_c \in \mathbb{R}^3$, surface normals $\hat{n}_c$, and 5-class contact modes (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`),
  - True physical parameters: friction $\mu$, peg/payload mass $m$ (varied, unlike Stage 3's constant `0.35 kg`!), and contact stiffness/compliance $k_c$.

## 4. Physical Variations, Failure/Recovery & Paired Counterfactuals
- **Ordinary Interaction Trajectories:**
  - Friction $\mu \in [0.15, 0.85]$, radial clearance $c \in [0.1\text{ mm}, 1.0\text{ mm}]$, peg mass $m \in [0.20\text{ kg}, 1.20\text{ kg}]$, initial lateral offset $\in [0, 3.0\text{ mm}]$, tilt $\in [0^\circ, 5^\circ]$.
  - Failure & recovery strata: `nominal_insertion`, `rim_impact_bounce`, `sliding_search_recovery`, `jamming_wedging_backoff`.
- **Paired Counterfactual Scenarios:**
  - Identical initial state $(q_0, T_0^{\text{peg}}, D_0, I_0)$ and identical action sequence $a_{0:T}$ replayed in simulation under controlled single-factor perturbations:
    - $\text{do}(\mu \leftarrow \mu_{\text{low}}=0.20)$ vs $\text{do}(\mu \leftarrow \mu_{\text{high}}=0.80)$,
    - $\text{do}(m \leftarrow 0.25\text{ kg})$ vs $\text{do}(m \leftarrow 1.00\text{ kg})$,
    - $\text{do}(c \leftarrow 0.15\text{ mm})$ vs $\text{do}(c \leftarrow 0.60\text{ mm})$.

## 5. Split Design & Evaluation Metrics
- **Splits (Seed-Isolated):** `train` (70%), `val` (10%), `calib` (10% — conformal calibration only), `test` (10% — locked single-use evaluation).
- **Metrics & Units:**
  - 3D Point/Surface Error: Chamfer Distance ($\text{mm}^2$), Hausdorff ($\text{mm}$), per-point L2 ($\text{mm}$) at $H=1,3,5,10,20$.
  - Force-Grounded Dynamics: 6-axis Wrench MSE ($\text{N}^2$, $(\text{N}\cdot\text{m})^2$) overall and stratified by contact transition vs. steady contact.
  - Contact Mode F1: Macro-F1, `FirstContact` F1, `Sliding` F1, `Impact` F1, ECE/Brier.
  - Physical Sys-ID: $\mu$, $m$, $k_c$ $R^2$ and RMSE.
  - Counterfactual Accuracy: $\Delta \hat{x}(\text{do}(\theta'))$ and $\Delta \hat{w}(\text{do}(\theta'))$ RMSE against paired counterfactual rollouts.
  - Uncertainty & Calibration: OOD AUROC, AURC, and empirical split-conformal coverage under exchangeability.
