# HOROS PROBE-1 — P62.3 Physical Identifiability Specification

## 1. Unified Identification Output Contract

Every physical parameter estimate is represented via `PhysicalEstimate` (and `InertiaIdentificationResult` for rigid-body inertia) with six explicit `IdentificationStatus` states:
- `IDENTIFIED`: Parameter is uniquely constrained by valid, synchronized measurements meeting excitation and model-assumption checks.
- `LOWER_BOUND`: Available observations establish only a one-sided physical inequality (e.g., $\mu \ge \|\mathbf{F}_t\| / F_n$ while sticking).
- `PARTIALLY_IDENTIFIABLE`: A proxy or regime-restricted ratio is observable (e.g., kinetic sliding force ratio) without full static parameter identification.
- `PRIOR_OR_FALLBACK`: Estimate relies on a fallback signal (e.g., commanded displacement instead of measured pad deformation, or contact load-moment proxy).
- `UNIDENTIFIABLE`: Observations lack excitation, geometry, observations, or degrees of freedom required to constrain the parameter.
- `INVALID_MEASUREMENT`: Unsynchronized streams, non-finite values, invalid coordinate frames, or physically impossible outputs.

## 2. Workstream Formulations & Identifiability Requirements

### 2.1 Friction Identification (`identify_friction`)
- **Model:** Coulomb friction ratio $\mu = \|\mathbf{F}_t\| / F_n$ (`dimensionless`).
- **Requirements for `IDENTIFIED`:**
  - Synchronized trajectory ($T \ge 3$) with strictly increasing finite timestamps (`synchronized=True`).
  - Continuous contact ($F_n \ge 0.1$ N at all steps) and normal-force stability ($\text{CV}(F_n) \le 0.15$).
  - Sensor noise bounded ($F_{n,\text{noise}} \le 0.25 \cdot \bar{F}_n$, tangential ramp jitter ratio $\le 0.75$).
  - Observed sticking phase ($v_{\text{slip}} < 0.001$ m/s) followed by incipient slip onset ($0.001 \le v_{\text{slip}} \le 0.01$ m/s) under a positive tangential loading ramp ($\Delta \|\mathbf{F}_t\| \ge 0.05$ N, $\Delta r \ge 0.02$).
- **Slow sliding without transition / gross sliding:** Never reported as `IDENTIFIED`; classified as `PARTIALLY_IDENTIFIABLE`.

### 2.2 Mass Identification (`identify_mass`)
- **Equation:** $\sum \mathbf{F}_{\text{contact}} + \mathbf{F}_{\text{ext}} = m (\mathbf{a} - \mathbf{g})$ (`kg`).
- **Least-Squares Estimator:** $\hat{m} = (\mathbf{U}^T \mathbf{Y}) / (\mathbf{U}^T \mathbf{U})$ with $\mathbf{u}_t = \mathbf{a}_t - \mathbf{g}$ and $\mathbf{y}_t = \mathbf{R}\mathbf{F}_{\text{contact}, t} + \mathbf{F}_{\text{ext}, t}$.
- **Requirements:** Observed acceleration, observed external forces (`external_forces_observed=True`), valid `WORLD` or `SENSOR_FRAME` with proper $SO(3)$ rotation, Earth-like gravity vector ($8.0 \le \|\mathbf{g}\| \le 11.5$ m/s$^2$), $\text{RMS}(\mathbf{a} - \mathbf{g}) \ge 1.0$ m/s$^2$, and $\hat{m} > 0$.

### 2.3 Rotational Inertia Tensor Identification (`identify_inertia`)
- **Equation:** $\boldsymbol{\tau} = \mathbf{I}\boldsymbol{\alpha} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega})$ about the object Center of Mass (`kg*m^2`).
- **Parameterization:** $\boldsymbol{\theta} = [I_{xx}, I_{yy}, I_{zz}, I_{xy}, I_{xz}, I_{yz}]^T \in \mathbb{R}^6$, stacked into $\mathbf{A}(\boldsymbol{\omega}, \boldsymbol{\alpha})\boldsymbol{\theta} = \boldsymbol{\tau}$ ($3T \times 6$).
- **Identifiability & Physical Validity:**
  - Frame must be `COM_RELATIVE` (`OBJECT_ORIGIN` rejected without COM offset).
  - $T \ge 2$ synchronized observations ($\ge 6$ equations), $\text{rank}(\mathbf{A}) = 6$, condition number $\kappa(\mathbf{A}) \le 1000$.
  - Estimated symmetric matrix $\hat{\mathbf{I}} = \hat{\mathbf{I}}^T$ must be positive definite ($\lambda_1 > 0$) and satisfy the rigid-body principal-moment triangle inequality ($\lambda_1 + \lambda_2 \ge \lambda_3$).

### 2.4 Contact Geometry & Coordinate Frames
- **Units:** Millimeters in `ContactToken` (Schema `v1.1.0`, 21D); meters in dynamics (`extract_com_relative_lever_arms_m`).
- **Validity States:** `VALID_MEASURED`, `MISSING`, `INVALID`, `ESTIMATED_OR_INFERRED`.
- **Coordinate Frames:** `WORLD`, `OBJECT_ORIGIN`, `COM_RELATIVE`, `UNKNOWN`. Missing `(0,0,0)` defaults are tagged `MISSING` / `UNKNOWN` and excluded from dynamics.

### 2.5 Incremental Compliance (`identify_compliance`)
- **Equation:** $k_c = \|\Delta \mathbf{F}_s\| / \|\Delta \delta\|$ (`N/mm`), OLS slope over valid increments with $\|\Delta \delta\| \ge 10^{-4}$ mm and $\|\Delta \mathbf{F}_s\| \ge 0.01$ N.
- **Requirements:** $T \ge 2$ synchronized samples with continuous contact; single snapshots return `UNIDENTIFIABLE`; commanded displacement without measured pad deformation returns `PRIOR_OR_FALLBACK`.
