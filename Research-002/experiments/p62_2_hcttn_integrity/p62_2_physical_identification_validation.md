# HOROS PROBE-1 — P62.2 Physical Identification Validation

## 1. Path 1: Friction Identification (`estimate_tangential_path`)

The P62.1 estimator computed `shared_mu = max_ratio / 0.85` across all active contacts, conflating static sticking traction ratios with true Coulomb friction limits. P62.2 replaces this heuristic with physical regime separation:

1. **Insufficient Normal Load ($F_n < 0.1$ N or uncontacted):**
   - Status: `UNIDENTIFIABLE`
   - Output: $\hat{\mu} = 0.0$, $\sigma_\mu = 1.0$.
2. **Sticking Regime ($v_{\text{slip}} < 0.001$ m/s or no slip velocity excitation):**
   - Status: `STICKING_LOWER_BOUND`
   - Physics: Tangential equilibrium only establishes the inequality $\mu \ge \mu_{\text{bound}} = \|\mathbf{F}_s\| / F_n$.
   - Output: `friction_lower_bounds[i] = ||Fs|| / Fn`, conservative uncertainty $\sigma_\mu \ge 0.25$ (or `0.85` without shear excitation).
3. **Incipient Slip Regime ($0.001 \le v_{\text{slip}} \le 0.01$ m/s):**
   - Status: `INCIPIENT_SLIP_IDENTIFIABLE`
   - Physics: Coulomb boundary transition directly exposes static friction $\hat{\mu}_i = \|\mathbf{F}_{si}\| / F_{ni}$.
   - Output: Low epistemic uncertainty $\sigma_\mu \in [0.01, 0.15]$.
4. **Gross Slip Regime ($v_{\text{slip}} > 0.01$ m/s):**
   - Status: `GROSS_SLIP`
   - Output: Kinetic friction ratio $\hat{\mu}_{k, i} = \|\mathbf{F}_{si}\| / F_{ni}$ with moderate uncertainty $\sigma_\mu \in [0.05, 0.35]$.

## 2. Path 1: Incremental Compliance Identification

Local tangential contact stiffness is evaluated incrementally in N/mm:
$$k_{c,i} = \frac{\|\mathbf{F}_{s,i}(t) - \mathbf{F}_{s,i}(t-1)\|}{\|\delta_i(t) - \delta_i(t-1)\|}$$

- **Signal Source Distinction:** `deformation_source` explicitly distinguishes direct `MEASURED_DEFORMATION` (from `measured_deformations`) from `COMMANDED_DISPLACEMENT_FALLBACK` (when only robot/finger `displacements` are supplied), assigning higher compliance uncertainty to commanded fallbacks.
- **Singular / Zero-Excitation Guard:** Identification requires $\|\Delta \delta_i\| \ge 10^{-4}$ mm and $\|\Delta \mathbf{F}_{si}\| \ge 0.01$ N. Below either threshold, `compliance_identifiable[i] = False`, $k_{c,i}$ returns `nominal_compliance` safely with `sigma_kc = 1.0` and zero division-by-zero or non-finite values.

## 3. Path 2: Mass & Multi-Axis Rotational Inertia (`estimate_microlift_path`)

- **Effective Vertical Acceleration:** Averages `vertical_accelerations` strictly over active contacts (`contact_mask`) so inactive finger slots cannot corrupt $a_z$. Rejects regimes with $|g + a_z| < 1.0$ m/s$^2$ or $g + a_z \le 0$ as unidentifiable.
- **Multi-Axis Diagonal Moments of Inertia:** Replaces the erroneous isotropic sum with axis-specific moments around the object reference frame:
  $$I_{xx} = \sum_{i \in \text{active}} m_i (y_i^2 + z_i^2), \quad I_{yy} = \sum_{i \in \text{active}} m_i (x_i^2 + z_i^2), \quad I_{zz} = \sum_{i \in \text{active}} m_i (x_i^2 + y_i^2)$$
  where $m_i = \alpha_i \hat{m}$.
- **Geometric Conditioning & Contact Count Gating:** Enforces $N_{\text{active}} \ge 3$ and lever-arm matrix condition number $\kappa \le 50.0$. Collinear/ill-conditioned grasps or $< 3$ contacts fail closed (`lift_identifiable = False`, $\sigma_m = 1.0$).
