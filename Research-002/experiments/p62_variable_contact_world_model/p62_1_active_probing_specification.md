# HOROS PROBE-1 — Active Physical Probing Specification
## Dual-Pathway Non-Destructive System Identification

### 1. Dual Active Probing Architecture

To identify latent physical parameters without privileged information leakage, HCTT-N integrates two decoupled active physical probing pathways:

```
                            [Active Probing Channels]
                                        │
             ┌──────────────────────────┴──────────────────────────┐
             ▼                                                     ▼
  [Path 1: Tangential Micro-Probing]                   [Path 2: Controlled Micro-Lift]
  - Perturbation: Tangential delta_Fs                  - Perturbation: Vertical delta_Fz
  - Bounds: ||Fs|| < 0.85 * mu * Fn                   - Bounds: delta_Fz maintained in contact
  - Identifies:                                       - Identifies:
    * Friction coefficient mu                           * Total object mass m
    * Dynamic compliance kc                             * Dynamic inertia tensor I
    * Incipient slip onset                              * Load sharing distribution alpha_i
    * Grasp stability margin Sm                         * Multi-contact lift feasibility
```

### 2. Path 1: Tangential Micro-Probing Formulation

- **Safety Invariant**: At no point during tangential micro-probing may any contact break or slip grossly. Commanded perturbation enforces:
  $$\|\mathbf{F}_s + \Delta \mathbf{F}_s\| \le \mu_{\min} F_n$$
- **Friction Estimation**: Using observable shear-to-normal force ratio at incipient slip:
  $$\hat{\mu}_i = \min\left(\mu_{\max}, \max\left(\mu_{\min}, \frac{\|\mathbf{F}_{si}\|}{0.85 F_{ni}}\right)\right)$$
- **Local Contact Compliance**: Inferred from localized pad deformation $\Delta \delta$ under commanded shear:
  $$\hat{k}_{ci} = \frac{\|\Delta \mathbf{F}_{si}\|}{\|\Delta \delta_i\|}$$
- **Stability Margin**: Quantifies distance to the boundary of the friction cone:
  $$S_{\text{margin}, i} = 1.0 - \frac{\|\mathbf{F}_{si}\|}{\hat{\mu}_i F_{ni}}$$

### 3. Path 2: Controlled Micro-Lift Formulation

- **Vertical Force Equilibrium**: During controlled micro-lift, the vertical force sum balances gravity and vertical acceleration:
  $$\sum_{i=1}^N F_{zi} = m (g + a_z)$$
- **Mass Estimation**:
  $$\hat{m} = \frac{\sum_{i=1}^N F_{zi}}{g + a_z}$$
- **Multi-Contact Load Distribution**:
  $$\alpha_i = \frac{F_{ni}}{\sum_{k=1}^N F_{nk}}, \quad \sum_{i=1}^N \alpha_i = 1.0$$
- **Dynamic Inertia Inversion**: Effective diagonal rotational inertia estimated via contact distribution moments:
  $$I_{jj} = \sum_{i=1}^N \alpha_i \hat{m} r_{ij}^2$$
