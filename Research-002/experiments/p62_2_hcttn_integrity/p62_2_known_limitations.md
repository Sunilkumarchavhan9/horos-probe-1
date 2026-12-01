# HOROS PROBE-1 — P62.2 Known Limitations

1. **Untrained Architectural Weights (`TRAINING_PERMITTED = 0`):**
   Per P62.2 research governance rules, zero gradient steps or optimizer updates have been performed. Forward predictions validate structural causality, RoPE rotation, probing signal routing, shape contracts, and permutation symmetries rather than learned predictive accuracy on empirical trajectories.
2. **Diagonal Inertia Approximation:**
   `estimate_microlift_path` estimates the effective diagonal rotational moments $(I_{xx}, I_{yy}, I_{zz})$ from contact load distribution weights and COM-relative lever arms rather than inverting a full $6 \times 6$ off-diagonal spatial inertia tensor across dynamic rotational excitation.
3. **Commanded vs. Measured Deformation:**
   When tactile pad deformation (`measured_deformations`) is unavailable and callers omit it, `estimate_tangential_path` falls back to commanded displacement (`COMMANDED_DISPLACEMENT_FALLBACK`) with elevated compliance uncertainty; series compliance of the robot/actuator transmission can bias raw stiffness in fallback mode.
4. **Single-Surface Friction Working Reference During Sticking:**
   When all active contacts remain in `STICKING_LOWER_BOUND`, relative stability margin comparison across fingers uses a working margin factor ($1.1 \times \max_i \mu_{\text{lower}, i}$) until at least one contact reaches `INCIPIENT_SLIP_IDENTIFIABLE`.
5. **Single-Snapshot Fallback Behavior:**
   If callers omit `prev_shear_forces` and `prev_measured_deformations` in `estimate_tangential_path`, incremental compliance treats the single observation as an excursion from zero tangential preload.
