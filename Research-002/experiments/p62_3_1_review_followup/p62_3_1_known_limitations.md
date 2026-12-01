# HOROS PROBE-1 — P62.3.1 Known Limitations

1. **Analytical Fixtures Only (No Hardware Validation):**
   All P62.3 and P62.3.1 tests use deterministic in-memory analytical fixtures. Real hardware sensor characteristics (tactile hysteresis, cross-axis crosstalk, thermal drift, actuator compliance, and real inertial benchmarks) remain unverified.
2. **Rigid-Body & Dry Coulomb Model Assumptions:**
   Mass and inertia estimators assume rigid-body Newton-Euler dynamics; friction identification assumes dry, rate-independent Coulomb breakaway.
3. **Default Force-Balance Residual Floor:**
   When `force_noise_std_n` is not supplied to `identify_mass`, residual consistency uses a 15% relative / 0.25 N noise floor rather than a per-sensor calibrated covariance matrix.
4. **Hardware Synchronization Latency:**
   Timestamp monotonicity and `synchronized` flags verify ordering and caller-declared alignment, not physical clock skew or phase lag across tactile and optical sensors.
5. **Untrained Neural World Model:**
   Per governance constraints (`TRAINING_PERMITTED = 0`), HCTT-N weights remain untrained.
