# HOROS PROBE-1 — P62.3 Known Limitations

1. **Analytical Simulation vs. Physical Hardware Validation:**
   All P62.3 validation tests use deterministic in-memory analytical fixtures. Real-world hardware validation (physical tactile taxel hysteresis, sensor drift, actuator backlash, and real object inertia benchmarks) has not been executed.
2. **Rigid-Body & Dry Coulomb Assumptions:**
   - Mass and inertia estimators assume rigid-body Newton-Euler dynamics without internal fluid slosh or flexible-body modes.
   - Friction identification assumes dry rate-independent Coulomb friction; viscoelastic elastomer rate dependence is not modeled.
3. **Unmodeled Time-Synchronization Latency:**
   `identify_friction`, `identify_compliance`, and `identify_inertia` verify timestamp monotonicity and explicit `synchronized` flags, but cannot independently detect hardware clock skew or phase lag between force and optical/encoder sensors without external calibration.
4. **COM-Relative Frame Requirement:**
   `identify_inertia` requires torques/positions relative to the object Center of Mass. When only `OBJECT_ORIGIN` geometry is known without `com_offset_in_object_mm`, inertia cannot be identified directly without estimating the 3D COM offset simultaneously.
5. **Untrained Neural World Model:**
   Per governance constraints (`TRAINING_PERMITTED = 0`), HCTT-N remains untrained; P62.3 establishes estimator mathematical identifiability rather than trained neural rollout accuracy.
