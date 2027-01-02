# HOROS PROBE-1 — AC.37P2 Force Validation Protocol

**Date:** 2027-01-02

## Independent Offline Validation Criteria (Simulator Force vs Hardware Force)
1. **Sampling completeness:** Exactly `5 / 5` `500 Hz` substep records per `100 Hz` control step across all `4` named wall filters (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`).
2. **Timestamp integrity:** Strictly monotonic `timestamp_ns`, `dt_s` consistent with `0.002 s` physics / `0.010 s` control.
3. **Frame & unit consistency:** World frame, Newtons (`N`), finite float values, shape `(N_env, N_body, 4, 3)`.
4. **Contact-state consistency:** Nonzero `force_matrix_w` must correlate temporally with peg-tip proximity to hole rim (`z ≈ 0.035 m` + axial/radial geometry) and velocity arrest / reaction direction (`+Z` upward normal on rim contact).
5. **Simulator vs hardware separation:** Passing criteria 1–4 validates **simulator contact-force telemetry only** — it does **not** establish hardware sensor calibration accuracy or safe physical robot force limits.
