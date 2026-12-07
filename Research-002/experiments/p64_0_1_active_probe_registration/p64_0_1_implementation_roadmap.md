# P64.0.1 — Ordered Implementation Roadmap

**Status:** `PROPOSED_PENDING_HUMAN_APPROVAL` (No steps below may execute until human sign-off is granted)

1. **Gate 0 — Human Sign-Off (`REQUIRES_HUMAN_APPROVAL`):** Approve `P64-DIR`, `P64-REG`, and `D-01`–`D-04`.
2. **Milestone P64.1 — Simulator Two-Phase Extension (`PROPOSED`):** Implement `P0`/`P1` probe-challenge controller, factorial $(\mu, \text{mass}) \times \{\text{constant, step, ramp}\}$ generator, append-only `t_dec` logger, `PROBE_CONTAMINATED` flag, and full provenance emission (`scenario_id`, `generator_cluster_id`, `simulator_version`, `physics_config_sha256`, `initial_condition_metadata`).
3. **Milestone P64.2 — Pilot & Dataset Generation (`BLOCKED` until `P64-EXEC`):** Generate seed/scenario-disjoint `train / val / calib / test` splits and verify `PROBE_CONTAMINATED <= 10%` and `0` nominal calibration slip.
4. **Milestone P64.3 — Baselines Stages 1–6 (`BLOCKED` until `TRAINING_PERMITTED = 1`):** Evaluate Static Heuristic -> Analytical RLS/Kalman -> Linear `L` -> MLP + Frozen `B1`–`B4` -> TCN/GRU -> Calibrated Uncertainty using episode/cluster-level `LCB95` (`statistical_bootstrap.py`).
5. **Milestone P64.4 — HCTT-256 Conditional Evaluation (`BLOCKED`):** Run `HCTT-256` **only if** Stages 1–6 establish a clear falsifiable gap justifying transformer capacity.
