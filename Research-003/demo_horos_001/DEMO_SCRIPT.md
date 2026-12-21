# HOROS 0.0.1 Technical Demo Script — PROBE-1 Franka Peg-in-Hole

**Runtime:** ~2 minutes | **Data Source:** Real Isaac Sim 5.1.0 / L40S artifact (`phase043-modal-smoke-26`) | **Fabricated data:** None.

1. **Initial state (0:00–0:20):**
   Show `demo_summary.json -> initial_state`. The Franka peg starts `161.16 mm` horizontally misaligned from the hole mouth at `[0.5, 0.0, 0.035]`.
2. **Observation → Action loop (0:20–0:45):**
   Explain the 100 Hz control / 20 Hz observation contract (`400` control steps, `80` HDF5 observation frames, `action_values` shape `(80, 7)`). Point out the verified step-0 Cartesian delta command `[0.00035, 0.0, 0.0] m`.
3. **Peg-tip trajectory & gated braking decay (0:45–1:15):**
   Open `outputs/smoke26_peg_tip_error.svg`. Highlight:
   - Zero far-field decay activations (`> 35 mm`, fixing Smoke-24's `215` false activations).
   - 28 gated decay steps strictly inside `35 mm` (amber vertical bands, steps `103–130`).
   - Error drops from `161.16 mm` to **`9.53 mm` minimum** (`9.93 mm` final, `X = +0.10 mm`, `Y = -9.93 mm`).
4. **Contact & safety telemetry (1:15–1:35):**
   Show `0.0 N` max contact force, `0` collisions, `0` joint/velocity/position limit violations, `0` acceleration clips, and `0` unsafe descent authorizations.
5. **Honest final outcome & frozen GRU comparison (1:35–2:00):**
   State explicitly that insertion **failed** (`FAILED / horizon_reached_no_insertion`) because residual Y error stalled at `-9.93 mm` under the `±0.03 rad` lag clamp and `< 0.005 m/s` creep. Note that the frozen GRU baseline (`b07b931b...28468`) is verified and awaiting multi-config dataset collection before training.
