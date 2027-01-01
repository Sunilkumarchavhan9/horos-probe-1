# PROBE-1 — Experimental Results and Gaps

## Verified Empirical Results on Disk
1. **CPU Analytical Baselines (`ep00`, `ep01`, `smoke_22/24/26`, `76` causal windows each, unmodified code):**
   - Short horizon (`H=1..5`, `10–50 ms`): `constant_velocity` wins on all 5 episodes (`0.02–0.50 mm` vs `0.52–1.32 mm` peg-tip FK RMSE).
   - Long horizon (`H=20`, `200 ms`): physics models win on 4/5 episodes (`ep01`: `lagrangian_franka` **`3.13 mm`** vs `5.05 mm`; `smoke_22/24/26`: `diagonal_effective` **`3.03–3.62 mm`** vs `4.40–5.22 mm`).
   - `coupled_effective` equals `diagonal_effective` identically without calibrated coupling parameters.
2. **`Research-002` Phase 3.4 / P4-T3 (synthetic):** trained baselines + conformal calibration + margin MLP (`best_val_margin_mae = 0.1297`).
3. **Paper Claims (`HOROS_PROBE-1_Research_Paper.pdf`):** `3,400` core + `2,800` auxiliary simulation trials in Isaac Lab / PhysX 5 reported in manuscript (separate from `Research-003`'s `phase23p` Franka peg-in-hole dataset pipeline).
4. **Offline Software Suite:** `618 passed, 8 skipped` in `Research-003/tests`.

## Live Runtime & Qualification Status (Verified at HEAD `4532c12`)
- **Offline complete:** AC.11 fail-closed owner boundaries, AC.12 V2.1 `probe1_p23p_single_episode_v1.1` telemetry contract, AC.13 200-step diagnostic config, AC.14 preflight, AC.15 launch gate, AC.17 Modal SDK `1.7.1` + workspace `sunilkumarchavhan9` verified.
- **Not verified / blocked:**
  - `im-wL9XuJayzChwRHFFcTmd43` cannot be confirmed read-only (`hydrate()` unsupported, `image logs` empty, `names list` empty).
  - `horos-ngc-credentials` missing in workspace, **proven not required** when `HOROS_USE_NGC_RUNTIME_SECRET` is unset.
  - NVIDIA EULA **`NOT_ACCEPTED`**.
  - Owner launch authorization **`NOT_AUTHORIZED`**.
  - All **7** safety thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`.

## Key Gaps
- Zero live V2.1 episodes with 500 Hz `force_matrix_w` substep telemetry.
- Zero trained `Research-003` checkpoints.
- Zero real-robot / benchtop load-cell validation.
- Two competing untrained neural stacks (`FrankaHCTTWorldModel` vs `Probe1PyTorchWorldModel`).
