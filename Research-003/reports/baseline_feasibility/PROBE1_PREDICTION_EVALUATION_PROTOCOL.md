# PROBE-1 — Prediction Evaluation Protocol

**Implemented in:** `Research-003/src/probe1_world_model/dataset_adapter.py` + `baselines_and_eval.py`

- **Sampling frequency & time units:** `100 Hz` control (`dt_s = 0.01 s`, verified exact `dt_min=dt_max=0.010000 s` on `ep00`/`ep01`).
- **Horizons:** `H ∈ {1, 3, 5, 10, 20}` (`10, 30, 50, 100, 200 ms`). All 5 episodes (`T=400`) support every horizon.
- **Windowing:** `history_len=10`, `horizon=20`, `stride=5` → **`76` causal windows per episode** (`380` total windows across 5 episodes).
- **Target definitions:** Future joint position `q_rad[t+h]`, joint velocity `dq_rad_s[t+h]`, FK peg-tip world position `peg_tip_pos_m[t+h]`, and hole-relative position `hole_rel_pos_m[t+h]`.
- **Leakage prevention:** `build_causal_windows()` passes only `hist_q_rad[<=t]`, `hist_dq_rad_s[<=t]`, and `future_q_target_rad[t..t+H-1]` to `predictor()`. Evaluation-only targets `target_*[t+1..t+H]` are never passed in.
- **Missing-signal handling:** `wrench_6d` and missing `contact_force_n` remain explicitly masked (`None` / `UNAVAILABLE`), never zero-filled.
- **Aggregation:** RMSE per horizon across all windows within each episode (`joint_pos_rmse_rad`, `joint_vel_rmse_rad_s`, `peg_tip_rmse_mm`, `hole_rel_rmse_mm`).
- **Episode-level split:** Since only `5` episodes exist (`2` V1 `p23p` + `3` Smoke), **no train/test split is claimed**; these runs are strictly **zero-shot analytical evaluations** (zero fitted parameters).
