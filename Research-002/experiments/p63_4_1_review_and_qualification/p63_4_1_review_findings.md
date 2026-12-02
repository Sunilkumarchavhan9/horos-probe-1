# HOROS PROBE-1 — P63.4.1 Review Findings Closure (PR #66)

**Branch:** `research/probe1-p6341-review-and-hctt256-qualification`  
**Base (`origin/main`):** `9911c02`

## Summary of PR #66 Outstanding Review Threads

All three outstanding review threads on PR #66 are resolved below without modifying `Research-002/src/`, `Research-002/checkpoints/`, `Research-002/tests/`, or locked thresholds in `contracts.py`:

1. **A1 — D-02 Exact Macro-F1 Metric (`p63_4_signed_decision_register.md`):**
   - **Exact evaluator key:** `macro_f1_all_5` in `_compute_multiclass_f1` (`Research-002/src/world_model_vnext/evaluator.py:130`), exposed in report output as `mode_macro_f1_all_5` (`evaluator.py:836`).
   - **Exact class set:** Operational contact modes `0..4` (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`). Safety modes `5` (`Jamming`) and `6` (`Release`) are excluded and tracked separately.
   - **Zero-support handling:** Any mode in `0..4` with `support == 0` is scored `0.0` in `all_f1s` and included in the 5-mode mean (`macro_f1_all_5`), never silently omitted (unlike `macro_f1_present_modes`).
   - **Thresholds:** Mandatory gate `0.800` ($\text{LCB}_{95\%}$) and stretch gate `0.850` ($\text{LCB}_{95\%}$), both evaluated on `macro_f1_all_5`. Per-class `f1` and `support` (`per_class`) must always be reported.
   - **Evaluator implementation check (epistemic honesty):** `HCTTReadOnlyEvaluator` (`evaluator.py`) currently computes `mode_macro_f1_all_5` as a **point estimate pooled over valid timesteps** and does **not** yet compute episode-level stratified cluster bootstrap `LCB95`. Episode-level cluster-bootstrap `LCB95` ($B = 10,000$) must be implemented in a later authorized code phase before $\text{LCB}_{95\%}$ claims can be produced directly from `HCTTReadOnlyEvaluator`.
   - **Locked contract preserved:** `contracts.BENCHMARK_ACCEPTANCE_TARGETS["contact_mode_macro_f1_min"] = 0.85` remains unchanged pending human sign-off.

2. **A2 — D-06 Channels 6–10 (`p63_4_1_hcttn_action_contract_review.md`):**
   - Removed force-vs-displacement ambiguity by specifying **normal preload force target $F_{N,\text{cmd},i}$ in Newtons ($\text{N}$)** uniformly across all five contact slots `6..10` (with explicit range, normalization, saturation, sign, 100 Hz interval, and `0.0 N` inactive-slot behavior).
   - Because no 12D multi-finger actuator/simulator exists in code yet, the candidate contract is marked **`NOT_FROZEN`** (`PENDING_HUMAN_SIGN_OFF`) and `HCTT-N` remains **`BLOCKED`**.

3. **A3 — D-06 Channel 11 (`p63_4_1_hcttn_action_contract_review.md`):**
   - Removed tangential-dither-vs-squeeze ambiguity by selecting **tangential micro-probe velocity $\dot{\delta}_{\text{probe}}$ in $\text{mm/s}$** (physically orthogonal to Channels 6–10 normal preload and aligned with Path 1 tangential system identification).
   - Marked **`NOT_FROZEN` / `UNRESOLVED_EMBODIMENT_SIM`** until an embodied 12D simulator implements it.
