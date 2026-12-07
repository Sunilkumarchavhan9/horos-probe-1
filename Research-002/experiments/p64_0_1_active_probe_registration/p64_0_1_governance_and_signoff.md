# P64.0.1 — Governance & Human Sign-Off Matrix

**Base Commit:** `77ff1f2150eafb80e056d2db5ce32119d3872b45` (`origin/main`)

## 1. Mandatory Governance Restrictions (`VERIFIED`)

`TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `HCTT-N = BLOCKED` (`NOT_FROZEN`) | `GR00T-G1 = BLOCKED`

## 2. Human Decisions Required (`REQUIRES_HUMAN_APPROVAL`)

| ID | Decision | Consequence of Approval | Consequence of Rejection | Status |
|---|---|---|---|---|
| **P64-DIR** | Select Safe Active Physical Probing (Direction A + B control) before HCTT (Direction C) | Prioritizes low-compute falsifiable active-probe qualification | Reverts to offline `HCTT-256` or alternative track | `PENDING_HUMAN_SIGN_OFF` |
| **P64-REG** | Formally register `horos_active_probe_v1.0` protocol | Freezes hypotheses `H1`–`H8`, safety caps, and rejection rules | Protocol remains unregistered draft | `PENDING_HUMAN_SIGN_OFF` |
| **P64-EXEC** | Authorize simulator execution, dataset generation, training & holdout use | Separate gated authorizations (`TRAINING_PERMITTED=1`, etc.) | All execution remains blocked | `PENDING_HUMAN_SIGN_OFF` |
| **D-01** | `HCTT-256` experimental track priority | Confirms `23D/5D` (`CompliantPreLiftContactEnv`) first | Requires re-scoping track | `PENDING_HUMAN_SIGN_OFF` |
| **D-02** | Contact-mode `macro_f1_all_5` `0.800`/`0.850` `LCB95` gate | Enables updating `contracts.py` (`0.85`) | Keeps `0.85` point-estimate target | `PENDING_HUMAN_SIGN_OFF` |
| **D-03** | Dynamic conditioning `\|a\| > 0.05 m/s^2` for mass $R^2$ | Static segments reported `UNIDENTIFIABLE` | Keeps unconditional mass $R^2$ | `PENDING_HUMAN_SIGN_OFF` |
| **D-04** | 4-term distillation default + 3-term ablation | Locks training objective weights | Requires alternate objective choice | `PENDING_HUMAN_SIGN_OFF` |
| **D-05** | Hybrid inertia (`ActivePhysicalProbingEstimator` Path 2) | Preserves 12-head `HCTT-N` contract | Requires new neural inertia head | `PENDING_HUMAN_SIGN_OFF` |
| **D-06** | `HCTT-N` 12D action semantics (`NOT_FROZEN`) | Keeps `HCTT-N` isolated until 12D sim exists | Requires immediate 12D sim scoping | `PENDING_HUMAN_SIGN_OFF` |
| **D-07** | `GR00T-G1` two-stage (`E1` then `E2`) separation | Prohibits RGB-derived tactile synthesis | Requires alternate tactile acquisition | `PENDING_HUMAN_SIGN_OFF` |
