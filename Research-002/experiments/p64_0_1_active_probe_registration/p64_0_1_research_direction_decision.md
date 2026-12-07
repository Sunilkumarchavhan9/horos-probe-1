# P64.0.1 — Research Direction Decision Memo

**Base Commit:** `77ff1f2150eafb80e056d2db5ce32119d3872b45` (`origin/main`, includes P64.0 / PR #76)  
**Branch:** `research/probe1-p6401-active-probe-registration`  
**Status:** `PROPOSED` / `REQUIRES_HUMAN_APPROVAL` (`D-01` and `P64-DIR` remain `PENDING_HUMAN_SIGN_OFF`)

---

## 1. Epistemic Classification Legend

Every claim in this package uses one of: `VERIFIED`, `IMPLEMENTED`, `PROPOSED`, `UNRESOLVED`, `BLOCKED`, `REQUIRES_HUMAN_APPROVAL`.

---

## 2. Formal Comparison of Research Directions

| Criterion | Direction A — Safe Active Physical Probing | Direction B — Passive Physical State Estimation | Direction C — Generic Contact World-Model Training (`HCTT`) |
|---|---|---|---|
| **Core Question** | Can a safe sub-slip probe (`P1`) identify silent $\mu$ and mass shifts separately and forecast challenge failure strictly before `t_slip`? | Can passive observation (`P0`) and frozen `B1`–`B4` already identify silent physical shifts? | Does training a 6-layer `HCTT` transformer reduce multi-step dynamics error vs. `B1`–`B4`? |
| **Scientific Novelty** | **Targeted / Narrow** (`PROPOSED`): conjunction of safe sub-slip $\mu$/mass separation + calibrated pre-slip forecast before `t_slip` not found in retrieved papers (`horos_research_novelty_assessment.md`) | **Baseline / Control** (`VERIFIED` partial): Phase 3.7.2 showed passive 10-step MLP mass $R^2 = -0.0705$, B3 transition AUROC `0.4811–0.5051` | **Low** (`VERIFIED` in `00-research-charter.md`): direct overlap with `OmniVTA` (`arXiv:2603.19201`), `ContactWorld` (`2606.13877`), `DexTouch-WM` (`2609.20649`), `DexTacWAM` (`2609.24976`) |
| **Available Data** | `0` two-phase `(probe -> challenge)` factorial episodes (`BLOCKED` until generated) | `40` Stage 3.2.2 pilot + `1,500` Stage 3/3.5 episodes lack two-phase challenge labels (`UNRESOLVED`) | `1,500` HCTT-256 episodes (`VERIFIED`), `0` active-probe contrast episodes |
| **Simulator Feasibility** | High (`VERIFIED` in `compliant_prelift_env.py`: controls $\mu$, mass, `dt=0.01 s`, slip `16:20`); needs two-phase controller (`PROPOSED`) | High (`IMPLEMENTED` in `compliant_prelift_env.py`) | High (`VERIFIED`), but cannot answer the active-probing hypothesis |
| **Computational Cost** | Very Low (heuristic, RLS/Kalman, ridge/logistic, MLP) | Very Low | Moderate–High (6-layer transformer + ensembles) |
| **Experimental Falsifiability** | High: 8 pre-registered inequalities (`H1`–`H8`) & explicit rejection criteria | High: falsifies `H1` immediately if `P0` AUROC `> 0.60` | Low for scientific causality (lower MSE does not isolate probing information) |
| **Expected Contribution** | Definitive yes/no on whether active probing supplies pre-slip failure information | Required control arm (`P0`, `B1`–`B4`) | Deferred until simpler models establish a meaningful gap |

---

## 3. Recommended Priority (`REQUIRES_HUMAN_APPROVAL`)

- **Priority 1:** **Direction A — Safe Active Physical Probing**, with **Direction B** (`P0` passive observation + frozen `B1`–`B4` + linear `L`) as mandatory comparison arms.
- **Deferred:** **Direction C — Generic HCTT Training**, deferred until simpler baselines (`Static Heuristic -> RLS/Kalman -> Linear L -> MLP -> TCN/GRU -> Calibrated Uncertainty`) establish a falsifiable gap.
- **Governance:** `D-01` and `P64-DIR` remain `PENDING_HUMAN_SIGN_OFF`; nothing is approved or authorized here.
