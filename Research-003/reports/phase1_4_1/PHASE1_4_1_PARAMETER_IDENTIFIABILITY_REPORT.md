# HOROS PROBE-1 — Phase 1.4.1 Parameter Identifiability Audit

**Verdict:** **`PARAMETER_IDENTIFIABILITY_INSUFFICIENT`**

| Fold / Fit | Cond # | `c02` | `c06` | `c26` | `cor_06` | `cor_26` | `cor_60` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full 3-run | `5,306.45` | `-0.1461` | `-0.0003` | `-0.1597` | `+14.9738` *(near `+15`)* | **`-15.0000`** *(bound)* | `+5.4946` |
| Exp A (holdout 26) | `1,134.08` | **`+0.7961`** *(near `+0.8`)* | `+0.5318` | **`+0.8000`** *(bound)* | **`+14.9042`** *(near `+15`)* | `-9.0299` | `+0.3295` |
| Exp B (holdout 24) | `952.84` | `-0.5880` | `+0.1773` | `+0.0002` | `+5.9644` | **`-14.9972`** *(bound)* | `+4.2909` |
| Exp C (holdout 22) | `8,007.13` | **`+0.7999`** *(bound)* | **`+0.7976`** *(near `+0.8`)* | `-0.3115` | `+10.1017` | `-11.0149` | `+12.4596` |

- **`c02`, `c06`, `c26`:** **Unidentifiable** — flip signs and hit `±0.80` bounds across folds.
- **`cor_06`, `cor_26`, `cor_60`:** **Weakly identifiable / bound-hit effective terms** — do **not** represent real Franka physical Coriolis constants.
