# P63.6 — Rare-Class and Five-Class Macro-F1 Audit

**Base Commit:** `7d2e03c` (`origin/main`)  
**Audited Symbol:** `compute_macro_f1_from_confusion_matrix`, `compute_per_class_f1_from_confusion_matrix`, `evaluate_episode_stratified_bootstrap`  
**Audit Classification:** **`PASS`** (matches P63.4.1 / P63.5 contract; conservative under rare/absent modes)

---

## 1. Fixed Five-Class Metric (`[0, 1, 2, 3, 4]`)

`statistical_bootstrap.py` computes `macro_f1_all_5` from the **aggregate $5 \times 5$ confusion matrix** across all operational modes `0..4` (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`) and never omits a class or averages per-episode F1 scores.

---

## 2. Edge-Case Impact Analysis

| Case | Behavior in `statistical_bootstrap.py` | Impact on `macro_f1_all_5` & `LCB95` |
|---|---|---|
| **1. Class absent from original sample (`support == 0`)** | `F1_c = 0.0` (when `2*TP+FP+FN == 0`), included in 5-class mean (`max <= 0.80`); `zero_support_classes_in_sample` & `absent_class_disclosure` populated | Prevents silent inflation; explicitly discloses that competence on the absent mode is **not** demonstrated |
| **2. Class present in sample, absent in bootstrap replicate** | In replicates where all episodes containing rare mode `c` are missed, `F1_c = 0.0` in that replicate (`macro_f1_all_5` drops by up to `0.20`) | Produces a bimodal/left-skewed bootstrap distribution and pulls `LCB95` conservatively downward |
| **3. Rare class in very few episodes** | `episodes_with_class[c]` is reported per mode; if `K` episodes contain mode `c` out of `N_s`, miss probability is $(1 - K/N_s)^{N_s} \approx e^{-K}$ | For $K \le 2$ in a single stratum, $> 13\%$ of replicates miss mode `c`, so `LCB95` (5th percentile) reflects zero-support penalty rather than smooth F1 variance |
| **4. Stratum with 1 episode (`N_s = 1`)** | `rng.choice([idx], size=1, replace=True)` always selects that single episode | Zero within-stratum variance from that stratum (can understate uncertainty if a rare class resides solely in a 1-episode stratum) |
| **5. Bootstrap replicate with zero support for $\ge 1$ classes** | Every zero-support class contributes `0.0` to the 5-class unweighted mean | No division-by-zero; no silent class dropping |
