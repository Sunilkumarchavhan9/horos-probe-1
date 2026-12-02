# P63.4.3 — Window Boundary Correction (`HCTTTemporalDataset`)

**Base Commit:** `40c5eb8` (`origin/main`, including merged PR #68)  
**Source Audited:** `Research-002/src/world_model_vnext/dataset.py` (`HCTTTemporalDataset._build_window_index`, `__getitem__`)  
**Supersedes Window Formula In:** `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_window_semantics_audit.md`  
**Measured Ground-Truth Artifact:** `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_dataset_qualification.json`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## 1. Purpose of Correction

In P63.4.2 (`p63_4_2_window_semantics_audit.md`), the measured window counts (`10,500` / `1,000` for Peg-in-Hole; `5,500` / `0` for Stage 3 PreLift; `15,500` / `6,000` for PreLift Long) were accurately recorded from `HCTTTemporalDataset`, **but** the explanatory prose and closed-form equations were off by one step:

1. P63.4.2 incorrectly stated that future availability requires `(T - 1) - t` steps strictly after `t` and wrote `max(0, T - 9 - min_future_steps)`.
2. P63.4.2 incorrectly reported maximum complete future horizon as `T - 10` (`20, 10, 30`) instead of `T - 9` (`21, 11, 31`).

This document corrects the mathematical boundary derivation to match the actual implementation in `dataset.py`, which is the source of truth.

---

## 2. Verified Implementation in `dataset.py`

In `Research-002/src/world_model_vnext/dataset.py`:

### 2.1 `_build_window_index` (lines 262–282)

For each episode of length $T$ (`ep.episode_length`) and anchor step $t \in \{0, \dots, T-1\}$:

```python
req_hist = self.history_horizon if self.window_mode == "strict_unpadded" else self.min_history_steps
req_fut = self.min_future_steps
for t in range(T):
    valid_hist = min(self.history_horizon, t + 1)
    valid_fut = min(self.future_horizon, T - t)
    if valid_hist < req_hist or valid_fut < req_fut:
        continue
```

### 2.2 History, Future Indexing, `future_mask`, and Target Alignment (`__getitem__`, lines 287–346)

- **History window:** `[hist_start .. hist_end)` where `hist_start = max(0, t - H_hist + 1)` and `hist_end = t + 1`, giving `n_hist = t + 1` (for `t < H_hist - 1`) or `H_hist` (for `t >= H_hist - 1`).
  - `hist_states[pad_left:] = ep.states[hist_start:hist_end]`
  - `hist_wrenches[pad_left:] = ep.wrenches[hist_start:hist_end]`
  - Causal past-executed action at history index $\tau$ is `ep.actions[tau - 1]` (zero at $\tau = 0$); `ep.actions[t]` is **not** placed in `hist_prev_actions`.
- **Future window:** `[t .. fut_end)` where `fut_end = min(T, t + H_fut)` and `n_fut = fut_end - t = min(H_fut, T - t)`.
  - `future_actions[:n_fut] = ep.actions[t:fut_end]`
  - `future_mask[:n_fut] = True` (remaining `H_fut - n_fut` slots are `False` and zero-padded)
  - `target_next_states[:n_fut] = ep.next_states[t:fut_end]`
  - `target_next_wrenches[:n_fut] = ep.next_wrenches[t:fut_end]`

Because each episode step $t$ stores `(states[t], actions[t], next_states[t], next_wrenches[t])` as a transition, step $t$ itself provides the first future transition `(actions[t] -> next_states[t])`. Therefore, `T - t` future transitions are available starting at anchor $t$, **not** `(T - 1) - t`.

---

## 3. Corrected Boundary Equations (`strict_unpadded`, `H_hist = 10`)

For `window_mode="strict_unpadded"` with `history_horizon = 10`, `future_horizon = 20`, and `min_future_steps = F` ($1 \le F \le 20$):

1. **History requirement:** `min(10, t + 1) >= 10` $\implies$ **`t >= 9`**
2. **Future requirement:** `min(20, T - t) >= F` $\implies$ **`T - t >= F`**
3. **Inclusive upper boundary:** **`t <= T - F`**
4. **Inclusive anchor count per episode:**
   $$\text{anchors}(T, F) = \max\big(0,\; (T - F) - 9 + 1\big) = \max(0,\; T - F - 8)$$
5. **Full future horizon $H$ ($F = H \le H_{\text{fut}}$):**
   $$\text{full\_anchors}(T, H) = \max(0,\; T - H - 8)$$
6. **Maximum complete future horizon ($H_{\max}$, requiring $\ge 1$ anchor at $t = 9$):**
   $$T - H_{\max} - 8 \ge 1 \implies H_{\max} = T - 9$$

---

## 4. Verified Counts & Maximum Complete Future Horizons

| Dataset | Task | $T$ | Episodes | $F=1$ (`T - 1 - 8` per ep) | $F=20$ (`T - 20 - 8` per ep) | $H_{\max} = T - 9$ | Configured Horizons Supported ($\{1, 3, 5, 10, 20\}$) |
|---|---|---:|---:|---:|---:|---:|---|
| `stage3_production/training` | `peg_in_hole` | 30 | 500 | $21 \times 500 =$ **10,500** | $2 \times 500 =$ **1,000** | **21** | `[1, 3, 5, 10, 20]` |
| `stage3_production/training` | `compliant_prelift` | 20 | 500 | $11 \times 500 =$ **5,500** | $0 \times 500 =$ **0** | **11** | `[1, 3, 5, 10]` (**$H=20$ unsupported**) |
| `stage35_production/prelift_long/training` | `compliant_prelift` | 40 | 500 | $31 \times 500 =$ **15,500** | $12 \times 500 =$ **6,000** | **31** | `[1, 3, 5, 10, 20]` |

---

## 5. Why `F = 1` Must Never Be Reported as Full-$H = 20$ Availability

When `min_future_steps = 1` (`F = 1`), `HCTTTemporalDataset` emits every anchor $t \in [9, T - 1]$ that has at least **one** valid future transition (`n_fut >= 1`). Anchors near the end of an episode ($t > T - 20$) have `n_fut < 20` and are zero-padded in `future_actions`, `target_next_states`, and `target_next_wrenches` with `future_mask[n_fut:] = False`.

Consequently:
- `F = 1` counts **partial rollout anchors** (`10,500`, `5,500`, `15,500`), where trailing horizon steps are masked out.
- `F = 20` counts **complete unpadded 20-step rollouts** (`1,000`, `0`, `6,000`), where `future_mask` is `True` across all 20 steps.
- Reporting `F = 1` counts as full-$H=20$ sample availability overstates Peg-in-Hole by $10.5\times$ (`10,500` vs `1,000`), misrepresents Stage 3 PreLift (`5,500` vs `0`, where $H=20$ is physically impossible because $T=20 < 9 + 20$), and overstates PreLift Long by $2.58\times$ (`15,500` vs `6,000`).
