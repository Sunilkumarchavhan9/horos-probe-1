# P63.4.2 — `HCTTTemporalDataset` Window Semantics Audit

**Base Commit:** `9fbe905` (`origin/main`)  
**Source Inspected:** `Research-002/src/world_model_vnext/dataset.py` (`HCTTTemporalDataset.__init__`, `_build_window_index`)  
**Verification Artifact:** `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_dataset_qualification.json`  
**Governance:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## 1. Exact Windowing Semantics in `HCTTTemporalDataset`

In `Research-002/src/world_model_vnext/dataset.py`, `HCTTTemporalDataset` constructs temporal anchor indices `(ep_idx, t)` in `_build_window_index` using:

- `req_hist = self.history_horizon if self.window_mode == "strict_unpadded" else self.min_history_steps`
- `req_fut = self.min_future_steps`

For an episode of length $T$ (with $0$-based step indices $t \in \{0, \dots, T-1\}$), an anchor $t$ is included when:

- **History availability:** $t + 1 \ge \text{req\_hist}$ (for `window_mode="strict_unpadded"` and `history_horizon=10`, $t \ge 9$).
- **Future availability:** $(T - 1) - t \ge \text{req\_fut}$ (i.e., at least `min_future_steps` steps exist strictly after $t$).

Therefore, under `window_mode="strict_unpadded"`, `history_horizon=10`, `future_horizon=20`:

$$\text{valid anchors per episode} = \max\big(0,\; (T - \text{min\_future\_steps}) - 9\big) = \max\big(0,\; T - 9 - \text{min\_future\_steps}\big)$$

### Why Condition A (`min_future_steps=1`) Differs from Condition B (`min_future_steps=20`)

- **Condition A (`window_mode="strict_unpadded", min_future_steps=1`):** Requires 10 unpadded history steps ($t \ge 9$) and **at least 1 future step** ($t \le T - 2$). Trailing future steps beyond $T-1$ are zero-padded and masked out via `future_valid_mask`. This counts **all partially valid rollout anchors**, not full-20-step rollouts.
- **Condition B (`window_mode="strict_unpadded", min_future_steps=20`):** Requires 10 unpadded history steps ($t \ge 9$) and a **complete, unpadded 20-step future** ($t \le T - 21$). Every returned anchor has `future_valid_mask` all-true across all $H = 20$ steps.

---

## 2. Independently Verified Window Counts

All counts below were measured directly by instantiating `HCTTTemporalDataset` on `origin/main` (`9fbe905`) with `history_horizon=10`, `future_horizon=20`, `window_mode="strict_unpadded"`, and `min_history_steps=1`.

| Dataset | Task Filter | $T$ | Episodes | Condition A (`min_future_steps=1`) | Condition B (`min_future_steps=20`, Full $H=20$) | Per-Episode Formula (A / B) |
|---|---|---:|---:|---:|---:|---|
| `stage3_production/training` | `peg_in_hole` | 30 | 500 | **10,500** | **1,000** | $21 \times 500$ / $2 \times 500$ |
| `stage3_production/training` | `compliant_prelift` | 20 | 500 | **5,500** | **0** | $11 \times 500$ / $0 \times 500$ |
| `stage35_production/prelift_long/training` | `compliant_prelift` | 40 | 500 | **15,500** | **6,000** | $31 \times 500$ / $12 \times 500$ |

### Verification Against Expected Full-Horizon Counts

- **Stage 3.3 Peg-in-Hole ($T=30$):** `1,000` full-$H=20$ windows verified (`1,000 == 1,000`).
- **Stage 3.3 PreLift ($T=20$):** `0` full-$H=20$ windows verified (`0 == 0`), because $10 + 20 = 30 > 20$.
- **Stage 3.5 PreLift (`prelift_long`, $T=40$):** `6,000` full-$H=20$ windows verified (`6,000 == 6,000`).

---

## 3. Supported Horizons per Dataset (Under `strict_unpadded`, `history_horizon=10`)

For a horizon $H$ to have $\ge 1$ complete unpadded window per episode ($T - 9 - H \ge 1 \iff H \le T - 10$):

| Dataset | $T$ | Max Complete Future ($T - 10$) | Supported Horizons $H \in \{1, 3, 5, 10, 20\}$ |
|---|---:|---:|---|
| `stage3_production/training` (`peg_in_hole`) | 30 | 20 | `[1, 3, 5, 10, 20]` |
| `stage3_production/training` (`compliant_prelift`) | 20 | 10 | `[1, 3, 5, 10]` (**$H=20$ unsupported**) |
| `stage35_production/prelift_long/training` (`compliant_prelift`) | 40 | 30 | `[1, 3, 5, 10, 20]` |

### Reporting Rule Going Forward

Any benchmark or qualification report referencing `HCTTTemporalDataset` MUST report **both** `(window_mode, min_future_steps)` explicitly and MUST NOT present `min_future_steps=1` window counts as full-horizon ($H=20$) sample counts.
