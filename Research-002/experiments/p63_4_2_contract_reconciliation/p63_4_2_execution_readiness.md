# P63.4.2 — Execution Readiness Assessment (HCTT-256 & HCTT-N)

**Base Commit:** `9fbe905` (`origin/main`)  
**Verification Artifact:** `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_dataset_qualification.json`

---

## 1. Governance & Authorization State (Unchanged)

| Flag | Value |
|---|---|
| `TRAINING_PERMITTED` | `0` |
| `EXECUTION_AUTHORIZED` | `0` |
| `NEW_HOLDOUT_GENERATION` | `NOT_AUTHORIZED` |
| `FINAL_HOLDOUT_EVALUATION` | `BLOCKED` |

This milestone is read-only research and contract reconciliation. No model training, dataset generation, or holdout evaluation is authorized.

---

## 2. HCTT-256 Readiness Breakdown (Explicitly Separated Dimensions)

HCTT-256 readiness is separated into four independent dimensions rather than a single conflated boolean:

1. **Schema Compatibility:** **READY** — `stage3_production` (`peg_in_hole`, `compliant_prelift`) and `stage35_production/prelift_long` (`compliant_prelift`) conform to the HCTT-256 observation/action/target contract and load cleanly via `HCTTTemporalDataset` and `AuditTargetLoader`.
2. **Complete-Horizon Window Availability (`window_mode="strict_unpadded"`, `history_horizon=10`):**
   - `stage3_production` (`peg_in_hole`, $T=30$): **10,500** (`min_future_steps=1`) / **1,000** (`min_future_steps=20`). Supported horizons: **`[1, 3, 5, 10, 20]`**.
   - `stage3_production` (`compliant_prelift`, $T=20$): **5,500** (`min_future_steps=1`) / **0** (`min_future_steps=20`). Supported horizons: **`[1, 3, 5, 10]`** ($H=20$ not supported).
   - `stage35_production/prelift_long` (`compliant_prelift`, $T=40$): **15,500** (`min_future_steps=1`) / **6,000** (`min_future_steps=20`). Supported horizons: **`[1, 3, 5, 10, 20]`**.
3. **Split & Audit Provenance:** **VERIFIED (non-holdout)** — All `500` `prelift_long` episodes join via `AuditTargetLoader` (`500/500`), partition cleanly into `train=348`, `val=76`, `calib=76` (`0` quarantined, `0` duplicate IDs, `0` Stage 3 ID/seed overlap) under `stage35_final_split_manifest.json` (`sha256: 3a12c74d894e062bfc530f10d93eab38fc08616fed6803733f3182114c2e4d64`). `final_holdout/` and `final_test` remain sealed.
4. **Training Authorization:** **`NOT_AUTHORIZED`** (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`).

---

## 3. HCTT-N Readiness State

- **Status:** **`BLOCKED`**
- **Action Contract (Channels 6–11):** **`NOT_FROZEN`** (reconciled in `p63_4_2_action_normalization_review.md` with `[0.0, 1.0]` preferred for Channels 6–10 and explicit `contact_mask` ordering if `[-1.0, +1.0]` is used).
- **Dataset & Adapter:** No multi-$N$ ($N \in \{3, 4, 5\}$) production dataset exists yet for HCTT-N; HCTT-256 datasets cannot be used to train or qualify HCTT-N.
