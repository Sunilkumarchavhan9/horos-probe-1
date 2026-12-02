# P63.4.2 — `prelift_long` Split & Provenance Audit

**Base Commit:** `9fbe905` (`origin/main`)  
**Manifest Audited:** `Research-002/experiments/stage35_production/stage35_final_split_manifest.json`  
**Verification Artifact:** `Research-002/experiments/p63_4_2_contract_reconciliation/p63_4_2_dataset_qualification.json`  
**Holdout Access:** `final_holdout/` was **NOT** accessed; `final_test` identifiers were **NOT** inspected (`final_test_inspected: false`, `final_test_status: "SEALED_UNTIL_AUTHORIZED_STAGE4_EVAL"`).

---

## 1. Manifest Checksum & Partition Summary (Non-Holdout Only)

- **Manifest path:** `Research-002/experiments/stage35_production/stage35_final_split_manifest.json`
- **Manifest SHA-256:** `3a12c74d894e062bfc530f10d93eab38fc08616fed6803733f3182114c2e4d64`

Non-holdout partition counts recorded in the manifest:

| Manifest Partition | Count |
|---|---:|
| `train` | 698 |
| `val` | 126 |
| `calib` | 126 |
| `exploratory_baseline_quarantined` | 100 |
| `legacy_short_horizon_preserved` | 450 |
| `final_test` | *SEALED (not inspected)* |

---

## 2. `prelift_long` Episode & `AuditTargetLoader` Verification

Inspected `Research-002/experiments/stage35_production/prelift_long/training` (`compliant_prelift`, $T=40$):

- **Episodes discovered:** `500`
- **Duplicate `sample_id`s within `prelift_long`:** `0`
- **`AuditTargetLoader` joins succeeded:** `500 / 500` (`100%`)

---

## 3. Non-Holdout Split Membership & Disjointness

Membership of the 500 `prelift_long` episodes across non-holdout partitions in `stage35_final_split_manifest.json`:

| Partition | `prelift_long` Episodes |
|---|---:|
| `train` | **348** |
| `val` | **76** |
| `calib` | **76** |
| `exploratory_baseline_quarantined` | **0** |
| `permitted_test_split` | **0** |
| **Total verified (non-holdout)** | **500** (`348 + 76 + 76`) |

### Disjointness & Cross-Dataset Overlap Checks

- **Non-holdout manifest `sample_id` overlap across partitions:** `0`
- **Non-holdout manifest `seed` overlap across partitions:** `0`
- **Overlap between `prelift_long` and `stage3_production` `sample_id`s:** `0`
- **Overlap between `prelift_long` and `stage3_production` seeds:** `0`

---

## 4. Audit Conclusion

1. Every one of the `500` `prelift_long` episodes is accounted for in the non-holdout development partitions (`348 train`, `76 val`, `76 calib`), with zero quarantined episodes and zero `AuditTargetLoader` join failures.
2. Zero duplicate `sample_id`s, zero cross-partition ID/seed overlaps among non-holdout splits, and zero ID/seed overlaps with `stage3_production`.
3. `final_holdout/` and `final_test` remain completely sealed and uninspected.
