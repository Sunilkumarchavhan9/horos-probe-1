# HOROS PROBE-1 — Experiment 3B Lineage & Preservation Record

**Experiment ID:** `hctt256_stage3_exp3b_conservative_lr_v1`  
**Status:** `FROZEN_RESEARCH_BASELINE`  
**Disposition:** `IMPROVED_OVER_EXP3A_BUT_REGRESSIONS_REMAIN`

## 1. Immutable Model Lineage

- **Parent (`v1/best.pt`):** Epoch `39`, step `21,372`, SHA-256 `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`
- **Prior Run (`exp3a_v2/best.pt`, `last.pt`):** Ep `1` (`59f3b5a644dd385179d1dec4b7c00b29d3cc062e1cd0a0a263a75040a7c9d278`), Ep `9` (`a155d61810271db4c82202f203714e9d0fa6f4c060ac7a9e877de6d5aac240fb`)
- **Exp 3B Best (`exp3b_v1/best.pt`):** Epoch `35`, step `23,030`, internal `val_loss = 0.639589`, SHA-256 `7167d72c015abd30e7f4d4d107e9c6e9a06bb583cca0fb5d3444f9063f6be4bf`
- **Exp 3B Last (`exp3b_v1/last.pt`):** Epoch `40`, step `26,320`, internal `val_loss = 0.667914`, SHA-256 `168c4646ccea44db88d0ad505b866ec2f01e38c543f5d872d251f454166119ba`
- **Frozen Config:** `exp3b_frozen_config.json` (`candidate_config_sha256 = ad40688d7c919c67fb728c6dfd1a133cd503f0bf8b42969cf861b2d8abad73b1`, `resolved_runtime_config_sha256 = c8284a18a43a46513e250e455bba812ae40f39c4b405fc1c4f574ebdd7f05e3b`)
- **Authorization:** `AUTH-HCTT256-STAGE3-EXP3B-CONSERVATIVE-LR-01` (`consumed = true` at `2026-12-11T17:37:06.635864Z`)

## 2. Unresolved Regressions Preserved for Future Reference

1. `compliant_prelift` state MSE remains higher than `v1/best.pt` at `H=1, 3, 5, 10, 20`.
2. `peg_in_hole` `Sliding` F1 (`0.2851`) remains below `v1/best.pt` (`0.4954`).
3. `peg_in_hole` state MSE at `H=3, 5, 20` remains higher than `v1/best.pt`.
4. `peg_in_hole` constant-mass (`0.35 kg`) RMSE drifted from `0.0040` (`v1`) to `0.0613`.
5. `epistemic_trust_head` and `conformal_quantiles` remain uncalibrated (`UNCALIBRATED_PRETRAINING`).
