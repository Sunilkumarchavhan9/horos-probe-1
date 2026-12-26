# HOROS PROBE-1 — Phase 1.4.1 Calibration Reproducibility Report

**Base Commit:** `229b7b616e3329c055ea7f819b3e2f7f85602304` (`research/probe1-coupled-dynamics-telemetry`)  
**Runtime:** Python `3.12.10`, `numpy==1.26.4`, `scipy==1.14.1`, `h5py==3.12.1`, `pytest==8.3.3`

- **Original Smoke-22/24/26 hashes:** `9 / 9` verified exact match (`match=True`).
- **Diagonal calibration (`phase1_4_diagonal_calibration`):** `calibrated_plant_params.json` = `9d99cd7072f619870d10f5d400c46bfff5c471e53958f150c5231a7b06668f2c` (`EXIT=0`, bit-identical across runs).
- **Coupled calibration (`phase1_4_coupled_calibration`):**
  - `coupled_plant_params.json` = `bb5c0f1bb21c9fea76b724fec39fac734cc6136fe4f9496e2aea6968677996f4` (`EXIT=0`)
  - `coupled_loso_results.json` = `e664e187d8cf1e750f42e148cbcdb5782a7fee10cc4ab5479f67cc29837e3a16`
  - `model_comparison.csv` = `aa51f0d2885b7a20322c0d34f44572fe54e0cec5583a15570bc5dce211c09b92`
- **Historical plots (`calibrated_plant_j0_fit.svg`, `calibrated_plant_j6_fit.svg`):** untouched (`git diff` empty).
