# HOROS PROBE-1 — ContactWorld External Baseline Report (Phase 0.2)

**Status:** **`FORMALLY_BLOCKED`** (No model training; no unverified reproduction claims)  
**Upstream Repository:** `PokuangZhou/ContactWorld`  
**Pinned Upstream Commit:** `8d0d0edff44f2bb28b58d96e3cf638088589e789` (`main`)  
**Dataset & Checkpoints Source:** `https://huggingface.co/datasets/Pokuang/ContactWorld/tree/main` (100k-step `PointCloud`-only checkpoint)

---

## 1. Verified Blockers

1. **Missing Upstream License (`license: None`):** Inspection of `PokuangZhou/ContactWorld` at commit `8d0d0edff44f2bb28b58d96e3cf638088589e789` confirmed zero `LICENSE` files in the repository tree (`license: None` in GitHub metadata). Redistribution or unapproved dependency bundling is blocked pending upstream license clarification.
2. **Linux-Only Closed-Loop Simulator Dependency (`isaacgym` + ManiFeel):** `install_cw.sh` and `eval_planner.py` require Linux `mamba`, NVIDIA Isaac Gym Preview 4 (unsupported on Windows), and ManiFeel patches.
3. **Missing Local `zarr` & Unmeasured VRAM Headroom:** `zarr` is not installed in the local Windows environment, and the estimated ~2–6 GB VRAM requirement leaves zero verified headroom on the local `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB`).

## 2. Unblocking Path (Requires Separate Approval)

1. Obtain explicit license confirmation from the `PokuangZhou/ContactWorld` authors.
2. Provision an isolated Linux GPU environment (`>=16–24 GB` VRAM) with `zarr`, `pytorch_lightning`, and Isaac Gym to run `eval_rollout.py` (`PointCloud`-only) and `eval_planner.py` on the official Zarr data, recording actual peak VRAM, latency, and SHA-256 report digests.
