# HOROS PROBE-1 — Phase 1.8B HCTT-256 CUDA Runtime Qualification Report

## Explicit Verdicts (Real RTX 5070 Laptop GPU Execution)

| Gate | Verdict | Evidence |
| --- | --- | --- |
| **CUDA Runtime** | **`CUDA_RUNTIME_READY`** | `NVIDIA GeForce RTX 5070 Laptop GPU` (compute capability `12.0`), `torch==2.7.0+cu128`, matmul on `cuda:0` finite (`9.312 MiB` peak allocated). |
| **HCTT Forward/Backward** | **`HCTT_FORWARD_BACKWARD_READY`** | Exact unmodified `HCTTWorldModel` (`5,440,353` params, `peg_in_hole` 15/6): `loss_step1 = 7.739161 → loss_step2 = 2.923258`, `all_grads_finite = true`, `107` nonzero-grad params, `max_grad_norm = 73.998665`. |
| **Checkpoint Round-Trip** | **`CHECKPOINT_ROUNDTRIP_READY`** | `max_checkpoint_eval_diff = 0.0` (exact bit-for-bit reload equality in `eval()` mode). |
| **Preflight Readiness Gate** | **`HARDENED`** | Requires explicit qualification evidence flags + `real_pilot_collected` before reporting `TRAINING_PREFLIGHT_READY`. |

*Note: Qualification used explicitly labeled **SYNTHETIC** tensors solely to prove software/CUDA execution. It is **not** evidence of learned dynamics, predictive accuracy, contact understanding, or generalization.*

---

## 1. Environment & GPU Measurements

| Metric | Value |
| --- | --- |
| Python | `3.12.10` (isolated `.venv-torch`; existing `.venv` untouched) |
| PyTorch / Vision / Audio | `2.7.0+cu128` / `0.22.0+cu128` / `2.7.0+cu128` |
| Scientific / Crypto deps | `numpy==1.26.4`, `scipy==1.14.1`, `h5py==3.12.1`, `pytest==8.3.3`, `cryptography==51.0.1` |
| GPU | `NVIDIA GeForce RTX 5070 Laptop GPU` (`compute_capability: 12.0`, driver `621.47`) |
| HCTT Peak VRAM Allocated | **`154.358 MiB`** |
| HCTT Peak VRAM Reserved | **`160.0 MiB`** |

---

## 2. Actual Issues Found & Fixed During Live Execution

1. `torch.cuda.reset_peak_memory_stats(device)` raised `RuntimeError: Invalid device argument` before the CUDA caching allocator was initialized in PyTorch `2.7.0+cu128`. Fixed by adding `torch.empty(1, device=device)` warm-up before resetting peak stats.
2. Importing `Research-002/src/world_model_vnext/__init__.py` required `cryptography` (imported by `security_attestation.py`). Installed `cryptography==51.0.1` inside `.venv-torch`.

---

## 3. Executed Test Results (`.venv-torch`)

| Command | Result | Exit Code |
| --- | --- | ---: |
| `python -m probe1_world_model.hctt_cuda_qualification` | `CUDA_RUNTIME_READY` / `HCTT_FORWARD_BACKWARD_READY` / `CHECKPOINT_ROUNDTRIP_READY` | `0` |
| `pytest Research-003/tests/test_phase18b_hctt_cuda_runtime.py -v` | **`2 passed, 1 skipped in 18.73s`** *(skip: CPU-only `torch_missing` check)* | `0` |

*Temporary checkpoint directory `tmp_ckpt/` removed after verification. Governance untouched: `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.*
