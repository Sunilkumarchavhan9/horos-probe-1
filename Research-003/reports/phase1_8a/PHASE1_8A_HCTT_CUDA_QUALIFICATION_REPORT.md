# HOROS PROBE-1 — Phase 1.8A HCTT-256 CUDA Runtime Qualification Report

## Explicit Verdicts

| Gate | Verdict | Evidence |
| --- | --- | --- |
| **Manifest Integrity** | **`MANIFEST_INTEGRITY_READY`** | Independent canonical SHA-256 recomputation implemented and tested (`6 passed` covering valid, modified episode ID, modified seed, modified scenario config, bad embedded hash, bad configured hash). |
| **CUDA Runtime** | **`PYTORCH_RUNTIME_BLOCKED`** | Isolated `.venv-torch` does not exist yet; package installation was **not** executed without explicit approval. |
| **HCTT Forward/Backward** | **`PYTORCH_RUNTIME_BLOCKED`** | Test honestly skipped (`torch` absent in offline CPU `.venv`). |
| **Checkpoint Round-Trip** | **`PYTORCH_RUNTIME_BLOCKED`** | Test honestly skipped (`torch` absent in offline CPU `.venv`). |

---

## 1. Repository & Governance State

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Branch:** `research/probe1-p18a-hctt-cuda-qualification` (from `ea1e24f18109c16252585cef8cc01ace7c35f1fc`)
- **Hardware (probed in Phase 1.7):** `NVIDIA GeForce RTX 5070 Laptop GPU` (`driver_version: 621.47`, `8,151 MiB` VRAM, Windows 11 Home, Python `3.12.10`)
- **Authorization Locks:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` (`auth_locks.ok = true`, untouched)

---

## 2. Independent Manifest SHA-256 Fix (`training_preflight.py`)

Added `verify_pilot_plan_manifest_sha256(manifest_path, expected_configured_sha256)`:
- Strips `plan_sha256`, serializes identically to `pilot_collector.py` (`json.dumps(payload, indent=2, sort_keys=True)`), recomputes SHA-256, and verifies against **both** the embedded `plan_sha256` and configured `pilot_plan_manifest_sha256`.
- Live verification output:
  - `recomputed_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`
  - `embedded_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`
  - `configured_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`

---

## 3. Actual Executed Test Results

| Command | Result | Exit Code |
| --- | --- | ---: |
| `pytest Research-003/tests/test_phase18a_hctt_cuda.py -v` | **`6 passed, 1 skipped in 0.83s`** | `0` |
| `python -m probe1_world_model.training_preflight` | `config_valid: true`, `manifest_integrity.ok: true`, `status: "RUNTIME_BLOCKED"` | `0` |
| `pytest Research-003/tests` | **`387 passed, 16 skipped in 34.77s`** | `0` |

---

## 4. Exact Reproduction Commands to Unblock CUDA Qualification (Owner-Approved)

```powershell
py -3.12 -m venv .venv-torch
.\.venv-torch\Scripts\Activate.ps1
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

*Phase 1.8A verifies software/manifest infrastructure only. No training, Modal jobs, live Isaac Sim, or cloud GPUs were executed.*
