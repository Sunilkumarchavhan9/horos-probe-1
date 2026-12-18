# HOROS PROBE-1 — Final Compute Infrastructure Decisions & Modal vs. Brev Capability Audit

**Date:** 2026-12-17  
**Branch:** `research/probe1-modal-vs-brev-capability-audit` (PR #160)  
**Cloud Spend During Audit:** `$0.00` (`ZERO` Modal functions launched, `ZERO` Brev instances provisioned)

**Evidence Classification Legend (Used Throughout):**
`DOCUMENTED SUPPORT` | `ACCOUNT-LEVEL AVAILABILITY` | `CONFIGURATION EVIDENCE` | `PREVIOUSLY TESTED` | `RECOMMENDED PROVIDER` | `UNVERIFIED` | `FAILED`

---

## 1. Executive Summary

HOROS PROBE-1 adopts a complementary two-provider compute architecture:
- **MODAL = AI MODEL COMPUTE** (PyTorch training, world-model training, Transformers, fine-tuning, CUDA experiments, inference, offline model evaluation, and GPU-accelerated dataset preprocessing).
- **NVIDIA BREV = ROBOTICS SIMULATION COMPUTE** (Isaac Sim 5.1.0, Isaac Lab 2.3.2, PhysX, Franka Panda, dexterous manipulation, humanoid simulation, contact dynamics, simulator-generated datasets, simulator-in-the-loop evaluation, and Vulkan/RTX qualification).

Successful CUDA execution on Modal (`torch.cuda.is_available() == True`) is **not** Isaac Sim compatibility, and a built Docker image (`horos-probe1-isaaclab23`) or listed GPU is **not** proof of validated simulation. Both Modal (`620.70.10` / gVisor) and Brev AWS DLAMI (`595.112.13`) previously failed RTX/Hydra initialization in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`. Brev is selected as the robotics simulation platform because its native Linux VM (`SRP` rebootable lifecycle + `sudo`) allows pinning **R580 (`580.65.06 <= version < 581.0.0`)**—which remains **`UNVERIFIED`** until the separately authorized `$5.00` / `75-minute` R580 `--physics-only` run completes.

---

## 2. Final Modal vs. Brev Provider Decision

- **Modal (`AI MODEL COMPUTE` — `RECOMMENDED PROVIDER` for ML/AI):** Selected for repeatable PyTorch/Transformer/world-model training, fine-tuning, CUDA experiments, inference, offline evaluation/benchmarking, checkpoint management, and parallel dataset preprocessing. Do **not** use Modal as the primary Isaac Sim environment while gVisor (`4.19.0-gvisor`) and host-locked `620.70.10` driver limitations remain unresolved.
- **NVIDIA Brev (`ROBOTICS SIMULATION COMPUTE` — `RECOMMENDED PROVIDER` for Sim):** Selected for Isaac Sim 5.1.0, Isaac Lab 2.3.2, PhysX, Franka Panda, dexterous/multi-finger manipulation, humanoid simulation, contact dynamics, simulator-generated rollouts, simulator-in-the-loop evaluation, and Vulkan/RTX qualification due to native Linux kernel access, `nvidia` kernel module control, `sudo` + `SRP` rebootable lifecycle, and `391 GB` NVMe (`/opt/dlami/nvme`).

---

## 3. Modal Capability Matrix (`modal client version: 1.7.0`, profile `sunilkumarchavhan9`)

| Capability | Classification | Evidence Details |
|---|---|---|
| **GPU Models & VRAM** | `DOCUMENTED SUPPORT` / `PREVIOUSLY TESTED` (`L40S`) | `T4` (16 GB), `L4` (24 GB), `A10` (24 GB), `L40S` (48 GB), `A100-40GB`, `A100-80GB`, `H100` (80 GB), `H200` (141 GB), `B200`/`B300`, `RTX-PRO-6000`. Prior runs provisioned `L40S` (`46068 MiB` Vulkan / `45508 MiB` CUDA). |
| **CUDA & PyTorch 2.7.0+cu128** | `DOCUMENTED SUPPORT` / `PREVIOUSLY TESTED` | `torch.cuda.is_available() == True` verified on Modal `L40S` (`phase03g-qual-01`–`03`). |
| **Custom Docker Images** | `CONFIGURATION EVIDENCE` / `PREVIOUSLY TESTED` | `Dockerfile.isaaclab23` built Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0`, Isaac Lab `2.3.2`. *(Built image != validated workload.)* |
| **Persistent Volumes** | `ACCOUNT-LEVEL AVAILABILITY` / `PREVIOUSLY TESTED` | `horos-probe1-kit-cache` and `horos-probe1-sim-outputs` verified; persisted JSON reports & SHA-256 manifests. Ephemeral `.dmp` files are lost on native crash. |
| **Runtime, Timeouts & Multi-GPU** | `DOCUMENTED SUPPORT` / `CONFIGURATION EVIDENCE` | Up to `24h` (`86400s`) per function (`MODAL_TIMEOUT_SECONDS = 3600`); multi-GPU supported (`UNVERIFIED` in HOROS). |
| **Host Driver & Kernel (`4.19.0-gvisor`)** | `PREVIOUSLY TESTED` / `FAILED` (for Isaac Sim RTX) | Host-controlled driver **`620.70.10`** (`nvproxy`); user cannot pin R580. `rtx.neuraylib.plugin` logged `"nvidia" kernel module is not loaded`. |
| **Isaac Sim 5.1.0 RTX / Hydra** | `FAILED` | Crashed at `21s` inside `omni::usd::UsdManager::createHydraEngine` -> `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` (`phase03g-qual-03`). |
| **Isaac Sim `--physics-only` on Modal** | `UNVERIFIED` | Not tested live on Modal. |

---

## 4. Brev Capability Matrix (`brev v0.6.337`, org `sunil-b8ac62-90ry`)

| Capability | Classification | Evidence Details |
|---|---|---|
| **Cloud Providers & GPU Catalog** | `ACCOUNT-LEVEL AVAILABILITY` | `aws`, `gcp`, `crusoe`, `nebius`, `lambda-labs`, `launchpad`, Shadeform (`L4`, `RTX 4090`, `L40`/`L40S`, `A100`, `H100`, `GH200`, `H200`). |
| **Target `aws` `g6e.2xlarge`** | `ACCOUNT-LEVEL AVAILABILITY` / `PREVIOUSLY TESTED` | `1x NVIDIA L40S` (48 GB), `64 GB` RAM, `8` vCPUs, `150+ GB` disk + `391 GB` NVMe (`/opt/dlami/nvme`), `SRP` (Stoppable, **Rebootable**, Flex Ports). |
| **Native Linux Kernel & Docker** | `PREVIOUSLY TESTED` | Kernel `6.8.0-1073-aws`, `nvidia` kmod loaded, `Docker 29.10.2`, `nvidia-container-runtime`, `horos-probe1-isaaclab23:brev` built and ran. |
| **SSH, File Transfer & Lifecycle** | `ACCOUNT-LEVEL AVAILABILITY` / `PREVIOUSLY TESTED` | `brev exec`, `brev copy`, `brev ls`, `brev delete`, and `SRP` reboot verified. Snapshots are `UNVERIFIED` in CLI. |
| **Vulkan (`1.3.204`)** | `PREVIOUSLY TESTED` (Device enum) | `vulkaninfo --summary` enumerated `NVIDIA L40S` (`595.112.13`). |
| **Isaac Sim 5.1.0 RTX on Driver `595.112.13`** | `FAILED` | Crashed at `11s` in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` (`phase03g-brev-qual-01`). |
| **R580 (`580.65.06+`) Physics-Only & RTX** | `CONFIGURATION EVIDENCE` / `UNVERIFIED` | Narrow APT install + R580 gate (`runtime_preflight.py`) + `$5 / 75-min` guard (`phase0410_budget_guard.py`) implemented; live execution remains `UNVERIFIED`. |

---

## 5. Definitive HOROS Workload Allocation

| HOROS workload | Final provider decision | Reason |
|---|---|---|
| PyTorch training | **MODAL** | Previously tested CUDA/PyTorch execution, GPU scaling and per-second billing. |
| World-model training | **MODAL** | Primary ML training environment with GPU scaling and checkpoint storage. |
| Transformer training | **MODAL** | CUDA-based model training without maintaining idle VM instances. |
| CUDA experiments | **MODAL** | Existing successful CUDA initialization and PyTorch execution. |
| Isaac Sim physics-only | **BREV** | Native Linux VM, kernel access and greater NVIDIA driver control. |
| Isaac Lab 2.3.2 | **BREV** | Native Linux and Docker environment are better suited to simulator dependencies. |
| Franka Panda simulation | **BREV** | Simulator-coupled PhysX and robotics environment execution. |
| Dexterous manipulation | **BREV** | Contact-rich manipulation and multi-finger physics simulation. |
| Humanoid simulation | **BREV** | Native robotics simulation with control over system resources and drivers. |
| Contact dynamics | **BREV** | Physics engine and simulator execution. |
| RTX rendering | **BREV** | Preferred qualification target because of native Linux and driver control. |
| Vulkan execution | **BREV** | Preferred native GPU runtime environment. |
| Simulator-generated dataset generation | **BREV** | Generate physics-based robot interaction data within Isaac Sim. |
| Offline dataset preprocessing | **MODAL** | GPU-accelerated data transformation and parallel processing. |
| Model inference | **MODAL** | Scalable CUDA inference workloads. |
| Model evaluation | **MODAL** | Repeatable model-only evaluation and benchmarking. |
| Simulator-in-the-loop evaluation | **BREV** | Requires interaction with the actual physics simulator. |
| Cross-embodiment model training | **MODAL** | ML training and world-model optimization. |
| Robotics environment validation | **BREV** | Native simulator execution and physical interaction tests. |

---

## 6. Evidence & Validation Status Summary
- **Previously Tested Successfully:** Modal CUDA + `torch==2.7.0+cu128`, Modal Volumes (`horos-probe1-kit-cache`, `horos-probe1-sim-outputs`), `Dockerfile.isaaclab23` image builds on Modal and Brev, Brev native kernel (`6.8.0-1073-aws`) + `Docker 29.10.2` + `vulkaninfo` (`1.3.204`), and crash-safe `--supervised` SHA-256 reporting.
- **Previously Tested Unsuccessfully (`FAILED`):** Isaac Sim `5.1.0` headless RTX initialization on Modal (`620.70.10`, gVisor) and Brev (`595.112.13`, native AWS) — both crashed in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.
- **Documented / Configured Only (`CONFIGURATION EVIDENCE` / `DOCUMENTED SUPPORT`):** R580 driver gate (`580.65.06 <= version < 581.0.0`), `$5.00 / 75-min` `StageACBudgetAndDeadlineGuard`, Modal multi-GPU training, and Modal `24h` timeouts.
- **Still Unverified (`UNVERIFIED`):** Live R580 physics-only simulation on Brev, live R580 RTX/RGB-D rendering, and Brev CLI billing queries.

---

## 7. Credits & Pricing Comparison (Verified `2026-12-17`)

- **Modal:**
  - Account billing (`modal billing summary` / `modal billing report --for today`): `$0.17` metered cost covered by `-$0.17` credits (**`$0.00` billed**; today `$0.00`). Remaining workspace credit balance is not exposed by CLI.
  - Quoted per-second rates (`modal.com/pricing`): `L40S` ~`$1.99/hr`, `A100 40GB` ~`$2.19/hr`, `A100 80GB` ~`$2.69/hr`, `H100` ~`$4.29/hr`, `H200` ~`$4.99/hr` (+ CPU/RAM per-second).
- **NVIDIA Brev:**
  - Founder-confirmed credits: **`$988.61 USD`** (not queryable via `brev` CLI).
  - Quoted rates (`brev search gpu --wide`): AWS `g6e.2xlarge` (`L40S` 48 GB, `SRP`) **`$2.69/hr`** + disk **`~$0.12/GB/month`** (`150 GB` ≈ `$0.025/hr`).
  - *Note:* Separate first R580 physics-only experiment has a proposed `$5.00` / `75-min` ceiling (`PENDING_FOUNDER_AUTHORIZATION`); prices/balances are not guaranteed indefinitely.

---

## 8. Logical Compute Architecture

```text
                  HOROS PROBE-1
                        |
             Research Orchestration
                        |
             +----------+----------+
             |                     |
          MODAL                  BREV
       AI MODEL COMPUTE     ROBOTICS SIMULATION
             |                     |
       PyTorch Training       Isaac Sim 5.1.0
       World Models           Isaac Lab 2.3.2
       Transformers           PhysX
       Model Inference        Franka Panda
       Model Evaluation       Dexterous Hands
       Dataset Processing     Humanoid Simulation
             |                     |
             +----------+----------+
                        |
                 Artifact Storage
                        |
             Research Results / Benchmarks
                        |
               HOROS Evaluation Layer
```

*(Logical architecture only: `run_brev_r580_physics_only.py` and `modal_sim_app.py` / `modal_sim_infra.py` exist independently with detached SHA-256 manifests; automated cross-provider dataset/checkpoint sync between Brev and Modal Volumes remains to be implemented when Stage C passes.)*

---

## 9. Artifact-Transfer & Reproducibility Strategy
- **Pipeline:** (1) Generate physical interaction rollouts in Brev -> (2) Store HDF5 datasets + SHA-256 manifests -> (3) Transfer validated datasets (`brev copy` -> `modal volume put` / persistent research storage) -> (4) Train & evaluate world models on Modal -> (5) Run simulator-in-the-loop evaluation on Brev -> (6) Compare predictions against actual simulator outcomes. Do **not** treat synthetic model-generated rollouts as ground-truth simulator data.
- **Mandatory Experiment Manifest Fields:** Record provider, cloud/region (if available), GPU model & VRAM, CPU & RAM, NVIDIA driver, CUDA, PyTorch, Isaac Sim/Lab versions, Docker image digest, Git commit SHA, dataset version, experiment ID, start/end UTC timestamps, actual compute cost, generated artifacts, validation outcome, and failure details with checksums.

---

## 10. Unverified Capabilities, Known Failures & Operational Rules
- **Known Failures:** `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` `SIGSEGV` on Modal (`620.70.10`) and Brev (`595.112.13`).
- **Unverified:** R580 (`580.65.06+`) live `--physics-only` and RTX rendering on Brev; Modal `--physics-only`.
- **Operational Rules:** Keep physics-only qualification separate from RTX qualification; never declare RTX validated until live checks pass; never duplicate expensive simulation work across Modal and Brev.

---

## 11. Final Execution Recommendation
Use **Modal** exclusively for AI model training, inference, preprocessing, and offline evaluation, and use **NVIDIA Brev (`aws` `g6e.2xlarge`, `SRP`)** exclusively for Isaac Sim 5.1.0 / Isaac Lab 2.3.2 physics, robotics simulation, and simulator dataset generation — proceeding next with the separately authorized `$5.00` / `75-minute` R580 `--physics-only` qualification on Brev.
