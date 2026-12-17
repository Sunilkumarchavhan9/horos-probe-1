# HOROS — Modal vs. NVIDIA Brev Read-Only Capability Audit

**Date:** 2026-12-17  
**Cloud Spend During Audit:** `$0.00` (`ZERO` apps launched, `ZERO` instances created)  
**Evidence Labels Used Throughout:**
1. **Documented support** — verified in official Modal or NVIDIA Brev documentation
2. **Account-level availability** — verified via read-only CLI (`modal` / `brev`) on active HOROS accounts
3. **Configuration evidence** — verified in `Research-003/` configs, Dockerfiles, or scripts
4. **Previously tested** — empirically observed in prior HOROS execution logs/reports
5. **Unverified** — not yet proven live in our environment

---

## 1. Modal Capability Matrix (`modal client version: 1.7.0`, profile `sunilkumarchavhan9`)

| Capability | Status & Evidence Label | Details |
|---|---|---|
| **GPU Models & VRAM** | **Documented support** + **Previously tested** (`L40S`) | `T4` (16 GB), `L4` (24 GB), `A10` (24 GB), `L40S` (48 GB), `A100-40GB`, `A100-80GB`, `H100` (80 GB), `H200` (141 GB), `B200`/`B300`, `RTX-PRO-6000`. Prior runs provisioned `L40S` (`46068 MiB` Vulkan / `45508 MiB` CUDA). |
| **CUDA & PyTorch** | **Documented support** + **Previously tested** | Pre-configured NVIDIA CUDA Driver API; `torch==2.7.0+cu128` `torch.cuda.is_available() == True` verified on Modal `L40S` (`phase03g-qual-01`–`03`). |
| **Custom Docker Images** | **Documented support** + **Configuration evidence** + **Previously tested** | `modal.Image.from_dockerfile("Research-003/docker/Dockerfile.isaaclab23")` built Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0`, Isaac Lab `v2.3.2`. |
| **NVIDIA Driver & Kernel Control** | **Documented support** (Host-controlled) + **Previously tested** | Runs inside **`4.19.0-gvisor`** (`nvproxy`); host driver is **`620.70.10`** and **cannot be pinned to R580 (`580.65.06`–`580.x`)** by the user. `rtx.neuraylib.plugin` logged `"nvidia" kernel module is not loaded`. |
| **Persistent Volumes** | **Account-level availability** + **Previously tested** | `modal volume list` confirms `horos-probe1-kit-cache` and `horos-probe1-sim-outputs` exist; persisted JSON reports & SHA-256 manifests. Ephemeral container Breakpad `.dmp` files are lost on native crash unless written to a Volume. |
| **Multi-GPU & Networking** | **Documented support** | Multi-GPU (`gpu="H100:8"`, etc.) and outbound network access supported; **Unverified** in HOROS runs. |
| **Runtime & Timeouts** | **Documented support** + **Configuration evidence** | Default `300s`, configurable up to **24 hours (`86400s`)** per function (`MODAL_TIMEOUT_SECONDS = 3600` in `modal_sim_infra.py`). |
| **Isaac Sim 5.1.0 / Lab 2.3.2 & RTX** | **Previously tested (FAILED RTX)** / **Unverified (Physics-only)** | `cuda` and `gpu.foundation.plugin` Vulkan initialized on `L40S`, but `omni::usd::UsdManager::createHydraEngine` crashed with native `SIGSEGV` in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` (`phase03g-qual-03`, `21s`). `--physics-only` is **Unverified** on Modal. |

---

## 2. NVIDIA Brev Capability Matrix (`brev v0.6.337`, org `sunil-b8ac62-90ry`)

| Capability | Status & Evidence Label | Details |
|---|---|---|
| **Cloud Providers & GPU Types** | **Account-level availability** | Read-only `brev search gpu --wide` lists `aws`, `gcp`, `crusoe`, `nebius`, `lambda-labs`, `launchpad`, and Shadeform (`massedcompute`, `verda`, `hyperstack`, `excesssupply`, `paperspace`, `denvr`, `vultr`): `L4` (24 GB), `RTX 4090` (24 GB), `L40`/`L40S` (48 GB), `A100` (40/80 GB), `H100` (80/96 GB), `GH200` (96 GB), `H200` (141 GB). |
| **Target `aws` `g6e.2xlarge`** | **Account-level availability** + **Previously tested** | `1x NVIDIA L40S` (48 GB VRAM), `64 GB` RAM, `8` vCPUs, `10GB–16TB` disk + `391 GB` NVMe (`/opt/dlami/nvme`), `SRP` (Stoppable, **Rebootable**, Flex Ports), `BOOT: 7m`. |
| **Driver Installation & Control** | **Previously tested** (root `sudo`) + **Documented support** | Native AWS Linux kernel (`6.8.0-1073-aws`, `nvidia` kernel module loaded). Default DLAMI boots `595.112.13`; `sudo` + `SRP` allows narrow APT R580 (`nvidia-driver-580-server-open`) install + `sudo reboot`. Live R580 binding on DLAMI remains **Unverified** until executed. |
| **CUDA, PyTorch & Docker** | **Previously tested** | `Docker 29.10.2` + `nvidia-container-runtime` (`--gpus all`) and `horos-probe1-isaaclab23:brev` (`Python 3.11.11`, `torch 2.7.0+cu128`, `isaacsim 5.1.0.0`, `isaaclab 0.54.2`) built and ran on `g6e.2xlarge`. |
| **SSH, Disks & Lifecycle** | **Account-level availability** + **Previously tested** | `brev exec` / `brev shell` / `brev copy` verified; `brev create` supports `--mode vm|container`, `--rebootable`, `--stoppable`, `--startup-script`. Snapshots are **Unverified** in Brev CLI (`v0.6.337`). |
| **Isaac Sim 5.1.0 / Vulkan / RTX** | **Previously tested (FAILED on 595.112.13)** / **Unverified on R580** | `vulkaninfo --summary` enumerated `Vulkan 1.3.204` (`NVIDIA L40S`), but driver `595.112.13` crashed in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`. R580 (`580.65.06 <= version < 581.0.0`) physics-only and RTX rendering remain **Unverified** live. |

---

## 3. HOROS Workload Compatibility Comparison

| Workload | Modal Fit | Brev (`aws` `SRP` VM) Fit | Evidence Summary |
|---|---|---|---|
| **PyTorch model training** | **Best (Scale/Burst)** | **Strong** | Modal offers per-second billing, `L40S`/`A100`/`H100`/`H200`, `24h` timeout, and `horos-probe1-sim-outputs` Volumes (**Documented support** + **Previously tested** CUDA). |
| **World-model training** | **Best** | **Strong** | Multi-GPU `A100`/`H100`/`H200` + per-second billing on Modal avoids idle VM charges between runs (**Documented support**). |
| **Isaac Sim physics** | **Uncertain (`620.70.10` / gVisor)** | **Best (with R580 pin)** | Native Linux kernel + `nvidia` kmod + `SRP` reboot enables R580 (`580.65.06+`), though live R580 physics-only is **Unverified** on both. |
| **Isaac Lab (`v2.3.2`)** | **Blocked on RTX** (`--physics-only` **Unverified**) | **Best (with R580 pin)** | Same `librtx.scenedb.plugin.so` crash occurred on both `620.70.10` (Modal) and `595.112.13` (Brev); only Brev `aws` (`SRP`) allows pinning R580. |
| **Franka Panda / Dexterous / Humanoid sim** | **Blocked for RTX/RGB-D** | **Best** | Contact-rich PhysX + dual RGB-D (`320x180`) requires RT-capable GPU (`L40S`/`L4`) + R580 driver + native kernel (`>= 32–64 GB` RAM). |
| **RTX rendering (Vulkan/Hydra)** | **Failed (`SIGSEGV`)** | **Unverified on R580** (Failed on `595.112.13`) | Both platforms crashed in `createHydraEngine`; Brev is the only one where R580 can be tested. |
| **Dataset generation (60+ configs)** | **Blocked until RTX/physics verified** | **Best** | `g6e.2xlarge` has `391 GB` NVMe + `64 GB` RAM + `brev copy` + no gVisor syscall overhead. |
| **Evaluation & benchmarking** | **Best (CPU/GPU PyTorch)** | **Strong** | Modal serverless containers + Volumes give fast, zero-idle-cost reproducible evals (**Documented support** + **Previously tested**). |

---

## 4. Current Credits & Pricing (Read-Only Verified `2026-12-17`)

- **Modal (`modal billing summary` / `modal billing report --for today`):**
  - Metered cost: `$0.17` (`Ephemeral Apps: $0.17`, covered by `Credits: -$0.17`, **`Billed Cost: $0.00`**; today's report: `$0.00`).
  - Published rates (`modal.com/pricing`): `L4` `$0.000206/s` (~`$0.74/hr`), `L40S` `$0.000553/s` (~`$1.99/hr`), `A100-40GB` `$0.000608/s` (~`$2.19/hr`), `A100-80GB` `$0.000747/s` (~`$2.69/hr`), `H100` `$0.001192/s` (~`$4.29/hr`), `H200` `$0.001386/s` (~`$4.99/hr`), plus CPU `$0.0000131/core/s` and RAM `$0.00000222/GiB/s`.
- **NVIDIA Brev (`brev search gpu --wide`, `2026-12-17`):**
  - Credits: **`$988.61 USD`** (founder-confirmed; CLI cannot query billing).
  - Quoted rates: `aws` `g6e.2xlarge` (`L40S` 48 GB, `SRP`) **`$2.69/hr`** + `$0.12/GB/mo` disk; `aws` `g6.2xlarge` (`L4` 24 GB, `SRP`) `$1.17/hr`; `crusoe` `l40s-48gb.1x` (`SP`) `$1.74/hr`; `massedcompute_A100_sxm4_80G` `$1.72/hr`; `hyperstack_H100` `$3.24/hr`; `gpu-h200-sxm.1gpu-16vcpu-200gb` `$6.48/hr`.

---

## 5. Unsupported or Uncertain Capabilities
1. **Modal:** User-pinned R580 driver (`580.65.06+`), native `nvidia` kernel module (masked by `4.19.0-gvisor` `nvproxy`), and `cudaMallocManaged` under gVisor.
2. **Brev:** Pre-boot driver guarantee (`brev search gpu` omits driver version), non-`aws` `R` rebootable flag (`crusoe`/`nebius`/`shadeform` lack `R`), and CLI-based billing/snapshot queries.
3. **Both Platforms (Unverified):** Live R580 (`580.65.06 <= driver < 581.0.0`) Isaac Sim `5.1.0` `--physics-only` and full 11-point RGB-D execution.

---

## 6. Recommended Compute Allocation Strategy

| Workload Category | Recommended Provider | Rationale |
|---|---|---|
| **Isaac Sim 5.1.0 Physics & Isaac Lab v2.3.2** | **NVIDIA Brev (`aws` `g6e.2xlarge`, `SRP`)** | Only option with native Linux kernel, `sudo` + `R` rebootable lifecycle to pin **R580 (`580.65.06+`)**, and `391 GB` NVMe for Docker/containerd. |
| **Robotics Simulation (Franka, Dexterous, Humanoid) & Dataset Generation** | **NVIDIA Brev (`aws` `g6e.2xlarge` / `g6.2xlarge`)** | Native PhysX + Vulkan + persistent NVMe/EBS diagnostics without gVisor `nvproxy` restrictions. |
| **PyTorch World-Model Training & Evaluation / Benchmarking** | **Modal (`A100-80GB` / `H100` / `L40S`)** | Per-second billing, zero idle VM cost, built-in `modal.Volume` checkpoints (`horos-probe1-sim-outputs`), and up to `24h` function runs. |
