# HOROS PROBE-1 — Phase 0.4.8 Host Availability & R580 Driver Strategy Report

**Date:** 2026-12-16  
**Query Method:** Read-only `brev ls`, `brev search gpu --wide`, `brev create --help`, and official Ubuntu/NVIDIA/AWS documentation (`ZERO` instances provisioned, `$0.00` spent)

---

## 1. Current Active Instances
- `brev ls`: **`No instances in org sunil-b8ac62-90ry`** (confirmed 0 active GPUs).

---

## 2. Provider Comparison Matrix (Driver Risk, Features, Pricing, RAM, Storage)

| Instance Type | Provider | GPU / VRAM | Host RAM | Disk / NVMe | Brev Features | Rate | Preinstalled Driver & R580 Risk |
|---|---|---|---|---|---|---|---|
| **`g6e.2xlarge`** *(Recommended)* | `aws` | `1x L40S` (48 GB) | 64 GB | `10GB-16TB` + `391 GB` NVMe (`/opt/dlami/nvme`) | **`SRP`** (Stoppable, **Rebootable**, Flex Ports) | `$2.69/hr` | DLAMI boots **`595.112.13`** (observed); supports `sudo` purge + R580 install + `sudo reboot`; must reinstall `nvidia-container-toolkit` and put Docker/containerd on `/opt/dlami/nvme` |
| `g6e.xlarge` | `aws` | `1x L40S` (48 GB) | 32 GB | `10GB-16TB` | **`SRP`** | `$2.23/hr` | Same AWS DLAMI driver-swap path; tighter 32 GB RAM (right at minimum) |
| `g6.2xlarge` | `aws` | `1x L4` (24 GB) | 32 GB | `10GB-16TB` | **`SRP`** | `$1.17/hr` | Same AWS DLAMI driver-swap path; lower cost (`$1.17/hr`), 24 GB VRAM (meets 16 GB min / 24 GB target) |
| `l40s-48gb.1x` | `crusoe` | `1x L40S` (48 GB) | 147 GB | `128 GB` | **`SP`** (no `R` rebootable flag in Brev) | `$1.74/hr` | Pre-boot driver **`NOT_VERIFIED`**; lacks Brev `R` (rebootable) flag, making kernel-bound driver replacement higher-risk if `sudo reboot` is blocked |
| `g2-standard-8:nvidia-l4:1` | `gcp` | `1x L4` (24 GB) | 32 GB | `10GB-16TB` | **`SP`** (no `R` rebootable flag in Brev) | `$1.02/hr` | Pre-boot driver **`NOT_VERIFIED`**; lacks Brev `R` flag; GCP images may auto-upgrade via `google-install-gpus` unless held |
| `massedcompute_L40S` | `massedcompute:shadeform` | `1x L40S` (48 GB) | 72 GB | `625 GB` | **`-`** (not stoppable/rebootable) | `$1.18/hr` | Pre-boot driver **`NOT_VERIFIED`**; no `S`/`R`/`P` lifecycle controls |
| `excesssupply_RTX4090` | `excesssupply:shadeform` | `1x RTX 4090` (24 GB) | 70 GB | `850 GB` | **`-`** | `$0.72/hr` | Pre-boot driver **`NOT_VERIFIED`**; no `S`/`R`/`P` lifecycle controls |

**Key Brev CLI Finding (`brev create --help`):** Brev supports `--rebootable` ("Only use instances that can be rebooted"), `--mode vm|container`, and `--startup-script`, but does **not** expose a custom AMI/OS-image selector or pre-boot driver filter. Only `aws` (`SRP`) exposes the `R` (Rebootable) capability in `brev search gpu --wide`, which is critical for safely reloading kernel-bound NVIDIA drivers.

---

## 3. Reproducible R580 Driver Installation, Verification & Rollback Procedure

### Target Requirement
`580.65.06 <= driver < 581.0.0` on Ubuntu 22.04 x86_64 (`nvidia` kernel module loaded, Docker `nvidia` runtime active).

### Option A — Ubuntu 22.04 APT Server Package (Primary Recommended)
Ubuntu 22.04 (`restricted` + `multiverse`, `jammy-updates`/`jammy-security`) provides the `nvidia-graphics-drivers-580-server` family (`nvidia-driver-580-server-open` / `nvidia-driver-580-server`, recommended for L40S/L4 Ada Lovelace data-center GPUs):
```bash
# 1. Capture baseline & stop container services
nvidia-smi > /tmp/driver_baseline.txt 2>&1 || true
dpkg -l | grep -i nvidia > /tmp/dpkg_nvidia_baseline.txt || true
sudo systemctl stop docker.socket docker containerd

# 2. Purge pre-installed post-R580 driver packages (e.g. 595.x)
sudo apt-get purge -y "^nvidia-.*" "^libnvidia-.*"
sudo apt-get autoremove -y

# 3. Install R580 server-open driver + NVIDIA Container Toolkit and hold packages
sudo add-apt-repository -y restricted multiverse
sudo apt-get update
sudo apt-get install -y nvidia-driver-580-server-open nvidia-container-toolkit
sudo apt-mark hold nvidia-driver-580-server-open nvidia-dkms-580-server-open nvidia-utils-580-server

# 4. Reconfigure Docker runtime + reboot
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo reboot
```

### Option B — Official NVIDIA `.run` Archive (Exact `580.65.06` Fallback)
If `apt-cache policy nvidia-driver-580-server-open` does not resolve an `580.x` candidate in `[580.65.06, 581.0.0)`:
```bash
curl -fsSLO https://us.download.nvidia.com/XFree86/Linux-x86_64/580.65.06/NVIDIA-Linux-x86_64-580.65.06.run
chmod +x NVIDIA-Linux-x86_64-580.65.06.run
sudo apt-get install -y build-essential libglvnd-dev pkg-config linux-headers-$(uname -r)
sudo ./NVIDIA-Linux-x86_64-580.65.06.run --silent --dkms --no-questions
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo reboot
```

### Post-Reboot Verification (Fail-Closed Gate)
1. `nvidia-smi` confirms `Driver Version: 580.xx.xx` (`580.65.06 <= driver < 581.0.0`) and `NVIDIA L40S` / `L4`.
2. `lsmod | grep nvidia` confirms `nvidia`, `nvidia_uvm`, `nvidia_modeset` loaded.
3. `docker run --rm --gpus all ubuntu:22.04 nvidia-smi` succeeds.
4. `PYTHONPATH=Research-003/src python Research-003/scripts/brev_runtime_preflight.py --host-only --skip-vulkan` returns `READY_FOR_BREV_QUALIFICATION`.

### Rollback / Abort Procedure
- If APT `nvidia-driver-580-server-open` fails to install or `nvidia-smi` fails after reboot: fall back once to Option B (`580.65.06` `.run` with `--dkms`), or immediately run `brev delete <instance>` to cap wasted compute at `< $0.30` and switch to a clean Ubuntu 22.04 LTS EC2/Brev host.

---

## 4. Epistemic Summary
- **Verified Facts:** `brev ls` shows 0 active instances; `aws` `g6e.2xlarge` (`$2.69/hr`) and `g6.2xlarge` (`$1.17/hr`) are the only L40S/L4 options in Brev with `SRP` (including **Rebootable**); Ubuntu 22.04 APT (`nvidia-driver-580-server-open`) and NVIDIA `580.65.06` `.run` archive provide reproducible R580 installation paths.
- **Unverified / Missing Information:** Exact `apt-cache policy` output inside AWS DLAMI vs Crusoe/GCP images cannot be verified without booting an instance; live R580 Isaac Sim `5.1.0` execution remains `NOT_VERIFIED`.
