# HOROS PROBE-1 — Phase 0.4.9 R580 Driver Installation Technical Audit

**Date:** 2026-12-16  
**Scope:** Independent verification of Option A (Ubuntu 22.04 APT) and Option B (NVIDIA `.run` installer) on AWS `g6e.2xlarge` (L40S, Ada Lovelace)

---

## 1. Option A — Ubuntu 22.04 APT (`nvidia-driver-580-server-open`)

- **Package & Version Availability:** Ubuntu 22.04 (`jammy-updates` / `jammy-security`, `restricted` + `multiverse`) provides `nvidia-graphics-drivers-580-server` (`nvidia-driver-580-server-open`, `nvidia-driver-580-server`, `nvidia-dkms-580-server-open`, `nvidia-utils-580-server`, e.g., `580.178.04` / `580.95.05`, satisfying `580.65.06 <= driver < 581.0.0`).
- **L40S Compatibility:** L40S (Ada Lovelace, PCI `10de:26b9`) is fully supported by both `nvidia-driver-580-server-open` (NVIDIA's recommended OpenRM stack for Ada/Hopper data-center GPUs and matching AWS DLAMI's OpenRM architecture) and `nvidia-driver-580-server`.
- **Defect in Prior Purge Pattern:** `sudo apt-get purge -y "^nvidia-.*" "^libnvidia-.*"` is **too broad** on AWS DLAMI because it also removes `nvidia-container-toolkit`, `nvidia-container-toolkit-base`, `libnvidia-container1`, `libnvidia-container-tools`, and `nvidia-fabricmanager`/CUDA packages.
- **Corrected Narrow Purge:**
  ```bash
  sudo apt-get purge -y \
    "nvidia-driver-*" "nvidia-dkms-*" "nvidia-kernel-common-*" "nvidia-kernel-source-*" \
    "nvidia-utils-*" "libnvidia-gl-*" "libnvidia-compute-*" "libnvidia-decode-*" \
    "libnvidia-encode-*" "libnvidia-cfg1-*" "xserver-xorg-video-nvidia-*"
  ```
- **Container Toolkit & Docker/containerd Persistence:** Reinstall/verify `nvidia-container-toolkit` and run `sudo nvidia-ctk runtime configure --runtime=docker --set-as-default`. Placing `/var/lib/docker` (`data-root` in `/etc/docker/daemon.json`) and `/var/lib/containerd` (symlink to `/opt/dlami/nvme/containerd`) on `/opt/dlami/nvme` **survives `sudo reboot`** (only instance *stop/start* clears instance-store NVMe, not in-OS reboot).

---

## 2. Option B — Official NVIDIA `.run` Archive (`580.65.06`)

- **URL & Availability:** `https://us.download.nvidia.com/XFree86/Linux-x86_64/580.65.06/NVIDIA-Linux-x86_64-580.65.06.run` is available from NVIDIA's official Unix Driver Archive.
- **Risks & Requirements:**
  1. **MUST NOT run on top of a partially purged or broken APT NVIDIA install** (finish `sudo dpkg --configure -a` and purge all APT `nvidia-driver-*` / `nvidia-dkms-*` / `nvidia-kernel-*` packages first).
  2. **Open vs. Proprietary Kernel Module:** On AWS `g6e.2xlarge` (L40S), pass `-m=kernel-open` (alongside `--silent --dkms --no-questions`) to match the OpenRM environment, plus `build-essential libglvnd-dev pkg-config linux-headers-$(uname -r)`.
  3. **Secure Boot Risk:** If UEFI Secure Boot is enabled (`mokutil --sb-state`), unsigned DKMS modules from `.run` will fail to load after reboot without MOK enrollment. Prefer Option A (signed Ubuntu kernel/DKMS packages) and check `mokutil --sb-state` before ever attempting Option B.

---

## 3. Reboot, Recovery & Viability Verdict

- **Brev AWS `SRP` Lifecycle:** `g6e.2xlarge` (`SRP`: Stoppable, **Rebootable**, Flex Ports) supports `sudo reboot` and SSH reconnection; `/opt/dlami/nvme` persists across warm OS reboots.
- **Viability Verdict:** **Option A (narrow APT purge + `nvidia-driver-580-server-open` + `apt-mark hold` + `nvidia-container-toolkit` + `sudo reboot`) is genuinely viable.** Option B is a secondary fallback only if APT lacks an R580 candidate and Secure Boot is disabled; if a reboot fails to restore `nvidia-smi`, terminate immediately (`brev delete`) rather than debugging a broken kernel module on metered GPU time.
