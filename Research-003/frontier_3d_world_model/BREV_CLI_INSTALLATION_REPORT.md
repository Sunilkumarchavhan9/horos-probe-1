# HOROS PROBE-1 — Brev CLI Installation Report

**Date:** 2026-12-16  
**Repository:** `Sunilkumarchavhan9/horos-probe-1` (`main` @ `9d98cf1f898f89c87f123992f8a507f0fc6b019d`)

---

## 1. Local Environment & WSL2 Inspection
- **Host OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, `64-bit`)
- **WSL2 Status:** Installed (Default Version: `2`, Default Distribution: `Ubuntu-22.04`)
- **Disk Space:**
  - WSL2 root (`/`): `1007G` total, `952G` available (`1%` used)
  - Windows `C:\` (`/mnt/c`): `448G` total, `224G` available (`51%` used)

## 2. Brev CLI Installation & Verification (Ubuntu-22.04 WSL2)
- **Installer:** Official Brev CLI install script (`https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh`)
- **Binary Path:** `/home/sunil_kumar/.local/bin/brev`
- **Installed Version:** **`v0.6.337`**
- **CLI Help Verified:** `brev help`, `brev create --help`, `brev search --help`, `brev login --help` (exit 0).

## 3. Authentication Status
- **Status:** **`PENDING_BROWSER_LOGIN`**
- `brev login` was initiated for `sunil@horoslab.org` and generated an NVIDIA NGC browser sign-in session, which timed out after 5 minutes waiting for browser completion (`timed out waiting for login`).
- **Action Required Before Provisioning:** Run `wsl -d Ubuntu-22.04 -- /home/sunil_kumar/.local/bin/brev login` and complete browser sign-in, then verify `brev list orgs` and `brev list`.
- *(Zero credentials, tokens, or SSH keys are stored in the repository or reports.)*
