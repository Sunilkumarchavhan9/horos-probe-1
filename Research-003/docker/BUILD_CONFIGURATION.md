# HOROS PROBE-1 — Reproducible Runtime Build Configuration

**Dockerfile:** `Research-003/docker/Dockerfile.isaaclab23`

## 1. Pinned Software & Asset Stack

| Component | Exact Version / Commit | Verification Source |
|---|---|---|
| Base OS | `ubuntu:22.04` | Official Docker Hub Ubuntu 22.04 |
| Python | `3.11.11` | `https://www.python.org/ftp/python/3.11.11/Python-3.11.11.tar.xz` |
| Python Source SHA-256 | `2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3` | Verified via `sha256sum -c -` during build |
| `pip` / `setuptools` / `wheel` | `24.3.1` / `75.6.0` / `0.45.1` | Exact PyPI pins |
| PyTorch / TorchVision | `2.7.0` / `0.22.0` (`cu128`) | `https://download.pytorch.org/whl/cu128` |
| Isaac Sim | `5.1.0` (`isaacsim[all,extscache]==5.1.0`) | `https://pypi.nvidia.com` |
| Isaac Lab | `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`) | `https://github.com/isaac-sim/IsaacLab.git` |
| Franka Asset | `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`) | `https://github.com/frankaemika/franka_ros.git` |
| NumPy / h5py / pytest | `1.26.4` / `3.12.1` / `8.3.4` | Exact PyPI pins |

## 2. Governance & Limitations

- NVIDIA EULA variables (`ACCEPT_EULA`, `OMNI_KIT_ACCEPT_EULA`) are **not** baked into the image. Explicit human approval is required at execution time.
- A successful Docker or Modal image build **does not** prove that Isaac Sim 5.1.0, Vulkan/RTX rendering, or Modal L40S headless RGB-D capture works. Live GPU qualification on a qualified host or approved Modal L40S worker is still required.
