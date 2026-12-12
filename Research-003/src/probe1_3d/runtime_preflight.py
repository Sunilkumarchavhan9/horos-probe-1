"""Fail-closed Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime compatibility preflight checker."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple


TARGET_OS = "Linux"
TARGET_DISTRO_ID = "ubuntu"
TARGET_DISTRO_VERSION = "22.04"
TARGET_ARCH = "x86_64"
REQUIRED_PYTHON_MAJOR_MINOR = (3, 11)
MIN_GLIBC_VERSION = (2, 35)
MIN_NVIDIA_DRIVER = (580, 65, 6)
MIN_GPU_VRAM_MIB = 16384
RECOMMENDED_GPU_VRAM_MIB = 24576
MIN_SYSTEM_RAM_GIB = 32.0
MIN_DISK_FREE_GIB = 50.0
PINNED_ISAACSIM_VERSION = "5.1.0"
PINNED_ISAACLAB_PREFIX = "2.3."
PINNED_ISAACLAB_COMMIT = "37ddf626871758333d6ed89cf64ad702aef127d0"


@dataclass(frozen=True)
class HostSystemSnapshot:
    os_name: str
    machine: str
    python_version: str
    cpu_cores: int
    disk_free_gib: float
    distro_id: Optional[str] = None
    distro_version: Optional[str] = None
    glibc_version: Optional[str] = None
    nvidia_driver_version: Optional[str] = None
    system_ram_gib: Optional[float] = None
    gpu_name: Optional[str] = None
    gpu_vram_mib: Optional[int] = None
    isaacsim_version: Optional[str] = None
    isaaclab_version: Optional[str] = None
    isaaclab_repo_path: Optional[str] = None
    isaaclab_git_commit: Optional[str] = None


def _parse_ver_tuple(ver_str: str) -> Optional[Tuple[int, ...]]:
    m = re.match(r"^\s*(\d+(?:\.\d+)*)", str(ver_str))
    if not m:
        return None
    return tuple(int(p) for p in m.group(1).split("."))


def _read_linux_os_release() -> Tuple[Optional[str], Optional[str]]:
    p = Path("/etc/os-release")
    if not p.exists():
        return None, None
    vals: Dict[str, str] = {}
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"')
    return vals.get("ID"), vals.get("VERSION_ID")


def _read_system_ram_gib() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                # /proc/meminfo reports MemTotal in KiB (1024 bytes); convert to GiB (1024^3 bytes).
                kib = int(line.split()[1])
                return round(kib / (1024.0 * 1024.0), 4)
    return None


def _read_nvidia_driver_version() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def _read_isaaclab_git_commit(repo_path: Optional[Path | str]) -> Optional[str]:
    """Reads the actual checked-out Git HEAD commit directly from `repo_path`."""
    if repo_path is None:
        return None
    rp = Path(repo_path)
    if not rp.is_dir():
        return None
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(rp), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return sha if len(sha) == 40 else None
    except Exception:
        return None


def _read_pkg_version(dist_names: Tuple[str, ...], mod_names: Tuple[str, ...]) -> Optional[str]:
    for dn in dist_names:
        try:
            return importlib.metadata.version(dn)
        except Exception:
            pass
    for mn in mod_names:
        try:
            m = importlib.import_module(mn)
            v = getattr(m, "__version__", None)
            if v is not None:
                return str(v)
            return "unknown"
        except Exception:
            pass
    return None


def collect_host_snapshot(isaaclab_repo_path: Optional[Path | str] = None) -> HostSystemSnapshot:
    os_name = platform.system()
    distro_id, distro_version = _read_linux_os_release() if os_name == "Linux" else (None, None)
    libc_name, libc_ver = platform.libc_ver()
    glibc_version = libc_ver if libc_name == "glibc" and libc_ver else None

    gpu_name: Optional[str] = None
    gpu_vram_mib: Optional[int] = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
            gpu_vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    except Exception:
        pass

    repo_resolved = Path(isaaclab_repo_path) if isaaclab_repo_path is not None else (Path.home() / "IsaacLab")
    du = shutil.disk_usage(os.getcwd())
    return HostSystemSnapshot(
        os_name=os_name,
        machine=platform.machine(),
        python_version=platform.python_version(),
        cpu_cores=int(os.cpu_count() or 1),
        disk_free_gib=round(du.free / (1024**3), 2),
        distro_id=distro_id,
        distro_version=distro_version,
        glibc_version=glibc_version,
        nvidia_driver_version=_read_nvidia_driver_version(),
        system_ram_gib=_read_system_ram_gib(),
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        isaacsim_version=_read_pkg_version(("isaacsim",), ("isaacsim",)),
        isaaclab_version=_read_pkg_version(("isaaclab",), ("isaaclab", "omni.isaac.lab")),
        isaaclab_repo_path=str(repo_resolved),
        isaaclab_git_commit=_read_isaaclab_git_commit(repo_resolved),
    )


def evaluate_runtime_compatibility(
    snapshot: Optional[HostSystemSnapshot] = None,
    *,
    isaaclab_repo_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fail-closed evaluation of all Isaac Sim 5.1.0 / Isaac Lab v2.3.2 host requirements."""
    snap = snapshot or collect_host_snapshot(isaaclab_repo_path=isaaclab_repo_path)
    blockers: List[str] = []
    warnings: List[str] = []

    if snap.os_name != TARGET_OS:
        blockers.append(f"Unsupported OS {snap.os_name!r}; Ubuntu 22.04 Linux x86_64 required.")
    if snap.distro_id != TARGET_DISTRO_ID or snap.distro_version != TARGET_DISTRO_VERSION:
        blockers.append(
            f"Unsupported/unverified Linux distro ({snap.distro_id!r}, {snap.distro_version!r}); "
            f"Ubuntu {TARGET_DISTRO_VERSION} required."
        )
    if snap.machine.lower() != TARGET_ARCH:
        blockers.append(f"Unsupported CPU architecture {snap.machine!r}; {TARGET_ARCH} required.")

    py_parts = _parse_ver_tuple(snap.python_version)
    if py_parts is None or py_parts[:2] != REQUIRED_PYTHON_MAJOR_MINOR:
        blockers.append(f"Python {snap.python_version} != required 3.11.x.")

    glibc_parts = _parse_ver_tuple(snap.glibc_version) if snap.glibc_version else None
    if glibc_parts is None:
        blockers.append("glibc version is missing/unverified (requires >= 2.35).")
    elif glibc_parts[:2] < MIN_GLIBC_VERSION:
        blockers.append(f"glibc {snap.glibc_version} < minimum 2.35.")

    drv_parts = _parse_ver_tuple(snap.nvidia_driver_version) if snap.nvidia_driver_version else None
    if drv_parts is None:
        blockers.append("NVIDIA driver version is missing/unverified (requires >= 580.65.06).")
    elif (drv_parts + (0, 0, 0))[:3] < MIN_NVIDIA_DRIVER:
        blockers.append(f"NVIDIA driver {snap.nvidia_driver_version} < minimum 580.65.06.")

    if snap.gpu_vram_mib is None:
        blockers.append("GPU VRAM is missing/unverified (requires >= 16384 MiB).")
    elif snap.gpu_vram_mib < MIN_GPU_VRAM_MIB:
        blockers.append(
            f"GPU VRAM {snap.gpu_vram_mib} MiB ({snap.gpu_name}) < minimum {MIN_GPU_VRAM_MIB} MiB (16 GiB)."
        )
    elif snap.gpu_vram_mib < RECOMMENDED_GPU_VRAM_MIB:
        warnings.append(
            f"GPU VRAM {snap.gpu_vram_mib} MiB meets 16 GiB minimum but is below 24 GiB dual-RGB-D target."
        )

    if snap.system_ram_gib is None:
        blockers.append(f"System RAM is missing/unverified (requires >= {MIN_SYSTEM_RAM_GIB} GiB).")
    elif snap.system_ram_gib < MIN_SYSTEM_RAM_GIB:
        blockers.append(f"System RAM {snap.system_ram_gib} GiB < minimum {MIN_SYSTEM_RAM_GIB} GiB.")

    if snap.disk_free_gib < MIN_DISK_FREE_GIB:
        blockers.append(f"Free disk {snap.disk_free_gib} GiB < minimum {MIN_DISK_FREE_GIB} GiB.")

    if snap.isaacsim_version != PINNED_ISAACSIM_VERSION:
        blockers.append(
            f"isaacsim version {snap.isaacsim_version!r} != pinned {PINNED_ISAACSIM_VERSION!r}."
        )

    if (
        snap.isaaclab_version is None
        or snap.isaaclab_version in ("installed", "unknown")
        or not str(snap.isaaclab_version).startswith(PINNED_ISAACLAB_PREFIX)
    ):
        blockers.append(
            f"isaaclab version {snap.isaaclab_version!r} does not match pinned {PINNED_ISAACLAB_PREFIX}x."
        )

    if snap.isaaclab_git_commit != PINNED_ISAACLAB_COMMIT:
        blockers.append(
            f"isaaclab_git_commit {snap.isaaclab_git_commit!r} (at {snap.isaaclab_repo_path!r}) "
            f"!= pinned {PINNED_ISAACLAB_COMMIT!r}."
        )

    return {
        "compatible": len(blockers) == 0,
        "status": "READY_FOR_SMOKE_TEST" if len(blockers) == 0 else "BLOCKED",
        "snapshot": asdict(snap),
        "blocking_reasons": blockers,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Isaac Lab Runtime Preflight")
    parser.add_argument("--isaaclab-repo", type=Path, default=None, help="Path to local IsaacLab git clone")
    args = parser.parse_args()
    print(json.dumps(evaluate_runtime_compatibility(isaaclab_repo_path=args.isaaclab_repo), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
