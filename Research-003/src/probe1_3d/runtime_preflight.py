"""Isaac Sim 5.1.0 / Isaac Lab 2.3.x runtime compatibility preflight checker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import os
import platform
import shutil
from typing import Any, Dict, List, Optional


TARGET_OS = "Linux"
TARGET_ARCH = "x86_64"
REQUIRED_PYTHON_MAJOR_MINOR = (3, 11)
MIN_GPU_VRAM_MIB = 16384
RECOMMENDED_GPU_VRAM_MIB = 24576
MIN_DISK_FREE_GB = 50.0


@dataclass(frozen=True)
class HostSystemSnapshot:
    os_name: str
    machine: str
    python_version: str
    cpu_cores: int
    disk_free_gb: float
    gpu_name: Optional[str]
    gpu_vram_mib: int
    isaacsim_version: Optional[str]
    isaaclab_version: Optional[str]


def collect_host_snapshot() -> HostSystemSnapshot:
    gpu_name: Optional[str] = None
    gpu_vram_mib = 0
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
            gpu_vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    except Exception:
        pass

    def _pkg_ver(mod_name: str) -> Optional[str]:
        try:
            m = importlib.import_module(mod_name)
            return str(getattr(m, "__version__", "installed"))
        except Exception:
            return None

    du = shutil.disk_usage(os.getcwd())
    return HostSystemSnapshot(
        os_name=platform.system(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        cpu_cores=int(os.cpu_count() or 1),
        disk_free_gb=round(du.free / (1024**3), 2),
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        isaacsim_version=_pkg_ver("isaacsim"),
        isaaclab_version=_pkg_ver("isaaclab") or _pkg_ver("omni.isaac.lab"),
    )


def evaluate_runtime_compatibility(snapshot: Optional[HostSystemSnapshot] = None) -> Dict[str, Any]:
    snap = snapshot or collect_host_snapshot()
    blockers: List[str] = []
    warnings: List[str] = []

    if snap.os_name != TARGET_OS:
        blockers.append(f"Unsupported OS {snap.os_name!r}; Isaac Lab 2.3 / Isaac Sim 5.1 requires Ubuntu 22.04 Linux x86_64.")
    if snap.machine.lower() not in ("x86_64", "amd64"):
        blockers.append(f"Unsupported CPU architecture {snap.machine!r}; x86_64 required.")

    py_parts = tuple(int(x) for x in snap.python_version.split(".")[:2])
    if py_parts != REQUIRED_PYTHON_MAJOR_MINOR:
        blockers.append(f"Python {snap.python_version} != required 3.11.x for Isaac Sim 5.1.0 / Isaac Lab 2.3.x.")

    if snap.gpu_vram_mib < MIN_GPU_VRAM_MIB:
        blockers.append(
            f"GPU VRAM {snap.gpu_vram_mib} MiB ({snap.gpu_name}) < minimum {MIN_GPU_VRAM_MIB} MiB (16 GB)."
        )
    elif snap.gpu_vram_mib < RECOMMENDED_GPU_VRAM_MIB:
        warnings.append(
            f"GPU VRAM {snap.gpu_vram_mib} MiB meets 16 GB minimum but is below 24 GB dual-RGB-D engineering target."
        )

    if snap.disk_free_gb < MIN_DISK_FREE_GB:
        blockers.append(f"Free disk {snap.disk_free_gb} GB < minimum {MIN_DISK_FREE_GB} GB for Isaac Sim/Lab install.")

    if snap.isaacsim_version is None:
        blockers.append("isaacsim==5.1.0 is not installed.")
    if snap.isaaclab_version is None:
        blockers.append("isaaclab==2.3.x is not installed.")

    return {
        "compatible": len(blockers) == 0,
        "status": "READY_FOR_SMOKE_TEST" if len(blockers) == 0 else "BLOCKED",
        "snapshot": asdict(snap),
        "blocking_reasons": blockers,
        "warnings": warnings,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_runtime_compatibility(), indent=2))
