#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.6 Zero-Cost NVIDIA Brev Native Linux Host Preflight.

Reuses `probe1_3d.runtime_preflight` and `probe_vulkan_and_rtx_runtime` without
duplicating core compatibility logic, adding Brev-specific native-kernel,
`nvidia` kernel module, Docker/nvidia-container-toolkit, Vulkan ICD, and
persistent storage checks. Never provisions instances or consumes credits.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.phase03f_qualification import probe_vulkan_and_rtx_runtime  # noqa: E402
from probe1_3d.runtime_preflight import (  # noqa: E402
    HostSystemSnapshot,
    collect_host_snapshot,
    evaluate_runtime_compatibility,
)


@dataclass(frozen=True)
class BrevHostProbe:
    """Brev native-Linux host capability snapshot (all fields fail closed when missing)."""

    kernel_release: str
    nvidia_kmod_loaded: bool
    docker_available: bool
    nvidia_container_runtime_available: bool
    vulkan_icd_files: Tuple[str, ...]
    persistent_dir: str
    persistent_dir_writable: bool
    vulkaninfo_stdout: Optional[str] = None
    vulkaninfo_returncode: Optional[int] = None


def _detect_nvidia_kmod_loaded() -> bool:
    if Path("/sys/module/nvidia").is_dir():
        return True
    proc_modules = Path("/proc/modules")
    if proc_modules.is_file():
        for line in proc_modules.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.split(" ", 1)[0] == "nvidia":
                return True
    return False


def _detect_docker_and_nvidia_runtime() -> Tuple[bool, bool]:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, False
    try:
        out = subprocess.check_output(
            [docker_bin, "info", "--format", "{{json .Runtimes}}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return True, ("nvidia" in out.lower())
    except Exception:
        return True, Path("/usr/bin/nvidia-container-runtime").exists() or bool(shutil.which("nvidia-ctk"))


def _check_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe_file = path / ".horos_brev_write_probe"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        return True
    except Exception:
        return False


def collect_brev_host_probe(persistent_dir: Path) -> BrevHostProbe:
    icd_dirs = (Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d"))
    icd_files = tuple(str(p) for d in icd_dirs if d.is_dir() for p in sorted(d.glob("*.json")))
    docker_ok, nvidia_rt_ok = _detect_docker_and_nvidia_runtime()
    return BrevHostProbe(
        kernel_release=platform.release(),
        nvidia_kmod_loaded=_detect_nvidia_kmod_loaded(),
        docker_available=docker_ok,
        nvidia_container_runtime_available=nvidia_rt_ok,
        vulkan_icd_files=icd_files,
        persistent_dir=str(persistent_dir),
        persistent_dir_writable=_check_dir_writable(persistent_dir),
    )


def evaluate_brev_host_readiness(
    *,
    snapshot: Optional[HostSystemSnapshot] = None,
    brev_probe: Optional[BrevHostProbe] = None,
    isaaclab_repo_path: Optional[Path | str] = None,
    persistent_dir: Path = Path("/home/ubuntu/workspace/horos_artifacts"),
    host_only: bool = False,
    require_docker: bool = True,
    require_vulkan: bool = True,
) -> Dict[str, Any]:
    """Fail-closed evaluation of a Brev native Linux host for Isaac Sim 5.1.0 / Isaac Lab 2.3.2."""
    snap = snapshot or collect_host_snapshot(isaaclab_repo_path=isaaclab_repo_path)
    probe = brev_probe or collect_brev_host_probe(persistent_dir)

    base = evaluate_runtime_compatibility(snap, isaaclab_repo_path=isaaclab_repo_path)
    blockers: List[str] = []
    warnings: List[str] = list(base.get("warnings", []))

    for reason in base.get("blocking_reasons", []):
        if host_only and (
            reason.startswith("Python ")
            or reason.startswith("isaacsim version")
            or reason.startswith("isaaclab version")
            or reason.startswith("isaaclab_git_commit")
        ):
            warnings.append(f"[host_only deferred to container] {reason}")
            continue
        blockers.append(reason)

    kr = probe.kernel_release.lower()
    if "gvisor" in kr or not probe.kernel_release.strip():
        blockers.append(
            f"Unsupported kernel {probe.kernel_release!r}; Brev native Linux kernel required (non-gVisor)."
        )
    if not probe.nvidia_kmod_loaded:
        blockers.append("Native NVIDIA kernel module (`nvidia`) is not loaded.")

    if require_docker:
        if not probe.docker_available:
            blockers.append("Docker CLI/daemon is not available for Dockerfile.isaaclab23.")
        elif not probe.nvidia_container_runtime_available:
            blockers.append("NVIDIA Container Toolkit (`nvidia` Docker runtime) not detected.")

    if not probe.persistent_dir_writable:
        blockers.append(f"Persistent artifact directory {probe.persistent_dir!r} is not writable.")

    vulkan_res_dict: Optional[Dict[str, Any]] = None
    if require_vulkan:
        if not probe.vulkan_icd_files:
            blockers.append("No Vulkan ICD JSON files found in /etc/vulkan/icd.d or /usr/share/vulkan/icd.d.")
        vk = probe_vulkan_and_rtx_runtime(
            expected_gpu_name=snap.gpu_name,
            rtx_rendering_verified=None,
            vulkaninfo_stdout=probe.vulkaninfo_stdout,
            vulkaninfo_returncode=probe.vulkaninfo_returncode,
            evidence_location="brev_host_preflight",
        )
        vulkan_res_dict = {
            "status": vk.status,
            "failure_reason": vk.failure_reason,
            "runtime_metadata": vk.runtime_metadata,
        }
        if vk.status == "FAIL" or not vk.runtime_metadata.get("vulkan_initialized"):
            blockers.append(f"Vulkan physical device enumeration failed/unverified: {vk.failure_reason}")

    ready = len(blockers) == 0
    return {
        "provider": "nvidia_brev",
        "ready": ready,
        "status": "READY_FOR_BREV_QUALIFICATION" if ready else "BLOCKED",
        "host_only": host_only,
        "blocking_reasons": blockers,
        "warnings": warnings,
        "snapshot": base["snapshot"],
        "brev_checks": {
            **asdict(probe),
            "vulkan_probe": vulkan_res_dict,
        },
        "cloud_spend_usd": 0.0,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Brev Zero-Cost Runtime Preflight")
    parser.add_argument("--isaaclab-repo", type=Path, default=Path("/opt/IsaacLab"))
    parser.add_argument(
        "--persistent-dir",
        type=Path,
        default=Path("/home/ubuntu/workspace/horos_artifacts"),
    )
    parser.add_argument("--host-only", action="store_true", help="Defer container-resident Python/Isaac checks.")
    parser.add_argument("--no-docker", action="store_true", help="Skip Docker check when running inside container.")
    parser.add_argument("--skip-vulkan", action="store_true", help="Skip vulkaninfo check on bare host pre-build.")
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args(argv)

    result = evaluate_brev_host_readiness(
        isaaclab_repo_path=args.isaaclab_repo,
        persistent_dir=args.persistent_dir,
        host_only=args.host_only,
        require_docker=not args.no_docker,
        require_vulkan=not args.skip_vulkan,
    )
    rendered = json.dumps(result, indent=2)
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
