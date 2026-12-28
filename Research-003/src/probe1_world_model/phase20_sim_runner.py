"""Phase 2.0 — First Real Franka Simulator Experience runner, qualifier & validator.

Targets exactly one diagnostic episode: ``p16_nominal_approach_00`` from the
SHA-256-verified Phase 1.6 pilot manifest.

Strictly fail-closed:
  - Reports ``REMOTE_GPU_REQUIRED`` / ``SIMULATOR_RUNTIME_BLOCKED`` when Isaac Sim 5.1.0,
    Isaac Lab 2.3.2, Ubuntu 22.04, or target VRAM/RAM envelope are absent.
  - Reports ``EXECUTION_NOT_AUTHORIZED`` unless explicit owner live authorization is set.
  - Never fabricates simulator measurements or marks a dry-run manifest as collected data.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)
from probe1_world_model.training_preflight import verify_pilot_plan_manifest_sha256

TARGET_EPISODE_ID = "p16_nominal_approach_00"
EXPECTED_CONTROL_STEPS = 400
EXPECTED_OBS_FRAMES = 80
EXPECTED_PHYSICS_HZ = 500
EXPECTED_CONTROL_HZ = 100
EXPECTED_OBS_HZ = 20
EXPECTED_SUBSTEPS_PER_CONTROL = EXPECTED_PHYSICS_HZ // EXPECTED_CONTROL_HZ
TARGET_VRAM_MIB = 24000
TARGET_RAM_GB = 32.0
PINNED_UBUNTU_VERSION = "22.04"
PINNED_ISAACSIM_VERSION = "5.1.0"
PINNED_ISAACLAB_VERSION = "2.3.2"
PINNED_ISAACLAB_PACKAGE_VERSION = "0.54.2"
PINNED_ISAACLAB_COMMIT = "37ddf626871758333d6ed89cf64ad702aef127d0"
PINNED_ISAACLAB_ROOT = "/opt/IsaacLab"
PINNED_TORCH_VERSION = "2.7.0"
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PILOT_MANIFEST_PATH = _REPO_ROOT / "Research-003" / "reports" / "phase1_6" / "pilot_plan_manifest.json"
REQUIRED_AVAILABILITY_KEYS: Tuple[str, ...] = (
    "applied_torque_nm",
    "computed_torque_nm",
    "contact_force_n",
    "wrench_6d",
)


def _detect_linux_distro() -> Tuple[Optional[str], Optional[str]]:
    """Read /etc/os-release on Linux without external dependencies."""
    os_release = Path("/etc/os-release")
    if not os_release.is_file():
        return None, None
    data: Dict[str, str] = {}
    for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip().strip('"')
    return data.get("ID"), data.get("VERSION_ID")


def _detect_system_ram_gb() -> Optional[float]:
    """Read total physical system RAM in GiB (read-only)."""
    sys_name = platform.system()
    if sys_name == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024 ** 2), 2)
    elif sys_name == "Windows":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
    return None


def _detect_nvidia_driver() -> Optional[str]:
    """Query nvidia-smi for host driver version (read-only)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            first = proc.stdout.strip().splitlines()
            if first:
                return first[0].strip()
    except Exception:
        return None
    return None


def _detect_package_version(dist_names: Tuple[str, ...], module_name: str) -> Optional[str]:
    """Resolve exact installed package version via metadata or module __version__."""
    for dist in dist_names:
        try:
            ver = importlib.metadata.version(dist)
            if ver:
                return str(ver).strip()
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    try:
        if importlib.util.find_spec(module_name) is not None:
            mod = importlib.import_module(module_name)
            ver = getattr(mod, "__version__", None)
            if ver:
                return str(ver).strip()
    except Exception:
        return None
    return None


def _normalize_ver(ver: Optional[str]) -> Optional[str]:
    """Normalize a version string by stripping leading v/V, build metadata (+...), and trailing .0 segments only."""
    if not ver:
        return None
    s = str(ver).strip().lstrip("vV")
    s = s.split("+", 1)[0]
    parts = s.split(".")
    if all(p.isdigit() for p in parts):
        while len(parts) > 1 and parts[-1] == "0":
            parts.pop()
        return ".".join(parts)
    return s


def _probe_isaaclab_provenance(
    *,
    repo_root: str = PINNED_ISAACLAB_ROOT,
) -> Dict[str, Any]:
    """Read-only provenance check for the pinned Isaac Lab checkout and resolved Python package."""
    repo_path = Path(repo_root)
    info: Dict[str, Any] = {
        "isaaclab_repo_path": None,
        "isaaclab_git_commit": None,
        "isaaclab_git_dirty": None,
        "isaaclab_package_path": None,
        "isaaclab_package_resolves_to_repo": None,
    }
    if not repo_path.is_dir():
        return info
    try:
        resolved_repo = repo_path.resolve()
        info["isaaclab_repo_path"] = str(resolved_repo)
    except Exception:
        return info

    git_bin = shutil.which("git")
    if git_bin:
        try:
            head_proc = subprocess.run(
                [git_bin, "-C", str(resolved_repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if head_proc.returncode == 0:
                commit = head_proc.stdout.strip()
                if commit:
                    info["isaaclab_git_commit"] = commit
        except Exception:
            pass
        try:
            status_proc = subprocess.run(
                [git_bin, "-C", str(resolved_repo), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if status_proc.returncode == 0:
                info["isaaclab_git_dirty"] = bool(status_proc.stdout.strip())
        except Exception:
            pass

    try:
        spec = importlib.util.find_spec("isaaclab")
        origin = getattr(spec, "origin", None) if spec is not None else None
        if origin:
            pkg_path = Path(origin).resolve()
            info["isaaclab_package_path"] = str(pkg_path)
            info["isaaclab_package_resolves_to_repo"] = resolved_repo in pkg_path.parents or pkg_path == resolved_repo
    except Exception:
        pass
    return info


def evaluate_runtime_qualification(
    snapshot: Dict[str, Any],
    *,
    required_os: str = "Linux",
    required_distro_id: str = "ubuntu",
    required_distro_version: str = PINNED_UBUNTU_VERSION,
    required_isaacsim_version: str = PINNED_ISAACSIM_VERSION,
    required_isaaclab_version: str = PINNED_ISAACLAB_VERSION,
    required_torch_version: str = PINNED_TORCH_VERSION,
    min_vram_mib: float = TARGET_VRAM_MIB,
    min_ram_gb: float = TARGET_RAM_GB,
    require_headless_renderer: bool = True,
) -> Dict[str, Any]:
    """Pure, deterministic fail-closed evaluator for runtime qualification snapshots.

    Never treats bare module importability as proof of version compatibility.
    """
    blockers: List[str] = []

    sys_name = snapshot.get("system")
    distro_id = (snapshot.get("distro_id") or "").lower() or None
    distro_ver = snapshot.get("distro_version")
    if sys_name != required_os:
        blockers.append(f"os_mismatch: detected {sys_name!r}, required {required_os!r} ({required_distro_id} {required_distro_version}).")
    else:
        if distro_id != required_distro_id or distro_ver != required_distro_version:
            blockers.append(
                f"distro_mismatch: detected {distro_id!r} {distro_ver!r}, required {required_distro_id!r} {required_distro_version!r}."
            )

    if not snapshot.get("isaacsim_available"):
        blockers.append("isaacsim_5_1_0_missing")
    else:
        sim_ver = _normalize_ver(snapshot.get("isaacsim_version"))
        req_sim_ver = _normalize_ver(required_isaacsim_version)
        if sim_ver != req_sim_ver:
            blockers.append(
                f"isaacsim_version_mismatch: detected {snapshot.get('isaacsim_version')!r}, required {required_isaacsim_version!r}."
            )

    if not snapshot.get("isaaclab_available"):
        blockers.append("isaaclab_2_3_2_missing")
    else:
        raw_lab_ver = snapshot.get("isaaclab_version")
        lab_ver = _normalize_ver(raw_lab_ver)
        req_lab_ver = _normalize_ver(required_isaaclab_version)
        if lab_ver == req_lab_ver:
            pass
        elif lab_ver == _normalize_ver(PINNED_ISAACLAB_PACKAGE_VERSION):
            repo_path = snapshot.get("isaaclab_repo_path")
            git_commit = snapshot.get("isaaclab_git_commit")
            git_dirty = snapshot.get("isaaclab_git_dirty")
            pkg_in_repo = snapshot.get("isaaclab_package_resolves_to_repo")

            prov_errors: List[str] = []
            if not repo_path or str(repo_path).rstrip("/") != PINNED_ISAACLAB_ROOT:
                prov_errors.append(
                    f"repo_path={repo_path!r} != required {PINNED_ISAACLAB_ROOT!r}"
                )
            if git_commit != PINNED_ISAACLAB_COMMIT:
                prov_errors.append(
                    f"git_commit={git_commit!r} != required {PINNED_ISAACLAB_COMMIT!r}"
                )
            if git_dirty is not False:
                prov_errors.append(
                    f"git_dirty={git_dirty!r} (must be strictly False / clean checkout)"
                )
            if pkg_in_repo is not True:
                prov_errors.append(
                    f"package_resolves_to_repo={pkg_in_repo!r} (must be strictly True)"
                )
            if prov_errors:
                blockers.append(
                    "isaaclab_provenance_failed: "
                    f"metadata {raw_lab_ver!r} rejected ({'; '.join(prov_errors)})."
                )
        else:
            blockers.append(
                f"isaaclab_version_mismatch: detected {raw_lab_ver!r}, required {required_isaaclab_version!r}."
            )

    torch_ver = _normalize_ver(snapshot.get("torch_version"))
    req_torch_ver = _normalize_ver(required_torch_version)
    if torch_ver is None:
        blockers.append("torch_missing")
    elif torch_ver != req_torch_ver:
        blockers.append(
            f"torch_version_mismatch: detected {snapshot.get('torch_version')!r}, required {required_torch_version!r}."
        )

    if not snapshot.get("cuda_available"):
        blockers.append("cuda_unavailable")

    vram_mib = snapshot.get("vram_mib")
    if vram_mib is None:
        blockers.append("vram_unknown")
    elif float(vram_mib) < float(min_vram_mib):
        blockers.append(f"vram_below_target: {vram_mib} MiB < {min_vram_mib} MiB required.")

    ram_gb = snapshot.get("system_ram_gb")
    if ram_gb is None:
        blockers.append("ram_unknown")
    elif float(ram_gb) < float(min_ram_gb):
        blockers.append(f"ram_below_target: {ram_gb} GB < {min_ram_gb} GB required.")

    if not snapshot.get("nvidia_driver_version"):
        blockers.append("nvidia_driver_unknown")

    if require_headless_renderer and not snapshot.get("headless_renderer_available"):
        blockers.append("headless_renderer_unavailable")

    ready = len(blockers) == 0
    needs_remote = (
        sys_name != required_os
        or (vram_mib is not None and float(vram_mib) < float(min_vram_mib))
        or (ram_gb is not None and float(ram_gb) < float(min_ram_gb))
    )
    verdict = "SIMULATOR_RUNTIME_READY" if ready else ("REMOTE_GPU_REQUIRED" if needs_remote else "SIMULATOR_RUNTIME_BLOCKED")
    return {
        "schema_version": "probe1_p21_simulator_qualification_v1.1",
        "runtime_verdict": verdict,
        "os": f"{sys_name} {snapshot.get('os_release', '')}".strip(),
        "distro_id": distro_id,
        "distro_version": distro_ver,
        "python_version": snapshot.get("python_version"),
        "nvidia_driver_version": snapshot.get("nvidia_driver_version"),
        "cuda_runtime_version": snapshot.get("cuda_runtime_version"),
        "torch_version": snapshot.get("torch_version"),
        "cuda_available": bool(snapshot.get("cuda_available")),
        "gpu_name": snapshot.get("gpu_name"),
        "vram_mib": vram_mib,
        "system_ram_gb": ram_gb,
        "isaacsim_available": bool(snapshot.get("isaacsim_available")),
        "isaacsim_version": snapshot.get("isaacsim_version"),
        "isaaclab_available": bool(snapshot.get("isaaclab_available")),
        "isaaclab_version": snapshot.get("isaaclab_version"),
        "headless_renderer_available": bool(snapshot.get("headless_renderer_available")),
        "requirements": {
            "os": f"{required_distro_id} {required_distro_version}",
            "isaacsim_version": required_isaacsim_version,
            "isaaclab_version": required_isaaclab_version,
            "torch_version": required_torch_version,
            "min_vram_mib": min_vram_mib,
            "min_ram_gb": min_ram_gb,
        },
        "blockers": blockers,
        "frequencies_hz": {
            "physics": EXPECTED_PHYSICS_HZ,
            "control": EXPECTED_CONTROL_HZ,
            "observation": EXPECTED_OBS_HZ,
            "raw_telemetry": EXPECTED_CONTROL_HZ,
        },
    }


def probe_simulator_runtime(
    *,
    min_vram_mib: float = TARGET_VRAM_MIB,
    min_ram_gb: float = TARGET_RAM_GB,
) -> Dict[str, Any]:
    """Read-only hardware & exact-version Isaac Sim 5.1.0 / Isaac Lab 2.3.2 runtime probe."""
    sys_name = platform.system()
    distro_id, distro_ver = _detect_linux_distro() if sys_name == "Linux" else (None, None)
    has_isaacsim = importlib.util.find_spec("isaacsim") is not None
    has_isaaclab = importlib.util.find_spec("isaaclab") is not None
    has_torch = importlib.util.find_spec("torch") is not None

    isaacsim_ver = _detect_package_version(("isaacsim", "isaacsim-core"), "isaacsim") if has_isaacsim else None
    isaaclab_ver = _detect_package_version(("isaaclab", "isaac-lab"), "isaaclab") if has_isaaclab else None
    isaaclab_prov = _probe_isaaclab_provenance() if has_isaaclab else {}

    gpu_name: Optional[str] = None
    vram_mib: Optional[float] = None
    cuda_ok = False
    torch_ver: Optional[str] = None
    cuda_runtime_ver: Optional[str] = None
    if has_torch:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_runtime_ver = getattr(torch.version, "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_mib = round(props.total_memory / (1024 ** 2), 1)

    vulkan_icd = any(
        Path(p).is_file()
        for p in (
            "/etc/vulkan/icd.d/nvidia_icd.json",
            "/usr/share/vulkan/icd.d/nvidia_icd.json",
        )
    )
    headless_ok = bool(sys_name == "Linux" and (vulkan_icd or bool(os.environ.get("DISPLAY"))))

    snapshot: Dict[str, Any] = {
        "system": sys_name,
        "os_release": platform.release(),
        "distro_id": distro_id,
        "distro_version": distro_ver,
        "python_version": platform.python_version(),
        "nvidia_driver_version": _detect_nvidia_driver(),
        "cuda_runtime_version": cuda_runtime_ver,
        "torch_version": torch_ver,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_mib": vram_mib,
        "system_ram_gb": _detect_system_ram_gb(),
        "isaacsim_available": has_isaacsim,
        "isaacsim_version": isaacsim_ver,
        "isaaclab_available": has_isaaclab,
        "isaaclab_version": isaaclab_ver,
        **isaaclab_prov,
        "headless_renderer_available": headless_ok,
    }
    return evaluate_runtime_qualification(
        snapshot,
        min_vram_mib=min_vram_mib,
        min_ram_gb=min_ram_gb,
    )


def load_verified_target_episode(
    manifest_path: Path,
    *,
    expected_sha256: str,
    episode_id: str = TARGET_EPISODE_ID,
) -> Dict[str, Any]:
    """Independently verify pilot manifest SHA-256 and extract the single target episode spec."""
    check = verify_pilot_plan_manifest_sha256(manifest_path, expected_configured_sha256=expected_sha256)
    if not check["ok"]:
        raise ValueError(f"Manifest integrity check failed: {check['errors']}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [ep for ep in raw.get("episodes", []) if ep.get("episode_id") == episode_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 episode named {episode_id!r}, found {len(matches)}.")
    return {
        "manifest_integrity": check,
        "episode_spec": matches[0],
    }


def validate_first_episode_payload(
    payload: Dict[str, Any],
    *,
    expected_episode_id: str = TARGET_EPISODE_ID,
) -> Dict[str, Any]:
    """Validate one collected episode against mandatory invariants.

    Rejects episodes with wrong counts, non-monotonic timestamps, wrong dimensions,
    non-finite required observations, fabricated unavailable fields, or limit/collision violations.
    """
    errors: List[str] = []
    if payload.get("episode_id") != expected_episode_id:
        errors.append(
            f"Unexpected episode_id: {payload.get('episode_id')!r} (expected {expected_episode_id!r})"
        )

    frames = payload.get("telemetry_frames")
    obs_count = payload.get("observation_frame_count")
    if not isinstance(frames, list) or len(frames) != EXPECTED_CONTROL_STEPS:
        errors.append(f"Expected {EXPECTED_CONTROL_STEPS} telemetry_frames, got {len(frames) if isinstance(frames, list) else type(frames).__name__}.")
        return {"qualified": False, "verdict": "IMPLEMENTATION_FAILED", "errors": errors}
    if obs_count != EXPECTED_OBS_FRAMES:
        errors.append(f"Expected {EXPECTED_OBS_FRAMES} observation frames (1:5 alignment), got {obs_count!r}.")

    prev_ts = -1
    for i, fr in enumerate(frames):
        ts = fr.get("timestamp_ns")
        if isinstance(ts, bool) or not isinstance(ts, int) or ts <= prev_ts:
            errors.append(f"frames[{i}].timestamp_ns must be non-bool strictly increasing int, got {ts!r}.")
        else:
            prev_ts = ts
        for req_key in ("q_rad", "dq_rad_s", "q_target_rad"):
            val = fr.get(req_key)
            if not isinstance(val, list) or len(val) != 7:
                errors.append(f"frames[{i}].{req_key} must have length 7.")
                continue
            arr = np.asarray(val, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                errors.append(f"frames[{i}].{req_key} contains non-finite values.")
            elif req_key == "q_rad":
                if not bool(np.all(arr >= FRANKA_JOINT_LOWER_RAD - 1e-4) and np.all(arr <= FRANKA_JOINT_UPPER_RAD + 1e-4)):
                    errors.append(f"frames[{i}].q_rad violates Franka joint limits.")
        avail = fr.get("availability")
        if not isinstance(avail, dict):
            errors.append(f"frames[{i}].availability must be a dict.")
        else:
            for opt_key in REQUIRED_AVAILABILITY_KEYS:
                status = avail.get(opt_key)
                if status not in ("AVAILABLE", "UNAVAILABLE"):
                    errors.append(f"frames[{i}].availability.{opt_key} must be 'AVAILABLE' or 'UNAVAILABLE', got {status!r}.")
                elif status == "UNAVAILABLE" and fr.get(opt_key) is not None:
                    errors.append(f"frames[{i}].{opt_key} marked UNAVAILABLE but contains non-null data.")
        if fr.get("collision_violation") is True:
            errors.append(f"frames[{i}] reports collision_violation=True.")
        if fr.get("torque_limit_violation") is True:
            errors.append(f"frames[{i}] reports torque_limit_violation=True.")

    obs_indices = payload.get("observation_step_indices")
    if obs_indices is not None:
        expected_indices = [(k + 1) * EXPECTED_SUBSTEPS_PER_CONTROL - 1 for k in range(EXPECTED_OBS_FRAMES)]
        if obs_indices != expected_indices:
            errors.append("observation_step_indices do not match exact 1:5 control-to-observation alignment.")

    declared_sha = payload.get("payload_sha256")
    if declared_sha is not None:
        stripped = {k: v for k, v in payload.items() if k != "payload_sha256"}
        canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if declared_sha != recomputed:
            errors.append(f"payload_sha256 mismatch: declared={declared_sha!r}, recomputed={recomputed!r}.")

    qualified = len(errors) == 0
    return {
        "qualified": qualified,
        "verdict": "DATASET_QUALIFIED" if qualified else "IMPLEMENTATION_FAILED",
        "num_telemetry_frames": len(frames),
        "observation_frame_count": obs_count,
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.0 simulator qualifier & single-episode gate.")
    parser.add_argument("--qualify", action="store_true", help="Run read-only runtime & manifest qualification.")
    parser.add_argument("--run-live", action="store_true", help="Attempt single diagnostic episode (requires authorization + Isaac Sim).")
    parser.add_argument("--owner-authorized", action="store_true", help="Explicit owner authorization flag (never set automatically).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_PILOT_MANIFEST_PATH)
    parser.add_argument("--expected-sha256", default="e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    rt = probe_simulator_runtime()
    target = load_verified_target_episode(args.manifest, expected_sha256=args.expected_sha256)

    if args.run_live:
        if not args.owner_authorized:
            out = {"status": "EXECUTION_NOT_AUTHORIZED", "runtime": rt, "target_episode_id": TARGET_EPISODE_ID}
            print(json.dumps(out, indent=2))
            return 2
        if rt["runtime_verdict"] != "SIMULATOR_RUNTIME_READY":
            out = {"status": rt["runtime_verdict"], "runtime": rt, "target_episode_id": TARGET_EPISODE_ID}
            print(json.dumps(out, indent=2))
            return 2
        out = {
            "status": "SIMULATOR_RUNTIME_READY_HOOK_PENDING_LIVE_CONTAINER",
            "runtime": rt,
            "target_episode_id": TARGET_EPISODE_ID,
        }
        print(json.dumps(out, indent=2))
        return 2

    out = {
        "runtime": rt,
        "manifest_integrity": target["manifest_integrity"],
        "target_episode_spec": target["episode_spec"],
        "live_episode_status": "EXECUTION_NOT_AUTHORIZED",
        "data_collected": False,
        "training_occurred": False,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
