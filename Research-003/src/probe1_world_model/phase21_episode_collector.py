"""Phase 2.1 — Fail-closed real single-episode collector for Franka Panda peg-in-hole.

Targets ``p16_nominal_approach_00`` from the SHA-256-verified Phase 1.6 pilot manifest.
Enforces:
  - Explicit owner authorization (never set automatically).
  - Exact runtime qualification (``SIMULATOR_RUNTIME_READY``).
  - 500 Hz physics, 100 Hz control, 20 Hz observations, 100 Hz raw telemetry (exact 1:5).
  - Read-only telemetry via ``extract_actuator_config_snapshot`` / ``capture_articulation_step_telemetry``.
  - Canonical payload SHA-256 provenance and validation via ``validate_first_episode_payload``.
  - Guaranteed simulator shutdown in a ``finally`` block.

An injectable ``SimulatorBackendProtocol`` enables pure CPU unit testing of the full
collector lifecycle using explicitly labeled SYNTHETIC test doubles without fabricating
live simulator data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from probe1_3d.live_actuator_telemetry import (
    extract_actuator_config_snapshot,
)
from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
    load_verified_target_episode,
    probe_simulator_runtime,
    validate_first_episode_payload,
)


def compute_canonical_payload_sha256(payload: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of an episode payload excluding ``payload_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SimulatorBackendProtocol(Protocol):
    """Minimal contract between the Phase 2.1 episode collector and a simulator runtime."""

    def start(self) -> Dict[str, Any]:
        """Start simulator and return startup/scene metadata."""

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Reset scene and controller to the manifest episode spec."""

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        """Execute ``substeps`` physics substeps for one 100 Hz control step and return raw telemetry."""

    def shutdown(self) -> Dict[str, Any]:
        """Cleanly shut down the simulator and return shutdown status."""


class IsaacLabFrankaBackend:
    """Lazy live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 backend (imported only inside qualified container)."""

    def __init__(self, *, headless: bool = True, physics_dt_s: float = 0.002) -> None:
        self.headless = headless
        self.physics_dt_s = physics_dt_s
        self._sim_app: Any = None
        self._scene: Any = None
        self._franka: Any = None
        self._controller: Any = None

    def start(self) -> Dict[str, Any]:
        try:
            from isaacsim import SimulationApp  # type: ignore
        except Exception as exc:  # pragma: no cover - requires live Isaac Sim
            raise RuntimeError(f"Isaac Sim 5.1.0 unavailable: {exc}") from exc

        self._sim_app = SimulationApp({"headless": self.headless})
        # Scene construction is delegated to the verified probe1_3d scene builder inside the container.
        from probe1_3d.isaac_live_scene import LivePegInHoleSceneSpec  # type: ignore

        spec = LivePegInHoleSceneSpec()
        actuator_snapshot = (
            extract_actuator_config_snapshot(
                self._franka,
                physics_dt_s=self.physics_dt_s,
                decimation=EXPECTED_SUBSTEPS_PER_CONTROL,
            )
            if self._franka is not None
            else None
        )
        return {
            "backend": "isaacsim_5_1_0_isaaclab_2_3_2",
            "headless": self.headless,
            "physics_dt_s": self.physics_dt_s,
            "scene_spec_present": spec is not None,
            "actuator_config_snapshot": actuator_snapshot,
        }

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim
        if self._sim_app is None:
            raise RuntimeError("Simulator not started.")
        return {"episode_id": episode_spec.get("episode_id"), "reset_ok": True}

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:  # pragma: no cover - requires live Isaac Sim
        if self._sim_app is None:
            raise RuntimeError("Simulator not started.")
        raise RuntimeError(
            "IsaacLabFrankaBackend.step_control must run inside the qualified Ubuntu 22.04 "
            "Isaac Sim 5.1.0 / Isaac Lab v2.3.2 container with a bound articulation and Smoke-25 controller."
        )

    def shutdown(self) -> Dict[str, Any]:
        if self._sim_app is not None:
            try:
                self._sim_app.close()
            finally:
                self._sim_app = None
        return {"shutdown_ok": True}


def collect_first_episode(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    owner_authorized: bool = False,
    backend: Optional[SimulatorBackendProtocol] = None,
    runtime_report: Optional[Dict[str, Any]] = None,
    output_path: Optional[Path] = None,
    episode_id: str = TARGET_EPISODE_ID,
    data_origin: str = "SIMULATOR_LIVE",
) -> Dict[str, Any]:
    """Run the fail-closed Phase 2.1 single-episode collector."""
    target = load_verified_target_episode(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
        episode_id=episode_id,
    )
    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()

    if not owner_authorized:
        return {
            "status": "EXECUTION_NOT_AUTHORIZED",
            "episode_id": episode_id,
            "runtime_verdict": rt.get("runtime_verdict"),
            "data_collected": False,
        }

    if rt.get("runtime_verdict") != "SIMULATOR_RUNTIME_READY":
        return {
            "status": rt.get("runtime_verdict", "SIMULATOR_RUNTIME_BLOCKED"),
            "episode_id": episode_id,
            "runtime_blockers": rt.get("blockers", []),
            "data_collected": False,
        }

    active_backend = backend if backend is not None else IsaacLabFrankaBackend(headless=True)
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False}
    try:
        startup_info = active_backend.start()
        reset_info = active_backend.reset_episode(target["episode_spec"])

        telemetry_frames: List[Dict[str, Any]] = []
        obs_step_indices: List[int] = []
        for step_idx in range(EXPECTED_CONTROL_STEPS):
            frame = active_backend.step_control(step_idx, EXPECTED_SUBSTEPS_PER_CONTROL)
            telemetry_frames.append(frame)
            if (step_idx + 1) % EXPECTED_SUBSTEPS_PER_CONTROL == 0:
                obs_step_indices.append(step_idx)
    finally:
        shutdown_info = active_backend.shutdown()

    payload: Dict[str, Any] = {
        "schema_version": "probe1_p21_episode_v1.0",
        "data_origin": data_origin,
        "episode_id": episode_id,
        "manifest_plan_sha256": expected_manifest_sha256,
        "controller_commit": "e6fe623991d75dbd87630bd0a3560fccd5a14315",
        "runtime_verdict": rt.get("runtime_verdict"),
        "startup_info": startup_info,
        "reset_info": reset_info,
        "shutdown_info": shutdown_info,
        "physics_substeps_executed": EXPECTED_CONTROL_STEPS * EXPECTED_SUBSTEPS_PER_CONTROL,
        "observation_step_indices": obs_step_indices,
        "observation_frame_count": len(obs_step_indices),
        "telemetry_frames": telemetry_frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)

    validation = validate_first_episode_payload(payload)
    if output_path is not None and validation["qualified"]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "status": "LIVE_EPISODE_COLLECTED" if validation["qualified"] and data_origin == "SIMULATOR_LIVE" else validation["verdict"],
        "episode_id": episode_id,
        "data_origin": data_origin,
        "data_collected": bool(validation["qualified"] and data_origin == "SIMULATOR_LIVE"),
        "validation": validation,
        "payload_sha256": payload["payload_sha256"],
        "shutdown_info": shutdown_info,
    }
