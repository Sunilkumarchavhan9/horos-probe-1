"""Phase 2.3M — Fail-closed single-episode execution gate & atomic artifact durability.

Targets exactly one canonical episode (default ``p16_nominal_approach_00``) from the
SHA-256-verified Phase 1.6 pilot manifest. Never runs batches, never triggers training,
never creates checkpoints, and never commits remote Modal volumes automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from probe1_world_model.phase20_sim_runner import (
    DEFAULT_PILOT_MANIFEST_PATH,
    TARGET_EPISODE_ID,
    load_verified_target_episode,
    validate_first_episode_payload,
)
from probe1_world_model.phase21_episode_collector import compute_canonical_payload_sha256

CANONICAL_MANIFEST_SHA256 = "e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1"


@dataclass(frozen=True)
class SingleEpisodeGateConfig:
    """Strict, single-episode-only gate configuration (no batching, no training)."""

    episode_id: str = TARGET_EPISODE_ID
    manifest_path: Path = DEFAULT_PILOT_MANIFEST_PATH
    expected_manifest_sha256: str = CANONICAL_MANIFEST_SHA256
    expected_horizon_steps: int = 400
    owner_authorized: bool = False
    approve_remote_artifact_write: bool = False
    training_permitted: int = 0
    execution_authorized: int = 0

    def validate(self) -> Dict[str, Any]:
        if not self.episode_id or not self.episode_id.strip():
            raise ValueError("episode_id must be non-empty.")
        if self.training_permitted != 0:
            raise PermissionError("TRAINING_PERMITTED must remain 0 in Phase 2.3M.")
        if isinstance(self.expected_horizon_steps, bool) or self.expected_horizon_steps <= 0:
            raise ValueError(f"expected_horizon_steps must be positive int, got {self.expected_horizon_steps!r}.")

        verified = load_verified_target_episode(
            self.manifest_path,
            expected_sha256=self.expected_manifest_sha256,
            episode_id=self.episode_id,
        )
        ep_spec = verified["episode_spec"]
        if int(ep_spec.get("horizon_steps", -1)) != int(self.expected_horizon_steps):
            raise ValueError(
                f"Manifest horizon_steps ({ep_spec.get('horizon_steps')}) != expected ({self.expected_horizon_steps})."
            )
        return verified


def verify_controller_entrypoint(controller: Any) -> str:
    """Verify the real Smoke-25 controller exposes a callable action method (fail closed)."""
    for method_name in ("compute_action", "compute_safe_action"):
        fn = getattr(controller, method_name, None)
        if callable(fn):
            return method_name
    raise RuntimeError(
        f"Controller {type(controller).__name__} exposes neither 'compute_action' nor 'compute_safe_action'."
    )


def write_and_verify_episode_atomically(
    payload: Dict[str, Any],
    target_path: Path,
    *,
    expected_episode_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically serialize, fsync, checksum-verify, publish, and independently re-read one episode.

    Refuses to overwrite an existing episode file (duplicate episode prevention).
    """
    if target_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing episode artifact: {target_path}")
    if target_path.is_dir() or not target_path.name.strip():
        raise ValueError(f"Invalid episode output path: {target_path}")

    exp_ep_id = str(expected_episode_id or payload.get("episode_id") or TARGET_EPISODE_ID)

    canonical_sha = compute_canonical_payload_sha256(payload)
    if payload.get("payload_sha256") is None:
        payload = dict(payload, payload_sha256=canonical_sha)
    elif payload["payload_sha256"] != canonical_sha:
        raise ValueError(
            f"payload_sha256 mismatch before write: declared={payload['payload_sha256']!r}, computed={canonical_sha!r}."
        )

    validation = validate_first_episode_payload(payload, expected_episode_id=exp_ep_id)
    if not validation["qualified"]:
        raise ValueError(f"Episode failed validation before write: {validation['errors']}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        file_sha256 = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    # Independent read-back verification after atomic publish.
    reread_bytes = target_path.read_bytes()
    reread_file_sha = hashlib.sha256(reread_bytes).hexdigest()
    reread_payload = json.loads(reread_bytes.decode("utf-8"))
    reread_validation = validate_first_episode_payload(reread_payload, expected_episode_id=exp_ep_id)
    independently_readable = (
        reread_file_sha == file_sha256
        and reread_payload.get("payload_sha256") == canonical_sha
        and reread_validation["qualified"]
    )
    return {
        "episode_id": payload.get("episode_id"),
        "target_path": str(target_path),
        "payload_sha256": canonical_sha,
        "file_sha256": reread_file_sha,
        "episode_serialized": True,
        "episode_validated": True,
        "episode_persisted": True,
        "episode_independently_readable": independently_readable,
    }


def evaluate_single_episode_authorization(
    cfg: SingleEpisodeGateConfig,
) -> Dict[str, Any]:
    """Fail-closed authorization gate check (never runs simulator or writes remote artifacts)."""
    verified = cfg.validate()
    if not cfg.owner_authorized or cfg.execution_authorized == 0:
        return {
            "status": "EXECUTION_NOT_AUTHORIZED",
            "episode_id": cfg.episode_id,
            "manifest_integrity": verified["manifest_integrity"],
            "episode_spec": verified["episode_spec"],
            "training_permitted": cfg.training_permitted,
            "approve_remote_artifact_write": cfg.approve_remote_artifact_write,
            "data_collected": False,
        }
    return {
        "status": "READY_FOR_SINGLE_EPISODE_EXECUTION",
        "episode_id": cfg.episode_id,
        "manifest_integrity": verified["manifest_integrity"],
        "episode_spec": verified["episode_spec"],
        "training_permitted": cfg.training_permitted,
        "approve_remote_artifact_write": cfg.approve_remote_artifact_write,
        "data_collected": False,
    }
