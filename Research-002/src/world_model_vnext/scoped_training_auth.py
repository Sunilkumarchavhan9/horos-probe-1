"""Narrowly scoped, fail-closed offline training authorization for HCTT-256.

Allows human approval of a single, cryptographically pinned offline training
experiment (`hctt256_stage3_first_training_v1`) while keeping global
`TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0`, and keeping all
simulator execution, active probing, dataset generation, and holdout access
strictly prohibited.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .contracts import HCTTArchitectureConfig
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError


SCOPED_AUTHORIZATION_ID = "AUTH-HCTT256-STAGE3-FIRST-TRAINING-V1"
SCOPED_EXPERIMENT_ID = "hctt256_stage3_first_training_v1"
SCOPED_MODEL_IDENTIFIER = "HOROS-WM-vNext-alpha"
SCOPED_CONFIG_SHA256 = "7dcf97249f3ffeaa9855588e9148e14162a6a5d0a7fdaa53debf3770f1f5e11f"
SCOPED_TRAIN_SPLIT_SHA256 = "9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05"
SCOPED_VAL_SPLIT_SHA256 = "abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e"
SCOPED_TRAIN_EPISODES = 700
SCOPED_VAL_EPISODES = 100
SCOPED_MAX_EPOCHS = 40
SCOPED_BATCH_SIZE = 32
SCOPED_SEED = 3402026
SCOPED_ENTRY_POINT = "Research-002/scripts/train_hctt256.py"

PENDING_STATUS = "PENDING_HUMAN_APPROVAL"
APPROVED_STATUS = "APPROVED"

PERMITTED_OPERATIONS = (
    "offline_hctt256_stage3_training",
    "stage3_val_checkpoint_selection",
    "stage3_val_evaluation",
)

PROHIBITED_OPERATIONS = (
    "simulator_step",
    "simulator_rollout",
    "active_probing",
    "controller_execution",
    "dataset_generation",
    "seed_allocation",
    "calib_split_access",
    "test_split_access",
    "final_holdout_access",
    "hardware_deployment",
)

_SPEC_FIELDS = (
    "authorization_id",
    "experiment_id",
    "model_identifier",
    "config_sha256",
    "train_split_sha256",
    "val_split_sha256",
    "train_episodes",
    "val_episodes",
    "max_epochs",
    "batch_size",
    "seed",
    "permitted_entry_point",
    "permitted_operations",
    "prohibited_operations",
    "created_at_utc",
    "expires_at_utc",
    "single_run_only",
)


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def compute_spec_sha256(artifact: Dict[str, Any]) -> str:
    spec_payload = {k: artifact[k] for k in _SPEC_FIELDS if k in artifact}
    return _canonical_sha256(spec_payload)


def compute_integrity_sha256(artifact: Dict[str, Any]) -> str:
    body = {k: v for k, v in artifact.items() if k != "integrity_sha256"}
    return _canonical_sha256(body)


def _parse_utc_iso(ts: Any, field_name: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise TrainingAuthorizationError(f"Authorization field '{field_name}' must be a non-empty ISO-8601 string.")
    norm = ts.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise TrainingAuthorizationError(f"Invalid ISO-8601 timestamp for '{field_name}': {ts!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_entry_point(entry_point: Optional[str]) -> str:
    if not isinstance(entry_point, str) or not entry_point.strip():
        return ""
    return entry_point.strip().replace("\\", "/")


def verify_scoped_training_authorization(
    auth_artifact_path: Optional[Path | str],
    *,
    experiment_id: str,
    model_identifier: str,
    config_sha256: str,
    train_split_sha256: str,
    val_split_sha256: str,
    epochs: int,
    batch_size: int,
    seed: int,
    entry_point: Optional[str],
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verifies a narrowly scoped offline training authorization artifact (fail-closed)."""
    if EXECUTION_AUTHORIZED != 0:
        raise TrainingAuthorizationError(
            f"Scoped offline authorization requires global EXECUTION_AUTHORIZED == 0, got {EXECUTION_AUTHORIZED}"
        )

    if auth_artifact_path is None:
        raise TrainingAuthorizationError(
            f"Training blocked: TRAINING_PERMITTED={TRAINING_PERMITTED}, EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED}, "
            "and no scoped authorization artifact was provided."
        )

    path = Path(auth_artifact_path)
    if not path.is_file():
        raise TrainingAuthorizationError(f"Scoped authorization artifact not found: {path}")

    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TrainingAuthorizationError(f"Failed to parse scoped authorization artifact {path}: {exc}") from exc

    if not isinstance(artifact, dict):
        raise TrainingAuthorizationError("Scoped authorization artifact must be a JSON object.")

    # 1. Integrity verification (immutable spec + full artifact digest)
    if artifact.get("spec_sha256") != compute_spec_sha256(artifact):
        raise TrainingAuthorizationError("Scoped authorization spec_sha256 integrity check failed.")
    if artifact.get("integrity_sha256") != compute_integrity_sha256(artifact):
        raise TrainingAuthorizationError("Scoped authorization integrity_sha256 check failed (artifact modified).")

    # 2. Approval, approver identity, consumption, and expiration
    status = artifact.get("approval_status")
    if status != APPROVED_STATUS:
        raise TrainingAuthorizationError(
            f"Scoped authorization is not approved (approval_status={status!r}, required={APPROVED_STATUS!r})."
        )
    approver = artifact.get("approver_identity")
    if not isinstance(approver, str) or not approver.strip():
        raise TrainingAuthorizationError("Approved authorization must include a non-empty approver_identity.")
    if bool(artifact.get("consumed", True)):
        raise TrainingAuthorizationError("Scoped authorization has already been consumed (single_run_only).")
    if not bool(artifact.get("single_run_only", False)):
        raise TrainingAuthorizationError("Scoped authorization must enforce single_run_only=true.")

    now = now_utc or datetime.now(timezone.utc)
    expires_at = _parse_utc_iso(artifact.get("expires_at_utc"), "expires_at_utc")
    if now >= expires_at:
        raise TrainingAuthorizationError(
            f"Scoped authorization expired at {expires_at.isoformat()} (current={now.isoformat()})."
        )

    # 3. Exact cryptographic binding to the single authorized experiment
    if artifact.get("authorization_id") != SCOPED_AUTHORIZATION_ID:
        raise TrainingAuthorizationError(
            f"Unexpected authorization_id {artifact.get('authorization_id')!r}; expected {SCOPED_AUTHORIZATION_ID!r}."
        )
    if artifact.get("experiment_id") != SCOPED_EXPERIMENT_ID or experiment_id != SCOPED_EXPERIMENT_ID:
        raise TrainingAuthorizationError(
            f"Experiment ID mismatch: artifact={artifact.get('experiment_id')!r}, request={experiment_id!r}."
        )
    if artifact.get("model_identifier") != SCOPED_MODEL_IDENTIFIER or model_identifier != SCOPED_MODEL_IDENTIFIER:
        raise TrainingAuthorizationError(
            f"Model identifier mismatch: artifact={artifact.get('model_identifier')!r}, request={model_identifier!r}."
        )
    if artifact.get("config_sha256") != SCOPED_CONFIG_SHA256 or config_sha256 != SCOPED_CONFIG_SHA256:
        raise TrainingAuthorizationError(
            f"Config SHA-256 mismatch: artifact={artifact.get('config_sha256')!r}, request={config_sha256!r}."
        )
    if artifact.get("train_split_sha256") != SCOPED_TRAIN_SPLIT_SHA256 or train_split_sha256 != SCOPED_TRAIN_SPLIT_SHA256:
        raise TrainingAuthorizationError("Train split SHA-256 mismatch against scoped authorization.")
    if artifact.get("val_split_sha256") != SCOPED_VAL_SPLIT_SHA256 or val_split_sha256 != SCOPED_VAL_SPLIT_SHA256:
        raise TrainingAuthorizationError("Val split SHA-256 mismatch against scoped authorization.")
    if int(artifact.get("train_episodes", -1)) != SCOPED_TRAIN_EPISODES:
        raise TrainingAuthorizationError("train_episodes mismatch against scoped authorization.")
    if int(artifact.get("val_episodes", -1)) != SCOPED_VAL_EPISODES:
        raise TrainingAuthorizationError("val_episodes mismatch against scoped authorization.")

    max_epochs = int(artifact.get("max_epochs", -1))
    if max_epochs != SCOPED_MAX_EPOCHS or epochs < 1 or epochs > max_epochs:
        raise TrainingAuthorizationError(
            f"Requested epochs={epochs} exceeds scoped max_epochs={max_epochs}."
        )
    if int(artifact.get("batch_size", -1)) != SCOPED_BATCH_SIZE or batch_size != SCOPED_BATCH_SIZE:
        raise TrainingAuthorizationError(
            f"Batch size mismatch: artifact={artifact.get('batch_size')}, request={batch_size}."
        )
    if int(artifact.get("seed", -1)) != SCOPED_SEED or seed != SCOPED_SEED:
        raise TrainingAuthorizationError(
            f"Seed mismatch: artifact={artifact.get('seed')}, request={seed}."
        )

    norm_ep = normalize_entry_point(entry_point)
    if artifact.get("permitted_entry_point") != SCOPED_ENTRY_POINT or norm_ep != SCOPED_ENTRY_POINT:
        raise TrainingAuthorizationError(
            f"Entry point {norm_ep!r} is not permitted; required {SCOPED_ENTRY_POINT!r}."
        )

    if tuple(artifact.get("permitted_operations", ())) != PERMITTED_OPERATIONS:
        raise TrainingAuthorizationError("permitted_operations mismatch against scoped policy.")
    if tuple(artifact.get("prohibited_operations", ())) != PROHIBITED_OPERATIONS:
        raise TrainingAuthorizationError("prohibited_operations mismatch against scoped policy.")

    return artifact


def mark_authorization_consumed(
    auth_artifact_path: Path | str,
    *,
    now_utc: Optional[datetime] = None,
) -> Path:
    """Marks a single-run scoped authorization artifact as consumed and updates integrity_sha256."""
    path = Path(auth_artifact_path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    ts = (now_utc or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z")
    artifact["consumed"] = True
    artifact["consumed_at_utc"] = ts
    artifact["integrity_sha256"] = compute_integrity_sha256(artifact)
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path
