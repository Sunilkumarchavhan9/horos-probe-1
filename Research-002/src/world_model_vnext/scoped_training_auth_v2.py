"""Separate, fail-closed scoped offline training authorization for HCTT-256 Experiment 2.

Completely independent of Experiment 1 (`scoped_training_auth.py`).
Initial status is strictly `PENDING_HUMAN_APPROVAL`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError


SCOPED_V2_AUTHORIZATION_ID = "AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1"
SCOPED_V2_EXPERIMENT_ID = "hctt256_stage3_exp2_objective_v2_1"
SCOPED_V2_MODEL_IDENTIFIER = "HOROS-WM-vNext-alpha"
SCOPED_V2_PARENT_CKPT_SHA256 = "66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221"
SCOPED_V2_TRAIN_SPLIT_SHA256 = "9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05"
SCOPED_V2_VAL_SPLIT_SHA256 = "abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e"
SCOPED_V2_OBJECTIVE_VERSION = "hctt256_objective_v2.1"
SCOPED_V2_OBJECTIVE_SHA256 = "ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95"
SCOPED_V2_SAMPLER_VERSION = "hctt256_task_balanced_sampler_v1.0"
SCOPED_V2_NORM_SCHEMA_VERSION = "hctt256_train_only_norm_v1.1"
SCOPED_V2_OUTPUT_DIR = "Research-002/experiments/hctt256_second_training/runs/v2_1"
SCOPED_V2_CHECKPOINT_DIR = "Research-002/experiments/hctt256_second_training/checkpoints/v2_1"
SCOPED_V2_ENTRY_POINT = "Research-002/scripts/train_hctt256.py"
SCOPED_V2_MAX_EPOCHS = 40
SCOPED_V2_BATCH_SIZE = 32
SCOPED_V2_SEED = 3402026

PENDING_STATUS = "PENDING_HUMAN_APPROVAL"
APPROVED_STATUS = "APPROVED"

_V2_SPEC_FIELDS = (
    "authorization_id",
    "experiment_id",
    "model_identifier",
    "candidate_config_sha256",
    "resolved_runtime_config_sha256",
    "parent_checkpoint_sha256",
    "train_split_sha256",
    "val_split_sha256",
    "max_epochs",
    "batch_size",
    "seed",
    "objective_version",
    "objective_v2_sha256",
    "task_sampler_version",
    "normalization_schema_version",
    "output_dir",
    "checkpoint_dir",
    "permitted_entry_point",
    "created_at_utc",
    "expires_at_utc",
    "single_run_only",
)


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_v2_spec_sha256(artifact: Dict[str, Any]) -> str:
    return _canonical_sha256({k: artifact[k] for k in _V2_SPEC_FIELDS if k in artifact})


def compute_v2_integrity_sha256(artifact: Dict[str, Any]) -> str:
    return _canonical_sha256({k: v for k, v in artifact.items() if k != "integrity_sha256"})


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


def verify_scoped_training_authorization_v2(
    auth_artifact_path: Optional[Path | str],
    *,
    experiment_id: str,
    model_identifier: str,
    resolved_runtime_config_sha256: str,
    parent_checkpoint_sha256: Optional[str],
    train_split_sha256: str,
    val_split_sha256: str,
    epochs: int,
    batch_size: int,
    seed: int,
    objective_sha256: str,
    output_dir: str,
    checkpoint_dir: str,
    entry_point: Optional[str],
    candidate_config_sha256: Optional[str] = None,
    objective_version: str = SCOPED_V2_OBJECTIVE_VERSION,
    task_sampler_version: str = SCOPED_V2_SAMPLER_VERSION,
    normalization_schema_version: str = SCOPED_V2_NORM_SCHEMA_VERSION,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verifies Experiment 2 scoped offline training authorization artifact (fail-closed)."""
    if EXECUTION_AUTHORIZED != 0:
        raise TrainingAuthorizationError("Scoped v2 authorization requires global EXECUTION_AUTHORIZED == 0")
    if auth_artifact_path is None:
        raise TrainingAuthorizationError(
            f"Experiment 2 training blocked: TRAINING_PERMITTED={TRAINING_PERMITTED}, "
            f"EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED}, and no v2 authorization artifact was provided."
        )

    path = Path(auth_artifact_path)
    if not path.is_file():
        raise TrainingAuthorizationError(f"Experiment 2 authorization artifact not found: {path}")

    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("spec_sha256") != compute_v2_spec_sha256(artifact):
        raise TrainingAuthorizationError("Experiment 2 authorization spec_sha256 integrity check failed.")
    if artifact.get("integrity_sha256") != compute_v2_integrity_sha256(artifact):
        raise TrainingAuthorizationError("Experiment 2 authorization integrity_sha256 check failed.")

    if artifact.get("approval_status") != APPROVED_STATUS:
        raise TrainingAuthorizationError(
            f"Experiment 2 authorization is not approved (status={artifact.get('approval_status')!r})."
        )
    approver = artifact.get("approver_identity")
    if not isinstance(approver, str) or not approver.strip():
        raise TrainingAuthorizationError("Approved Experiment 2 authorization requires approver_identity.")
    if bool(artifact.get("consumed", True)):
        raise TrainingAuthorizationError("Experiment 2 authorization has already been consumed.")
    if not bool(artifact.get("single_run_only", False)):
        raise TrainingAuthorizationError("Experiment 2 authorization must enforce single_run_only=true.")

    now = now_utc or datetime.now(timezone.utc)
    created_dt = _parse_utc_iso(artifact.get("created_at_utc"), "created_at_utc")
    expires_dt = _parse_utc_iso(artifact.get("expires_at_utc"), "expires_at_utc")
    if now < created_dt:
        raise TrainingAuthorizationError("Experiment 2 authorization is not yet active (before created_at_utc).")
    if now >= expires_dt:
        raise TrainingAuthorizationError("Experiment 2 authorization has expired.")

    cand_sha = artifact.get("candidate_config_sha256")
    if not isinstance(cand_sha, str) or len(cand_sha) != 64:
        raise TrainingAuthorizationError("Experiment 2 authorization missing valid candidate_config_sha256.")

    checks = [
        ("authorization_id", artifact.get("authorization_id"), SCOPED_V2_AUTHORIZATION_ID),
        ("experiment_id", artifact.get("experiment_id"), experiment_id),
        ("model_identifier", artifact.get("model_identifier"), model_identifier),
        ("resolved_runtime_config_sha256", artifact.get("resolved_runtime_config_sha256"), resolved_runtime_config_sha256),
        ("parent_checkpoint_sha256", artifact.get("parent_checkpoint_sha256"), parent_checkpoint_sha256),
        ("train_split_sha256", artifact.get("train_split_sha256"), train_split_sha256),
        ("val_split_sha256", artifact.get("val_split_sha256"), val_split_sha256),
        ("objective_version", artifact.get("objective_version"), objective_version),
        ("objective_v2_sha256", artifact.get("objective_v2_sha256"), objective_sha256),
        ("task_sampler_version", artifact.get("task_sampler_version"), task_sampler_version),
        ("normalization_schema_version", artifact.get("normalization_schema_version"), normalization_schema_version),
        ("output_dir", artifact.get("output_dir"), output_dir.replace("\\", "/")),
        ("checkpoint_dir", artifact.get("checkpoint_dir"), checkpoint_dir.replace("\\", "/")),
        ("permitted_entry_point", artifact.get("permitted_entry_point"), (entry_point or "").replace("\\", "/")),
    ]
    if candidate_config_sha256 is not None:
        checks.append(("candidate_config_sha256", cand_sha, candidate_config_sha256))

    for name, val, expected in checks:
        if val != expected:
            raise TrainingAuthorizationError(f"Experiment 2 authorization mismatch for '{name}': {val!r} != {expected!r}")

    if epochs < 1 or epochs > int(artifact.get("max_epochs", -1)):
        raise TrainingAuthorizationError(f"Requested epochs={epochs} exceeds max_epochs={artifact.get('max_epochs')}")
    if batch_size != int(artifact.get("batch_size", -1)):
        raise TrainingAuthorizationError("Experiment 2 authorization batch_size mismatch.")
    if seed != int(artifact.get("seed", -1)):
        raise TrainingAuthorizationError("Experiment 2 authorization seed mismatch.")

    return artifact


def mark_authorization_v2_consumed(
    auth_artifact_path: Path | str,
    *,
    now_utc: Optional[datetime] = None,
) -> Path:
    """Atomically marks a single-run v2 authorization artifact as consumed."""
    path = Path(auth_artifact_path)
    lock_path = path.with_name(f"{path.name}.consume.lock")
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError as exc:
        raise TrainingAuthorizationError(
            f"Concurrent or duplicate consumption detected for authorization: {path}"
        ) from exc

    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if bool(artifact.get("consumed", True)):
            raise TrainingAuthorizationError("Experiment 2 authorization has already been consumed.")
        ts = (now_utc or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z")
        artifact["consumed"] = True
        artifact["consumed_at_utc"] = ts
        artifact["integrity_sha256"] = compute_v2_integrity_sha256(artifact)
        tmp_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)
    return path
