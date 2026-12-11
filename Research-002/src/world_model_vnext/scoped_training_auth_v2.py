"""Separate, fail-closed scoped offline training authorization for HCTT-256 Experiment 2.

Completely independent of Experiment 1 (`scoped_training_auth.py`).
Initial status is strictly `PENDING_HUMAN_APPROVAL`.

Security / Identity Note:
- `spec_sha256` and `integrity_sha256` are SHA-256 tamper-detection digests over
  canonical JSON fields; they are NOT cryptographic digital signatures.
- `approver_identity` is an unauthenticated operator text field and does NOT
  cryptographically prove a real GitHub or OS user identity. Explicit human
  approval in the artifact is still required, but identity provenance relies on
  repository/PR review controls rather than asymmetric key signatures.
- Stale Lock Policy: `mark_authorization_v2_consumed()` uses an exclusive
  `*.consume.lock` file (`O_CREAT | O_EXCL`). A pre-existing lock file is NEVER
  automatically deleted because it may belong to an active competing consumer;
  an operator must manually inspect and clear a stale lock after a crash.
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

SCOPED_EXP3A_AUTHORIZATION_ID = "AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02"
SCOPED_EXP3A_EXPERIMENT_ID = "hctt256_stage3_exp3a_unit_invariant_state_scaling_v2"
SCOPED_EXP3A_OBJECTIVE_VERSION = "hctt256_objective_v2.1_exp3a_unit_invariant_proposal"
SCOPED_EXP3A_NORM_SCHEMA_VERSION = "hctt256_train_only_norm_v1.4_unit_invariant_state"
SCOPED_EXP3A_OUTPUT_DIR = "Research-002/experiments/hctt256_third_training/runs/exp3a_v2"
SCOPED_EXP3A_CHECKPOINT_DIR = "Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2"

SCOPED_EXP3B_AUTHORIZATION_ID = "AUTH-HCTT256-STAGE3-EXP3B-CONSERVATIVE-LR-01"
SCOPED_EXP3B_EXPERIMENT_ID = "hctt256_stage3_exp3b_conservative_lr_v1"
SCOPED_EXP3B_OUTPUT_DIR = "Research-002/experiments/hctt256_fourth_training/runs/exp3b_v1"
SCOPED_EXP3B_CHECKPOINT_DIR = "Research-002/experiments/hctt256_fourth_training/checkpoints/exp3b_v1"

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


_V2_RESUME_SPEC_FIELDS = (
    "authorization_id",
    "experiment_id",
    "model_identifier",
    "original_authorization_id",
    "original_authorization_integrity_sha256",
    "resume_checkpoint_sha256",
    "source_best_checkpoint_sha256",
    "candidate_config_sha256",
    "resolved_runtime_config_sha256",
    "resume_compatibility_sha256",
    "objective_version",
    "objective_v2_sha256",
    "task_sampler_version",
    "normalization_schema_version",
    "train_split_sha256",
    "val_split_sha256",
    "start_epoch",
    "max_epochs",
    "remaining_epochs",
    "global_step",
    "batch_size",
    "seed",
    "resume_mode",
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


def compute_v2_resume_spec_sha256(artifact: Dict[str, Any]) -> str:
    return _canonical_sha256({k: artifact[k] for k in _V2_RESUME_SPEC_FIELDS if k in artifact})


def compute_v2_integrity_sha256(artifact: Dict[str, Any]) -> str:
    return _canonical_sha256({k: v for k, v in artifact.items() if k != "integrity_sha256"})


compute_v2_resume_integrity_sha256 = compute_v2_integrity_sha256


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


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _validate_v2_artifact_envelope(
    artifact: Dict[str, Any],
    *,
    now_utc: Optional[datetime] = None,
    resume_mode: bool = False,
) -> None:
    expected_spec = compute_v2_resume_spec_sha256(artifact) if resume_mode else compute_v2_spec_sha256(artifact)
    if artifact.get("spec_sha256") != expected_spec:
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


def _verify_scoped_fresh_authorization_impl(
    auth_artifact_path: Optional[Path | str],
    *,
    expected_authorization_id: str,
    label: str,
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
    candidate_config_sha256: Optional[str],
    objective_version: str,
    task_sampler_version: str,
    normalization_schema_version: str,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    if TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0:
        raise TrainingAuthorizationError(
            f"Scoped {label} authorization requires TRAINING_PERMITTED == 0 and EXECUTION_AUTHORIZED == 0 "
            f"(got TRAINING_PERMITTED={TRAINING_PERMITTED}, EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED})."
        )
    if not _is_valid_sha256_hex(candidate_config_sha256):
        raise TrainingAuthorizationError(
            f"{label} requires a valid 64-hex candidate_config_sha256, got {candidate_config_sha256!r}."
        )
    if auth_artifact_path is None:
        raise TrainingAuthorizationError(
            f"{label} training blocked: TRAINING_PERMITTED={TRAINING_PERMITTED}, "
            f"EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED}, and no v2 authorization artifact was provided."
        )

    path = Path(auth_artifact_path)
    if not path.is_file():
        raise TrainingAuthorizationError(f"{label} authorization artifact not found: {path}")

    artifact = json.loads(path.read_text(encoding="utf-8"))
    if bool(artifact.get("resume_mode", False)) or "resume_checkpoint_sha256" in artifact:
        raise TrainingAuthorizationError(
            "Cross-mode violation: resume authorization artifact cannot be used for fresh training."
        )
    _validate_v2_artifact_envelope(artifact, now_utc=now_utc, resume_mode=False)

    cand_sha = artifact.get("candidate_config_sha256")
    if not _is_valid_sha256_hex(cand_sha):
        raise TrainingAuthorizationError(f"{label} authorization missing valid candidate_config_sha256.")

    checks = [
        ("authorization_id", artifact.get("authorization_id"), expected_authorization_id),
        ("experiment_id", artifact.get("experiment_id"), experiment_id),
        ("model_identifier", artifact.get("model_identifier"), model_identifier),
        ("candidate_config_sha256", cand_sha, candidate_config_sha256),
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

    for name, val, expected in checks:
        if val != expected:
            raise TrainingAuthorizationError(f"{label} authorization mismatch for '{name}': {val!r} != {expected!r}")

    if epochs < 1 or epochs > int(artifact.get("max_epochs", -1)):
        raise TrainingAuthorizationError(f"Requested epochs={epochs} exceeds max_epochs={artifact.get('max_epochs')}")
    if batch_size != int(artifact.get("batch_size", -1)):
        raise TrainingAuthorizationError(f"{label} authorization batch_size mismatch.")
    if seed != int(artifact.get("seed", -1)):
        raise TrainingAuthorizationError(f"{label} authorization seed mismatch.")

    return artifact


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
    return _verify_scoped_fresh_authorization_impl(
        auth_artifact_path,
        expected_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
        label="Experiment 2",
        experiment_id=experiment_id,
        model_identifier=model_identifier,
        resolved_runtime_config_sha256=resolved_runtime_config_sha256,
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        train_split_sha256=train_split_sha256,
        val_split_sha256=val_split_sha256,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        objective_sha256=objective_sha256,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        entry_point=entry_point,
        candidate_config_sha256=candidate_config_sha256,
        objective_version=objective_version,
        task_sampler_version=task_sampler_version,
        normalization_schema_version=normalization_schema_version,
        now_utc=now_utc,
    )


def generate_pending_authorization_exp3a(
    *,
    candidate_config_sha256: str,
    resolved_runtime_config_sha256: str,
    objective_v2_sha256: str,
    parent_checkpoint_sha256: str = SCOPED_V2_PARENT_CKPT_SHA256,
    train_split_sha256: str = SCOPED_V2_TRAIN_SPLIT_SHA256,
    val_split_sha256: str = SCOPED_V2_VAL_SPLIT_SHA256,
    output_dir: str = SCOPED_EXP3A_OUTPUT_DIR,
    checkpoint_dir: str = SCOPED_EXP3A_CHECKPOINT_DIR,
    permitted_entry_point: str = SCOPED_V2_ENTRY_POINT,
    created_at_utc: Optional[datetime] = None,
    expires_days: int = 7,
    output_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Generates a new unapproved (`PENDING_HUMAN_APPROVAL`) Experiment 3A authorization artifact."""
    for fname, fval in (
        ("candidate_config_sha256", candidate_config_sha256),
        ("resolved_runtime_config_sha256", resolved_runtime_config_sha256),
        ("objective_v2_sha256", objective_v2_sha256),
        ("parent_checkpoint_sha256", parent_checkpoint_sha256),
        ("train_split_sha256", train_split_sha256),
        ("val_split_sha256", val_split_sha256),
    ):
        if not _is_valid_sha256_hex(fval):
            raise TrainingAuthorizationError(f"Exp 3A authorization generator requires valid 64-hex {fname}.")
    if expires_days < 1:
        raise TrainingAuthorizationError("expires_days must be >= 1.")

    from datetime import timedelta

    now = (created_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires = now + timedelta(days=int(expires_days))
    artifact: Dict[str, Any] = {
        "authorization_id": SCOPED_EXP3A_AUTHORIZATION_ID,
        "experiment_id": SCOPED_EXP3A_EXPERIMENT_ID,
        "model_identifier": SCOPED_V2_MODEL_IDENTIFIER,
        "candidate_config_sha256": candidate_config_sha256,
        "resolved_runtime_config_sha256": resolved_runtime_config_sha256,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "train_split_sha256": train_split_sha256,
        "val_split_sha256": val_split_sha256,
        "max_epochs": SCOPED_V2_MAX_EPOCHS,
        "batch_size": SCOPED_V2_BATCH_SIZE,
        "seed": SCOPED_V2_SEED,
        "objective_version": SCOPED_EXP3A_OBJECTIVE_VERSION,
        "objective_v2_sha256": objective_v2_sha256,
        "task_sampler_version": SCOPED_V2_SAMPLER_VERSION,
        "normalization_schema_version": SCOPED_EXP3A_NORM_SCHEMA_VERSION,
        "output_dir": output_dir.replace("\\", "/"),
        "checkpoint_dir": checkpoint_dir.replace("\\", "/"),
        "permitted_entry_point": permitted_entry_point.replace("\\", "/"),
        "approval_status": PENDING_STATUS,
        "approver_identity": None,
        "created_at_utc": now.isoformat().replace("+00:00", "Z"),
        "expires_at_utc": expires.isoformat().replace("+00:00", "Z"),
        "single_run_only": True,
        "consumed": False,
        "consumed_at_utc": None,
    }
    artifact["spec_sha256"] = compute_v2_spec_sha256(artifact)
    artifact["integrity_sha256"] = compute_v2_integrity_sha256(artifact)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def validate_pending_authorization_exp3a_structure(auth_artifact_path: Path | str) -> Dict[str, Any]:
    """Validates structure and SHA-256 digests of a pending Experiment 3A authorization artifact."""
    artifact = json.loads(Path(auth_artifact_path).read_text(encoding="utf-8"))
    if artifact.get("spec_sha256") != compute_v2_spec_sha256(artifact):
        raise TrainingAuthorizationError("Exp 3A pending authorization spec_sha256 mismatch.")
    if artifact.get("integrity_sha256") != compute_v2_integrity_sha256(artifact):
        raise TrainingAuthorizationError("Exp 3A pending authorization integrity_sha256 mismatch.")
    if artifact.get("approval_status") != PENDING_STATUS:
        raise TrainingAuthorizationError(
            f"Expected {PENDING_STATUS}, got {artifact.get('approval_status')!r}."
        )
    if artifact.get("approver_identity") is not None or bool(artifact.get("consumed", True)):
        raise TrainingAuthorizationError("Pending Exp 3A authorization must have approver_identity=None and consumed=False.")
    if artifact.get("authorization_id") != SCOPED_EXP3A_AUTHORIZATION_ID:
        raise TrainingAuthorizationError("Pending Exp 3A authorization_id mismatch.")
    if artifact.get("experiment_id") != SCOPED_EXP3A_EXPERIMENT_ID:
        raise TrainingAuthorizationError("Pending Exp 3A experiment_id mismatch.")
    if artifact.get("normalization_schema_version") != SCOPED_EXP3A_NORM_SCHEMA_VERSION:
        raise TrainingAuthorizationError("Pending Exp 3A normalization_schema_version mismatch.")
    return artifact


def verify_scoped_training_authorization_exp3a(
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
    candidate_config_sha256: Optional[str],
    objective_version: str = SCOPED_EXP3A_OBJECTIVE_VERSION,
    task_sampler_version: str = SCOPED_V2_SAMPLER_VERSION,
    normalization_schema_version: str = SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verifies Experiment 3A scoped offline training authorization artifact (fail-closed)."""
    if experiment_id != SCOPED_EXP3A_EXPERIMENT_ID:
        raise TrainingAuthorizationError(
            f"Experiment 3A verifier rejected unexpected experiment_id={experiment_id!r}."
        )
    if normalization_schema_version != SCOPED_EXP3A_NORM_SCHEMA_VERSION:
        raise TrainingAuthorizationError(
            f"Experiment 3A verifier rejected unexpected normalization_schema_version={normalization_schema_version!r}."
        )
    if output_dir.replace("\\", "/") != SCOPED_EXP3A_OUTPUT_DIR or checkpoint_dir.replace("\\", "/") != SCOPED_EXP3A_CHECKPOINT_DIR:
        raise TrainingAuthorizationError("Experiment 3A verifier rejected non-isolated output/checkpoint directory.")
    if batch_size != SCOPED_V2_BATCH_SIZE or seed != SCOPED_V2_SEED or epochs > SCOPED_V2_MAX_EPOCHS:
        raise TrainingAuthorizationError("Experiment 3A verifier rejected schedule mismatch.")
    return _verify_scoped_fresh_authorization_impl(
        auth_artifact_path,
        expected_authorization_id=SCOPED_EXP3A_AUTHORIZATION_ID,
        label="Experiment 3A",
        experiment_id=SCOPED_EXP3A_EXPERIMENT_ID,
        model_identifier=model_identifier,
        resolved_runtime_config_sha256=resolved_runtime_config_sha256,
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        train_split_sha256=train_split_sha256,
        val_split_sha256=val_split_sha256,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        objective_sha256=objective_sha256,
        output_dir=SCOPED_EXP3A_OUTPUT_DIR,
        checkpoint_dir=SCOPED_EXP3A_CHECKPOINT_DIR,
        entry_point=entry_point,
        candidate_config_sha256=candidate_config_sha256,
        objective_version=objective_version,
        task_sampler_version=task_sampler_version,
        normalization_schema_version=SCOPED_EXP3A_NORM_SCHEMA_VERSION,
        now_utc=now_utc,
    )


def generate_pending_authorization_exp3b(
    *,
    candidate_config_sha256: str,
    resolved_runtime_config_sha256: str,
    objective_v2_sha256: str,
    parent_checkpoint_sha256: str = SCOPED_V2_PARENT_CKPT_SHA256,
    train_split_sha256: str = SCOPED_V2_TRAIN_SPLIT_SHA256,
    val_split_sha256: str = SCOPED_V2_VAL_SPLIT_SHA256,
    output_dir: str = SCOPED_EXP3B_OUTPUT_DIR,
    checkpoint_dir: str = SCOPED_EXP3B_CHECKPOINT_DIR,
    permitted_entry_point: str = SCOPED_V2_ENTRY_POINT,
    created_at_utc: Optional[datetime] = None,
    expires_days: int = 7,
    output_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Generates a new unapproved (`PENDING_HUMAN_APPROVAL`) Experiment 3B authorization artifact."""
    for fname, fval in (
        ("candidate_config_sha256", candidate_config_sha256),
        ("resolved_runtime_config_sha256", resolved_runtime_config_sha256),
        ("objective_v2_sha256", objective_v2_sha256),
        ("parent_checkpoint_sha256", parent_checkpoint_sha256),
        ("train_split_sha256", train_split_sha256),
        ("val_split_sha256", val_split_sha256),
    ):
        if not _is_valid_sha256_hex(fval):
            raise TrainingAuthorizationError(f"Exp 3B authorization generator requires valid 64-hex {fname}.")
    if expires_days < 1:
        raise TrainingAuthorizationError("expires_days must be >= 1.")

    from datetime import timedelta

    now = (created_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires = now + timedelta(days=int(expires_days))
    artifact: Dict[str, Any] = {
        "authorization_id": SCOPED_EXP3B_AUTHORIZATION_ID,
        "experiment_id": SCOPED_EXP3B_EXPERIMENT_ID,
        "model_identifier": SCOPED_V2_MODEL_IDENTIFIER,
        "candidate_config_sha256": candidate_config_sha256,
        "resolved_runtime_config_sha256": resolved_runtime_config_sha256,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "train_split_sha256": train_split_sha256,
        "val_split_sha256": val_split_sha256,
        "max_epochs": SCOPED_V2_MAX_EPOCHS,
        "batch_size": SCOPED_V2_BATCH_SIZE,
        "seed": SCOPED_V2_SEED,
        "objective_version": SCOPED_EXP3A_OBJECTIVE_VERSION,
        "objective_v2_sha256": objective_v2_sha256,
        "task_sampler_version": SCOPED_V2_SAMPLER_VERSION,
        "normalization_schema_version": SCOPED_EXP3A_NORM_SCHEMA_VERSION,
        "output_dir": output_dir.replace("\\", "/"),
        "checkpoint_dir": checkpoint_dir.replace("\\", "/"),
        "permitted_entry_point": permitted_entry_point.replace("\\", "/"),
        "approval_status": PENDING_STATUS,
        "approver_identity": None,
        "created_at_utc": now.isoformat().replace("+00:00", "Z"),
        "expires_at_utc": expires.isoformat().replace("+00:00", "Z"),
        "single_run_only": True,
        "consumed": False,
        "consumed_at_utc": None,
    }
    artifact["spec_sha256"] = compute_v2_spec_sha256(artifact)
    artifact["integrity_sha256"] = compute_v2_integrity_sha256(artifact)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def verify_scoped_training_authorization_exp3b(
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
    candidate_config_sha256: Optional[str],
    objective_version: str = SCOPED_EXP3A_OBJECTIVE_VERSION,
    task_sampler_version: str = SCOPED_V2_SAMPLER_VERSION,
    normalization_schema_version: str = SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verifies Experiment 3B scoped offline training authorization artifact (fail-closed)."""
    if experiment_id != SCOPED_EXP3B_EXPERIMENT_ID:
        raise TrainingAuthorizationError(
            f"Experiment 3B verifier rejected unexpected experiment_id={experiment_id!r}."
        )
    if normalization_schema_version != SCOPED_EXP3A_NORM_SCHEMA_VERSION:
        raise TrainingAuthorizationError(
            f"Experiment 3B verifier rejected unexpected normalization_schema_version={normalization_schema_version!r}."
        )
    if output_dir.replace("\\", "/") != SCOPED_EXP3B_OUTPUT_DIR or checkpoint_dir.replace("\\", "/") != SCOPED_EXP3B_CHECKPOINT_DIR:
        raise TrainingAuthorizationError("Experiment 3B verifier rejected non-isolated output/checkpoint directory.")
    if batch_size != SCOPED_V2_BATCH_SIZE or seed != SCOPED_V2_SEED or epochs > SCOPED_V2_MAX_EPOCHS:
        raise TrainingAuthorizationError("Experiment 3B verifier rejected schedule mismatch.")
    return _verify_scoped_fresh_authorization_impl(
        auth_artifact_path,
        expected_authorization_id=SCOPED_EXP3B_AUTHORIZATION_ID,
        label="Experiment 3B",
        experiment_id=SCOPED_EXP3B_EXPERIMENT_ID,
        model_identifier=model_identifier,
        resolved_runtime_config_sha256=resolved_runtime_config_sha256,
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        train_split_sha256=train_split_sha256,
        val_split_sha256=val_split_sha256,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        objective_sha256=objective_sha256,
        output_dir=SCOPED_EXP3B_OUTPUT_DIR,
        checkpoint_dir=SCOPED_EXP3B_CHECKPOINT_DIR,
        entry_point=entry_point,
        candidate_config_sha256=candidate_config_sha256,
        objective_version=objective_version,
        task_sampler_version=task_sampler_version,
        normalization_schema_version=SCOPED_EXP3A_NORM_SCHEMA_VERSION,
        now_utc=now_utc,
    )


def mark_authorization_v2_consumed(
    auth_artifact_path: Path | str,
    *,
    expected_spec_sha256: str,
    expected_integrity_sha256: str,
    now_utc: Optional[datetime] = None,
) -> Path:
    """Atomically marks a single-run v2 authorization artifact as consumed with TOCTOU checks.

    Requires `expected_spec_sha256` and `expected_integrity_sha256` captured from initial
    verification before acquiring the exclusive lock; no fallback is permitted.

    A pre-existing `*.consume.lock` file is never automatically deleted because it may belong
    to an active competing consumer; stale locks after process crashes require manual cleanup.
    """
    if not _is_valid_sha256_hex(expected_spec_sha256):
        raise TrainingAuthorizationError(
            f"Consumption requires a valid 64-hex expected_spec_sha256, got {expected_spec_sha256!r}."
        )
    if not _is_valid_sha256_hex(expected_integrity_sha256):
        raise TrainingAuthorizationError(
            f"Consumption requires a valid 64-hex expected_integrity_sha256, got {expected_integrity_sha256!r}."
        )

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
        is_resume = bool(artifact.get("resume_mode", False))
        _validate_v2_artifact_envelope(artifact, now_utc=now_utc, resume_mode=is_resume)
        if artifact.get("spec_sha256") != expected_spec_sha256:
            raise TrainingAuthorizationError(
                "TOCTOU violation: authorization spec_sha256 changed between verification and consumption."
            )
        if artifact.get("integrity_sha256") != expected_integrity_sha256:
            raise TrainingAuthorizationError(
                "TOCTOU violation: authorization integrity_sha256 changed between verification and consumption."
            )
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


def _validate_distinct_resume_authorization_id(
    authorization_id: Any,
    original_authorization_id: str,
) -> str:
    if not isinstance(authorization_id, str) or not authorization_id.strip():
        raise TrainingAuthorizationError("Resume authorization_id must be a non-empty, non-whitespace string.")
    norm_id = authorization_id.strip()
    if norm_id != authorization_id or norm_id in (original_authorization_id, SCOPED_V2_AUTHORIZATION_ID):
        raise TrainingAuthorizationError(
            f"Resume authorization_id {authorization_id!r} must be clean and distinct from original authorization."
        )
    return norm_id


def generate_pending_resume_authorization_v2(
    *,
    authorization_id: str,
    experiment_id: str,
    model_identifier: str,
    original_authorization_id: str,
    original_authorization_integrity_sha256: str,
    resume_checkpoint_sha256: str,
    source_best_checkpoint_sha256: str,
    candidate_config_sha256: str,
    resolved_runtime_config_sha256: str,
    resume_compatibility_sha256: str,
    objective_version: str,
    objective_v2_sha256: str,
    task_sampler_version: str,
    normalization_schema_version: str,
    train_split_sha256: str,
    val_split_sha256: str,
    start_epoch: int,
    max_epochs: int,
    global_step: int,
    batch_size: int,
    seed: int,
    output_dir: str,
    checkpoint_dir: str,
    permitted_entry_point: str = SCOPED_V2_ENTRY_POINT,
    created_at_utc: Optional[datetime] = None,
    expires_days: int = 7,
    output_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Generates a new unapproved (`PENDING_HUMAN_APPROVAL`) resume authorization artifact."""
    _validate_distinct_resume_authorization_id(authorization_id, original_authorization_id)
    for fname, fval in (
        ("original_authorization_integrity_sha256", original_authorization_integrity_sha256),
        ("resume_checkpoint_sha256", resume_checkpoint_sha256),
        ("source_best_checkpoint_sha256", source_best_checkpoint_sha256),
        ("candidate_config_sha256", candidate_config_sha256),
        ("resolved_runtime_config_sha256", resolved_runtime_config_sha256),
        ("resume_compatibility_sha256", resume_compatibility_sha256),
        ("objective_v2_sha256", objective_v2_sha256),
        ("train_split_sha256", train_split_sha256),
        ("val_split_sha256", val_split_sha256),
    ):
        if not _is_valid_sha256_hex(fval):
            raise TrainingAuthorizationError(f"Resume authorization generator requires valid 64-hex {fname}.")
    if start_epoch < 1 or start_epoch >= max_epochs:
        raise TrainingAuthorizationError(
            f"Resume requires 1 <= start_epoch < max_epochs (got start_epoch={start_epoch}, max_epochs={max_epochs})."
        )
    if global_step < 1 or batch_size < 1 or expires_days < 1:
        raise TrainingAuthorizationError("global_step, batch_size, and expires_days must be >= 1.")

    from datetime import timedelta

    now = (created_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires = now + timedelta(days=int(expires_days))
    artifact: Dict[str, Any] = {
        "authorization_id": authorization_id,
        "experiment_id": experiment_id,
        "model_identifier": model_identifier,
        "original_authorization_id": original_authorization_id,
        "original_authorization_integrity_sha256": original_authorization_integrity_sha256,
        "resume_checkpoint_sha256": resume_checkpoint_sha256,
        "source_best_checkpoint_sha256": source_best_checkpoint_sha256,
        "candidate_config_sha256": candidate_config_sha256,
        "resolved_runtime_config_sha256": resolved_runtime_config_sha256,
        "resume_compatibility_sha256": resume_compatibility_sha256,
        "objective_version": objective_version,
        "objective_v2_sha256": objective_v2_sha256,
        "task_sampler_version": task_sampler_version,
        "normalization_schema_version": normalization_schema_version,
        "train_split_sha256": train_split_sha256,
        "val_split_sha256": val_split_sha256,
        "start_epoch": int(start_epoch),
        "max_epochs": int(max_epochs),
        "remaining_epochs": int(max_epochs) - int(start_epoch),
        "global_step": int(global_step),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "resume_mode": True,
        "output_dir": output_dir.replace("\\", "/"),
        "checkpoint_dir": checkpoint_dir.replace("\\", "/"),
        "permitted_entry_point": permitted_entry_point.replace("\\", "/"),
        "approval_status": PENDING_STATUS,
        "approver_identity": None,
        "created_at_utc": now.isoformat().replace("+00:00", "Z"),
        "expires_at_utc": expires.isoformat().replace("+00:00", "Z"),
        "single_run_only": True,
        "consumed": False,
        "consumed_at_utc": None,
    }
    artifact["spec_sha256"] = compute_v2_resume_spec_sha256(artifact)
    artifact["integrity_sha256"] = compute_v2_resume_integrity_sha256(artifact)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def verify_scoped_resume_authorization_v2(
    auth_artifact_path: Optional[Path | str],
    *,
    experiment_id: str,
    model_identifier: str,
    original_authorization_id: str,
    original_authorization_integrity_sha256: str,
    resume_checkpoint_sha256: str,
    source_best_checkpoint_sha256: str,
    candidate_config_sha256: str,
    resolved_runtime_config_sha256: Optional[str] = None,
    resume_compatibility_sha256: str,
    objective_version: str,
    objective_sha256: str,
    task_sampler_version: str,
    normalization_schema_version: str,
    train_split_sha256: str,
    val_split_sha256: str,
    start_epoch: Optional[int] = None,
    max_epochs: int,
    global_step: Optional[int] = None,
    batch_size: int,
    seed: int,
    output_dir: str,
    checkpoint_dir: str,
    entry_point: Optional[str],
    original_auth_artifact_path: Optional[Path | str] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verifies Experiment 2 scoped offline RESUME authorization artifact (fail-closed)."""
    if TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0:
        raise TrainingAuthorizationError(
            f"Scoped v2 resume authorization requires TRAINING_PERMITTED == 0 and EXECUTION_AUTHORIZED == 0 "
            f"(got TRAINING_PERMITTED={TRAINING_PERMITTED}, EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED})."
        )
    req_hashes = [
        ("original_authorization_integrity_sha256", original_authorization_integrity_sha256),
        ("resume_checkpoint_sha256", resume_checkpoint_sha256),
        ("source_best_checkpoint_sha256", source_best_checkpoint_sha256),
        ("candidate_config_sha256", candidate_config_sha256),
        ("resume_compatibility_sha256", resume_compatibility_sha256),
        ("objective_sha256", objective_sha256),
    ]
    if resolved_runtime_config_sha256 is not None:
        req_hashes.append(("resolved_runtime_config_sha256", resolved_runtime_config_sha256))
    for fname, fval in req_hashes:
        if not _is_valid_sha256_hex(fval):
            raise TrainingAuthorizationError(f"Resume requires a valid 64-hex {fname}, got {fval!r}.")

    if auth_artifact_path is None:
        raise TrainingAuthorizationError("Experiment 2 resume blocked: no resume authorization artifact provided.")
    path = Path(auth_artifact_path)
    if not path.is_file():
        raise TrainingAuthorizationError(f"Experiment 2 resume authorization artifact not found: {path}")

    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("resume_mode") is not True or "resume_checkpoint_sha256" not in artifact:
        raise TrainingAuthorizationError(
            "Cross-mode violation: fresh-training authorization artifact cannot be used for resume."
        )
    _validate_v2_artifact_envelope(artifact, now_utc=now_utc, resume_mode=True)

    _validate_distinct_resume_authorization_id(artifact.get("authorization_id"), original_authorization_id)

    if original_auth_artifact_path is not None:
        orig_p = Path(original_auth_artifact_path)
        if not orig_p.is_file():
            raise TrainingAuthorizationError(f"Original consumed authorization artifact not found: {orig_p}")
        orig_art = json.loads(orig_p.read_text(encoding="utf-8"))
        if orig_art.get("authorization_id") != original_authorization_id:
            raise TrainingAuthorizationError("Original authorization_id mismatch against original artifact.")
        if orig_art.get("approval_status") != APPROVED_STATUS:
            raise TrainingAuthorizationError("Original authorization must have approval_status == APPROVED.")
        if orig_art.get("consumed") is not True:
            raise TrainingAuthorizationError("Original authorization must already be consumed before resuming.")
        recomputed_orig_spec = compute_v2_spec_sha256(orig_art)
        if orig_art.get("spec_sha256") != recomputed_orig_spec:
            raise TrainingAuthorizationError("Original authorization spec_sha256 integrity check failed.")
        recomputed_orig_integrity = compute_v2_integrity_sha256(orig_art)
        if orig_art.get("integrity_sha256") != recomputed_orig_integrity:
            raise TrainingAuthorizationError("Original authorization integrity_sha256 integrity check failed.")
        if recomputed_orig_integrity != original_authorization_integrity_sha256:
            raise TrainingAuthorizationError(
                "Original authorization recomputed integrity_sha256 mismatch against resume authorization."
            )

    art_start_epoch = int(artifact.get("start_epoch", -1))
    if art_start_epoch < 1 or art_start_epoch >= int(max_epochs):
        raise TrainingAuthorizationError(
            f"Resume authorization start_epoch={art_start_epoch} invalid for max_epochs={max_epochs}."
        )
    art_global_step = int(artifact.get("global_step", -1))
    if art_global_step < 1:
        raise TrainingAuthorizationError(f"Resume authorization global_step={art_global_step} must be >= 1.")
    if not _is_valid_sha256_hex(artifact.get("resolved_runtime_config_sha256")):
        raise TrainingAuthorizationError("Resume authorization missing valid 64-hex resolved_runtime_config_sha256.")

    expected_start = int(start_epoch) if start_epoch is not None else art_start_epoch
    expected_step = int(global_step) if global_step is not None else art_global_step
    expected_remaining = int(max_epochs) - expected_start
    checks = [
        ("experiment_id", artifact.get("experiment_id"), experiment_id),
        ("model_identifier", artifact.get("model_identifier"), model_identifier),
        ("original_authorization_id", artifact.get("original_authorization_id"), original_authorization_id),
        (
            "original_authorization_integrity_sha256",
            artifact.get("original_authorization_integrity_sha256"),
            original_authorization_integrity_sha256,
        ),
        ("resume_checkpoint_sha256", artifact.get("resume_checkpoint_sha256"), resume_checkpoint_sha256),
        ("source_best_checkpoint_sha256", artifact.get("source_best_checkpoint_sha256"), source_best_checkpoint_sha256),
        ("candidate_config_sha256", artifact.get("candidate_config_sha256"), candidate_config_sha256),
        ("resume_compatibility_sha256", artifact.get("resume_compatibility_sha256"), resume_compatibility_sha256),
        ("objective_version", artifact.get("objective_version"), objective_version),
        ("objective_v2_sha256", artifact.get("objective_v2_sha256"), objective_sha256),
        ("task_sampler_version", artifact.get("task_sampler_version"), task_sampler_version),
        ("normalization_schema_version", artifact.get("normalization_schema_version"), normalization_schema_version),
        ("train_split_sha256", artifact.get("train_split_sha256"), train_split_sha256),
        ("val_split_sha256", artifact.get("val_split_sha256"), val_split_sha256),
        ("start_epoch", art_start_epoch, expected_start),
        ("max_epochs", int(artifact.get("max_epochs", -1)), int(max_epochs)),
        ("remaining_epochs", int(artifact.get("remaining_epochs", -1)), expected_remaining),
        ("global_step", art_global_step, expected_step),
        ("batch_size", int(artifact.get("batch_size", -1)), int(batch_size)),
        ("seed", int(artifact.get("seed", -1)), int(seed)),
        ("output_dir", artifact.get("output_dir"), output_dir.replace("\\", "/")),
        ("checkpoint_dir", artifact.get("checkpoint_dir"), checkpoint_dir.replace("\\", "/")),
        ("permitted_entry_point", artifact.get("permitted_entry_point"), (entry_point or "").replace("\\", "/")),
    ]
    if resolved_runtime_config_sha256 is not None:
        checks.append(
            ("resolved_runtime_config_sha256", artifact.get("resolved_runtime_config_sha256"), resolved_runtime_config_sha256)
        )
    for name, val, expected in checks:
        if val != expected:
            raise TrainingAuthorizationError(
                f"Experiment 2 resume authorization mismatch for '{name}': {val!r} != {expected!r}"
            )

    return artifact
