"""Machine-readable security attestation generation and cryptographic evidence anchoring.

Stage 3.7C.6 Attestation Acceptance Hardening & Independent Runtime Verification:
- Explicit separation of test-signing pathway from production acceptance.
- Rejection of public test key and Ed25519-NON_PRODUCTION_TEST_KEY in production acceptance.
- Complete cryptographic binding of schema_version, envelope metadata, and evidence payload.
- Downgrade-resistant verification requiring explicit authorization for legacy records.
- Independent runtime identity consistency checks: strict tier matching, uncompromised UID escalation denial.
- Authoritative quarantine registry verification across NPZ and privileged JSON digests.
- Incomplete quarantine scans fail closed and can never receive clean/verified status.
- Source tree digest and dirty tree detection for unambiguous provenance anchoring.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import uuid

from cryptography.hazmat.primitives.asymmetric import ed25519

import stat
from world_model_vnext.contracts import (
    CANONICAL_QUARANTINE_REGISTRY_PATH,
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_PROTOCOL,
    COMPROMISED_HOLDOUT_STATUS,
    EXPECTED_QUARANTINE_REGISTRY_SHA256,
    CompromisedHoldoutError,
    ContractViolationError,
    HoldoutIneligibleError,
    QuarantineRegistryCorruptedError,
    assert_not_compromised_holdout_data,
    compute_file_sha256,
    get_compromised_npz_sha256,
    get_compromised_privileged_sha256,
    get_compromised_sample_ids,
    is_compromised_holdout_file_content,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
    is_compromised_holdout_seed,
    load_quarantine_record,
    read_and_verify_quarantine_registry,
    verify_quarantine_registry_integrity,
)
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED


ATTESTATION_SCHEMA_VERSION = "2.2.0"
ATTESTATION_MILESTONE = "Stage 3.7C.6 Attestation Acceptance Hardening & Independent Runtime Verification"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0.0", "2.0.0", "2.1.0", "2.2.0", "3.7C.4", "3.7C.5", "3.7C.6"})

# Permitted control verification statuses
STATUS_TESTED_AND_VERIFIED = "TESTED_AND_VERIFIED"
STATUS_IMPLEMENTED = "IMPLEMENTED"
STATUS_PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
STATUS_BLOCKED = "BLOCKED"

VALID_CONTROL_STATUSES = frozenset({
    STATUS_TESTED_AND_VERIFIED,
    STATUS_IMPLEMENTED,
    STATUS_PARTIALLY_VERIFIED,
    STATUS_BLOCKED,
})

# Dedicated Non-Production Test Key Information
# Production acceptance must strictly reject this key and scheme!
TEST_NONPROD_SIGNING_SCHEME = "Ed25519-NON_PRODUCTION_TEST_KEY"
TEST_NONPROD_PUBLIC_KEY_HEX = "f358db11ce627531bb342ab04c03f34a345e931ca993aa660ecec4d55c96fc5c"
_TEST_NONPROD_PUBLIC_KEY = ed25519.Ed25519PublicKey.from_public_bytes(
    bytes.fromhex(TEST_NONPROD_PUBLIC_KEY_HEX)
)


@dataclass(frozen=True)
class AttestationTrustPolicy:
    """Explicit trust configuration policy for validating security attestations."""

    trusted_public_keys: FrozenSet[str] = frozenset()
    allow_test_keys: bool = False
    allow_legacy_unsigned: bool = False
    enforce_production_acceptance: bool = False
    minimum_schema_version: str = "2.0.0"


DEFAULT_TEST_TRUST_POLICY = AttestationTrustPolicy(
    allow_test_keys=True,
    allow_legacy_unsigned=False,
    minimum_schema_version="2.0.0",
)

DEFAULT_PRODUCTION_TRUST_POLICY = AttestationTrustPolicy(
    allow_test_keys=False,
    allow_legacy_unsigned=False,
    enforce_production_acceptance=True,
    minimum_schema_version="2.0.0",
)

DEFAULT_LEGACY_AUDIT_POLICY = AttestationTrustPolicy(
    allow_test_keys=False,
    allow_legacy_unsigned=True,
    minimum_schema_version="1.0.0",
)


def canonicalize_attestation_bytes(obj: Any) -> bytes:
    """Produces deterministic UTF-8 bytes from JSON-serializable attestation payload."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def get_repo_root(start_path: Optional[Path] = None) -> Path:
    """Finds the root of the Git repository by searching parent directories for .git."""
    curr = (start_path or Path(__file__)).resolve()
    for p in [curr] + list(curr.parents):
        if (p / ".git").exists():
            return p
    return Path(__file__).resolve().parent.parent.parent.parent


def verify_commit_exists_in_repo(commit_sha: str, repo_root: Optional[Path] = None) -> bool:
    """Verifies that the commit SHA exists as a valid commit object in the repository."""
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha.lower()):
        return False
    root = repo_root or get_repo_root()
    if not (root / ".git").exists():
        return False
    try:
        res = subprocess.run(
            ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
            capture_output=True,
            timeout=5.0,
            cwd=root,
        )
        return res.returncode == 0
    except Exception:
        return False


def compute_source_tree_digest(source_dir: Optional[Path] = None) -> str:
    """Computes deterministic recursive SHA-256 digest across all Python source files.

    Normalizes relative POSIX paths, excludes transient caches, and deterministically
    hashes canonical relative paths and file contents.
    """
    if source_dir is None:
        source_dir = Path(__file__).resolve().parent
    source_dir = Path(source_dir).resolve()

    if not source_dir.is_dir():
        raise ContractViolationError(f"Source directory does not exist or is not a directory: {source_dir}")

    py_entries: List[Tuple[str, bytes]] = []
    ignored_dir_names = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache"}

    for root, dirs, files in os.walk(source_dir, topdown=True, followlinks=False):
        dirs[:] = sorted([d for d in dirs if d not in ignored_dir_names and not d.startswith(".")])
        root_path = Path(root).resolve()
        for fn in sorted(files):
            if fn.endswith(".py") and not fn.startswith("."):
                file_path = root_path / fn
                rel_path = file_path.relative_to(source_dir).as_posix()
                try:
                    file_bytes = file_path.read_bytes()
                except Exception as exc:
                    raise ContractViolationError(f"Cannot read source file '{rel_path}': {exc}")
                py_entries.append((rel_path, file_bytes))

    py_entries.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_path, file_bytes in py_entries:
        h.update(rel_path.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(file_bytes)).encode("ascii"))
        h.update(b"\0")
        h.update(file_bytes)

    return h.hexdigest()


def is_source_tree_dirty(
    repo_root: Optional[Path] = None,
    source_subpath: Optional[str] = None,
) -> bool:
    """Detects whether there are uncommitted changes (staged, unstaged, untracked) in tracked source files.

    Fails closed by raising ContractViolationError if Git status cannot be established.
    """
    root = repo_root or get_repo_root()
    rel_path = source_subpath or "Research-002/src/world_model_vnext"

    if not (root / ".git").exists():
        raise ContractViolationError(f"Cannot establish source tree status: no .git repository found at {root}.")

    try:
        res = subprocess.run(
            ["git", "status", "--porcelain", "-uall", rel_path],
            capture_output=True,
            text=True,
            timeout=5.0,
            cwd=root,
        )
        if res.returncode != 0:
            raise ContractViolationError(
                f"Git status failed with exit code {res.returncode}: {res.stderr.strip()}"
            )
        return bool(res.stdout.strip())
    except subprocess.TimeoutExpired as exc:
        raise ContractViolationError(f"Git status timed out after 5.0s: {exc}")
    except (FileNotFoundError, OSError) as exc:
        raise ContractViolationError(f"Git command execution failed: {exc}")


def get_source_commit_sha(repo_root: Optional[Path] = None) -> str:
    """Resolves the current Git commit SHA or returns UNKNOWN_UNCOMMITTED_REVISION."""
    env_sha = os.environ.get("GITHUB_SHA")
    if env_sha and len(env_sha) == 40 and re.fullmatch(r"[0-9a-f]{40}", env_sha.lower()):
        return env_sha.strip().lower()
    root = repo_root or get_repo_root()
    if not (root / ".git").exists():
        return "UNKNOWN_UNCOMMITTED_REVISION"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            cwd=root,
        )
        if res.returncode == 0:
            out_sha = res.stdout.strip().lower()
            if len(out_sha) == 40 and re.fullmatch(r"[0-9a-f]{40}", out_sha):
                return out_sha
    except Exception:
        pass
    return "UNKNOWN_UNCOMMITTED_REVISION"


def sign_attestation_digest_test_only(
    digest_sha256: str,
    private_key_seed: Optional[bytes] = None,
) -> str:
    """Explicitly isolated test-only utility to sign an attestation digest with non-production key."""
    if private_key_seed is None:
        # Isolated test seed — strictly rejected by production acceptance
        private_key_seed = hashlib.sha256(b"HOROS_PROBE1_STAGE37C4_NONPROD_ED25519_TEST_SIGNING_KEY_32B").digest()[:32]
    priv_key = ed25519.Ed25519PrivateKey.from_private_bytes(private_key_seed)
    sig_bytes = priv_key.sign(digest_sha256.encode("utf-8"))
    return sig_bytes.hex()


def sign_attestation_digest(digest_sha256: str) -> str:
    """Backward-compatible test signing entrypoint."""
    return sign_attestation_digest_test_only(digest_sha256)


def compute_evidence_digest(
    controls: Dict[str, Any],
    candidate_checkpoint_sha256: str = "",
    runtime_capabilities: Optional[Dict[str, Any]] = None,
    active_runtime_identity: Optional[Dict[str, Any]] = None,
    evaluator_context: Optional[Dict[str, Any]] = None,
    governance_invariants: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    schema_version: Optional[str] = None,
    milestone: Optional[str] = None,
    attestation_id: Optional[str] = None,
    generated_at_utc: Optional[str] = None,
    source_commit_sha: Optional[str] = None,
    signature_scheme: Optional[str] = None,
    signature_public_key_hex: Optional[str] = None,
) -> str:
    """Computes canonical SHA-256 digest across complete attestation evidence and envelope."""
    payload: Dict[str, Any] = {"controls": controls}
    if candidate_checkpoint_sha256:
        payload["candidate_checkpoint_sha256"] = str(candidate_checkpoint_sha256).strip().lower()
    if runtime_capabilities is not None:
        payload["runtime_capabilities"] = runtime_capabilities
    if active_runtime_identity is not None:
        payload["active_runtime_identity"] = active_runtime_identity
    if evaluator_context is not None:
        payload["evaluator_context"] = evaluator_context
    if governance_invariants is not None:
        payload["governance_invariants"] = governance_invariants
    if provenance is not None:
        payload["provenance"] = provenance

    # Bind envelope and schema into canonical payload for complete cryptographic binding
    if schema_version is not None:
        payload["schema_version"] = str(schema_version)
    if milestone is not None:
        payload["milestone"] = str(milestone)
    if attestation_id is not None:
        payload["attestation_id"] = str(attestation_id)
    if generated_at_utc is not None:
        payload["generated_at_utc"] = str(generated_at_utc)
    if source_commit_sha is not None:
        payload["source_commit_sha"] = str(source_commit_sha)
    if signature_scheme is not None:
        payload["signature_scheme"] = str(signature_scheme)
    if signature_public_key_hex is not None:
        payload["signature_public_key_hex"] = str(signature_public_key_hex)

    canonical = canonicalize_attestation_bytes(payload)
    return hashlib.sha256(canonical).hexdigest()


def compute_canonical_attestation_payload_digest(record: Dict[str, Any]) -> str:
    """Extracts and hashes all bound fields from a complete attestation record."""
    schema_ver = str(record.get("schema_version", ""))
    is_v22 = schema_ver in ("2.2.0", "3.7C.6")

    controls = record.get("controls", {})
    cand_sha = record.get("candidate_checkpoint_sha256", "")
    runtime_caps = record.get("runtime_capabilities", {})
    active_identity = record.get("active_runtime_identity")
    eval_ctx = record.get("evaluator_context")
    gov = record.get("governance_invariants")
    prov = record.get("provenance")

    if is_v22:
        return compute_evidence_digest(
            controls=controls,
            candidate_checkpoint_sha256=cand_sha,
            runtime_capabilities=runtime_caps,
            active_runtime_identity=active_identity if active_identity else None,
            evaluator_context=eval_ctx,
            governance_invariants=gov,
            provenance=prov,
            schema_version=schema_ver,
            milestone=record.get("milestone"),
            attestation_id=record.get("attestation_id"),
            generated_at_utc=record.get("generated_at_utc"),
            source_commit_sha=record.get("source_commit_sha"),
            signature_scheme=record.get("signature_scheme"),
            signature_public_key_hex=record.get("signature_public_key_hex"),
        )
    else:
        # Compatibility with schemas 2.0.0 and 2.1.0
        return compute_evidence_digest(
            controls=controls,
            candidate_checkpoint_sha256=cand_sha,
            runtime_capabilities=runtime_caps,
            active_runtime_identity=active_identity if active_identity else None,
            evaluator_context=eval_ctx if eval_ctx and "provenance" in record else None,
            governance_invariants=gov if gov and "provenance" in record else None,
            provenance=prov if prov else None,
        )


REQUIRED_INGESTION_ENTRYPOINTS: Tuple[str, ...] = (
    "load_clean_training_episode",
    "HCTTTemporalDataset",
    "AuditTargetLoader",
    "verify_dataset_eligibility",
    "verify_holdout_eligibility",
    "assert_training_locked",
    "assert_not_compromised_holdout_data",
    "HCTTTrainingRunner.verify_forward_and_loss_no_grad",
)

REQUIRED_ENTRYPOINT_CHECKS: Dict[str, Tuple[str, ...]] = {
    "load_clean_training_episode": ("path_rejected", "sha_rejected", "sample_id_rejected", "clean_accepted"),
    "HCTTTemporalDataset": ("path_rejected", "audit_leak_rejected"),
    "AuditTargetLoader": ("root_rejected", "protocol_rejected"),
    "verify_dataset_eligibility": ("sample_id_rejected",),
    "verify_holdout_eligibility": ("holdout_id_rejected", "caller_boolean_rejected", "no_authorization_denied"),
    "assert_training_locked": ("constants_locked", "training_rejected"),
    "assert_not_compromised_holdout_data": ("path_rejected", "sample_id_rejected", "seed_rejected"),
    "HCTTTrainingRunner.verify_forward_and_loss_no_grad": ("model_inputs_rejected", "audit_targets_rejected"),
}


def run_empirical_ingestion_quarantine_proof() -> Dict[str, Any]:
    """Empirically tests and verifies that every relevant dataset ingestion entrypoint enforces quarantine.

    Uses strictly synthetic in-memory fixtures and safe metadata checks without opening
    or consuming the quarantined Stage 3.5 final holdout.
    """
    import tempfile
    from unittest.mock import MagicMock, patch
    import numpy as np
    import torch
    from world_model_vnext.contracts import (
        temporary_synthetic_quarantine_digest,
        temporary_quarantine_registry_override,
    )
    from world_model_vnext.dataset import load_clean_training_episode, HCTTTemporalDataset
    from world_model_vnext.target_loader import AuditTargetLoader
    from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
    from world_model_vnext.runner import HCTTTrainingRunner, TrainingAuthorizationError

    proof_id = str(uuid.uuid4())
    now_utc = datetime.now(timezone.utc).isoformat()
    compromised_sids = list(get_compromised_sample_ids())
    target_sid = compromised_sids[0]

    tested_entrypoints: Dict[str, Dict[str, bool]] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)

        # 1. load_clean_training_episode
        lc_ep = {
            "path_rejected": False,
            "sha_rejected": False,
            "sample_id_rejected": False,
            "clean_accepted": False,
        }
        # 1a. Path rejection
        proh_p = tmp_dir / "stage35_final_holdout_probe.npz"
        proh_p.write_bytes(b"dummy_data")
        try:
            load_clean_training_episode(proh_p)
        except CompromisedHoldoutError:
            lc_ep["path_rejected"] = True

        # 1b. Real streaming SHA-256 content digest rejection (pre-load rejection without mock)
        clean_synth_p = tmp_dir / "clean_synth_probe.npz"
        np.savez(
            clean_synth_p,
            states=np.zeros((20, 23), dtype=np.float32),
            actions=np.zeros((20, 5), dtype=np.float32),
            next_states=np.zeros((20, 23), dtype=np.float32),
            wrenches=np.zeros((20, 6), dtype=np.float32),
            next_wrenches=np.zeros((20, 6), dtype=np.float32),
            sample_id="clean_synth_sample_001",
            task="compliant_prelift",
        )
        synth_sha = compute_file_sha256(clean_synth_p)
        with temporary_synthetic_quarantine_digest(synth_sha):
            try:
                load_clean_training_episode(clean_synth_p)
            except CompromisedHoldoutError:
                lc_ep["sha_rejected"] = True

        # 1c. Sample ID rejection
        sid_p = tmp_dir / "valid_archive_probe.npz"
        np.savez(
            sid_p,
            states=np.zeros((20, 23), dtype=np.float32),
            actions=np.zeros((20, 5), dtype=np.float32),
            next_states=np.zeros((20, 23), dtype=np.float32),
            wrenches=np.zeros((20, 6), dtype=np.float32),
            next_wrenches=np.zeros((20, 6), dtype=np.float32),
            sample_id=target_sid,
            task="compliant_prelift",
        )
        try:
            load_clean_training_episode(sid_p)
        except CompromisedHoldoutError:
            lc_ep["sample_id_rejected"] = True

        # 1d. Clean non-matching archive accepted
        try:
            rec = load_clean_training_episode(clean_synth_p)
            if rec.sample_id == "clean_synth_sample_001":
                lc_ep["clean_accepted"] = True
        except Exception:
            pass
        tested_entrypoints["load_clean_training_episode"] = lc_ep

        # 2. HCTTTemporalDataset
        ds_ep = {
            "path_rejected": False,
            "audit_leak_rejected": False,
        }
        proh_dir = tmp_dir / "stage35_final_holdout"
        proh_dir.mkdir(parents=True, exist_ok=True)
        try:
            HCTTTemporalDataset(proh_dir)
        except CompromisedHoldoutError:
            ds_ep["path_rejected"] = True

        clean_dir = tmp_dir / "clean_training_dir"
        clean_dir.mkdir(parents=True, exist_ok=True)
        leak_file = clean_dir / "probe.privileged.json"
        leak_file.write_text("{}", encoding="utf-8")
        try:
            HCTTTemporalDataset(clean_dir)
        except ContractViolationError:
            ds_ep["audit_leak_rejected"] = True
        leak_file.unlink()
        tested_entrypoints["HCTTTemporalDataset"] = ds_ep

        # 3. AuditTargetLoader
        atl_ep = {
            "root_rejected": False,
            "protocol_rejected": False,
        }
        try:
            AuditTargetLoader(proh_dir)
        except (HoldoutIneligibleError, CompromisedHoldoutError):
            atl_ep["root_rejected"] = True

        audit_dir = clean_dir / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        acc_manifest = clean_dir / "accepted_manifest.json"
        acc_manifest.write_text("[]", encoding="utf-8")
        aud_manifest = audit_dir / "stage3_3_audit_manifest.json"
        aud_manifest.write_text(json.dumps({
            "protocol": COMPROMISED_HOLDOUT_PROTOCOL,
            "total_accepted": 0,
        }), encoding="utf-8")
        try:
            AuditTargetLoader(clean_dir)
        except HoldoutIneligibleError:
            atl_ep["protocol_rejected"] = True
        tested_entrypoints["AuditTargetLoader"] = atl_ep

        # 4. HCTTReadOnlyEvaluator verify_dataset_eligibility
        vde_ep = {"sample_id_rejected": False}
        evaluator_mock_tl = MagicMock()
        evaluator = HCTTReadOnlyEvaluator(evaluator_mock_tl)
        mock_ds = MagicMock()
        mock_ds.training_dirs = [clean_dir]
        mock_ds.allowed_sample_ids = [target_sid]
        try:
            evaluator.verify_dataset_eligibility(mock_ds)
        except CompromisedHoldoutError:
            vde_ep["sample_id_rejected"] = True
        tested_entrypoints["verify_dataset_eligibility"] = vde_ep

        # 5. verify_holdout_eligibility: distinguish boolean credential rejection from default denial
        vhe_ep = {
            "holdout_id_rejected": False,
            "caller_boolean_rejected": False,
            "no_authorization_denied": False,
        }
        try:
            evaluator.verify_holdout_eligibility(COMPROMISED_HOLDOUT_ID)
        except HoldoutIneligibleError:
            vhe_ep["holdout_id_rejected"] = True

        try:
            evaluator.verify_holdout_eligibility("test_holdout", authorization_artifact={"certified_private_holdout": True})
        except HoldoutIneligibleError as exc:
            if "Caller-supplied boolean credentials" in str(exc):
                vhe_ep["caller_boolean_rejected"] = True

        try:
            evaluator.verify_holdout_eligibility("test_holdout", authorization_artifact=None)
        except HoldoutIneligibleError as exc:
            if "No authorized private holdout" in str(exc):
                vhe_ep["no_authorization_denied"] = True
        tested_entrypoints["verify_holdout_eligibility"] = vhe_ep

        # 6 & 8: Runner checks with PyTorch RNG state preservation
        py_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            runner = HCTTTrainingRunner()
            atl_runner_ep = {
                "constants_locked": False,
                "training_rejected": False,
            }
            try:
                runner.assert_training_locked()
                atl_runner_ep["constants_locked"] = True
            except Exception:
                pass
            try:
                runner.train()
            except TrainingAuthorizationError:
                atl_runner_ep["training_rejected"] = True
            tested_entrypoints["assert_training_locked"] = atl_runner_ep

            # 8. HCTTTrainingRunner.verify_forward_and_loss_no_grad data-consumption checks
            vf_ep = {
                "model_inputs_rejected": False,
                "audit_targets_rejected": False,
            }
            try:
                runner.verify_forward_and_loss_no_grad({"sample_id": target_sid}, {}, {})
            except CompromisedHoldoutError:
                vf_ep["model_inputs_rejected"] = True

            try:
                runner.verify_forward_and_loss_no_grad({}, {}, {target_sid: {}})
            except CompromisedHoldoutError:
                vf_ep["audit_targets_rejected"] = True
            tested_entrypoints["HCTTTrainingRunner.verify_forward_and_loss_no_grad"] = vf_ep
        finally:
            torch.set_rng_state(py_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        # 7. assert_not_compromised_holdout_data
        anc_ep = {
            "path_rejected": False,
            "sample_id_rejected": False,
            "seed_rejected": False,
        }
        try:
            assert_not_compromised_holdout_data("experiments/stage35_production/final_holdout")
        except CompromisedHoldoutError:
            anc_ep["path_rejected"] = True
        try:
            assert_not_compromised_holdout_data(target_sid)
        except CompromisedHoldoutError:
            anc_ep["sample_id_rejected"] = True
        try:
            assert_not_compromised_holdout_data(3531005)
        except CompromisedHoldoutError:
            anc_ep["seed_rejected"] = True
        tested_entrypoints["assert_not_compromised_holdout_data"] = anc_ep

        # 9. Ingestion adapter fail-closed when registry is corrupt or unavailable
        registry_failure_blocked = False
        payload_accessed = False
        orig_load = np.load

        def spy_load(*args, **kwargs):
            nonlocal payload_accessed
            payload_accessed = True
            return orig_load(*args, **kwargs)

        with temporary_quarantine_registry_override(tmp_dir / "nonexistent_registry.json"):
            with patch("numpy.load", side_effect=spy_load):
                try:
                    load_clean_training_episode(clean_synth_p)
                except (QuarantineRegistryCorruptedError, ContractViolationError):
                    if not payload_accessed:
                        registry_failure_blocked = True

    all_verified = (
        all(
            all(isinstance(v, bool) and v is True for v in checks.values())
            for checks in tested_entrypoints.values()
        )
        and (isinstance(registry_failure_blocked, bool) and registry_failure_blocked is True)
        and len(tested_entrypoints) == len(REQUIRED_INGESTION_ENTRYPOINTS)
    )

    proof_data = {
        "proof_id": proof_id,
        "timestamp_utc": now_utc,
        "controls_active": True,
        "immutable_registry_sha": EXPECTED_QUARANTINE_REGISTRY_SHA256,
        "entrypoints_tested": tested_entrypoints,
        "registry_dependency_verified": registry_failure_blocked,
        "all_entrypoints_verified": all_verified,
        "test_suite_reference": "Research-002/tests/test_p60_stage37c62_quarantine_proof.py",
    }
    canonical_bytes = json.dumps(proof_data, sort_keys=True).encode("utf-8")
    proof_digest = hashlib.sha256(canonical_bytes).hexdigest()
    proof_data["empirical_proof_digest_sha256"] = proof_digest

    return proof_data


def verify_ingestion_quarantine_evidence(evidence: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Strictly validates empirical quarantine evidence against required schema and entrypoints."""
    reasons: List[str] = []
    if not isinstance(evidence, dict) or not evidence:
        return False, ["Evidence must be a non-empty dictionary."]

    if evidence.get("controls_active") is not True:
        reasons.append("controls_active must be boolean True.")

    imm_sha = evidence.get("immutable_registry_sha")
    if not imm_sha or str(imm_sha).lower() != EXPECTED_QUARANTINE_REGISTRY_SHA256.lower():
        reasons.append("immutable_registry_sha does not match EXPECTED_QUARANTINE_REGISTRY_SHA256.")

    if evidence.get("registry_dependency_verified") is not True:
        reasons.append("registry_dependency_verified must be boolean True.")

    tested = evidence.get("entrypoints_tested")
    if not isinstance(tested, dict):
        reasons.append("entrypoints_tested must be a dictionary.")
    else:
        for ep, req_checks in REQUIRED_ENTRYPOINT_CHECKS.items():
            if ep not in tested:
                reasons.append(f"Missing required entrypoint in evidence: {ep}")
            else:
                checks = tested[ep]
                if not isinstance(checks, dict):
                    reasons.append(f"Incomplete verification for entrypoint: {ep}")
                else:
                    for chk in req_checks:
                        chk_val = checks.get(chk)
                        if not isinstance(chk_val, bool) or chk_val is not True:
                            reasons.append(f"Check '{chk}' for entrypoint '{ep}' must be boolean True, got {chk_val!r}")

    if evidence.get("all_entrypoints_verified") is not True:
        reasons.append("all_entrypoints_verified must be boolean True.")

    return len(reasons) == 0, reasons


def verify_quarantine_enforcement_controls(
    enforcement_evidence: Optional[Dict[str, Any]] = None,
    require_entrypoint_proof: bool = False,
) -> bool:
    """Verifies independent governance and architectural controls enforcing quarantine."""
    try:
        # 1. Authoritative registry integrity matches expected SHA-256
        registry_sha = verify_quarantine_registry_integrity()
        if registry_sha.lower() != EXPECTED_QUARANTINE_REGISTRY_SHA256.lower():
            return False

        # 2. Canonical registry path must exist on disk
        if not CANONICAL_QUARANTINE_REGISTRY_PATH.is_file():
            return False

        # 3. Governance invariants locked
        if TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0:
            return False

        # 4. Canonical status and protocol confirmed
        qrec = load_quarantine_record()
        if qrec.get("status") != COMPROMISED_HOLDOUT_STATUS:
            return False
        if qrec.get("holdout_id") != COMPROMISED_HOLDOUT_ID:
            return False

        # 5. Enforcement evidence validation
        if require_entrypoint_proof and enforcement_evidence is None:
            return False

        if enforcement_evidence is not None:
            if not isinstance(enforcement_evidence, dict) or not enforcement_evidence:
                return False

            # Require validated proof for any provided enforcement evidence
            is_valid, _ = verify_ingestion_quarantine_evidence(enforcement_evidence)
            if not is_valid:
                return False

        return True
    except Exception:
        return False


def _is_approved_boundary(target_path: Path, current_root: Optional[Path], repo_root: Path) -> bool:
    """Strictly validates component-based containment against approved repo and system temporary roots."""
    try:
        resolved = target_path.resolve()
    except (RuntimeError, OSError):
        return False
    approved_candidates = [repo_root.resolve()]
    if current_root is not None:
        try:
            approved_candidates.append(current_root.resolve())
        except Exception:
            pass
    try:
        temp_dir = Path(tempfile.gettempdir()).resolve()
        approved_candidates.append(temp_dir)
    except Exception:
        pass
    for cand in approved_candidates:
        try:
            if resolved == cand or resolved.is_relative_to(cand):
                return True
        except (AttributeError, ValueError):
            pass
    return False


def verify_physical_holdout_quarantine(
    search_dirs: Optional[Sequence[Path | str]] = None,
    enforcement_evidence: Optional[Dict[str, Any]] = None,
    require_entrypoint_proof: bool = False,
) -> Dict[str, Any]:
    """Empirically and recursively verifies physical quarantine of compromised Stage 3.5 holdout."""
    quarantine_record = load_quarantine_record()
    registry_sha = verify_quarantine_registry_integrity()
    quarantine_id = quarantine_record.get("quarantine_id", "HOROS-P1-R002-STAGE36-QREC-01")

    # Authoritative compromised digests and IDs from registry
    npz_digests = set(get_compromised_npz_sha256())
    priv_digests = set(get_compromised_privileged_sha256())
    compromised_content_hashes = npz_digests | priv_digests
    sample_ids = set(get_compromised_sample_ids())

    compromised_patterns = (
        "stage35_final_holdout",
        "holdout_compromised",
        "stage35_holdout",
        "compromised_holdout",
        "holdout_quarantine_record",
    )

    is_custom_search = (search_dirs is not None)

    research_root = Path(__file__).resolve().parent.parent.parent
    repo_root = research_root.parent

    exposed_files: List[str] = []
    unreadable_files: List[str] = []
    scanned_files_count = 0
    scanned_symlinks_count = 0
    symlinks_detected: List[str] = []
    directory_symlinks: List[str] = []
    external_symlinks: List[str] = []
    broken_symlinks: List[str] = []
    symlink_findings: List[Dict[str, Any]] = []

    search_roots_configured: List[str] = []
    search_roots_scanned: List[str] = []
    search_roots_scanned_paths: List[Path] = []
    missing_search_roots: List[str] = []
    unapproved_search_roots: List[str] = []

    scan_complete = True

    search_dirs_to_process: List[Path] = []
    seen_resolved: Set[Path] = set()
    if search_dirs is None:
        raw_candidates = [
            Path("Research-002/data"),
            Path("data"),
            Path("Research-002/experiments"),
            Path("experiments"),
        ]
        for raw in raw_candidates:
            search_roots_configured.append(str(raw))
            # Inspect candidate with lstat before resolution to identify configured symlinks
            try:
                raw_st = os.lstat(raw)
                if stat.S_ISLNK(raw_st.st_mode):
                    scanned_symlinks_count += 1
                    symlinks_detected.append(str(raw))
                    directory_symlinks.append(str(raw))
            except FileNotFoundError:
                # Optional absent default candidate
                continue
            except OSError as exc:
                unreadable_files.append(f"Invalid search root: {raw} ({exc})")
                scan_complete = False
                continue

            try:
                rp = raw.resolve()
            except (OSError, RuntimeError) as exc:
                broken_symlinks.append(str(raw))
                unreadable_files.append(f"Broken default search root link: {raw} ({exc})")
                scan_complete = False
                continue

            if rp.exists() and rp.is_dir():
                if rp not in seen_resolved:
                    seen_resolved.add(rp)
                    search_dirs_to_process.append(raw)
            else:
                if stat.S_ISLNK(raw_st.st_mode):
                    broken_symlinks.append(str(raw))
                    unreadable_files.append(f"Dangling default search root link: {raw} -> {rp}")
                    scan_complete = False

        if not any("experiments" in str(p).lower() for p in seen_resolved):
            unreadable_files.append("Missing required search root: experiments")
            missing_search_roots.append("experiments")
            scan_complete = False
    else:
        for ed in search_dirs:
            p = Path(ed)
            search_roots_configured.append(str(p))
            search_dirs_to_process.append(p)

    canonical_registry_path = CANONICAL_QUARANTINE_REGISTRY_PATH.resolve()
    canonical_quarantine_dir = (research_root / "experiments" / "stage36_holdout_quarantine").resolve()
    canonical_s35_dir = (research_root / "experiments" / "stage35_production").resolve()
    canonical_s35_holdout_dir = (canonical_s35_dir / "final_holdout").resolve()
    canonical_s35_manifests = {
        (canonical_s35_dir / "stage35_dataset_manifest.json").resolve(),
        (canonical_s35_dir / "stage35_final_split_manifest.json").resolve(),
    }

    def on_walk_error(err: OSError) -> None:
        nonlocal scan_complete
        unreadable_files.append(f"Directory traversal error: {err}")
        scan_complete = False

    pending_directory_symlink_checks: List[Tuple[Path, Path]] = []

    for ed in search_dirs_to_process:
        p = Path(ed)

        # Inspect un-resolved path with lstat
        try:
            root_st = os.lstat(p)
            if stat.S_ISLNK(root_st.st_mode):
                if str(p) not in symlinks_detected:
                    scanned_symlinks_count += 1
                    symlinks_detected.append(str(p))
                    directory_symlinks.append(str(p))
        except FileNotFoundError:
            unreadable_files.append(f"Missing search root: {p}")
            missing_search_roots.append(str(p))
            scan_complete = False
            continue
        except OSError as exc:
            unreadable_files.append(f"Invalid search root: {p} ({exc})")
            scan_complete = False
            continue

        try:
            resolved_p = p.resolve()
        except Exception as exc:
            unreadable_files.append(f"Invalid search root: {p} ({exc})")
            scan_complete = False
            continue

        if not resolved_p.exists():
            unreadable_files.append(f"Missing search root: {resolved_p}")
            missing_search_roots.append(str(resolved_p))
            scan_complete = False
            continue

        if not resolved_p.is_dir():
            unreadable_files.append(f"Non-directory search root: {resolved_p}")
            scan_complete = False
            continue

        if not _is_approved_boundary(resolved_p, None, repo_root):
            unreadable_files.append(f"Search root outside approved boundary: {resolved_p}")
            unapproved_search_roots.append(str(resolved_p))
            scan_complete = False
            continue

        search_roots_scanned.append(str(resolved_p))
        search_roots_scanned_paths.append(resolved_p)

        for root, dirs, files in os.walk(resolved_p, topdown=True, onerror=on_walk_error, followlinks=False):
            root_path = Path(root)

            # Strictly exclude canonical quarantine and canonical final_holdout directories
            try:
                resolved_root = root_path.resolve()
                if resolved_root == canonical_quarantine_dir or resolved_root.is_relative_to(canonical_quarantine_dir):
                    dirs[:] = []
                    continue
                if resolved_root == canonical_s35_holdout_dir or resolved_root.is_relative_to(canonical_s35_holdout_dir):
                    dirs[:] = []
                    continue
            except (AttributeError, ValueError):
                if str(root_path).startswith(str(canonical_quarantine_dir)) or str(root_path).startswith(str(canonical_s35_holdout_dir)):
                    dirs[:] = []
                    continue

            # P60.1: Inspect directories in dirs using lstat before resolving targets
            for d in list(dirs):
                d_entry = root_path / d
                try:
                    d_st = os.lstat(d_entry)
                    is_dir_symlink = stat.S_ISLNK(d_st.st_mode)
                except OSError as exc:
                    unreadable_files.append(f"{d_entry} (lstat failed: {exc})")
                    scan_complete = False
                    dirs.remove(d)
                    continue

                if is_dir_symlink:
                    scanned_symlinks_count += 1
                    symlinks_detected.append(str(d_entry))
                    directory_symlinks.append(str(d_entry))
                    dirs.remove(d)  # Never let os.walk recurse blindly

                    try:
                        target_str = os.readlink(d_entry)
                        target_path = Path(target_str)
                        if not target_path.is_absolute():
                            target_path = (d_entry.parent / target_path)
                        resolved_target = target_path.resolve()
                    except (OSError, RuntimeError) as exc:
                        broken_symlinks.append(str(d_entry))
                        is_loop = isinstance(exc, RuntimeError) or getattr(exc, "errno", None) == getattr(errno, "ELOOP", 40)
                        status_label = "cyclic_symlink_loop" if is_loop else "broken"
                        unreadable_files.append(f"{d_entry} ({status_label}: {exc})")
                        symlink_findings.append({
                            "path": str(d_entry),
                            "type": "directory_symlink",
                            "status": status_label,
                            "target": str(exc),
                        })
                        scan_complete = False
                        continue

                    # Boundary check: reject symlinks leaving approved search roots before inspecting target
                    is_outside = not _is_approved_boundary(resolved_target, resolved_p, repo_root)

                    if is_outside:
                        external_symlinks.append(str(d_entry))
                        unreadable_files.append(f"{d_entry} (directory symlink points outside approved root: {target_str} -> {resolved_target})")
                        symlink_findings.append({
                            "path": str(d_entry),
                            "type": "directory_symlink",
                            "status": "external_boundary_violation",
                            "target": str(resolved_target),
                        })
                        scan_complete = False
                        # Ensure no external target is read
                        continue

                    if not resolved_target.exists():
                        broken_symlinks.append(str(d_entry))
                        unreadable_files.append(f"{d_entry} (broken directory symlink: target does not exist -> {target_str})")
                        symlink_findings.append({
                            "path": str(d_entry),
                            "type": "directory_symlink",
                            "status": "broken",
                            "target": target_str,
                        })
                        scan_complete = False
                        continue

                    # Compromised holdout directory check
                    try:
                        if (
                            resolved_target == canonical_quarantine_dir
                            or resolved_target.is_relative_to(canonical_quarantine_dir)
                            or resolved_target == canonical_s35_holdout_dir
                            or resolved_target.is_relative_to(canonical_s35_holdout_dir)
                        ):
                            exposed_files.append(str(d_entry))
                            symlink_findings.append({
                                "path": str(d_entry),
                                "type": "directory_symlink",
                                "status": "compromised_holdout_link",
                                "target": str(resolved_target),
                            })
                            continue
                    except Exception:
                        pass

                    # Target coverage check: defer evaluation until all search roots are known
                    pending_directory_symlink_checks.append((d_entry, resolved_target))

            # P60.1: Inspect files using lstat before resolving targets
            for fn in sorted(files):
                f_entry = root_path / fn
                try:
                    f_st = os.lstat(f_entry)
                    is_file_symlink = stat.S_ISLNK(f_st.st_mode)
                except OSError as exc:
                    unreadable_files.append(f"{f_entry} (lstat failed: {exc})")
                    scan_complete = False
                    continue

                if is_file_symlink:
                    scanned_symlinks_count += 1
                    symlinks_detected.append(str(f_entry))

                    try:
                        target_str = os.readlink(f_entry)
                        target_path = Path(target_str)
                        if not target_path.is_absolute():
                            target_path = (f_entry.parent / target_path)
                        resolved_target = target_path.resolve()
                    except (OSError, RuntimeError) as exc:
                        broken_symlinks.append(str(f_entry))
                        is_loop = isinstance(exc, RuntimeError) or getattr(exc, "errno", None) == getattr(errno, "ELOOP", 40)
                        status_label = "cyclic_symlink_loop" if is_loop else "broken"
                        unreadable_files.append(f"{f_entry} ({status_label}: {exc})")
                        symlink_findings.append({
                            "path": str(f_entry),
                            "type": "file_symlink",
                            "status": status_label,
                            "target": str(exc),
                        })
                        scan_complete = False
                        continue

                    # Boundary check: reject symlinks leaving approved search roots before inspecting target
                    is_outside = not _is_approved_boundary(resolved_target, resolved_p, repo_root)

                    if is_outside:
                        external_symlinks.append(str(f_entry))
                        unreadable_files.append(f"{f_entry} (symlink points outside approved root: {target_str} -> {resolved_target})")
                        symlink_findings.append({
                            "path": str(f_entry),
                            "type": "file_symlink",
                            "status": "external_boundary_violation",
                            "target": str(resolved_target),
                        })
                        scan_complete = False
                        # Ensure no external target is read
                        continue

                    if not resolved_target.exists():
                        broken_symlinks.append(str(f_entry))
                        unreadable_files.append(f"{f_entry} (broken symlink: target does not exist -> {target_str})")
                        symlink_findings.append({
                            "path": str(f_entry),
                            "type": "file_symlink",
                            "status": "broken",
                            "target": target_str,
                        })
                        scan_complete = False
                        continue

                    # Race condition / target mutation check during scan
                    try:
                        target_str2 = os.readlink(f_entry)
                        if target_str != target_str2:
                            unreadable_files.append(f"{f_entry} (symlink target mutated during scan: {target_str} -> {target_str2})")
                            scan_complete = False
                            continue
                    except OSError as exc:
                        unreadable_files.append(f"{f_entry} (symlink re-inspection failed: {exc})")
                        scan_complete = False
                        continue

                    # Exclude canonical exemptions
                    if resolved_target == canonical_registry_path or f_entry == canonical_registry_path:
                        continue
                    if resolved_target in canonical_s35_manifests or f_entry in canonical_s35_manifests:
                        continue

                    # Check filename patterns
                    fn_lower = fn.lower()
                    target_name_lower = resolved_target.name.lower()
                    if any(pat in fn_lower for pat in compromised_patterns) or any(pat in target_name_lower for pat in compromised_patterns):
                        exposed_files.append(str(f_entry))
                        symlink_findings.append({
                            "path": str(f_entry),
                            "type": "file_symlink",
                            "status": "compromised_pattern_detected",
                            "target": str(resolved_target),
                        })
                        continue

                    # Check candidate archive / data formats
                    if target_name_lower.endswith((".npz", ".pt", ".json")):
                        scanned_files_count += 1
                        try:
                            stat_res = resolved_target.stat()
                            if stat_res.st_size > 100 * 1024 * 1024:
                                unreadable_files.append(f"{f_entry} (oversized target: {stat_res.st_size} bytes)")
                                scan_complete = False
                                continue
                            file_bytes = resolved_target.read_bytes()
                        except Exception as exc:
                            unreadable_files.append(f"{f_entry} ({type(exc).__name__}: {exc})")
                            scan_complete = False
                            continue

                        file_sha = hashlib.sha256(file_bytes).hexdigest().lower()
                        if file_sha in compromised_content_hashes:
                            exposed_files.append(str(f_entry))
                            symlink_findings.append({
                                "path": str(f_entry),
                                "type": "file_symlink",
                                "status": "compromised_hash_detected",
                                "target": str(resolved_target),
                            })
                            continue

                        if target_name_lower.endswith(".json") and stat_res.st_size < 10 * 1024 * 1024:
                            try:
                                json_text = file_bytes.decode("utf-8", errors="replace").lower()
                                if any(sid.lower() in json_text for sid in sample_ids):
                                    exposed_files.append(str(f_entry))
                                    symlink_findings.append({
                                        "path": str(f_entry),
                                        "type": "file_symlink",
                                        "status": "compromised_sample_id_detected",
                                        "target": str(resolved_target),
                                    })
                                    continue
                            except Exception:
                                pass

                    symlink_findings.append({
                        "path": str(f_entry),
                        "type": "file_symlink",
                        "status": "internal_valid",
                        "target": str(resolved_target),
                    })
                    continue

                # Normal regular file path
                file_path = f_entry
                resolved_file = file_path.resolve()

                # Exclude canonical exemptions
                if resolved_file == canonical_registry_path or file_path == canonical_registry_path:
                    continue
                if resolved_file in canonical_s35_manifests or file_path in canonical_s35_manifests:
                    continue

                fn_lower = fn.lower()

                # 1. Check filename patterns
                if any(pat in fn_lower for pat in compromised_patterns):
                    exposed_files.append(str(file_path))
                    continue

                # 2. Check candidate archive / data formats
                if fn_lower.endswith((".npz", ".pt", ".json")):
                    scanned_files_count += 1
                    try:
                        stat_file = file_path.stat()
                        if stat_file.st_size > 100 * 1024 * 1024:
                            unreadable_files.append(f"{file_path} (oversized: {stat_file.st_size} bytes)")
                            scan_complete = False
                            continue
                        file_bytes = file_path.read_bytes()
                    except Exception as exc:
                        unreadable_files.append(f"{file_path} ({type(exc).__name__}: {exc})")
                        scan_complete = False
                        continue

                    file_sha = hashlib.sha256(file_bytes).hexdigest().lower()
                    if file_sha in compromised_content_hashes:
                        exposed_files.append(str(file_path))
                        continue

                    if fn_lower.endswith(".json") and stat_file.st_size < 10 * 1024 * 1024:
                        try:
                            json_text = file_bytes.decode("utf-8", errors="replace").lower()
                            if any(sid.lower() in json_text for sid in sample_ids):
                                exposed_files.append(str(file_path))
                        except Exception:
                            pass

    # Evaluate deferred directory symlink target coverage against all processed search roots
    for d_entry, resolved_target in pending_directory_symlink_checks:
        is_target_scanned = any(
            (resolved_target == s_root or resolved_target.is_relative_to(s_root))
            for s_root in search_roots_scanned_paths
        )
        if not is_target_scanned:
            unreadable_files.append(f"{d_entry} (directory symlink points to unscanned target: {resolved_target})")
            symlink_findings.append({
                "path": str(d_entry),
                "type": "directory_symlink",
                "status": "unscanned_directory_target",
                "target": str(resolved_target),
            })
            scan_complete = False
        else:
            symlink_findings.append({
                "path": str(d_entry),
                "type": "directory_symlink",
                "status": "internal_valid",
                "target": str(resolved_target),
            })

    if unreadable_files:
        scan_complete = False

    # physical_exclusion_verified requires BOTH complete scan and ZERO exposed files
    physical_exclusion_verified = scan_complete and (len(exposed_files) == 0)

    # Independent enforcement controls verification:
    # A snapshot scan alone (custom search_dirs) CANNOT establish permanent enforcement
    if is_custom_search:
        quarantine_enforcement_controls_verified = (
            enforcement_evidence is not None and verify_quarantine_enforcement_controls(
                enforcement_evidence, require_entrypoint_proof=require_entrypoint_proof
            )
        )
    else:
        quarantine_enforcement_controls_verified = verify_quarantine_enforcement_controls(
            enforcement_evidence, require_entrypoint_proof=require_entrypoint_proof
        )

    quarantine_permanently_enforced = physical_exclusion_verified and quarantine_enforcement_controls_verified

    return {
        "quarantine_id": quarantine_id,
        "quarantine_registry_sha256": registry_sha,
        "compromised_holdout_id": COMPROMISED_HOLDOUT_ID,
        "compromised_holdout_status": COMPROMISED_HOLDOUT_STATUS,
        "compromised_holdout_protocol": COMPROMISED_HOLDOUT_PROTOCOL,
        "scan_complete": scan_complete,
        "physical_exclusion_verified": physical_exclusion_verified,
        "exposed_compromised_files_found": exposed_files,
        "unreadable_files": unreadable_files,
        "scanned_files_count": scanned_files_count,
        "scanned_symlinks_count": scanned_symlinks_count,
        "symlinks_detected": symlinks_detected,
        "directory_symlinks": directory_symlinks,
        "external_symlinks": external_symlinks,
        "broken_symlinks": broken_symlinks,
        "symlink_findings": symlink_findings,
        "search_roots_configured": search_roots_configured,
        "search_roots_scanned": search_roots_scanned,
        "missing_search_roots": missing_search_roots,
        "unapproved_search_roots": unapproved_search_roots,
        "dataset_ingestion_guard_verification": (
            enforcement_evidence if (enforcement_evidence and "entrypoints_tested" in enforcement_evidence) else None
        ),
        "quarantine_enforcement_controls_verified": quarantine_enforcement_controls_verified,
        "quarantine_permanently_enforced": quarantine_permanently_enforced,
    }


def verify_test_attestation_signature(record: Dict[str, Any]) -> bool:
    """Verifies that the attestation Ed25519 signature is valid using the dedicated test key."""
    sig_hex = record.get("attestation_signature")
    if not sig_hex or not isinstance(sig_hex, str):
        return False

    scheme = record.get("signature_scheme")
    if scheme != TEST_NONPROD_SIGNING_SCHEME:
        return False

    pub_hex = record.get("signature_public_key_hex")
    if pub_hex != TEST_NONPROD_PUBLIC_KEY_HEX:
        return False

    # Cross-validate top-level vs nested provenance
    prov = record.get("provenance")
    if prov is not None and isinstance(prov, dict):
        if record.get("source_commit_sha") != prov.get("source_commit_sha"):
            return False
        if record.get("attestation_id") != prov.get("attestation_uuid"):
            return False
        if record.get("generated_at_utc") != prov.get("generated_at_utc"):
            return False
        if record.get("milestone") != prov.get("milestone"):
            return False

    recomputed = compute_canonical_attestation_payload_digest(record)
    stored_digest = record.get("evidence_digest_sha256", "")
    schema_version = record.get("schema_version", "1.0.0")

    if stored_digest.lower() != recomputed.lower():
        if schema_version == "1.0.0":
            controls = record.get("controls", {})
            cand_sha = record.get("candidate_checkpoint_sha256", "")
            runtime_caps = record.get("runtime_capabilities", {})
            legacy_recomputed = compute_evidence_digest(
                controls=controls,
                candidate_checkpoint_sha256=cand_sha,
                runtime_capabilities=runtime_caps,
            )
            if stored_digest.lower() != legacy_recomputed.lower():
                return False
            recomputed = legacy_recomputed
        else:
            return False

    try:
        sig_bytes = bytes.fromhex(sig_hex)
        _TEST_NONPROD_PUBLIC_KEY.verify(sig_bytes, recomputed.encode("utf-8"))
        return True
    except Exception:
        return False


def verify_attestation_signature(record: Dict[str, Any]) -> bool:
    """Backward-compatible signature verification helper."""
    return verify_test_attestation_signature(record)


def verify_production_attestation_acceptance(
    record: Dict[str, Any],
    trust_policy: Optional[AttestationTrustPolicy] = None,
) -> bool:
    """Strict production acceptance: rejects test-key signatures and requires trusted production public key."""
    policy = trust_policy or DEFAULT_PRODUCTION_TRUST_POLICY

    # 1. Structural and invariant validation
    validate_security_attestation_schema(record, policy=policy)

    # 2. Reject test-key signing scheme unconditionally in production
    scheme = record.get("signature_scheme")
    if scheme == TEST_NONPROD_SIGNING_SCHEME:
        raise ContractViolationError(
            f"Production attestation acceptance strictly rejects test signature scheme '{TEST_NONPROD_SIGNING_SCHEME}'."
        )

    # 3. Check public key against authorized trust anchor
    pub_hex = record.get("signature_public_key_hex")
    if not pub_hex or pub_hex not in policy.trusted_public_keys:
        raise ContractViolationError(
            f"Attestation signed by untrusted public key '{pub_hex}': not anchored in trusted production keys."
        )

    # 4. Enforce clean, committed revision provenance
    prov = record.get("provenance", {})
    if not isinstance(prov, dict):
        raise ContractViolationError("Production attestation acceptance requires a valid provenance record.")
    if prov.get("is_dirty_source_tree") is not False:
        raise ContractViolationError("Production attestation acceptance strictly rejects dirty source trees.")

    commit_sha = record.get("source_commit_sha")
    if commit_sha == "UNKNOWN_UNCOMMITTED_REVISION":
        raise ContractViolationError("Production attestation acceptance strictly requires verified Git commit SHA.")
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha.lower()):
        raise ContractViolationError(
            f"Production attestation acceptance requires 40-hex lowercase commit SHA, got '{commit_sha}'."
        )

    # Verify that the claimed commit is a real Git commit in the repository
    if not verify_commit_exists_in_repo(commit_sha):
        raise ContractViolationError(f"Commit '{commit_sha}' does not exist in repository.")

    src_digest = prov.get("source_tree_digest_sha256")
    if not src_digest or not isinstance(src_digest, str) or len(src_digest) != 64:
        raise ContractViolationError("Production attestation acceptance requires valid 64-hex source tree digest.")

    # 5. Verify production Ed25519 signature against recomputed canonical payload digest
    recomputed = compute_canonical_attestation_payload_digest(record)
    sig_hex = record.get("attestation_signature", "")
    if not sig_hex or not isinstance(sig_hex, str):
        raise ContractViolationError("Attestation missing mandatory signature.")

    try:
        pub_key = ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        sig_bytes = bytes.fromhex(sig_hex)
        pub_key.verify(sig_bytes, recomputed.encode("utf-8"))
        return True
    except Exception as exc:
        raise ContractViolationError(f"Production Ed25519 signature verification failed: {exc}")


def verify_test_attestation_acceptance(record: Dict[str, Any]) -> bool:
    """Comprehensive test-only acceptance validation."""
    validate_security_attestation_schema(record, policy=DEFAULT_TEST_TRUST_POLICY)
    if not verify_test_attestation_signature(record):
        raise ContractViolationError("Test attestation Ed25519 signature verification failed.")
    return True


class SecurityAttestationBuilder:
    """Assembles and cryptographically anchors machine-readable security attestation records."""

    def __init__(
        self,
        candidate_checkpoint_sha256: str,
        runtime_capabilities: Dict[str, Any],
        active_runtime_identity: Optional[Dict[str, Any]] = None,
        source_commit_sha: Optional[str] = None,
    ) -> None:
        self.candidate_checkpoint_sha256 = str(candidate_checkpoint_sha256).strip().lower()
        if len(self.candidate_checkpoint_sha256) != 64:
            raise ContractViolationError("Candidate checkpoint SHA-256 must be a 64-hex string.")

        self.runtime_caps = dict(runtime_capabilities)
        self.active_runtime_identity = dict(active_runtime_identity or {})
        self.source_commit_sha = (source_commit_sha or get_source_commit_sha()).strip().lower()
        self.controls: Dict[str, Dict[str, Any]] = {}

    def record_control(
        self,
        control_id: str,
        name: str,
        status: str,
        evidence: Dict[str, Any],
        rationale: str = "",
    ) -> None:
        """Records an independently tested or audited security control with empirical evidence."""
        if status not in VALID_CONTROL_STATUSES:
            raise ContractViolationError(f"Invalid control status '{status}'. Must be one of {VALID_CONTROL_STATUSES}.")
        if not isinstance(evidence, dict):
            raise ContractViolationError(f"Control evidence must be a dictionary, got {type(evidence)}.")

        self.controls[control_id] = {
            "name": str(name),
            "status": status,
            "evidence": copy.deepcopy(evidence),
            "rationale": str(rationale),
        }

    def build(self, empirical_proof: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Constructs the complete, cryptographically anchored security attestation record."""
        now_utc = datetime.now(timezone.utc).isoformat()
        attestation_uuid = str(uuid.uuid4())

        evaluator_info = {
            "pid": os.getpid(),
            "os_name": os.name,
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "working_directory": str(Path.cwd()),
        }

        source_tree_digest = compute_source_tree_digest()
        try:
            is_dirty = is_source_tree_dirty()
        except Exception:
            # Fail closed: when source cleanliness cannot be established, treat tree as dirty
            is_dirty = True

        provenance_info = {
            "attestation_uuid": attestation_uuid,
            "generated_at_utc": now_utc,
            "source_commit_sha": self.source_commit_sha,
            "source_tree_digest_sha256": source_tree_digest,
            "is_dirty_source_tree": is_dirty,
            "milestone": ATTESTATION_MILESTONE,
        }

        if empirical_proof is None:
            empirical_proof = run_empirical_ingestion_quarantine_proof()
        quarantine_evidence = verify_physical_holdout_quarantine(
            enforcement_evidence=empirical_proof,
            require_entrypoint_proof=True,
        )

        governance_invariants = {
            "runtime_verified_invariants": {
                "training_permitted": TRAINING_PERMITTED,
                "execution_authorized": EXECUTION_AUTHORIZED,
                "gradient_steps_verified": 0,
                "optimizer_updates_verified": 0,
                "model_parameters_frozen": True,
            },
            "static_policy_declarations": {
                "new_holdout_generation": "NOT_AUTHORIZED",
                "new_seed_generation": "NOT_AUTHORIZED",
                "final_evaluation": "BLOCKED",
            },
            "physical_artifact_quarantine": quarantine_evidence,
            "dataset_ingestion_guard_verification": empirical_proof,
            "production_authorization_state": {
                "production_keys": "NOT_GENERATED",
                "production_vault": "NOT_INITIALIZED",
                "production_training": "PROHIBITED",
            },
            # Flat top-level keys for backward-compatibility with older consumers
            "training_permitted": TRAINING_PERMITTED,
            "execution_authorized": EXECUTION_AUTHORIZED,
            "gradient_steps": 0,
            "optimizer_updates": 0,
            "new_holdout_generation": "NOT_AUTHORIZED",
            "production_keys": "NOT_GENERATED",
            "production_vault": "NOT_INITIALIZED",
            "final_evaluation": "BLOCKED",
            "compromised_holdout_id": COMPROMISED_HOLDOUT_ID,
            "compromised_holdout_status": COMPROMISED_HOLDOUT_STATUS,
            "compromised_holdout_protocol": COMPROMISED_HOLDOUT_PROTOCOL,
        }

        # Assert governance invariants are intact
        if TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0:
            raise ContractViolationError("Cannot issue security attestation when governance invariants are breached!")

        # Complete cryptographic binding including schema and envelope
        evidence_digest = compute_evidence_digest(
            controls=self.controls,
            candidate_checkpoint_sha256=self.candidate_checkpoint_sha256,
            runtime_capabilities=self.runtime_caps,
            active_runtime_identity=self.active_runtime_identity if self.active_runtime_identity else None,
            evaluator_context=evaluator_info,
            governance_invariants=governance_invariants,
            provenance=provenance_info,
            schema_version=ATTESTATION_SCHEMA_VERSION,
            milestone=ATTESTATION_MILESTONE,
            attestation_id=attestation_uuid,
            generated_at_utc=now_utc,
            source_commit_sha=self.source_commit_sha,
            signature_scheme=TEST_NONPROD_SIGNING_SCHEME,
            signature_public_key_hex=TEST_NONPROD_PUBLIC_KEY_HEX,
        )

        attestation_sig = sign_attestation_digest_test_only(evidence_digest)

        record = {
            "schema_version": ATTESTATION_SCHEMA_VERSION,
            "milestone": ATTESTATION_MILESTONE,
            "attestation_id": attestation_uuid,
            "generated_at_utc": now_utc,
            "source_commit_sha": self.source_commit_sha,
            "candidate_checkpoint_sha256": self.candidate_checkpoint_sha256,
            "evidence_digest_sha256": evidence_digest,
            "attestation_signature": attestation_sig,
            "signature_scheme": TEST_NONPROD_SIGNING_SCHEME,
            "signature_public_key_hex": TEST_NONPROD_PUBLIC_KEY_HEX,
            "active_runtime_identity": copy.deepcopy(self.active_runtime_identity),
            "runtime_capabilities": copy.deepcopy(self.runtime_caps),
            "evaluator_context": evaluator_info,
            "provenance": provenance_info,
            "governance_invariants": governance_invariants,
            "controls": copy.deepcopy(self.controls),
        }

        return record


def validate_security_attestation_schema(
    record: Dict[str, Any],
    policy: Optional[AttestationTrustPolicy] = None,
) -> None:
    """Validates structure, governance invariants, cryptographic binding, and signatures of an attestation."""
    if not isinstance(record, dict):
        raise ContractViolationError("Attestation record must be a dictionary.")

    active_policy = policy or DEFAULT_TEST_TRUST_POLICY

    required_keys = {
        "schema_version",
        "milestone",
        "attestation_id",
        "generated_at_utc",
        "candidate_checkpoint_sha256",
        "evidence_digest_sha256",
        "runtime_capabilities",
        "evaluator_context",
        "governance_invariants",
        "controls",
    }
    missing = required_keys - set(record.keys())
    if missing:
        raise ContractViolationError(f"Attestation missing required fields: {sorted(missing)}.")

    schema_version = str(record["schema_version"])
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractViolationError(f"Unsupported schema version '{schema_version}'.")

    # Downgrade protection: legacy 1.0.0 requires explicit caller authorization
    is_legacy = (schema_version == "1.0.0")
    if is_legacy and not active_policy.allow_legacy_unsigned:
        raise ContractViolationError(
            f"Schema version '{schema_version}' is unsigned legacy and not permitted under current policy."
        )

    # Validate nested field types
    if not isinstance(record["runtime_capabilities"], dict):
        raise ContractViolationError("Attestation 'runtime_capabilities' must be a dictionary.")
    if not isinstance(record["evaluator_context"], dict):
        raise ContractViolationError("Attestation 'evaluator_context' must be a dictionary.")
    if not isinstance(record["governance_invariants"], dict):
        raise ContractViolationError("Attestation 'governance_invariants' must be a dictionary.")
    if not isinstance(record["controls"], dict):
        raise ContractViolationError("Attestation 'controls' must be a dictionary.")

    # Validate control entries
    for cid, ctrl in record["controls"].items():
        if not isinstance(ctrl, dict):
            raise ContractViolationError(f"Control '{cid}' must be a dictionary.")
        for field in ["name", "status", "evidence", "rationale"]:
            if field not in ctrl:
                raise ContractViolationError(f"Control '{cid}' missing required field '{field}'.")
        if ctrl["status"] not in VALID_CONTROL_STATUSES:
            raise ContractViolationError(f"Control '{cid}' has invalid status '{ctrl['status']}'.")
        if not isinstance(ctrl["evidence"], dict):
            raise ContractViolationError(f"Control '{cid}' evidence must be a dictionary.")

    # Strict validation of specific controls
    res_ctrl = record["controls"].get("ISO-RES-01")
    if res_ctrl and res_ctrl["status"] == STATUS_TESTED_AND_VERIFIED:
        ev = res_ctrl.get("evidence", {})
        obs = ev.get("observed_limits", ev)
        eff_cpu = obs.get("effective_cpu_cores")
        mem_bytes = obs.get("memory_max_bytes")
        pids = obs.get("pids_max")

        if eff_cpu is None or mem_bytes is None or pids is None:
            raise ContractViolationError(
                "Null or unavailable resource measurements cannot receive STATUS_TESTED_AND_VERIFIED for ISO-RES-01."
            )
        if eff_cpu > 2.0 or mem_bytes > 2 * 1024 * 1024 * 1024 or pids > 128:
            raise ContractViolationError(
                f"Incorrect resource quotas cannot receive STATUS_TESTED_AND_VERIFIED for ISO-RES-01. "
                f"Observed: CPU={eff_cpu}, Memory={mem_bytes}, PIDs={pids}."
            )
        if not ev.get("limits_available"):
            raise ContractViolationError("ISO-RES-01 cannot receive STATUS_TESTED_AND_VERIFIED when limits_available is False.")
        if not ev.get("enforced"):
            raise ContractViolationError("ISO-RES-01 cannot receive STATUS_TESTED_AND_VERIFIED when limits are not actively enforced.")

    net_ctrl = record["controls"].get("ISO-NET-01")
    if net_ctrl and net_ctrl["status"] == STATUS_TESTED_AND_VERIFIED:
        ev = net_ctrl.get("evidence", {})
        worker_tier = record.get("active_runtime_identity", {}).get("active_runtime_tier")
        ctrl_tier = ev.get("active_isolation_tier")
        valid_isolated_tiers = {"docker_oci", "native_namespaces", "wsl2_namespaces"}

        if ctrl_tier and ctrl_tier != worker_tier:
            raise ContractViolationError(
                f"Isolation tier mismatch: control evidence claims '{ctrl_tier}' but actual worker identity is '{worker_tier}'."
            )
        if not worker_tier or worker_tier not in valid_isolated_tiers:
            raise ContractViolationError(
                f"Network capability availability cannot substitute for actual worker isolation in ISO-NET-01 (tier={worker_tier})."
            )

    uid_ctrl = record["controls"].get("ISO-UID-01")
    if uid_ctrl and uid_ctrl["status"] == STATUS_TESTED_AND_VERIFIED:
        ev = uid_ctrl.get("evidence", {})
        if ev.get("uid") is None:
            raise ContractViolationError("Unavailable worker identity or unverified escalation denial cannot receive STATUS_TESTED_AND_VERIFIED for ISO-UID-01.")
        # Privilege escalation denial must NOT be overridden by no_new_privs alone
        if ev.get("escalation_prevented") is not True:
            raise ContractViolationError(
                "Unavailable worker identity or unverified escalation denial: privilege escalation denial control ISO-UID-01 requires escalation_prevented=True; no_new_privs cannot substitute."
            )

    vault_ctrl = record["controls"].get("ISO-VAULT-01")
    if vault_ctrl and vault_ctrl["status"] == STATUS_TESTED_AND_VERIFIED:
        ev = vault_ctrl.get("evidence", {})
        if not ev.get("conclusive_isolation") or ev.get("any_route_accessible"):
            raise ContractViolationError(
                "Private vault isolation cannot receive STATUS_TESTED_AND_VERIFIED when any route is accessible or inconclusive."
            )

    gov_ctrl = record["controls"].get("ISO-GOV-01")
    if gov_ctrl:
        ev = gov_ctrl.get("evidence", {})
        v_rt = ev.get("verified_runtime_invariants", {})
        tp = v_rt.get("training_permitted")
        ea = v_rt.get("execution_authorized")
        if tp is True or (tp is not None and tp != 0) or ea is True or (ea is not None and ea != 0):
            raise ContractViolationError(
                "ISO-GOV-01 evidence contradicts governance invariants: training_permitted and execution_authorized must be 0, not True or non-zero."
            )

    # Comprehensive governance invariant validation
    gov = record["governance_invariants"]
    rt_gov = gov.get("runtime_verified_invariants", gov)
    tp_rt = rt_gov.get("training_permitted")
    ea_rt = rt_gov.get("execution_authorized")
    tp_top = gov.get("training_permitted")
    ea_top = gov.get("execution_authorized")

    # Strictly check numeric 0 (boolean True/False is strictly rejected)
    if type(tp_rt) is bool or tp_rt != 0 or type(tp_top) is bool or tp_top != 0:
        raise ContractViolationError("Governance invariant breached: training_permitted != 0.")
    if type(ea_rt) is bool or ea_rt != 0 or type(ea_top) is bool or ea_top != 0:
        raise ContractViolationError("Governance invariant breached: execution_authorized != 0.")
    if rt_gov.get("gradient_steps_verified", 0) != 0 or gov.get("gradient_steps", 0) != 0:
        raise ContractViolationError("Governance invariant breached: gradient_steps != 0.")
    if rt_gov.get("optimizer_updates_verified", 0) != 0 or gov.get("optimizer_updates", 0) != 0:
        raise ContractViolationError("Governance invariant breached: optimizer_updates != 0.")

    policy_decl = gov.get("static_policy_declarations", gov)
    if policy_decl.get("new_holdout_generation") != "NOT_AUTHORIZED" or gov.get("new_holdout_generation") != "NOT_AUTHORIZED":
        raise ContractViolationError("Governance policy breached: new_holdout_generation != NOT_AUTHORIZED.")
    if policy_decl.get("final_evaluation") != "BLOCKED" or gov.get("final_evaluation") != "BLOCKED":
        raise ContractViolationError("Governance policy breached: final_evaluation != BLOCKED.")

    prod_state = gov.get("production_authorization_state", gov)
    if prod_state.get("production_keys") != "NOT_GENERATED" or gov.get("production_keys") != "NOT_GENERATED":
        raise ContractViolationError("Governance state breached: production_keys != NOT_GENERATED.")
    if prod_state.get("production_vault") != "NOT_INITIALIZED" or gov.get("production_vault") != "NOT_INITIALIZED":
        raise ContractViolationError("Governance state breached: production_vault != NOT_INITIALIZED.")

    # Quarantine evidence verification
    quar = gov.get("physical_artifact_quarantine") or gov.get("holdout_quarantine_enforcement") or {}
    if quar:
        if not quar.get("scan_complete", True):
            raise ContractViolationError("Physical holdout quarantine scan was incomplete: unreadable or oversized files exist.")
        if not quar.get("physical_exclusion_verified"):
            raise ContractViolationError("Physical holdout quarantine exclusion failed: exposed compromised files exist.")
        if quar.get("exposed_compromised_files_found"):
            raise ContractViolationError(f"Compromised holdout files detected in search paths: {quar.get('exposed_compromised_files_found')}.")
        if quar.get("unreadable_files"):
            raise ContractViolationError(f"Unreadable files detected during quarantine scan: {quar.get('unreadable_files')}.")
        if quar.get("broken_symlinks") and quar.get("scan_complete"):
            raise ContractViolationError("Physical holdout quarantine scan was incomplete: broken symlinks detected.")
        if quar.get("external_symlinks") and quar.get("scan_complete"):
            raise ContractViolationError("Physical holdout quarantine scan was incomplete: external symlinks detected.")
        if quar.get("missing_search_roots") and quar.get("scan_complete"):
            raise ContractViolationError("Physical holdout quarantine scan was incomplete: missing search roots detected.")
        if quar.get("unapproved_search_roots") and quar.get("scan_complete"):
            raise ContractViolationError("Physical holdout quarantine scan was incomplete: unapproved search roots detected.")
        if quar.get("quarantine_permanently_enforced") and not quar.get("quarantine_enforcement_controls_verified"):
            raise ContractViolationError("Permanent quarantine enforcement cannot be claimed without verified independent enforcement controls.")
        if not quar.get("scan_complete") and quar.get("physical_exclusion_verified"):
            raise ContractViolationError("Incomplete quarantine scan cannot claim verified physical exclusion.")

    # Dataset ingestion guard verification check
    ingest_guard = gov.get("dataset_ingestion_guard_verification")
    controls = record.get("controls", record.get("security_controls", {}))
    claims_verified_ingestion = False
    for cid, cinfo in controls.items():
        if isinstance(cinfo, dict) and ("ingestion" in cid.lower() or "quarantine" in cid.lower()):
            if cinfo.get("status") in ("TESTED_AND_VERIFIED", "VERIFIED"):
                claims_verified_ingestion = True

    claims_quarantine_enforcement = (
        claims_verified_ingestion
        or bool(quar.get("quarantine_enforcement_controls_verified"))
        or bool(quar.get("quarantine_permanently_enforced"))
    )
    if claims_quarantine_enforcement and ingest_guard is None:
        raise ContractViolationError("Record claims verified quarantine ingestion enforcement, but lacks mandatory dataset_ingestion_guard_verification proof.")

    if ingest_guard is not None:
        is_valid, reasons = verify_ingestion_quarantine_evidence(ingest_guard)
        if not is_valid:
            raise ContractViolationError(f"Dataset ingestion guard verification evidence invalid: {reasons}")

    # Modern schemas require signature, trusted key, and provenance consistency
    if not is_legacy:
        if "attestation_signature" not in record or not record["attestation_signature"]:
            raise ContractViolationError(f"Attestation schema '{schema_version}' requires a mandatory Ed25519 signature.")

        scheme = record.get("signature_scheme")
        if not scheme:
            raise ContractViolationError("Attestation missing mandatory 'signature_scheme'.")

        pub_hex = record.get("signature_public_key_hex")
        if not pub_hex:
            raise ContractViolationError("Attestation missing mandatory 'signature_public_key_hex'.")

        if active_policy.enforce_production_acceptance:
            if scheme == TEST_NONPROD_SIGNING_SCHEME:
                raise ContractViolationError(f"Production attestation acceptance strictly rejects test scheme '{scheme}'.")
            if pub_hex not in active_policy.trusted_public_keys:
                raise ContractViolationError(f"Untrusted public key '{pub_hex}' not anchored in production trust policy.")
        else:
            if active_policy.allow_test_keys:
                if scheme != TEST_NONPROD_SIGNING_SCHEME:
                    raise ContractViolationError(f"Unauthorized signature scheme: {scheme}.")
                if pub_hex != TEST_NONPROD_PUBLIC_KEY_HEX:
                    raise ContractViolationError(f"Untrusted public key: {pub_hex}.")
            else:
                if pub_hex not in active_policy.trusted_public_keys:
                    raise ContractViolationError(f"Untrusted public key: {pub_hex}.")

        # Provenance cross-validation
        prov = record.get("provenance")
        if not isinstance(prov, dict):
            raise ContractViolationError("Attestation missing mandatory 'provenance' dictionary.")
        if record.get("source_commit_sha") != prov.get("source_commit_sha"):
            raise ContractViolationError("Top-level source_commit_sha does not match provenance.source_commit_sha.")
        if record.get("attestation_id") != prov.get("attestation_uuid"):
            raise ContractViolationError("Top-level attestation_id does not match provenance.attestation_uuid.")
        if record.get("generated_at_utc") != prov.get("generated_at_utc"):
            raise ContractViolationError("Top-level generated_at_utc does not match provenance.generated_at_utc.")
        if record.get("milestone") != prov.get("milestone"):
            raise ContractViolationError("Top-level milestone does not match provenance.milestone.")

    # Verify evidence digest integrity
    expected_digest = record.get("evidence_digest_sha256", "")
    actual_digest = compute_canonical_attestation_payload_digest(record)

    if expected_digest.lower() != actual_digest.lower():
        if is_legacy:
            controls = record.get("controls", {})
            cand_sha = record.get("candidate_checkpoint_sha256", "")
            runtime_caps = record.get("runtime_capabilities", {})
            legacy_digest = compute_evidence_digest(
                controls=controls,
                candidate_checkpoint_sha256=cand_sha,
                runtime_capabilities=runtime_caps,
            )
            if expected_digest.lower() != legacy_digest.lower():
                raise ContractViolationError(
                    f"Legacy attestation evidence digest mismatch! Expected {expected_digest}, recomputed {legacy_digest}."
                )
        else:
            raise ContractViolationError(
                f"Attestation evidence digest mismatch! Expected {expected_digest}, recomputed {actual_digest}."
            )

    if not is_legacy:
        # Signature verification is strictly mandatory for modern schemas
        if active_policy.enforce_production_acceptance:
            pub_hex = record.get("signature_public_key_hex", "")
            sig_hex = record.get("attestation_signature", "")
            try:
                pub_key = ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
                sig_bytes = bytes.fromhex(sig_hex)
                pub_key.verify(sig_bytes, actual_digest.encode("utf-8"))
            except Exception as exc:
                raise ContractViolationError(f"Production Ed25519 signature verification failed: {exc}")
        else:
            if not verify_test_attestation_signature(record):
                raise ContractViolationError("Attestation Ed25519 signature verification failed.")


def verify_attestation_digest(
    record: Dict[str, Any],
    policy: Optional[AttestationTrustPolicy] = None,
    allow_legacy_unsigned: bool = False,
) -> bool:
    """Verifies evidence digest, governance invariants, schema validation, and digital signature."""
    try:
        active_policy = policy or AttestationTrustPolicy(
            allow_test_keys=True,
            allow_legacy_unsigned=allow_legacy_unsigned,
        )
        validate_security_attestation_schema(record, policy=active_policy)
        return True
    except Exception:
        return False


def save_security_attestation(record: Dict[str, Any], path: Path | str) -> Path:
    """Validates and writes the security attestation document to disk."""
    validate_security_attestation_schema(record)
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return p
