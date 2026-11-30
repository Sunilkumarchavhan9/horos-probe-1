"""HOROS PROBE-1 — Stage 3.7C.6.2
Quarantine Enforcement Proof & Filesystem Boundary Acceptance Test Suite (P60).

Coverage:
- P60-01: Original path inspection using lstat before resolve.
- P60-02: Symlinked files inside search root detected and accounted for.
- P60-03: Symlinked directories detected and accounted for.
- P60-04: External symlinks pointing outside approved root rejected without reading target.
- P60-05: Broken symlinks detected and fail scan completeness.
- P60-06: Symlink target mutation during scan detected and fails scan completeness.
- P60-07: Normal files and directories processed cleanly with full accounting.
- P60-08: Incomplete traversal fails scan completeness.
- P60-09: Complete inventory of dataset ingestion entrypoints identified.
- P60-10: Empirical proof that all ingestion entrypoints reject compromised paths, hashes, sample IDs, and seeds.
- P60-11: Registry corruption or missing file blocks ingestion (fail closed).
- P60-12: Unauthenticated boolean assertion rejected.
- P60-13: Missing or malformed enforcement evidence fails closed.
- P60-14: Snapshot scan cannot claim permanent enforcement without verified independent controls.
- P60-15: Complete entrypoint inventory required for permanent enforcement claim.
- P60-16: Missing search roots accounted for and fail scan completeness.
- P60-17: Unapproved search roots reported and fail scan completeness.
- P60-18: Canonical metadata exemptions strictly preserved; copied registry flagged.
- P60-19: Security attestation builder records complete empirical quarantine proof.
- P60-20: Zero governance invariants violated.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import pytest
import torch

from world_model_vnext.contracts import (
    CANONICAL_QUARANTINE_REGISTRY_PATH,
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_PROTOCOL,
    COMPROMISED_HOLDOUT_STATUS,
    EXPECTED_QUARANTINE_REGISTRY_SHA256,
    CompromisedHoldoutError,
    ContractViolationError,
    HoldoutIneligibleError,
    LOCKED_HCTT_CONFIG,
    QuarantineRegistryCorruptedError,
    assert_not_compromised_holdout_data,
    get_compromised_npz_sha256,
    get_compromised_privileged_sha256,
    get_compromised_sample_ids,
    read_and_verify_quarantine_registry,
)
from world_model_vnext.dataset import HCTTTemporalDataset, load_clean_training_episode
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, HCTTTrainingRunner, TrainingAuthorizationError
from world_model_vnext.runtime_isolation import detect_runtime_capabilities
from world_model_vnext.security_attestation import (
    DEFAULT_TEST_TRUST_POLICY,
    REQUIRED_INGESTION_ENTRYPOINTS,
    SecurityAttestationBuilder,
    run_empirical_ingestion_quarantine_proof,
    validate_security_attestation_schema,
    verify_ingestion_quarantine_evidence,
    verify_physical_holdout_quarantine,
    verify_quarantine_enforcement_controls,
)
from world_model_vnext.target_loader import AuditTargetLoader


def _try_symlink(src: Path, dst: Path, target_is_directory: bool = False) -> bool:
    """Attempts to create a symlink, returning False if unprivileged (e.g. Windows non-developer mode)."""
    try:
        os.symlink(src, dst, target_is_directory=target_is_directory)
        return True
    except OSError:
        return False


@pytest.fixture
def synthetic_checkpoint(tmp_path: Path) -> Tuple[Path, str]:
    """Creates a valid synthetic candidate checkpoint and computes its SHA-256 digest."""
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    ckpt_path = tmp_path / "candidate_model_p60.pt"
    torch.save(model.state_dict(), ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return ckpt_path, sha256


# ==============================================================================
# P60.1: Symlink and Filesystem Boundary Verification
# ==============================================================================

def test_p60_01_lstat_inspects_original_path_before_resolve(tmp_path: Path):
    """P60-01: Scanner uses os.lstat on unresolved original link before calling resolve()."""
    target_dir = tmp_path / "target_dir"
    target_dir.mkdir()
    target_file = target_dir / "real_target_payload.npz"
    target_file.write_bytes(b"data")

    scan_dir = tmp_path / "lstat_test_dir"
    scan_dir.mkdir()
    link_file = scan_dir / "unresolved_alias_link.npz"
    if not _try_symlink(target_file, link_file):
        pytest.skip("Symlink creation not supported in this test environment")

    call_order: List[Tuple[str, str]] = []
    orig_lstat = os.lstat
    orig_resolve = Path.resolve

    def spy_lstat(path, *args, **kwargs):
        p_str = str(path)
        if "unresolved_alias_link.npz" in p_str:
            call_order.append(("lstat", p_str))
        return orig_lstat(path, *args, **kwargs)

    def spy_resolve(self, *args, **kwargs):
        p_str = str(self)
        if "real_target_payload.npz" in p_str or "unresolved_alias_link.npz" in p_str:
            call_order.append(("resolve", p_str))
        return orig_resolve(self, *args, **kwargs)

    with patch("os.lstat", side_effect=spy_lstat), patch.object(Path, "resolve", spy_resolve):
        res = verify_physical_holdout_quarantine([scan_dir])
        assert res["scan_complete"] is True
        assert len(call_order) >= 2
        # Assert lstat on the unresolved link preceded any resolve() on link or target
        first_lstat_idx = next(i for i, (op, _) in enumerate(call_order) if op == "lstat")
        first_resolve_idx = next(i for i, (op, _) in enumerate(call_order) if op == "resolve")
        assert first_lstat_idx < first_resolve_idx


def test_p60_02_symlinked_files_inside_search_root_detected(tmp_path: Path):
    """P60-02: Symlinked files inside search root are detected and properly accounted for."""
    scan_dir = tmp_path / "symlink_file_dir"
    scan_dir.mkdir()
    target_file = scan_dir / "target_clean.json"
    target_file.write_text(json.dumps({"clean": True}), encoding="utf-8")
    link_file = scan_dir / "link_clean.json"

    symlink_created = _try_symlink(target_file, link_file)
    if not symlink_created:
        # Simulate symlink on platforms without symlink privilege
        orig_lstat = os.lstat
        def mock_lstat(p, *args, **kwargs):
            if str(p) == str(link_file):
                mock_st = MagicMock()
                mock_st.st_mode = stat.S_IFLNK | 0o777
                return mock_st
            return orig_lstat(p, *args, **kwargs)

        with patch("os.lstat", side_effect=mock_lstat), \
             patch("os.readlink", return_value=str(target_file)):
            link_file.write_text("{}", encoding="utf-8")
            res = verify_physical_holdout_quarantine([scan_dir])
    else:
        res = verify_physical_holdout_quarantine([scan_dir])

    assert res["scanned_symlinks_count"] >= 1
    assert any("link_clean.json" in s for s in res["symlinks_detected"])
    assert res["scan_complete"] is True
    assert res["physical_exclusion_verified"] is True


def test_p60_03_symlinked_directories_detected_and_accounted(tmp_path: Path):
    """P60-03: Symlinked directories are detected and accounted for without silent skipping."""
    scan_dir = tmp_path / "symlink_dir_test"
    scan_dir.mkdir()
    target_dir = scan_dir / "target_sub"
    target_dir.mkdir()
    link_dir = scan_dir / "link_sub"

    symlink_created = _try_symlink(target_dir, link_dir, target_is_directory=True)
    if not symlink_created:
        # Mock directory symlink by matching path name
        link_dir.mkdir()
        orig_lstat = os.lstat
        def mock_lstat(p, *args, **kwargs):
            if Path(p).name == "link_sub":
                mock_st = MagicMock()
                mock_st.st_mode = stat.S_IFLNK | 0o777
                return mock_st
            return orig_lstat(p, *args, **kwargs)

        with patch("os.lstat", side_effect=mock_lstat), \
             patch("os.readlink", return_value=str(target_dir)):
            res = verify_physical_holdout_quarantine([scan_dir])
    else:
        res = verify_physical_holdout_quarantine([scan_dir])

    assert res["scanned_symlinks_count"] >= 1
    assert any("link_sub" in d for d in res["directory_symlinks"])
    assert res["scan_complete"] is True


def test_p60_04_external_symlinks_rejected_without_reading_target(tmp_path: Path):
    """P60-04: Links pointing outside approved roots are rejected and marked incomplete without reading external data."""
    scan_dir = tmp_path / "external_link_dir"
    scan_dir.mkdir()
    link_file = scan_dir / "link_to_external.npz"
    link_file.write_bytes(b"placeholder")

    external_target_str = "C:/external_unapproved_store/target.npz" if os.name == "nt" else "/external_unapproved_store/target.npz"

    orig_lstat = os.lstat
    def mock_lstat(p, *args, **kwargs):
        if Path(p).name == "link_to_external.npz":
            mock_st = MagicMock()
            mock_st.st_mode = stat.S_IFLNK | 0o777
            return mock_st
        return orig_lstat(p, *args, **kwargs)

    with patch("os.lstat", side_effect=mock_lstat), \
         patch("os.readlink", return_value=external_target_str), \
         patch("pathlib.Path.read_bytes") as mock_read:
        res = verify_physical_holdout_quarantine([scan_dir])
        # External target bytes must never be read through untrusted link
        mock_read.assert_not_called()

    assert res["scan_complete"] is False
    assert res["physical_exclusion_verified"] is False
    assert any("outside approved root" in f for f in res["unreadable_files"])
    assert len(res["external_symlinks"]) >= 1


def test_p60_05_broken_symlinks_detected_and_fail_scan_completeness(tmp_path: Path):
    """P60-05: Broken symlinks pointing to non-existent targets are recorded in broken_symlinks and fail scan_complete."""
    scan_dir = tmp_path / "broken_link_dir"
    scan_dir.mkdir()
    nonexistent_target = scan_dir / "target_that_does_not_exist.npz"
    link_file = scan_dir / "broken_link.npz"
    link_file.write_bytes(b"")

    orig_lstat = os.lstat
    def mock_lstat(p, *args, **kwargs):
        if Path(p).name == "broken_link.npz":
            mock_st = MagicMock()
            mock_st.st_mode = stat.S_IFLNK | 0o777
            return mock_st
        return orig_lstat(p, *args, **kwargs)

    with patch("os.lstat", side_effect=mock_lstat), \
         patch("os.readlink", return_value=str(nonexistent_target)):
        res = verify_physical_holdout_quarantine([scan_dir])

    assert res["scan_complete"] is False
    assert res["physical_exclusion_verified"] is False
    assert any("broken symlink" in f for f in res["unreadable_files"])
    assert len(res["broken_symlinks"]) >= 1


def test_p60_06_symlink_target_mutation_detected(tmp_path: Path):
    """P60-06: Symlink target mutation during scan is detected and fails scan completeness."""
    scan_dir = tmp_path / "mutation_test_dir"
    scan_dir.mkdir()
    link_file = scan_dir / "mutating_link.json"
    link_file.write_text("{}", encoding="utf-8")

    orig_lstat = os.lstat
    def mock_lstat(p, *args, **kwargs):
        if str(p) == str(link_file):
            mock_st = MagicMock()
            mock_st.st_mode = stat.S_IFLNK | 0o777
            return mock_st
        return orig_lstat(p, *args, **kwargs)

    # Return different readlink targets across subsequent reads
    readlink_sequence = ["target_a.json", "target_b_mutated.json"]
    with patch("os.lstat", side_effect=mock_lstat), \
         patch("os.readlink", side_effect=readlink_sequence), \
         patch("pathlib.Path.exists", return_value=True):
        res = verify_physical_holdout_quarantine([scan_dir])

    assert res["scan_complete"] is False
    assert any("mutated during scan" in f for f in res["unreadable_files"])


def test_p60_07_normal_files_and_directories_processed_cleanly(tmp_path: Path):
    """P60-07: Regular files and directories are processed with full accounting and clean verification."""
    scan_dir = tmp_path / "normal_clean_dir"
    scan_dir.mkdir()
    sub = scan_dir / "sub"
    sub.mkdir()
    (sub / "clean.json").write_text(json.dumps({"normal": True}), encoding="utf-8")

    res = verify_physical_holdout_quarantine([scan_dir])
    assert res["scan_complete"] is True
    assert res["physical_exclusion_verified"] is True
    assert res["scanned_symlinks_count"] == 0
    assert len(res["exposed_compromised_files_found"]) == 0
    assert len(res["unreadable_files"]) == 0
    assert len(res["search_roots_scanned"]) == 1


def test_p60_08_incomplete_traversal_fails_scan_complete(tmp_path: Path):
    """P60-08: Traversal errors caught by os.walk fail scan_complete and physical_exclusion_verified."""
    scan_dir = tmp_path / "traversal_err_dir"
    scan_dir.mkdir()

    orig_walk = os.walk
    def mock_walk(top, *args, **kwargs):
        onerror = kwargs.get("onerror")
        if onerror:
            onerror(PermissionError(13, "Access denied during directory traversal", str(top)))
        return orig_walk(top, *args, **kwargs)

    with patch("os.walk", side_effect=mock_walk):
        res = verify_physical_holdout_quarantine([scan_dir])
        assert res["scan_complete"] is False
        assert res["physical_exclusion_verified"] is False
        assert any("Directory traversal error" in f for f in res["unreadable_files"])


# ==============================================================================
# P60.2: Actual Quarantine Enforcement Proof Across Ingestion Entrypoints
# ==============================================================================

def test_p60_09_all_required_ingestion_entrypoints_identified():
    """P60-09: Complete inventory of dataset ingestion and training adapter entrypoints is identified."""
    expected_entrypoints = {
        "load_clean_training_episode",
        "HCTTTemporalDataset",
        "AuditTargetLoader",
        "verify_dataset_eligibility",
        "verify_holdout_eligibility",
        "assert_training_locked",
        "assert_not_compromised_holdout_data",
        "HCTTTrainingRunner.verify_forward_and_loss_no_grad",
    }
    assert set(REQUIRED_INGESTION_ENTRYPOINTS) == expected_entrypoints


def test_p60_10_empirical_proof_rejects_compromised_paths_hashes_sample_ids():
    """P60-10: run_empirical_ingestion_quarantine_proof exercises real guards across all entrypoints."""
    proof = run_empirical_ingestion_quarantine_proof()

    assert proof["controls_active"] is True
    assert proof["immutable_registry_sha"] == EXPECTED_QUARANTINE_REGISTRY_SHA256
    assert proof["registry_dependency_verified"] is True
    assert proof["all_entrypoints_verified"] is True
    assert len(proof["empirical_proof_digest_sha256"]) == 64

    # Validate each entrypoint rejection check
    tested = proof["entrypoints_tested"]
    assert tested["load_clean_training_episode"]["path_rejected"] is True
    assert tested["load_clean_training_episode"]["sha_rejected"] is True
    assert tested["load_clean_training_episode"]["sample_id_rejected"] is True
    assert tested["load_clean_training_episode"]["clean_accepted"] is True
    assert tested["HCTTTemporalDataset"]["path_rejected"] is True
    assert tested["HCTTTemporalDataset"]["audit_leak_rejected"] is True
    assert tested["AuditTargetLoader"]["root_rejected"] is True
    assert tested["AuditTargetLoader"]["protocol_rejected"] is True
    assert tested["verify_dataset_eligibility"]["sample_id_rejected"] is True
    assert tested["verify_holdout_eligibility"]["holdout_id_rejected"] is True
    assert tested["verify_holdout_eligibility"]["caller_boolean_rejected"] is True
    assert tested["verify_holdout_eligibility"]["no_authorization_denied"] is True
    assert tested["assert_training_locked"]["constants_locked"] is True
    assert tested["assert_training_locked"]["training_rejected"] is True
    assert tested["assert_not_compromised_holdout_data"]["path_rejected"] is True
    assert tested["assert_not_compromised_holdout_data"]["sample_id_rejected"] is True
    assert tested["assert_not_compromised_holdout_data"]["seed_rejected"] is True
    assert tested["HCTTTrainingRunner.verify_forward_and_loss_no_grad"]["model_inputs_rejected"] is True
    assert tested["HCTTTrainingRunner.verify_forward_and_loss_no_grad"]["audit_targets_rejected"] is True


def test_p60_11_registry_corruption_or_missing_blocks_ingestion(tmp_path: Path):
    """P60-11: Failure to load or verify authoritative quarantine registry blocks data access."""
    # 1. Reader unit tests
    missing_reg = tmp_path / "missing_registry.json"
    with pytest.raises(QuarantineRegistryCorruptedError):
        read_and_verify_quarantine_registry(missing_reg)

    corrupt_reg = tmp_path / "corrupt_registry.json"
    corrupt_reg.write_text("{\"corrupted\": true}", encoding="utf-8")
    with pytest.raises(QuarantineRegistryCorruptedError):
        read_and_verify_quarantine_registry(corrupt_reg)

    # 2. Synthetic ingestion tests: adapter stops before payload access
    from world_model_vnext.contracts import temporary_quarantine_registry_override
    from world_model_vnext.dataset import load_clean_training_episode
    import numpy as np

    valid_fixture = tmp_path / "clean_fixture.npz"
    np.savez(
        valid_fixture,
        states=np.zeros((20, 23), dtype=np.float32),
        actions=np.zeros((20, 5), dtype=np.float32),
        next_states=np.zeros((20, 23), dtype=np.float32),
        wrenches=np.zeros((20, 6), dtype=np.float32),
        next_wrenches=np.zeros((20, 6), dtype=np.float32),
        sample_id="clean_fixture_001",
        task="compliant_prelift",
    )

    # 2a. Ingestion with missing registry fails closed before payload access
    payload_accessed = False
    orig_load = np.load

    def spy_load(*args, **kwargs):
        nonlocal payload_accessed
        payload_accessed = True
        return orig_load(*args, **kwargs)

    with temporary_quarantine_registry_override(missing_reg):
        with patch("numpy.load", side_effect=spy_load):
            with pytest.raises((QuarantineRegistryCorruptedError, ContractViolationError)):
                load_clean_training_episode(valid_fixture)
            assert payload_accessed is False

    # 2b. Ingestion with corrupt registry fails closed before payload access
    payload_accessed = False
    with temporary_quarantine_registry_override(corrupt_reg):
        with patch("numpy.load", side_effect=spy_load):
            with pytest.raises((QuarantineRegistryCorruptedError, ContractViolationError)):
                load_clean_training_episode(valid_fixture)
            assert payload_accessed is False


def test_p60_12_unauthenticated_boolean_assertion_rejected():
    """P60-12: Unauthenticated bare boolean assertion {'controls_active': True} is rejected as proof."""
    bare_bool = {"controls_active": True}
    assert verify_quarantine_enforcement_controls(bare_bool) is False


def test_p60_13_missing_or_malformed_enforcement_evidence_fails_closed():
    """P60-13: Missing or malformed enforcement evidence fails closed."""
    assert verify_quarantine_enforcement_controls("not_a_dictionary") is False
    assert verify_quarantine_enforcement_controls({"controls_active": False}) is False
    assert verify_quarantine_enforcement_controls(None, require_entrypoint_proof=True) is False

    is_valid, reasons = verify_ingestion_quarantine_evidence({"malformed": True})
    assert is_valid is False
    assert len(reasons) > 0


def test_p60_14_snapshot_scan_cannot_claim_permanent_enforcement_without_controls(tmp_path: Path):
    """P60-14: Clean snapshot scan cannot establish permanent quarantine enforcement without verified controls."""
    clean_dir = tmp_path / "clean_isolated_dir"
    clean_dir.mkdir()
    dummy = clean_dir / "sample.json"
    dummy.write_text(json.dumps({"innocent": True}), encoding="utf-8")

    res = verify_physical_holdout_quarantine([clean_dir], enforcement_evidence=None)
    assert res["scan_complete"] is True
    assert res["physical_exclusion_verified"] is True
    assert res["quarantine_enforcement_controls_verified"] is False
    assert res["quarantine_permanently_enforced"] is False


def test_p60_15_complete_entrypoint_inventory_required_for_permanent_enforcement(tmp_path: Path):
    """P60-15: Permanent enforcement requires the complete inventory of tested entrypoints."""
    clean_dir = tmp_path / "clean_dir_test_p60"
    clean_dir.mkdir()

    # Incomplete evidence (omits AuditTargetLoader)
    incomplete_ev = {
        "controls_active": True,
        "immutable_registry_sha": EXPECTED_QUARANTINE_REGISTRY_SHA256,
        "registry_dependency_verified": True,
        "all_entrypoints_verified": True,
        "entrypoints_tested": {
            "load_clean_training_episode": {"path_rejected": True},
            "HCTTTemporalDataset": {"path_rejected": True},
        },
    }
    res = verify_physical_holdout_quarantine(
        [clean_dir],
        enforcement_evidence=incomplete_ev,
        require_entrypoint_proof=True,
    )
    assert res["quarantine_enforcement_controls_verified"] is False
    assert res["quarantine_permanently_enforced"] is False

    # Complete empirical evidence
    valid_ev = run_empirical_ingestion_quarantine_proof()
    res_valid = verify_physical_holdout_quarantine(
        [clean_dir],
        enforcement_evidence=valid_ev,
        require_entrypoint_proof=True,
    )
    assert res_valid["quarantine_enforcement_controls_verified"] is True
    assert res_valid["quarantine_permanently_enforced"] is True


# ==============================================================================
# P60.3: Search-Root Completeness & Canonical Exemptions
# ==============================================================================

def test_p60_16_missing_search_roots_accounted_and_fail_scan_complete(tmp_path: Path):
    """P60-16: Missing search roots are recorded in missing_search_roots and fail scan completeness."""
    missing_dir = tmp_path / "nonexistent_root_dir_xyz"
    res = verify_physical_holdout_quarantine([missing_dir])

    assert res["scan_complete"] is False
    assert res["physical_exclusion_verified"] is False
    assert any("Missing search root" in f for f in res["unreadable_files"])
    assert len(res["missing_search_roots"]) >= 1


def test_p60_17_unapproved_search_roots_reported_and_fail_scan_complete():
    """P60-17: Search roots outside approved repository/temp boundaries fail scan completeness."""
    unapproved_path = Path("C:/unapproved_external_root") if os.name == "nt" else Path("/unapproved_external_root")

    orig_lstat = os.lstat
    def mock_lstat(p, *args, **kwargs):
        if str(p) == str(unapproved_path):
            mock_st = MagicMock()
            mock_st.st_mode = stat.S_IFDIR | 0o777
            return mock_st
        return orig_lstat(p, *args, **kwargs)

    with patch("os.lstat", side_effect=mock_lstat), \
         patch.object(Path, "exists", return_value=True), \
         patch.object(Path, "is_dir", return_value=True), \
         patch("pathlib.Path.is_relative_to", return_value=False):
        res = verify_physical_holdout_quarantine([unapproved_path])
        assert res["scan_complete"] is False
        assert any("Search root outside approved boundary" in f for f in res["unreadable_files"])
        assert len(res["unapproved_search_roots"]) >= 1


def test_p60_18_canonical_metadata_exemptions_strictly_preserved(tmp_path: Path):
    """P60-18: Only canonical registry and manifests are exempt; duplicates are flagged."""
    dup_dir = tmp_path / "duplicate_registry_dir"
    dup_dir.mkdir()

    dup_reg = dup_dir / "holdout_quarantine_record.json"
    dup_reg.write_text(json.dumps({
        "sample_id": list(get_compromised_sample_ids())[0],
    }), encoding="utf-8")

    res = verify_physical_holdout_quarantine([dup_dir])
    assert res["physical_exclusion_verified"] is False
    assert any("holdout_quarantine_record.json" in f for f in res["exposed_compromised_files_found"])


# ==============================================================================
# P60.4 & P60.5: Attestation Builder & Invariant Enforcement
# ==============================================================================

def test_p60_19_security_attestation_builder_records_complete_quarantine_proof(
    synthetic_checkpoint: Tuple[Path, str],
):
    """P60-19: SecurityAttestationBuilder binds complete empirical quarantine and ingestion proof."""
    _, ckpt_sha = synthetic_checkpoint
    caps = detect_runtime_capabilities()

    builder = SecurityAttestationBuilder(
        candidate_checkpoint_sha256=ckpt_sha,
        runtime_capabilities=caps,
        active_runtime_identity={"active_runtime_tier": "subprocess_fallback"},
    )
    record = builder.build()

    gov = record["governance_invariants"]
    quar = gov["physical_artifact_quarantine"]
    assert quar["scan_complete"] is True
    assert quar["physical_exclusion_verified"] is True
    assert quar["quarantine_enforcement_controls_verified"] is True
    assert quar["quarantine_permanently_enforced"] is True
    assert "scanned_symlinks_count" in quar
    assert "directory_symlinks" in quar
    assert "external_symlinks" in quar
    assert "broken_symlinks" in quar
    assert "symlink_findings" in quar
    assert "search_roots_configured" in quar
    assert "search_roots_scanned" in quar

    ingest_guard = gov["dataset_ingestion_guard_verification"]
    assert ingest_guard["all_entrypoints_verified"] is True
    assert ingest_guard["registry_dependency_verified"] is True

    # Validate against schema
    validate_security_attestation_schema(record, policy=DEFAULT_TEST_TRUST_POLICY)


def test_p60_20_zero_governance_invariants_violated():
    """P60-20: Mandatory governance invariants are strictly maintained throughout execution."""
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert COMPROMISED_HOLDOUT_ID == "stage35_final_holdout"
    assert COMPROMISED_HOLDOUT_STATUS == "COMPROMISED_PUBLIC_EXPOSURE"
    assert COMPROMISED_HOLDOUT_PROTOCOL == "HOROS-P1-R002-STAGE3.5-FINAL_HOLDOUT"
    assert EXPECTED_QUARANTINE_REGISTRY_SHA256 == "f46319f0dcbf37ccb336807287ff7ea7cfae25f96150f0e747c32cd9d61a3f8c"
