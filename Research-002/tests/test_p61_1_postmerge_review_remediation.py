"""Test suite for Stage 3.7C.6.3 CodeRabbit post-merge review remediation (P61.1).

Verifies fixes for all 8 review threads from PR #50:
1. Worker isolation matrix labels reflect Linux native-namespace evidence.
2. Threat model documents pathname check-to-use window vs np.load.
3. No duplicate symlink accounting for default root symlinks.
4. Directory symlink target coverage is independent of search root ordering.
5. Quarantine enforcement claims require ingestion guard verification even when controls={}.
6. Worker isolation environment does not inject site.getusersitepackages().
7. Symlink test skips cleanly when symlinks unsupported.
8. Approved boundary check handles temporary directory containment.
"""

import os
import stat
import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import patch

import pytest

from world_model_vnext.runtime_isolation import detect_runtime_capabilities
from world_model_vnext.security_attestation import (
    ContractViolationError,
    SecurityAttestationBuilder,
    _is_approved_boundary,
    validate_security_attestation_schema,
    verify_physical_holdout_quarantine,
)
from world_model_vnext.worker_isolation import create_sanitized_worker_environment


def _try_symlink(target: Path, link: Path, target_is_directory: bool = False) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
        return True
    except (OSError, NotImplementedError):
        return False


# ==============================================================================
# Finding 1: Worker Isolation Matrix Documentation
# ==============================================================================

def test_p61_1_01_worker_isolation_labels_in_security_matrix():
    matrix_path = Path("Research-002/experiments/stage37_blind_evaluation/stage37c63_security_control_matrix.md")
    if not matrix_path.exists():
        pytest.skip("Control matrix path not in current directory context")
    content = matrix_path.read_text(encoding="utf-8")
    assert "Linux Native Namespaces" in content or "Linux native namespaces" in content
    assert "PARTIALLY_VERIFIED" in content


# ==============================================================================
# Finding 2: Threat Model TOCTOU Documentation
# ==============================================================================

def test_p61_1_02_threat_model_toctou_documentation():
    threat_path = Path("Research-002/experiments/stage37_blind_evaluation/stage37c63_threat_model.md")
    if not threat_path.exists():
        pytest.skip("Threat model path not in current directory context")
    content = threat_path.read_text(encoding="utf-8")
    assert "check-to-use" in content.lower() or "toctou" in content.lower()
    assert "np.load" in content


# ==============================================================================
# Finding 3: No Duplicate Symlink Accounting
# ==============================================================================

def test_p61_1_03_no_duplicate_symlink_accounting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configured default root candidate symlinks must be counted exactly once during default discovery."""
    real_exp = tmp_path / "experiments_real"
    real_exp.mkdir()
    (real_exp / "keep.txt").write_text("ok")

    link_exp = tmp_path / "experiments"
    if not _try_symlink(real_exp, link_exp, target_is_directory=True):
        pytest.skip("Symlink creation not supported")

    # Run with cwd at tmp_path so default candidate Path("experiments") is discovered via search_dirs=None
    monkeypatch.chdir(tmp_path)
    res = verify_physical_holdout_quarantine(search_dirs=None)
    symlinks_detected = res["symlinks_detected"]
    exp_key = str(Path("experiments"))

    # Verify that Path("experiments") is recorded exactly once across candidate discovery and root processing
    assert symlinks_detected.count(exp_key) == 1
    assert res["directory_symlinks"].count(exp_key) == 1


# ==============================================================================
# Finding 4: Directory Symlink Order Invariance
# ==============================================================================

def test_p61_1_04_directory_symlink_order_invariance(tmp_path: Path):
    """Symlink in root A pointing to target in root B succeeds regardless of root ordering."""
    root_a = tmp_path / "root_a"
    root_a.mkdir()
    root_b = tmp_path / "root_b"
    root_b.mkdir()
    target_in_b = root_b / "sub_b"
    target_in_b.mkdir()
    (target_in_b / "file.txt").write_text("data")

    link_in_a = root_a / "link_to_b"
    if not _try_symlink(target_in_b, link_in_a, target_is_directory=True):
        pytest.skip("Directory symlinks not supported")

    # Order 1: root_a before root_b
    res_ab = verify_physical_holdout_quarantine([root_a, root_b])
    assert res_ab["scan_complete"] is True, f"Unreadable files: {res_ab['unreadable_files']}"

    # Order 2: root_b before root_a
    res_ba = verify_physical_holdout_quarantine([root_b, root_a])
    assert res_ba["scan_complete"] is True, f"Unreadable files: {res_ba['unreadable_files']}"


# ==============================================================================
# Finding 5: Quarantine Enforcement Claims Require Ingestion Guard
# ==============================================================================

def test_p61_1_05_quarantine_enforcement_requires_ingestion_guard():
    """Claiming quarantine enforcement controls or permanent enforcement without ingestion proof fails closed."""
    minimal_valid_record = {
        "schema_version": "2.0.0",
        "milestone": "P61",
        "attestation_id": "test-attestation-001",
        "generated_at_utc": "2026-11-30T12:00:00Z",
        "candidate_checkpoint_sha256": "aa" * 32,
        "evidence_digest_sha256": "ee" * 32,
        "runtime_capabilities": {
            "governance_invariants": {
                "execution_authorized": 0,
                "training_permitted": 0,
                "gradient_steps_verified": 0,
                "optimizer_updates_verified": 0,
            },
        },
        "evaluator_context": {},
        "governance_invariants": {
            "execution_authorized": 0,
            "training_permitted": 0,
            "gradient_steps": 0,
            "optimizer_updates": 0,
            "new_holdout_generation": "NOT_AUTHORIZED",
            "final_evaluation": "BLOCKED",
            "production_keys": "NOT_GENERATED",
            "production_vault": "NOT_INITIALIZED",
            "physical_artifact_quarantine": {
                "scan_complete": True,
                "physical_exclusion_verified": True,
                "quarantine_enforcement_controls_verified": True,
                "quarantine_permanently_enforced": True,
            },
        },
        "controls": {},
    }

    with pytest.raises(ContractViolationError, match="Record claims verified quarantine ingestion enforcement"):
        validate_security_attestation_schema(minimal_valid_record)


# ==============================================================================
# Finding 6: Worker Isolation Environment No User-Site Injection
# ==============================================================================

def test_p61_1_06_isolated_worker_no_user_site_injection():
    """create_sanitized_worker_environment must not inject site.getusersitepackages() into child PYTHONPATH."""
    with patch("site.getusersitepackages", return_value="/tmp/untrusted/fake/user_site"):
        env = create_sanitized_worker_environment()
        pp = env.get("PYTHONPATH", "")
        assert "/tmp/untrusted/fake/user_site" not in pp


# ==============================================================================
# Finding 7: Symlink Test Skip When Unsupported
# ==============================================================================

def test_p61_1_07_symlink_test_cleanly_handled():
    """Verify _try_symlink returns boolean and does not raise unhandled exception."""
    res = _try_symlink(Path("/nonexistent/source"), Path("/nonexistent/link"))
    assert res is False


# ==============================================================================
# Finding 8: Approved Boundary Handles Temp Directory Containment
# ==============================================================================

def test_p61_1_08_approved_boundary_temp_containment(tmp_path: Path):
    """_is_approved_boundary correctly rejects external paths using disjoint repository and temporary roots."""
    base_dir = tmp_path / "sandbox_boundary_test"
    base_dir.mkdir()
    mock_repo = base_dir / "repo"
    mock_repo.mkdir()
    mock_temp = base_dir / "temp"
    mock_temp.mkdir()

    repo_sub = mock_repo / "Research-002"
    repo_sub.mkdir()
    temp_sub = mock_temp / "scratch"
    temp_sub.mkdir()

    with patch("tempfile.gettempdir", return_value=str(mock_temp)):
        assert _is_approved_boundary(repo_sub, None, mock_repo) is True
        assert _is_approved_boundary(temp_sub, None, mock_repo) is True

        outside_path = base_dir / "external_unapproved"
        outside_path.mkdir()
        assert _is_approved_boundary(outside_path, None, mock_repo) is False

        pseudo_repo = base_dir / f"{mock_repo.name}_fake"
        pseudo_temp = base_dir / f"{mock_temp.name}_fake"
        assert _is_approved_boundary(pseudo_repo, None, mock_repo) is False
        assert _is_approved_boundary(pseudo_temp, None, mock_repo) is False
