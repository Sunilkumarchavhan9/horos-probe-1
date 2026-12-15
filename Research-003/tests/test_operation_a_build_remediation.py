"""Operation A Build Failure Remediation Regression Tests.

Verifies:
1. Dockerfile.isaaclab23 dependency consistency (torch==2.7.0, torchvision==0.22.0,
   torchaudio==2.7.0 cu128, isaacsim==5.1.0, pinned IsaacLab commit).
2. Scoped build-time EULA ARGs defaulting to empty (never baked as runtime ENV).
3. _build_validated_image_build_args() fail-closed gating before image construction.
4. Dry-run behavior (zero GPU, zero image build, zero spend) and Operation A isolation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalSimInfraConfig,
    NvidiaEulaAcceptanceRecord,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE_PATH = REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal_sim_app  # noqa: E402


def test_dockerfile_pins_torchaudio_and_scopes_eula_build_args() -> None:
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert '"torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0"' in text
    assert "https://download.pytorch.org/whl/cu128" in text
    assert '"isaacsim[all,extscache]==5.1.0"' in text
    assert "ISAACLAB_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0" in text

    # EULA ARGs must default to empty and NEVER be baked into runtime ENV
    assert 'ARG ACCEPT_EULA=""' in text
    assert 'ARG OMNI_KIT_ACCEPT_EULA=""' in text
    assert "ENV ACCEPT_EULA" not in text
    assert "ENV OMNI_KIT_ACCEPT_EULA" not in text
    assert 'ACCEPT_EULA="${ACCEPT_EULA}" OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA}" ./isaaclab.sh --install' in text

    pinned = ModalSimInfraConfig().pinned_versions()
    assert pinned["torch_version"] == "2.7.0"
    assert pinned["torchvision_version"] == "0.22.0"
    assert pinned["torchaudio_version"] == "2.7.0"


def test_build_validated_image_build_args_requires_approval_and_eula() -> None:
    bad_gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=False,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="SUNIL KUMAR CHAVHAN",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="SUNIL KUMAR CHAVHAN",
            accepted_at_utc="2026-12-15T06:54:32Z",
        ),
    )
    with pytest.raises(PermissionError):
        modal_sim_app._build_validated_image_build_args(bad_gate)

    good_gate = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="SUNIL KUMAR CHAVHAN",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="SUNIL KUMAR CHAVHAN",
            accepted_at_utc="2026-12-15T06:54:32Z",
        ),
    )
    assert modal_sim_app._build_validated_image_build_args(good_gate) == {
        "ACCEPT_EULA": "Y",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    }


def test_operation_a_dry_run_and_pre_image_approval_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_dry = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-qual-01",
            "--job-kind",
            "phase03g_qualification",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "1.00",
        ]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["status"] == "DRY_RUN_ONLY"
    assert dry_out["gpu_provisioned"] is False
    assert dry_out["remote_image_built"] is False
    assert dry_out["credits_spent"] == 0.0
    assert dry_out["pinned_versions"]["torchaudio_version"] == "2.7.0"

    # Missing EULA timestamp must block BEFORE _create_modal_app_and_worker is called
    create_called = False

    def _fail_if_called(**kwargs: object) -> None:
        nonlocal create_called
        create_called = True
        raise AssertionError("_create_modal_app_and_worker must not run when EULA is invalid.")

    monkeypatch.setattr(modal_sim_app, "modal", object())
    monkeypatch.setattr(modal_sim_app, "_create_modal_app_and_worker", _fail_if_called)

    rc_blk = modal_sim_app.main(
        [
            "--job-id",
            "phase03g-qual-01",
            "--job-kind",
            "phase03g_qualification",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "SUNIL KUMAR CHAVHAN",
        ]
    )
    assert rc_blk == 1
    assert create_called is False
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
