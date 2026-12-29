"""Modal simulation infrastructure specification and fail-closed approval gates for HOROS PROBE-1.

This module defines the pinned Modal deployment configuration targeting NVIDIA L40S,
persistent storage volumes, NGC secret references, runtime/GPU attestation, secret
redaction, and explicit human-approval gates. Dry-run is the default; no remote image
build, GPU allocation, or Isaac Sim execution occurs without explicit approval.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from probe1_3d.runtime_preflight import PINNED_ISAACLAB_COMMIT
from probe1_3d.sim_assets import FRANKA_PINNED_COMMIT

PINNED_ISAACSIM_VERSION = "5.1.0"
PINNED_ISAACLAB_VERSION = "v2.3.2"
PINNED_TORCH_VERSION = "2.7.0"
PINNED_TORCHVISION_VERSION = "0.22.0"
PINNED_TORCHAUDIO_VERSION = "2.7.0"
PINNED_NUMPY_VERSION = "1.26.4"
PINNED_H5PY_VERSION = "3.12.1"
PINNED_PYTEST_VERSION = "8.3.4"
PINNED_PYTHON_VERSION = "3.11.11"
PINNED_PYTHON_SOURCE_SHA256 = "2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3"

MODAL_APP_NAME = "horos-probe1-sim-infra"
MODAL_GPU_TYPE = "L40S"
MODAL_MEMORY_MIB = 32768
MODAL_TIMEOUT_SECONDS = 3600
PINNED_MODAL_IMAGE_ID: Optional[str] = None

MODAL_SIM_OUTPUTS_VOLUME_NAME = "horos-probe1-sim-outputs"
MODAL_KIT_CACHE_VOLUME_NAME = "horos-probe1-kit-cache"
MODAL_SIM_OUTPUTS_MOUNT = "/vol/sim_outputs"
MODAL_KIT_CACHE_MOUNT = "/vol/kit_cache"
MODAL_SMOKE_TEST_REPORT_DIR = "/vol/sim_outputs/smoke_test_reports"
MODAL_DATASET_OUTPUT_DIR = "/vol/sim_outputs/datasets"

MODAL_NGC_SECRET_NAME = "horos-ngc-credentials"
MODAL_NGC_SECRET_ENV_KEYS: Tuple[str, ...] = ("NGC_API_KEY", "NGC_ORG")

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|credential|ngc[_-]?key|auth[_-]?header)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
)


def redact_secrets(payload: Any) -> Any:
    """Recursively redact secret keys and token-like string values from logs/reports."""
    if isinstance(payload, dict):
        redacted: Dict[str, Any] = {}
        for k, v in payload.items():
            if _SENSITIVE_KEY_PATTERN.search(str(k)):
                redacted[k] = "[REDACTED]"
            else:
                redacted[k] = redact_secrets(v)
        return redacted
    if isinstance(payload, list):
        return [redact_secrets(item) for item in payload]
    if isinstance(payload, tuple):
        return [redact_secrets(item) for item in payload]
    if isinstance(payload, str):
        out = payload
        for pat in _SENSITIVE_VALUE_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out
    return payload


@dataclass(frozen=True)
class NvidiaEulaAcceptanceRecord:
    """Explicit, auditable human acceptance record for NVIDIA Isaac Sim EULA.

    Environment variables (ACCEPT_EULA / OMNI_KIT_ACCEPT_EULA) are never evidence
    of acceptance and must not be set until this record is validated.
    """

    accepted: bool = False
    approver_identity: Optional[str] = None
    accepted_at_utc: Optional[str] = None
    eula_version: str = "NVIDIA-Isaac-Sim-5.1.0-EULA"
    acceptance_source: str = "cli_explicit_flag"

    def validate(self, expected_approver: str) -> None:
        if self.accepted is not True:
            raise PermissionError("NVIDIA EULA acceptance record has accepted != True.")
        if not self.approver_identity or not self.approver_identity.strip():
            raise PermissionError("NVIDIA EULA acceptance record missing approver_identity.")
        if self.approver_identity.strip() != expected_approver.strip():
            raise PermissionError(
                "NVIDIA EULA acceptance approver_identity does not match gate approver_identity."
            )
        if not self.accepted_at_utc or not self.accepted_at_utc.strip():
            raise PermissionError("NVIDIA EULA acceptance record missing accepted_at_utc timestamp.")
        ts = self.accepted_at_utc.strip()
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        try:
            datetime.fromisoformat(ts)
        except ValueError as exc:
            raise PermissionError(f"Invalid NVIDIA EULA accepted_at_utc timestamp: {self.accepted_at_utc!r}") from exc
        if not self.eula_version or not self.eula_version.strip():
            raise PermissionError("NVIDIA EULA acceptance record missing eula_version.")
        if not self.acceptance_source or not self.acceptance_source.strip():
            raise PermissionError("NVIDIA EULA acceptance record missing acceptance_source.")


@dataclass(frozen=True)
class HumanApprovalGate:
    """Explicit human approval flags required before any remote/paid/licensed action."""

    nvidia_eula_accepted: bool = False
    approve_remote_image_build: bool = False
    approve_existing_image_use: bool = False
    approve_gpu_provisioning: bool = False
    approve_paid_job_execution: bool = False
    approve_remote_artifact_write: bool = False
    approver_identity: Optional[str] = None
    eula_record: Optional[NvidiaEulaAcceptanceRecord] = None

    def require_valid_eula_record(self) -> NvidiaEulaAcceptanceRecord:
        """Validate that an explicit, auditable NVIDIA EULA acceptance record is present."""
        if not self.approver_identity or not self.approver_identity.strip():
            raise PermissionError("NVIDIA EULA validation blocked: non-empty approver_identity required.")
        if self.nvidia_eula_accepted is not True:
            raise PermissionError("NVIDIA EULA validation blocked: nvidia_eula_accepted != True.")
        if self.eula_record is None:
            raise PermissionError(
                "NVIDIA EULA validation blocked: explicit NvidiaEulaAcceptanceRecord is required."
            )
        self.eula_record.validate(self.approver_identity)
        return self.eula_record

    def require_for_action(self, action: str) -> None:
        """Fail closed unless all approvals required for the requested action are granted."""
        if not self.approver_identity or not self.approver_identity.strip():
            raise PermissionError(
                f"Action {action!r} blocked: non-empty approver_identity is required."
            )
        requirements = {
            "image_build": (
                ("nvidia_eula_accepted", self.nvidia_eula_accepted),
                ("approve_remote_image_build", self.approve_remote_image_build),
            ),
            "existing_image_use": (
                ("nvidia_eula_accepted", self.nvidia_eula_accepted),
                ("approve_existing_image_use", self.approve_existing_image_use),
            ),
            "gpu_provision": (
                ("approve_gpu_provisioning", self.approve_gpu_provisioning),
            ),
            "paid_execute": (
                ("nvidia_eula_accepted", self.nvidia_eula_accepted),
                ("approve_gpu_provisioning", self.approve_gpu_provisioning),
                ("approve_paid_job_execution", self.approve_paid_job_execution),
                ("approve_remote_artifact_write", self.approve_remote_artifact_write),
            ),
            "remote_write": (
                ("approve_remote_artifact_write", self.approve_remote_artifact_write),
            ),
        }
        if action not in requirements:
            raise ValueError(f"Unknown gated action: {action!r}")
        missing = [name for name, granted in requirements[action] if granted is not True]
        if missing:
            raise PermissionError(
                f"Action {action!r} blocked; missing explicit human approvals: {missing}"
            )
        if action in ("image_build", "existing_image_use", "paid_execute") and self.eula_record is not None:
            self.eula_record.validate(self.approver_identity.strip())

    def require_all_live_approvals(self) -> None:
        """Enforce all five independent human approvals before any live Modal lifecycle."""
        for action in ("image_build", "gpu_provision", "paid_execute", "remote_write"):
            self.require_for_action(action)

    def require_for_existing_image_execution(self) -> None:
        """Enforce approvals for executing on an existing pinned image without image_build."""
        self.require_valid_eula_record()
        for action in ("existing_image_use", "gpu_provision", "paid_execute", "remote_write"):
            self.require_for_action(action)


def apply_nvidia_eula_env_after_validation(
    gate: HumanApprovalGate,
    environ: Optional[Dict[str, str]] = None,
) -> NvidiaEulaAcceptanceRecord:
    """Validate explicit EULA acceptance record before setting NVIDIA runtime env vars."""
    import os

    record = gate.require_valid_eula_record()
    target = os.environ if environ is None else environ
    target["ACCEPT_EULA"] = "Y"
    target["OMNI_KIT_ACCEPT_EULA"] = "YES"
    return record


@dataclass(frozen=True)
class ModalSimInfraConfig:
    """Pinned Modal simulation infrastructure configuration."""

    app_name: str = MODAL_APP_NAME
    gpu_type: str = MODAL_GPU_TYPE
    memory_mib: int = MODAL_MEMORY_MIB
    timeout_seconds: int = MODAL_TIMEOUT_SECONDS
    dockerfile_path: str = "Research-003/docker/Dockerfile.isaaclab23"
    sim_outputs_volume: str = MODAL_SIM_OUTPUTS_VOLUME_NAME
    kit_cache_volume: str = MODAL_KIT_CACHE_VOLUME_NAME
    sim_outputs_mount: str = MODAL_SIM_OUTPUTS_MOUNT
    kit_cache_mount: str = MODAL_KIT_CACHE_MOUNT
    smoke_test_report_dir: str = MODAL_SMOKE_TEST_REPORT_DIR
    dataset_output_dir: str = MODAL_DATASET_OUTPUT_DIR
    ngc_secret_name: str = MODAL_NGC_SECRET_NAME
    ngc_secret_env_keys: Tuple[str, ...] = MODAL_NGC_SECRET_ENV_KEYS
    dry_run: bool = True

    def __post_init__(self) -> None:
        if self.gpu_type != "L40S":
            raise ValueError(
                f"Modal simulation infrastructure requires gpu_type='L40S', got {self.gpu_type!r}."
            )
        if self.memory_mib < 32768:
            raise ValueError(
                f"Modal simulation infrastructure requires memory_mib >= 32768, got {self.memory_mib}."
            )
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if self.smoke_test_report_dir == self.dataset_output_dir:
            raise ValueError("smoke_test_report_dir must be separate from dataset_output_dir.")
        if not self.ngc_secret_name.strip():
            raise ValueError("ngc_secret_name must be non-empty.")

    def volume_mounts(self) -> Dict[str, str]:
        return {
            self.sim_outputs_mount: self.sim_outputs_volume,
            self.kit_cache_mount: self.kit_cache_volume,
        }

    def pinned_versions(self) -> Dict[str, str]:
        return {
            "isaacsim_version": PINNED_ISAACSIM_VERSION,
            "isaaclab_version": PINNED_ISAACLAB_VERSION,
            "isaaclab_commit": PINNED_ISAACLAB_COMMIT,
            "franka_commit": FRANKA_PINNED_COMMIT,
            "torch_version": PINNED_TORCH_VERSION,
            "torchvision_version": PINNED_TORCHVISION_VERSION,
            "torchaudio_version": PINNED_TORCHAUDIO_VERSION,
            "numpy_version": PINNED_NUMPY_VERSION,
            "h5py_version": PINNED_H5PY_VERSION,
            "pytest_version": PINNED_PYTEST_VERSION,
            "python_version": PINNED_PYTHON_VERSION,
            "python_source_sha256": PINNED_PYTHON_SOURCE_SHA256,
        }


@dataclass(frozen=True)
class ModalJobConfig:
    """Structured job configuration and execution metadata for a Modal simulation job."""

    job_id: str
    job_kind: str
    isaaclab_repo: str = "/opt/IsaacLab"
    output_dir: str = MODAL_SMOKE_TEST_REPORT_DIR
    dry_run: bool = True
    max_duration_seconds: int = 900
    max_spend_usd: Optional[float] = None
    estimated_hourly_rate_usd: float = 2.30
    pinned_image_id: Optional[str] = None
    subprocess_timeout_override_seconds: Optional[int] = None
    episode_steps: Optional[int] = None
    approval: HumanApprovalGate = field(default_factory=HumanApprovalGate)

    def __post_init__(self) -> None:
        if not self.job_id.strip():
            raise ValueError("job_id must be non-empty.")
        if self.job_kind not in (
            "smoke_test",
            "phase03f_qualification",
            "phase03g_qualification",
            "phase043_smoke_collection",
            "phase043_pilot_collection",
            "phase23_live_qualification",
            "phase23_controller_smoke_test",
            "phase23_initial_state_smoke_test",
            "phase23w_scene_integrity_smoke_test",
            "phase23x_one_action_repaired_smoke_test",
            "phase23p_single_episode",
            "physics_pass",
            "rgbd_replay",
        ):
            raise ValueError(f"Unsupported job_kind: {self.job_kind!r}")
        if self.max_duration_seconds <= 0 or self.max_duration_seconds > MODAL_TIMEOUT_SECONDS:
            raise ValueError(
                f"max_duration_seconds must be in (0, {MODAL_TIMEOUT_SECONDS}], got {self.max_duration_seconds}."
            )
        if self.episode_steps is not None:
            if isinstance(self.episode_steps, bool) or not isinstance(self.episode_steps, int):
                raise ValueError(f"episode_steps must be an int, got {self.episode_steps!r}.")
            if self.episode_steps <= 0 or self.episode_steps > 1000:
                raise ValueError(f"episode_steps must be in [1, 1000], got {self.episode_steps}.")
        if self.estimated_hourly_rate_usd <= 0.0:
            raise ValueError("estimated_hourly_rate_usd must be positive.")
        if self.max_spend_usd is not None:
            if self.max_spend_usd <= 0.0:
                raise ValueError(f"max_spend_usd must be positive, got {self.max_spend_usd}.")
            est_cost = self.estimated_max_cost_usd()
            if est_cost > self.max_spend_usd:
                raise ValueError(
                    f"Estimated max cost (${est_cost:.4f} USD for {self.max_duration_seconds}s) "
                    f"exceeds configured max_spend_usd (${self.max_spend_usd:.4f} USD)."
                )

    def estimated_max_cost_usd(self) -> float:
        return round((self.max_duration_seconds / 3600.0) * self.estimated_hourly_rate_usd, 4)


def build_runtime_gpu_attestation(
    *,
    gpu_name: Optional[str],
    gpu_vram_mib: Optional[int],
    nvidia_driver_version: Optional[str],
    cuda_available: bool,
    vulkan_icd_present: bool,
    headless_rgbd_verified: bool = False,
    isaacsim_version: Optional[str] = None,
    isaaclab_version: Optional[str] = None,
    isaaclab_commit: Optional[str] = None,
    franka_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Build structured runtime version and GPU attestation for every Modal job report."""
    return {
        "attested_at_utc": datetime.now(timezone.utc).isoformat(),
        "pinned_targets": {
            "isaacsim_version": PINNED_ISAACSIM_VERSION,
            "isaaclab_version": PINNED_ISAACLAB_VERSION,
            "isaaclab_commit": PINNED_ISAACLAB_COMMIT,
            "franka_commit": FRANKA_PINNED_COMMIT,
        },
        "observed_runtime": {
            "isaacsim_version": isaacsim_version or "UNVERIFIED",
            "isaaclab_version": isaaclab_version or "UNVERIFIED",
            "isaaclab_commit": isaaclab_commit or "UNVERIFIED",
            "franka_commit": franka_commit or "UNVERIFIED",
            "gpu_name": gpu_name or "UNVERIFIED",
            "gpu_vram_mib": gpu_vram_mib,
            "nvidia_driver_version": nvidia_driver_version or "UNVERIFIED",
            "cuda_available": bool(cuda_available),
            "vulkan_icd_present": bool(vulkan_icd_present),
            "headless_rgbd_verified": bool(headless_rgbd_verified),
        },
        "modal_rendering_caveat": (
            "CUDA availability on Modal does not by itself prove Vulkan, RTX ray-tracing, "
            "or headless Isaac Sim RGB-D camera rendering works; live L40S verification is required."
        ),
    }


def plan_or_validate_modal_job(
    job_cfg: ModalJobConfig,
    infra_cfg: Optional[ModalSimInfraConfig] = None,
) -> Dict[str, Any]:
    """Return dry-run plan by default, or validate all human approvals before live dispatch."""
    infra = infra_cfg or ModalSimInfraConfig()
    effective_dry_run = bool(job_cfg.dry_run or infra.dry_run)

    reserved_startup_teardown = min(180, max(60, job_cfg.max_duration_seconds // 5))
    default_sub_timeout = max(60, job_cfg.max_duration_seconds - reserved_startup_teardown)
    if job_cfg.subprocess_timeout_override_seconds is not None:
        physics_subprocess_timeout = int(job_cfg.subprocess_timeout_override_seconds)
    elif job_cfg.job_kind == "phase043_smoke_collection":
        physics_subprocess_timeout = min(180, default_sub_timeout)
    else:
        physics_subprocess_timeout = default_sub_timeout
    # Verified Modal per-second pricing: L40S $0.000553/s, CPU $0.0000131/core-s (2 cores), RAM $0.00000222/GiB-s
    dur = float(job_cfg.max_duration_seconds)
    gpu_cost = round(dur * 0.000553, 4)
    memory_gib = infra.memory_mib / 1024.0
    memory_cost = round(dur * memory_gib * 0.00000222, 4)
    cpu_cost = round(dur * 2.0 * 0.0000131, 4)
    warm_total_max = round(gpu_cost + cpu_cost + memory_cost, 4)
    startup_sec = min(120.0, dur * 0.15)
    teardown_sec = min(60.0, max(0.0, dur - startup_sec) * 0.1)
    execution_sec = max(0.0, dur - startup_sec - teardown_sec)
    per_sec_total = warm_total_max / dur if dur > 0 else 0.0
    startup_cost = round(startup_sec * per_sec_total, 4)
    teardown_cost = round(teardown_sec * per_sec_total, 4)
    execution_cost = round(max(0.0, warm_total_max - startup_cost - teardown_cost), 4)

    effective_image_id = (job_cfg.pinned_image_id or PINNED_MODAL_IMAGE_ID or "").strip() or None
    is_physics_pass = job_cfg.job_kind == "physics_pass" or (
        job_cfg.job_kind in ("phase043_smoke_collection", "phase043_pilot_collection")
        and bool(effective_image_id)
    )
    image_reuse_status = (
        {
            "status": "PINNED_IMAGE_CONFIGURED" if effective_image_id else "BLOCKED_BY_IMAGE_REFERENCE",
            "requires_immutable_image": True,
            "uses_from_dockerfile": False,
            "force_rebuild": False,
            "pinned_image_id": effective_image_id,
            "local_dir_layer_sync_expected": True,
            "note": (
                "physics_pass uses modal.Image.from_id(pinned_image_id) and never calls "
                "modal.Image.from_dockerfile(). Execution blocks with BLOCKED_BY_IMAGE_REFERENCE "
                "before GPU allocation if no valid pinned image ID is provided."
            ),
        }
        if is_physics_pass
        else {
            "status": "REMOTE_IMAGE_CACHE_STATUS_UNVERIFIED",
            "requires_immutable_image": False,
            "uses_from_dockerfile": True,
            "force_rebuild": False,
            "pinned_image_id": effective_image_id,
            "dockerfile_unchanged_base_cache_eligible": True,
            "local_dir_layer_sync_expected": True,
            "remote_cache_verified_before_run": False,
            "note": (
                "Dockerfile.isaaclab23 base layers are eligible for Modal cache reuse; Research-003 "
                "local edits trigger a lightweight add_local_dir layer sync. Exact cache hit vs cold "
                "rebuild is only known when app.run() executes."
            ),
        }
    )

    cost_and_timeout_limitations = {
        "estimated_runtime_compute_cost_usd": warm_total_max,
        "configured_spend_estimate_limit_usd": job_cfg.max_spend_usd,
        "is_hard_billing_cap": False,
        "hard_cap_limitation_reason": (
            "Client-side max_spend_usd is an estimate guard only. Modal does not expose a per-job "
            "hard billing cap in Python SDK; only Modal Workspace Spend Limits exist (subject to billing metering delay)."
        ),
        "cold_image_build_excluded": True,
        "subprocess_timeout_seconds": job_cfg.max_duration_seconds,
        "modal_container_timeout_seconds": infra.timeout_seconds,
        "lifecycle_deadline": {
            "total_lifecycle_deadline_seconds": job_cfg.max_duration_seconds,
            "reserved_startup_and_teardown_seconds": reserved_startup_teardown,
            "physics_subprocess_timeout_seconds": physics_subprocess_timeout,
            "modal_function_timeout_seconds": infra.timeout_seconds,
            "enforced_from_before_remote_dispatch": True,
        },
        "complete_cost_estimate_usd": {
            "l40s_rate_per_second_usd": 0.000553,
            "gpu_l40s_cost_usd": gpu_cost,
            "cpu_cost_usd": cpu_cost,
            "memory_32gib_cost_usd": memory_cost,
            "startup_cost_usd": startup_cost,
            "execution_cost_usd": execution_cost,
            "artifact_persistence_and_teardown_cost_usd": teardown_cost,
            "warm_cached_image_total_max_usd": warm_total_max,
            "cold_image_build_cost_estimate_usd": 0.25,
            "cold_image_build_runtime_estimate_seconds": 1500,
            "max_estimated_cost_under_900s_deadline_usd": warm_total_max,
        },
        "execution_isolation": {
            "max_containers": 1,
            "min_containers": 0,
            "buffer_containers": 0,
            "max_inputs": 1,
            "retries": 0,
            "single_use_containers": True,
            "gpu_count": 1,
            "gpu_type": infra.gpu_type,
            "background_jobs": False,
            "unique_job_id": job_cfg.job_id,
        },
        "image_reuse_status": image_reuse_status,
        "note": (
            "Estimated runtime compute cost is NOT a hard Modal billing cap; cold image "
            "build cost/time is reported separately, and total_lifecycle_deadline_seconds "
            "enforces the end-to-end wall-clock limit from before remote dispatch."
        ),
    }

    if effective_dry_run:
        effective_steps = (
            job_cfg.episode_steps
            if job_cfg.episode_steps is not None
            else (
                400
                if job_cfg.job_kind == "phase23p_single_episode"
                else (50 if job_cfg.job_kind in ("phase043_smoke_collection", "phase043_pilot_collection") else None)
            )
        )
        return redact_secrets(
            {
                "status": "DRY_RUN_ONLY",
                "dry_run": True,
                "gpu_provisioned": False,
                "remote_image_built": False,
                "isaac_sim_executed": False,
                "credits_spent": 0.0,
                "episode_steps": effective_steps,
                "job_config": asdict(job_cfg),
                "infra_config": asdict(infra),
                "pinned_versions": infra.pinned_versions(),
                "volume_mounts": infra.volume_mounts(),
                "cost_and_timeout_limitations": cost_and_timeout_limitations,
                "attestation": build_runtime_gpu_attestation(
                    gpu_name=None,
                    gpu_vram_mib=None,
                    nvidia_driver_version=None,
                    cuda_available=False,
                    vulkan_icd_present=False,
                    headless_rgbd_verified=False,
                ),
            }
        )

    # All distinct approvals are checked before app.run() can build/use an image,
    # resolve persistent volumes, allocate a GPU, or write remote artifacts.
    if job_cfg.job_kind == "physics_pass" or (
        job_cfg.job_kind in ("phase043_smoke_collection", "phase043_pilot_collection")
        and job_cfg.approval.approve_existing_image_use
        and not job_cfg.approval.approve_remote_image_build
    ):
        job_cfg.approval.require_for_existing_image_execution()
    elif job_cfg.job_kind in ("phase23_live_qualification", "phase23_controller_smoke_test", "phase23_initial_state_smoke_test", "phase23w_scene_integrity_smoke_test", "phase23x_one_action_repaired_smoke_test", "phase23p_single_episode"):
        # Return JSON evidence inline unless approve_remote_artifact_write is explicitly granted.
        # Keep paid execution, episode execution, and remote persistence independent.
        job_cfg.approval.require_valid_eula_record()
        if job_cfg.approval.approve_existing_image_use and not job_cfg.approval.approve_remote_image_build:
            job_cfg.approval.require_for_action("existing_image_use")
        else:
            job_cfg.approval.require_for_action("image_build")
        job_cfg.approval.require_for_action("gpu_provision")
        if job_cfg.approval.approve_paid_job_execution is not True:
            raise PermissionError(
                "Action 'paid_execute' blocked; missing explicit human approvals: ['approve_paid_job_execution']"
            )
    else:
        job_cfg.approval.require_all_live_approvals()
    return redact_secrets(
        {
            "status": "AUTHORIZED_FOR_MODAL_DISPATCH",
            "dry_run": False,
            "job_config": asdict(job_cfg),
            "infra_config": asdict(infra),
            "pinned_versions": infra.pinned_versions(),
            "volume_mounts": infra.volume_mounts(),
            "cost_and_timeout_limitations": cost_and_timeout_limitations,
        }
    )
