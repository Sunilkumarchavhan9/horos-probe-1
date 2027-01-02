"""HOROS PROBE-1 — Phase 1: Canonical Data Contract & Adapter (probe1_unified_embodied_v1.0).

Provides one SI-unit, explicitly masked, observable-vs-privileged-separated data
contract that bridges existing Franka 7-DoF + AC.37P5 four-wall contact telemetry
toward the shared HCTT-256 backbone — without modifying existing contracts or
fabricating unavailable measurements.

Strict guarantees:
- All units strictly SI: m, m/s, rad, rad/s, N, N*m, integer ns timestamps.
- World-frame coordinate convention explicitly recorded.
- Missing normal/friction/resultant channels stay ``None`` with mask ``False``;
  never replaced with fabricated zeros.
- ``contact_resultant_force_w = contact_normal_force_w + contact_friction_force_w``
  computed ONLY when both components are genuinely present and valid.
- ``net_forces_w`` is NEVER double-counted or substituted.
- ``wrench_6d`` remains ``None`` and masked ``False`` (no genuine 6-axis sensor).
- Privileged simulator keys are strictly rejected from observable inputs and
  isolated in ``UnifiedPrivilegedSidecar``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

UNIFIED_CONTRACT_VERSION = "probe1_unified_embodied_v1.0"
UNIFIED_COORDINATE_FRAME = "world"
UNIFIED_UNITS: Dict[str, str] = {
    "position": "m",
    "velocity": "m/s",
    "angle": "rad",
    "angular_velocity": "rad/s",
    "force": "N",
    "torque": "N*m",
    "timestamp": "ns",
}

WALL_FILTER_NAMES: Tuple[str, ...] = (
    "wall_pos_x",
    "wall_neg_x",
    "wall_pos_y",
    "wall_neg_y",
)

# Strict superset of Research-002 PRIVILEGED_FORBIDDEN_IN_OBSERVABLE + sim params.
PRIVILEGED_FORBIDDEN_KEYS: FrozenSet[str] = frozenset(
    {
        "mu_static",
        "mu_kinetic",
        "static_friction",
        "dynamic_friction",
        "friction_mu",
        "restitution",
        "contact_offset_m",
        "rest_offset_m",
        "stick_radius",
        "bristle_state",
        "bristle_deflection",
        "bristle_velocity",
        "mass_kg",
        "peg_mass_kg",
        "hole_offset_xy_m",
        "peg_pose_se3",
        "hole_pose_se3",
    }
)


def assert_no_privileged_keys_in_observable(mapping: Dict[str, Any]) -> None:
    """Reject any privileged simulator key from entering observable data."""
    if not isinstance(mapping, dict):
        raise ValueError("Observable payload must be a dict.")
    found = sorted(k for k in mapping.keys() if k in PRIVILEGED_FORBIDDEN_KEYS)
    if found:
        raise ValueError(f"Privileged fields forbidden in observable payload: {found}")


def _validate_vector(val: Any, length: int, name: str) -> List[float]:
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {arr.shape}.")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values.")
    return [float(x) for x in arr]


def _validate_wall_matrix(val: Any, num_filters: int, name: str) -> List[List[float]]:
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape != (num_filters, 3):
        raise ValueError(f"{name} must have shape ({num_filters}, 3), got {arr.shape}.")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values.")
    return [[float(c) for c in row] for row in arr]


@dataclass(frozen=True)
class EmbodimentSpec:
    """Explicit embodiment metadata (SI units) so contract stays robot-agnostic."""

    embodiment_id: str
    dof: int
    joint_names: Tuple[str, ...]
    end_effector_frame: str
    joint_lower_rad: Optional[Tuple[float, ...]] = None
    joint_upper_rad: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not self.embodiment_id or self.dof < 1:
            raise ValueError("embodiment_id must be non-empty and dof >= 1.")
        if len(self.joint_names) != self.dof:
            raise ValueError(f"joint_names length {len(self.joint_names)} != dof {self.dof}.")


@dataclass(frozen=True)
class UnifiedModalityMasks:
    """Independent boolean validity masks for every observable modality."""

    joint_pos: bool
    joint_vel: bool
    action: bool
    ee_pose: bool
    contact_normal_force_w: bool
    contact_friction_force_w: bool
    contact_resultant_force_w: bool
    wrench_6d: bool = False

    def __post_init__(self) -> None:
        if self.contact_resultant_force_w and not (
            self.contact_normal_force_w and self.contact_friction_force_w
        ):
            raise ValueError(
                "contact_resultant_force_w mask cannot be True unless both normal and friction masks are True."
            )
        if self.wrench_6d:
            raise ValueError(
                "wrench_6d mask cannot be True: genuine 6-axis wrench telemetry is unavailable."
            )


@dataclass(frozen=True)
class UnifiedPrivilegedSidecar:
    """Explicitly isolated privileged simulator labels (never passed into model inputs)."""

    static_friction: Optional[float] = None
    dynamic_friction: Optional[float] = None
    restitution: Optional[float] = None
    contact_offset_m: Optional[float] = None
    rest_offset_m: Optional[float] = None
    mass_kg: Optional[float] = None
    extra_privileged: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UnifiedObservableStep:
    """One causal SI-unit observable timestep under probe1_unified_embodied_v1.0."""

    control_step_idx: int
    timestamp_ns: int
    control_dt_s: float
    joint_pos_rad: List[float]
    joint_vel_rad_s: List[float]
    action_q_target_rad: List[float]
    ee_pos_w_m: Optional[List[float]]
    ee_quat_wxyz: Optional[List[float]]
    contact_normal_force_w: Optional[List[float]]
    contact_friction_force_w: Optional[List[float]]
    contact_resultant_force_w: Optional[List[float]]
    per_wall_normal_force_w: Optional[List[List[float]]]
    per_wall_friction_force_w: Optional[List[List[float]]]
    per_wall_resultant_force_w: Optional[List[List[float]]]
    wrench_6d: Optional[List[float]]
    contact_state: str
    masks: UnifiedModalityMasks

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp_ns, int) or isinstance(self.timestamp_ns, bool):
            raise ValueError(f"timestamp_ns must be int, got {self.timestamp_ns!r}.")
        if not math.isfinite(self.control_dt_s) or self.control_dt_s <= 0.0:
            raise ValueError(f"control_dt_s must be finite and > 0, got {self.control_dt_s!r}.")
        if self.wrench_6d is not None or self.masks.wrench_6d:
            raise ValueError("wrench_6d must remain None with mask False in v1.0.")
        if self.masks.contact_normal_force_w != (self.contact_normal_force_w is not None):
            raise ValueError("contact_normal_force_w value/mask mismatch.")
        if self.masks.contact_friction_force_w != (self.contact_friction_force_w is not None):
            raise ValueError("contact_friction_force_w value/mask mismatch.")
        if self.masks.contact_resultant_force_w != (self.contact_resultant_force_w is not None):
            raise ValueError("contact_resultant_force_w value/mask mismatch.")


@dataclass(frozen=True)
class UnifiedEpisodeRecord:
    """Observable episode record with optional isolated privileged sidecar."""

    contract_version: str
    episode_id: str
    embodiment: EmbodimentSpec
    units: Dict[str, str]
    coordinate_frame: str
    filter_names: Tuple[str, ...]
    observable_steps: Tuple[UnifiedObservableStep, ...]
    privileged_sidecar: Optional[UnifiedPrivilegedSidecar] = None

    def to_observable_dict(self) -> Dict[str, Any]:
        """Serialize ONLY observable data (never includes privileged_sidecar)."""
        return {
            "contract_version": self.contract_version,
            "episode_id": self.episode_id,
            "embodiment": {
                **asdict(self.embodiment),
                "joint_names": list(self.embodiment.joint_names),
                "joint_lower_rad": list(self.embodiment.joint_lower_rad)
                if self.embodiment.joint_lower_rad is not None
                else None,
                "joint_upper_rad": list(self.embodiment.joint_upper_rad)
                if self.embodiment.joint_upper_rad is not None
                else None,
            },
            "units": dict(self.units),
            "coordinate_frame": self.coordinate_frame,
            "filter_names": list(self.filter_names),
            "observable_steps": [asdict(s) for s in self.observable_steps],
        }

    def observable_sha256(self) -> str:
        raw = json.dumps(
            self.to_observable_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def adapt_franka_step_to_unified(
    obs_dict: Dict[str, Any],
    *,
    num_filters: int = 4,
) -> UnifiedObservableStep:
    """Adapt one Franka 7-DoF + AC.37P5 contact-telemetry dict to ``UnifiedObservableStep``.

    Enforces strict missing-data behavior, zero fabricated zeros, zero
    ``net_forces_w`` double counting, ``wrench_6d`` masked ``False``, and zero
    privileged-key leakage.
    """
    assert_no_privileged_keys_in_observable(obs_dict)

    step_idx = obs_dict.get("control_step_idx")
    ts_ns = obs_dict.get("timestamp_ns")
    dt_s = obs_dict.get("control_dt_s")
    if not isinstance(step_idx, int) or isinstance(step_idx, bool) or step_idx < 0:
        raise ValueError(f"Invalid control_step_idx: {step_idx!r}")
    if not isinstance(ts_ns, int) or isinstance(ts_ns, bool):
        raise ValueError(f"Invalid timestamp_ns: {ts_ns!r}")
    if isinstance(dt_s, bool) or not isinstance(dt_s, (int, float)) or not math.isfinite(float(dt_s)) or float(dt_s) <= 0.0:
        raise ValueError(f"Invalid control_dt_s: {dt_s!r}")

    q_rad = _validate_vector(obs_dict.get("q_rad"), 7, "q_rad")
    dq_rad_s = _validate_vector(obs_dict.get("dq_rad_s"), 7, "dq_rad_s")
    q_target_rad = _validate_vector(obs_dict.get("q_target_rad"), 7, "q_target_rad")

    raw_ee_pos = obs_dict.get("peg_tip_position_m")
    raw_ee_quat = obs_dict.get("peg_root_quat_wxyz")
    ee_pos_valid = raw_ee_pos is not None and raw_ee_quat is not None
    ee_pos = _validate_vector(raw_ee_pos, 3, "peg_tip_position_m") if ee_pos_valid else None
    ee_quat = _validate_vector(raw_ee_quat, 4, "peg_root_quat_wxyz") if ee_pos_valid else None

    # Normal force (world frame, N) — never substitute net_forces_w!
    raw_per_wall_n = obs_dict.get("per_filter_vectors_n")
    raw_net_n = obs_dict.get("contact_normal_force_w")
    per_wall_n: Optional[List[List[float]]] = None
    net_n: Optional[List[float]] = None
    if raw_per_wall_n is not None:
        per_wall_n = _validate_wall_matrix(raw_per_wall_n, num_filters, "per_filter_vectors_n")
        net_n = [float(x) for x in np.asarray(per_wall_n, dtype=np.float64).sum(axis=0)]
    elif raw_net_n is not None:
        net_n = _validate_vector(raw_net_n, 3, "contact_normal_force_w")

    # Friction force (world frame, N) — never fabricate zero when missing!
    raw_per_wall_f = obs_dict.get("per_filter_friction_vectors_n")
    raw_net_f = obs_dict.get("contact_friction_force_w")
    per_wall_f: Optional[List[List[float]]] = None
    net_f: Optional[List[float]] = None
    if raw_per_wall_f is not None:
        per_wall_f = _validate_wall_matrix(raw_per_wall_f, num_filters, "per_filter_friction_vectors_n")
        net_f = [float(x) for x in np.asarray(per_wall_f, dtype=np.float64).sum(axis=0)]
    elif raw_net_f is not None:
        net_f = _validate_vector(raw_net_f, 3, "contact_friction_force_w")

    # Resultant force computed ONLY when both normal and friction are genuinely valid.
    net_r: Optional[List[float]] = None
    per_wall_r: Optional[List[List[float]]] = None
    if net_n is not None and net_f is not None:
        net_r = [float(net_n[i] + net_f[i]) for i in range(3)]
    if per_wall_n is not None and per_wall_f is not None:
        per_wall_r = [
            [float(per_wall_n[w][c] + per_wall_f[w][c]) for c in range(3)]
            for w in range(num_filters)
        ]

    # Genuine 6-axis wrench telemetry is unavailable in current Franka sim scene.
    if obs_dict.get("wrench_6d") is not None:
        raise ValueError(
            "wrench_6d is not currently available in probe1_unified_embodied_v1.0 and must remain None."
        )

    masks = UnifiedModalityMasks(
        joint_pos=True,
        joint_vel=True,
        action=True,
        ee_pose=ee_pos_valid,
        contact_normal_force_w=net_n is not None,
        contact_friction_force_w=net_f is not None,
        contact_resultant_force_w=net_r is not None,
        wrench_6d=False,
    )

    return UnifiedObservableStep(
        control_step_idx=step_idx,
        timestamp_ns=ts_ns,
        control_dt_s=float(dt_s),
        joint_pos_rad=q_rad,
        joint_vel_rad_s=dq_rad_s,
        action_q_target_rad=q_target_rad,
        ee_pos_w_m=ee_pos,
        ee_quat_wxyz=ee_quat,
        contact_normal_force_w=net_n,
        contact_friction_force_w=net_f,
        contact_resultant_force_w=net_r,
        per_wall_normal_force_w=per_wall_n,
        per_wall_friction_force_w=per_wall_f,
        per_wall_resultant_force_w=per_wall_r,
        wrench_6d=None,
        contact_state=str(obs_dict.get("contact_state", "UNVERIFIED")),
        masks=masks,
    )


def serialize_unified_observable_json(record: UnifiedEpisodeRecord) -> str:
    """Serialize observable-only record with canonical SHA-256 (excludes privileged sidecar)."""
    payload = record.to_observable_dict()
    payload["observable_sha256"] = record.observable_sha256()
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def deserialize_unified_observable_json(raw_json: str) -> UnifiedEpisodeRecord:
    """Deserialize and verify canonical SHA-256, units, frame, and masks."""
    raw = json.loads(raw_json)
    if not isinstance(raw, dict):
        raise ValueError("Serialized record must be a JSON object.")
    if raw.get("contract_version") != UNIFIED_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported contract_version {raw.get('contract_version')!r}; expected {UNIFIED_CONTRACT_VERSION!r}."
        )
    if raw.get("coordinate_frame") != UNIFIED_COORDINATE_FRAME:
        raise ValueError(f"Expected coordinate_frame {UNIFIED_COORDINATE_FRAME!r}.")
    if raw.get("units") != UNIFIED_UNITS:
        raise ValueError("SI unit metadata mismatch.")
    if "privileged_sidecar" in raw:
        raise ValueError("Privileged sidecar must never appear inside observable JSON export.")

    recorded_sha = raw.get("observable_sha256")
    stripped = {k: v for k, v in raw.items() if k != "observable_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    if recorded_sha != recomputed:
        raise ValueError("observable_sha256 integrity mismatch.")

    emb_raw = raw["embodiment"]
    emb = EmbodimentSpec(
        embodiment_id=emb_raw["embodiment_id"],
        dof=int(emb_raw["dof"]),
        joint_names=tuple(emb_raw["joint_names"]),
        end_effector_frame=emb_raw["end_effector_frame"],
        joint_lower_rad=tuple(emb_raw["joint_lower_rad"]) if emb_raw.get("joint_lower_rad") is not None else None,
        joint_upper_rad=tuple(emb_raw["joint_upper_rad"]) if emb_raw.get("joint_upper_rad") is not None else None,
    )
    steps: List[UnifiedObservableStep] = []
    for s in raw["observable_steps"]:
        m_raw = s["masks"]
        masks = UnifiedModalityMasks(**m_raw)
        steps.append(
            UnifiedObservableStep(
                control_step_idx=int(s["control_step_idx"]),
                timestamp_ns=int(s["timestamp_ns"]),
                control_dt_s=float(s["control_dt_s"]),
                joint_pos_rad=list(s["joint_pos_rad"]),
                joint_vel_rad_s=list(s["joint_vel_rad_s"]),
                action_q_target_rad=list(s["action_q_target_rad"]),
                ee_pos_w_m=list(s["ee_pos_w_m"]) if s["ee_pos_w_m"] is not None else None,
                ee_quat_wxyz=list(s["ee_quat_wxyz"]) if s["ee_quat_wxyz"] is not None else None,
                contact_normal_force_w=list(s["contact_normal_force_w"]) if s["contact_normal_force_w"] is not None else None,
                contact_friction_force_w=list(s["contact_friction_force_w"]) if s["contact_friction_force_w"] is not None else None,
                contact_resultant_force_w=list(s["contact_resultant_force_w"]) if s["contact_resultant_force_w"] is not None else None,
                per_wall_normal_force_w=s["per_wall_normal_force_w"],
                per_wall_friction_force_w=s["per_wall_friction_force_w"],
                per_wall_resultant_force_w=s["per_wall_resultant_force_w"],
                wrench_6d=s["wrench_6d"],
                contact_state=str(s["contact_state"]),
                masks=masks,
            )
        )
    return UnifiedEpisodeRecord(
        contract_version=raw["contract_version"],
        episode_id=raw["episode_id"],
        embodiment=emb,
        units=dict(raw["units"]),
        coordinate_frame=raw["coordinate_frame"],
        filter_names=tuple(raw["filter_names"]),
        observable_steps=tuple(steps),
        privileged_sidecar=None,
    )


def batch_observable_steps(steps: Sequence[UnifiedObservableStep]) -> Dict[str, np.ndarray]:
    """Batch steps into explicit ``(data, mask)`` tensors where missing entries stay ``NaN`` (never 0)."""
    if not steps:
        raise ValueError("steps must be non-empty.")
    t = len(steps)
    normal = np.full((t, 3), np.nan, dtype=np.float32)
    friction = np.full((t, 3), np.nan, dtype=np.float32)
    resultant = np.full((t, 3), np.nan, dtype=np.float32)
    m_normal = np.zeros((t,), dtype=bool)
    m_friction = np.zeros((t,), dtype=bool)
    m_resultant = np.zeros((t,), dtype=bool)
    m_wrench = np.zeros((t,), dtype=bool)
    for i, s in enumerate(steps):
        if s.masks.contact_normal_force_w and s.contact_normal_force_w is not None:
            normal[i] = np.asarray(s.contact_normal_force_w, dtype=np.float32)
            m_normal[i] = True
        if s.masks.contact_friction_force_w and s.contact_friction_force_w is not None:
            friction[i] = np.asarray(s.contact_friction_force_w, dtype=np.float32)
            m_friction[i] = True
        if s.masks.contact_resultant_force_w and s.contact_resultant_force_w is not None:
            resultant[i] = np.asarray(s.contact_resultant_force_w, dtype=np.float32)
            m_resultant[i] = True
    return {
        "joint_pos_rad": np.asarray([s.joint_pos_rad for s in steps], dtype=np.float32),
        "joint_vel_rad_s": np.asarray([s.joint_vel_rad_s for s in steps], dtype=np.float32),
        "action_q_target_rad": np.asarray([s.action_q_target_rad for s in steps], dtype=np.float32),
        "timestamp_ns": np.asarray([s.timestamp_ns for s in steps], dtype=np.int64),
        "contact_normal_force_w": normal,
        "contact_friction_force_w": friction,
        "contact_resultant_force_w": resultant,
        "mask_normal": m_normal,
        "mask_friction": m_friction,
        "mask_resultant": m_resultant,
        "mask_wrench_6d": m_wrench,
    }
