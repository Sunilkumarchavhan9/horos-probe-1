"""HOROS PROBE-1 — Contact Token Specification and Serialization.

Defines the non-privileged contact token representation for variable-contact
multi-finger manipulation (N in {3, 4, 5}).

Each contact token encapsulates strictly observable, non-privileged physical
quantities at a single contact interface:
- Normal force Fn (scalar >= 0)
- Shear force Fs (2D tangential vector)
- Local deformation delta (scalar >= 0)
- Slip velocity v_slip (2D tangential relative velocity)
- Contact status (5-class one-hot: UNCONTACTED, STICKING, INCIPIENT_SLIP, GROSS_SLIP, BREAKING)
- Surface normal orientation (3D unit vector)
- Localized action history (3D localized command delta)
- Sensor confidence / SNR metric in [0, 1]
- Object-relative 3D contact coordinates (x, y, z) in millimeters (Schema v1.1.0)

Strictly prohibits ground-truth privileged parameters (true friction coefficient mu,
true object mass m, true inertial tensor I, or future contact forces).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .contracts import ContractViolationError

SCHEMA_VERSION = "1.1.0"
CONTACT_TOKEN_DIM_V1 = 18
CONTACT_TOKEN_DIM_V2 = 21
CONTACT_TOKEN_DIM = CONTACT_TOKEN_DIM_V2
MAX_SUPPORTED_CONTACTS = 5
MIN_SUPPORTED_CONTACTS = 3


class ContactStatus(enum.IntEnum):
    UNCONTACTED = 0
    STICKING = 1
    INCIPIENT_SLIP = 2
    GROSS_SLIP = 3
    BREAKING = 4


class GeometryValidity(str, enum.Enum):
    """Explicit validity state for 3D contact geometry."""
    VALID_MEASURED = "VALID_MEASURED"
    MISSING = "MISSING"
    INVALID = "INVALID"
    ESTIMATED_OR_INFERRED = "ESTIMATED_OR_INFERRED"


class CoordinateFrame(str, enum.Enum):
    """Coordinate convention for 3D contact positions (units: millimeters in token, meters in dynamics)."""
    WORLD = "WORLD"
    OBJECT_ORIGIN = "OBJECT_ORIGIN"
    COM_RELATIVE = "COM_RELATIVE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ContactToken:
    """Observable physical state at an individual physical contact point."""
    finger_id: int
    normal_force: float
    shear_force: Tuple[float, float]
    deformation: float
    slip_velocity: Tuple[float, float]
    status: ContactStatus
    surface_normal: Tuple[float, float, float]
    action_history: Tuple[float, float, float]
    sensor_confidence: float = 1.0
    contact_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    geometry_validity: Optional[GeometryValidity] = None
    coordinate_frame: Optional[CoordinateFrame] = None

    def __post_init__(self):
        pos_arr = np.asarray(self.contact_position, dtype=np.float64)
        is_finite_pos = pos_arr.shape == (3,) and bool(np.all(np.isfinite(pos_arr)))
        if self.geometry_validity is None:
            if not is_finite_pos:
                resolved = GeometryValidity.INVALID
            elif np.allclose(pos_arr, 0.0, atol=1e-12):
                # Default (0, 0, 0) without explicit VALID_MEASURED flag is treated as MISSING
                resolved = GeometryValidity.MISSING
            else:
                resolved = GeometryValidity.VALID_MEASURED
            object.__setattr__(self, "geometry_validity", resolved)
        elif not is_finite_pos and self.geometry_validity != GeometryValidity.MISSING:
            object.__setattr__(self, "geometry_validity", GeometryValidity.INVALID)

        # Only apply OBJECT_ORIGIN default when coordinate_frame was omitted (None);
        # an explicitly supplied CoordinateFrame.UNKNOWN must be preserved.
        if self.coordinate_frame is None:
            if (
                self.geometry_validity == GeometryValidity.VALID_MEASURED
                and is_finite_pos
                and not np.allclose(pos_arr, 0.0, atol=1e-12)
            ):
                object.__setattr__(self, "coordinate_frame", CoordinateFrame.OBJECT_ORIGIN)
            else:
                object.__setattr__(self, "coordinate_frame", CoordinateFrame.UNKNOWN)

    @property
    def has_valid_geometry(self) -> bool:
        """True only when contact_position is measured or inferred and finite (not MISSING/INVALID)."""
        return self.geometry_validity in (
            GeometryValidity.VALID_MEASURED,
            GeometryValidity.ESTIMATED_OR_INFERRED,
        )

    def to_vector(self, schema_version: str = SCHEMA_VERSION) -> np.ndarray:
        """Serializes token into a feature vector (21D for v1.1.0, 18D for v1.0.0)."""
        if schema_version == "1.0.0":
            dim = CONTACT_TOKEN_DIM_V1
        elif schema_version == "1.1.0":
            dim = CONTACT_TOKEN_DIM_V2
        else:
            raise ContractViolationError(f"Unsupported contact token schema_version: {schema_version}")

        status_one_hot = np.zeros(5, dtype=np.float32)
        status_one_hot[int(self.status)] = 1.0

        vec = np.empty(dim, dtype=np.float32)
        vec[0] = max(0.0, float(self.normal_force))
        vec[1:3] = self.shear_force
        vec[3] = max(0.0, float(self.deformation))
        vec[4:6] = self.slip_velocity
        vec[6:11] = status_one_hot
        vec[11:14] = self.surface_normal
        vec[14:17] = self.action_history
        vec[17] = float(np.clip(self.sensor_confidence, 0.0, 1.0))
        if dim == CONTACT_TOKEN_DIM_V2:
            if self.has_valid_geometry:
                vec[18:21] = self.contact_position
            else:
                vec[18:21] = (0.0, 0.0, 0.0)
        return vec

    @classmethod
    def from_vector(
        cls,
        vec: Sequence[float],
        finger_id: int = 0,
        geometry_validity: Optional[GeometryValidity] = None,
        coordinate_frame: Optional[CoordinateFrame] = None,
    ) -> "ContactToken":
        """Deserializes an 18D (v1.0.0) or 21D (v1.1.0) feature vector into a ContactToken."""
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] not in (CONTACT_TOKEN_DIM_V1, CONTACT_TOKEN_DIM_V2):
            raise ContractViolationError(
                f"Expected 18D or 21D contact token vector, got shape {arr.shape}"
            )
        status_idx = int(np.argmax(arr[6:11]))
        if arr.shape[0] == CONTACT_TOKEN_DIM_V2:
            contact_pos = (float(arr[18]), float(arr[19]), float(arr[20]))
            inferred_validity = geometry_validity
            resolved_frame = coordinate_frame
        else:
            if geometry_validity in (GeometryValidity.VALID_MEASURED, GeometryValidity.ESTIMATED_OR_INFERRED):
                raise ContractViolationError(
                    "18D v1.0.0 contact token vector contains no position fields and cannot carry valid geometry"
                )
            if coordinate_frame not in (None, CoordinateFrame.UNKNOWN):
                raise ContractViolationError(
                    "18D v1.0.0 contact token vector contains no position fields and cannot carry a coordinate frame"
                )
            contact_pos = (0.0, 0.0, 0.0)
            inferred_validity = GeometryValidity.MISSING
            resolved_frame = CoordinateFrame.UNKNOWN
        return cls(
            finger_id=finger_id,
            normal_force=float(arr[0]),
            shear_force=(float(arr[1]), float(arr[2])),
            deformation=float(arr[3]),
            slip_velocity=(float(arr[4]), float(arr[5])),
            status=ContactStatus(status_idx),
            surface_normal=(float(arr[11]), float(arr[12]), float(arr[13])),
            action_history=(float(arr[14]), float(arr[15]), float(arr[16])),
            sensor_confidence=float(arr[17]),
            contact_position=contact_pos,
            geometry_validity=inferred_validity,
            coordinate_frame=resolved_frame,
        )

    def to_dict(self, schema_version: str = SCHEMA_VERSION) -> Dict[str, Any]:
        cf_val = (self.coordinate_frame or CoordinateFrame.UNKNOWN).value
        payload: Dict[str, Any] = {
            "schema_version": schema_version,
            "finger_id": self.finger_id,
            "normal_force": float(self.normal_force),
            "shear_force": [float(f) for f in self.shear_force],
            "deformation": float(self.deformation),
            "slip_velocity": [float(v) for v in self.slip_velocity],
            "status": self.status.name,
            "surface_normal": [float(n) for n in self.surface_normal],
            "action_history": [float(a) for a in self.action_history],
            "sensor_confidence": float(self.sensor_confidence),
        }
        if schema_version != "1.0.0":
            payload["contact_position"] = [float(c) for c in self.contact_position]
            payload["geometry_validity"] = (self.geometry_validity or GeometryValidity.MISSING).value
            payload["coordinate_frame"] = cf_val
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ContactToken":
        """Deserializes v1.0.0 or v1.1.0 ContactToken dictionary payloads."""
        sv = str(payload.get("schema_version", "1.0.0"))
        if sv not in ("1.0.0", "1.1.0"):
            raise ContractViolationError(f"Unsupported contact token schema_version: {sv}")

        has_pos = "contact_position" in payload and sv != "1.0.0"
        if has_pos:
            raw_pos = payload["contact_position"]
            if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 3:
                raise ContractViolationError(
                    f"contact_position must be a 3-element sequence, got {raw_pos}"
                )
            pos_arr = np.asarray(raw_pos, dtype=np.float64)
            pos = (float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2]))
            is_finite_pos = bool(np.all(np.isfinite(pos_arr)))
        else:
            pos = (0.0, 0.0, 0.0)
            is_finite_pos = False

        gv_raw = payload.get("geometry_validity") if has_pos else None
        if gv_raw is not None:
            gv = GeometryValidity(gv_raw)
        elif has_pos:
            if not is_finite_pos:
                gv = GeometryValidity.INVALID
            elif np.allclose(pos, 0.0, atol=1e-12):
                # Metadata-free [0,0,0] placeholder remains MISSING
                gv = GeometryValidity.MISSING
            else:
                gv = GeometryValidity.VALID_MEASURED
        else:
            gv = GeometryValidity.MISSING

        cf_raw = payload.get("coordinate_frame") if has_pos else None
        cf = CoordinateFrame(cf_raw) if cf_raw is not None else (
            CoordinateFrame.OBJECT_ORIGIN if gv == GeometryValidity.VALID_MEASURED else CoordinateFrame.UNKNOWN
        )
        return cls(
            finger_id=int(payload["finger_id"]),
            normal_force=float(payload["normal_force"]),
            shear_force=(float(payload["shear_force"][0]), float(payload["shear_force"][1])),
            deformation=float(payload["deformation"]),
            slip_velocity=(float(payload["slip_velocity"][0]), float(payload["slip_velocity"][1])),
            status=ContactStatus[str(payload["status"])],
            surface_normal=(
                float(payload["surface_normal"][0]),
                float(payload["surface_normal"][1]),
                float(payload["surface_normal"][2]),
            ),
            action_history=(
                float(payload["action_history"][0]),
                float(payload["action_history"][1]),
                float(payload["action_history"][2]),
            ),
            sensor_confidence=float(payload.get("sensor_confidence", 1.0)),
            contact_position=(pos[0], pos[1], pos[2]),
            geometry_validity=gv,
            coordinate_frame=cf,
        )


@dataclass
class ContactFrame:
    """Collection of contact tokens for a single multi-finger observation timestep."""
    timestep: int
    tokens: List[ContactToken]
    max_fingers: int = MAX_SUPPORTED_CONTACTS
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if len(self.tokens) > self.max_fingers:
            raise ContractViolationError(
                f"Number of contact tokens ({len(self.tokens)}) exceeds max_fingers ({self.max_fingers})"
            )
        if self.schema_version not in ("1.0.0", "1.1.0"):
            raise ContractViolationError(f"Unsupported schema_version: {self.schema_version}")

    @property
    def num_active_contacts(self) -> int:
        return sum(1 for t in self.tokens if t.status != ContactStatus.UNCONTACTED)

    def to_tensor(self, token_dim: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Converts frame to tensors: (tokens_tensor, mask_tensor).

        Returns:
            tokens: (max_fingers, token_dim) where default token_dim matches schema_version.
            mask: (max_fingers,) boolean tensor where True = valid/present contact.
        """
        if token_dim is None:
            dim = CONTACT_TOKEN_DIM_V1 if self.schema_version == "1.0.0" else CONTACT_TOKEN_DIM_V2
            sv = self.schema_version
        elif token_dim == CONTACT_TOKEN_DIM_V1:
            dim = CONTACT_TOKEN_DIM_V1
            sv = "1.0.0"
        elif token_dim == CONTACT_TOKEN_DIM_V2:
            dim = CONTACT_TOKEN_DIM_V2
            sv = "1.1.0"
        else:
            raise ContractViolationError(f"Unsupported contact token_dim: {token_dim}")

        feats = np.zeros((self.max_fingers, dim), dtype=np.float32)
        mask = np.zeros(self.max_fingers, dtype=bool)

        for i, token in enumerate(self.tokens):
            if i >= self.max_fingers:
                break
            feats[i] = token.to_vector(schema_version=sv)
            mask[i] = True

        return torch.from_numpy(feats), torch.from_numpy(mask)


def _validate_vec3(vec: Any, name: str) -> np.ndarray:
    """Validates that `vec` is a finite 3-component vector (rejecting scalars and wrong shapes)."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ContractViolationError(f"{name} must be a finite 3-component vector, got {vec}")
    return arr


def _validate_so3(rot: Any, name: str) -> np.ndarray:
    """Validates that `rot` is a finite proper 3x3 rotation matrix (det == +1)."""
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        raise ContractViolationError(f"{name} must be a finite 3x3 rotation matrix")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-4):
        raise ContractViolationError(f"{name} must be a proper SO(3) rotation matrix (det=+1)")
    return r


def transform_contact_position(
    position_mm: Sequence[float],
    from_frame: CoordinateFrame,
    to_frame: CoordinateFrame,
    object_origin_world_mm: Optional[Sequence[float]] = None,
    object_rotation_world: Optional[np.ndarray] = None,
    com_offset_in_object_mm: Optional[Sequence[float]] = None,
) -> Tuple[float, float, float]:
    """Converts a 3D contact position (mm) between WORLD, OBJECT_ORIGIN, and COM_RELATIVE frames.

    Raises ContractViolationError if required frame transformation metadata is missing,
    malformed, or if either frame is CoordinateFrame.UNKNOWN.
    """
    pos = _validate_vec3(position_mm, "position_mm")
    if from_frame == CoordinateFrame.UNKNOWN or to_frame == CoordinateFrame.UNKNOWN:
        raise ContractViolationError("Cannot transform contact position with UNKNOWN coordinate frame")
    if from_frame == to_frame:
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    # Step 1: convert from `from_frame` to `OBJECT_ORIGIN`
    if from_frame == CoordinateFrame.OBJECT_ORIGIN:
        pos_obj = pos
    elif from_frame == CoordinateFrame.COM_RELATIVE:
        if com_offset_in_object_mm is None:
            raise ContractViolationError("com_offset_in_object_mm required to convert from COM_RELATIVE")
        com_off = _validate_vec3(com_offset_in_object_mm, "com_offset_in_object_mm")
        pos_obj = pos + com_off
    elif from_frame == CoordinateFrame.WORLD:
        if object_origin_world_mm is None or object_rotation_world is None:
            raise ContractViolationError(
                "object_origin_world_mm and object_rotation_world required to convert from WORLD"
            )
        origin = _validate_vec3(object_origin_world_mm, "object_origin_world_mm")
        rot = _validate_so3(object_rotation_world, "object_rotation_world")
        pos_obj = rot.T @ (pos - origin)
    else:
        raise ContractViolationError(f"Unsupported source frame: {from_frame}")

    # Step 2: convert from `OBJECT_ORIGIN` to `to_frame`
    if to_frame == CoordinateFrame.OBJECT_ORIGIN:
        out = pos_obj
    elif to_frame == CoordinateFrame.COM_RELATIVE:
        if com_offset_in_object_mm is None:
            raise ContractViolationError(
                "com_offset_in_object_mm is required; refusing to silently treat OBJECT_ORIGIN as COM_RELATIVE"
            )
        com_off = _validate_vec3(com_offset_in_object_mm, "com_offset_in_object_mm")
        out = pos_obj - com_off
    elif to_frame == CoordinateFrame.WORLD:
        if object_origin_world_mm is None or object_rotation_world is None:
            raise ContractViolationError(
                "object_origin_world_mm and object_rotation_world required to convert to WORLD"
            )
        origin = _validate_vec3(object_origin_world_mm, "object_origin_world_mm")
        rot = _validate_so3(object_rotation_world, "object_rotation_world")
        out = origin + (rot @ pos_obj)
    else:
        raise ContractViolationError(f"Unsupported target frame: {to_frame}")

    return (float(out[0]), float(out[1]), float(out[2]))


def extract_com_relative_lever_arms_m(
    tokens: Sequence[ContactToken],
    com_offset_in_object_mm: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts COM-relative lever arms in meters and a validity mask from contact tokens.

    Unavailable (MISSING), INVALID, or UNKNOWN-frame geometry is marked invalid in the
    returned boolean mask and never treated as a valid zero vector for dynamics/inertia.
    """
    if com_offset_in_object_mm is not None:
        _validate_vec3(com_offset_in_object_mm, "com_offset_in_object_mm")

    n = len(tokens)
    arms_m = np.zeros((n, 3), dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    for i, tok in enumerate(tokens):
        if tok.status == ContactStatus.UNCONTACTED or not tok.has_valid_geometry:
            continue
        if tok.coordinate_frame == CoordinateFrame.COM_RELATIVE:
            arms_m[i] = np.asarray(tok.contact_position, dtype=np.float64) * 1e-3
            valid_mask[i] = True
        elif tok.coordinate_frame == CoordinateFrame.OBJECT_ORIGIN and com_offset_in_object_mm is not None:
            com_pos_mm = transform_contact_position(
                tok.contact_position,
                from_frame=CoordinateFrame.OBJECT_ORIGIN,
                to_frame=CoordinateFrame.COM_RELATIVE,
                com_offset_in_object_mm=com_offset_in_object_mm,
            )
            arms_m[i] = np.asarray(com_pos_mm, dtype=np.float64) * 1e-3
            valid_mask[i] = True
    return arms_m, valid_mask


def extract_contact_tokens_from_raw_state(
    normal_forces: np.ndarray,
    shear_forces: np.ndarray,
    slip_velocities: np.ndarray,
    deformations: Optional[np.ndarray] = None,
    surface_normals: Optional[np.ndarray] = None,
    action_deltas: Optional[np.ndarray] = None,
    confidences: Optional[np.ndarray] = None,
    contact_threshold: float = 0.05,
    slip_threshold: float = 0.005,
    contact_positions: Optional[np.ndarray] = None,
    coordinate_frame: Optional[CoordinateFrame] = None,
    geometry_validities: Optional[Sequence[GeometryValidity]] = None,
) -> List[ContactToken]:
    """Constructs contact tokens from raw sensor/state arrays."""
    n_fingers = len(normal_forces)
    tokens: List[ContactToken] = []

    if contact_positions is None:
        if geometry_validities is not None and any(
            g in (GeometryValidity.VALID_MEASURED, GeometryValidity.ESTIMATED_OR_INFERRED)
            for g in geometry_validities
        ):
            raise ContractViolationError(
                "Cannot mark geometry as VALID_MEASURED or ESTIMATED_OR_INFERRED when contact_positions is None"
            )
        if coordinate_frame not in (None, CoordinateFrame.UNKNOWN):
            raise ContractViolationError(
                "Cannot assign non-UNKNOWN coordinate_frame when contact_positions is None"
            )

    for i in range(n_fingers):
        fn = float(normal_forces[i])
        fs = (float(shear_forces[i, 0]), float(shear_forces[i, 1])) if shear_forces.ndim > 1 else (float(shear_forces[i]), 0.0)
        v_slip = (float(slip_velocities[i, 0]), float(slip_velocities[i, 1])) if slip_velocities.ndim > 1 else (float(slip_velocities[i]), 0.0)
        v_mag = np.hypot(v_slip[0], v_slip[1])

        # Infer operational contact status
        if fn < contact_threshold:
            status = ContactStatus.UNCONTACTED
        elif v_mag > slip_threshold * 2.0:
            status = ContactStatus.GROSS_SLIP
        elif v_mag > slip_threshold:
            status = ContactStatus.INCIPIENT_SLIP
        else:
            status = ContactStatus.STICKING

        def_val = float(deformations[i]) if deformations is not None else max(0.0, fn * 0.01)
        sn = (float(surface_normals[i, 0]), float(surface_normals[i, 1]), float(surface_normals[i, 2])) if surface_normals is not None else (0.0, 0.0, 1.0)
        act = (float(action_deltas[i, 0]), float(action_deltas[i, 1]), float(action_deltas[i, 2])) if action_deltas is not None else (0.0, 0.0, 0.0)
        conf = float(confidences[i]) if confidences is not None else 1.0

        if contact_positions is not None:
            pos_arr = np.asarray(contact_positions[i], dtype=np.float64)
            if pos_arr.shape != (3,):
                pos = (0.0, 0.0, 0.0)
                gv = GeometryValidity.INVALID
                cf = coordinate_frame if coordinate_frame is not None else CoordinateFrame.UNKNOWN
            else:
                pos = (float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2]))
                if geometry_validities is not None:
                    gv = geometry_validities[i]
                elif np.all(np.isfinite(pos_arr)):
                    gv = GeometryValidity.VALID_MEASURED
                else:
                    gv = GeometryValidity.INVALID
                cf = coordinate_frame
        else:
            pos = (0.0, 0.0, 0.0)
            gv = geometry_validities[i] if geometry_validities is not None else GeometryValidity.MISSING
            cf = CoordinateFrame.UNKNOWN

        tokens.append(
            ContactToken(
                finger_id=i,
                normal_force=fn,
                shear_force=fs,
                deformation=def_val,
                slip_velocity=v_slip,
                status=status,
                surface_normal=sn,
                action_history=act,
                sensor_confidence=conf,
                contact_position=pos,
                geometry_validity=gv,
                coordinate_frame=cf,
            )
        )

    return tokens


def assert_no_privileged_contact_data(data: Dict[str, Any]) -> None:
    """Verifies that no privileged parameters are passed into the contact token pipeline."""
    forbidden = {
        "ground_truth_friction",
        "ground_truth_mass",
        "true_friction_coefficient",
        "true_mass",
        "true_inertia",
        "friction_coefficient_gt",
        "mass_gt",
        "mu_ground_truth",
    }
    found = forbidden.intersection(set(data.keys()))
    if found:
        raise ContractViolationError(
            f"Privileged simulation parameters detected in contact token pipeline: {sorted(found)}"
        )
