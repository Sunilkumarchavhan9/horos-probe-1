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
            vec[18:21] = self.contact_position
        return vec

    @classmethod
    def from_vector(cls, vec: Sequence[float], finger_id: int = 0) -> "ContactToken":
        """Deserializes an 18D (v1.0.0) or 21D (v1.1.0) feature vector into a ContactToken."""
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] not in (CONTACT_TOKEN_DIM_V1, CONTACT_TOKEN_DIM_V2):
            raise ContractViolationError(
                f"Expected 18D or 21D contact token vector, got shape {arr.shape}"
            )
        status_idx = int(np.argmax(arr[6:11]))
        contact_pos = (
            (float(arr[18]), float(arr[19]), float(arr[20]))
            if arr.shape[0] == CONTACT_TOKEN_DIM_V2
            else (0.0, 0.0, 0.0)
        )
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
        )

    def to_dict(self, schema_version: str = SCHEMA_VERSION) -> Dict[str, Any]:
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
        return payload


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
) -> List[ContactToken]:
    """Constructs contact tokens from raw sensor/state arrays."""
    n_fingers = len(normal_forces)
    tokens: List[ContactToken] = []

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
        pos = (
            (float(contact_positions[i, 0]), float(contact_positions[i, 1]), float(contact_positions[i, 2]))
            if contact_positions is not None
            else (0.0, 0.0, 0.0)
        )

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
