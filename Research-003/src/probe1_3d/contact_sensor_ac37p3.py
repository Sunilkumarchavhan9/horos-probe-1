"""AC.37P3 — Complete linear contact-force accounting & minimal sensor fixture spec.

Distinguishes normal force (``force_matrix_w``) from friction force
(``friction_forces_w``). Never silently substitutes normal force for total
linear contact force and never treats missing friction data as zero friction.
Explicitly marks contact torque and 6-axis wrench as unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

WALL_FILTER_NAMES: Tuple[str, ...] = (
    "wall_pos_x",
    "wall_neg_x",
    "wall_pos_y",
    "wall_neg_y",
)

EXPECTED_PHYSICS_DT_S = 0.002
EXPECTED_PHYSICS_HZ = 500
EXPECTED_CONTROL_HZ = 100
EXPECTED_SUBSTEPS_PER_CONTROL = 5

CONTACT_OFFSET_M = 0.001
REST_OFFSET_M = 0.0
RADIAL_CLEARANCE_M = 0.00045


@dataclass(frozen=True)
class ContactSensorFixtureCase:
    """Isolated rigid-body test case for sensor-only live qualification (no Franka robot)."""

    case_id: str
    description: str
    expect_normal_nonzero: bool
    expect_friction_nonzero: bool
    analytical_note: str


SENSOR_FIXTURE_CASES: Tuple[ContactSensorFixtureCase, ...] = (
    ContactSensorFixtureCase(
        case_id="case_01_no_contact",
        description="Sensor block suspended above support plane with clearance > contact_offset_m.",
        expect_normal_nonzero=False,
        expect_friction_nonzero=False,
        analytical_note="F_normal = [0, 0, 0] N, F_friction = [0, 0, 0] N, F_resultant = [0, 0, 0] N.",
    ),
    ContactSensorFixtureCase(
        case_id="case_02_static_normal_contact",
        description="Known-mass rigid block resting statically on horizontal plane under gravity.",
        expect_normal_nonzero=True,
        expect_friction_nonzero=False,
        analytical_note="Expected |F_normal_z| = m * g acting upward (+Z) on sensor body.",
    ),
    ContactSensorFixtureCase(
        case_id="case_03_controlled_normal_loading",
        description="Static block with known additional downward external load F_ext.",
        expect_normal_nonzero=True,
        expect_friction_nonzero=False,
        analytical_note="Expected |F_normal_z| = m * g + F_ext acting upward (+Z).",
    ),
    ContactSensorFixtureCase(
        case_id="case_04_controlled_tangential_friction",
        description="Loaded block dragged tangentially at constant velocity across plane.",
        expect_normal_nonzero=True,
        expect_friction_nonzero=True,
        analytical_note="Expected |F_friction_xy| ≈ mu_d * |F_normal_z|, opposing relative slip.",
    ),
    ContactSensorFixtureCase(
        case_id="case_05_separation_after_contact",
        description="Block lifted cleanly above plane beyond contact_offset_m.",
        expect_normal_nonzero=False,
        expect_friction_nonzero=False,
        analytical_note="Forces return cleanly to [0, 0, 0] N with no residual bias.",
    ),
    ContactSensorFixtureCase(
        case_id="case_06_multiple_filtered_wall_partners",
        description="Rigid probe contacting >= 2 of the 4 named wall filter partners simultaneously.",
        expect_normal_nonzero=True,
        expect_friction_nonzero=False,
        analytical_note="Per-wall filter indices preserve exact wall_pos_x/neg_x/pos_y/neg_y attribution.",
    ),
)


def compute_linear_contact_force_accounting(
    *,
    force_matrix_w: Any,
    friction_forces_w: Any,
    filter_names: Sequence[str] = WALL_FILTER_NAMES,
    require_resultant: bool = True,
    max_reported_contacts_per_prim: Optional[int] = None,
    observed_contact_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and combine normal + friction linear contact forces in world frame (N).

    Strict fail-closed rules:
    - Never substitutes ``force_matrix_w`` for total resultant force.
    - Never treats missing ``friction_forces_w`` as zero friction.
    - Explicitly marks ``torque_available=False`` and ``wrench_6d_available=False``.
    """
    errors: List[str] = []
    expected_n = len(filter_names)
    if expected_n == 0:
        raise ValueError("filter_names must be non-empty.")

    def _validate_4d(arr_obj: Any, label: str) -> Optional[np.ndarray]:
        if arr_obj is None:
            errors.append(f"{label} is unavailable")
            return None
        arr = np.asarray(arr_obj, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
            errors.append(f"{label} has invalid shape {arr.shape}; expected (N_env, N_body, {expected_n}, 3)")
            return None
        if arr.shape[2] != expected_n:
            errors.append(f"{label} filter count {arr.shape[2]} != expected {expected_n}")
            return None
        if not bool(np.isfinite(arr).all()):
            errors.append(f"{label} contains non-finite values")
            return None
        return arr

    if (
        max_reported_contacts_per_prim is not None
        and observed_contact_count is not None
        and observed_contact_count > max_reported_contacts_per_prim
    ):
        errors.append(
            f"contact buffer truncation: observed={observed_contact_count} > capacity={max_reported_contacts_per_prim}"
        )

    normal_arr = _validate_4d(force_matrix_w, "force_matrix_w")
    friction_arr = _validate_4d(friction_forces_w, "friction_forces_w")

    if normal_arr is not None and friction_arr is not None and normal_arr.shape != friction_arr.shape:
        errors.append(f"shape mismatch: normal={normal_arr.shape} vs friction={friction_arr.shape}")

    per_wall: Dict[str, Dict[str, Any]] = {}
    net_normal: Optional[List[float]] = None
    net_friction: Optional[List[float]] = None
    net_resultant: Optional[List[float]] = None

    if normal_arr is not None:
        w_n = normal_arr[0, 0]
        net_normal = [float(x) for x in w_n.sum(axis=0)]
    if friction_arr is not None:
        w_f = friction_arr[0, 0]
        net_friction = [float(x) for x in w_f.sum(axis=0)]

    both_valid = (
        normal_arr is not None
        and friction_arr is not None
        and normal_arr.shape == friction_arr.shape
    )
    if both_valid:
        w_n = normal_arr[0, 0]
        w_f = friction_arr[0, 0]
        w_r = w_n + w_f
        net_resultant = [float(x) for x in w_r.sum(axis=0)]
        for i, name in enumerate(filter_names):
            per_wall[name] = {
                "normal_n": [float(x) for x in w_n[i]],
                "friction_n": [float(x) for x in w_f[i]],
                "resultant_n": [float(x) for x in w_r[i]],
                "resultant_norm_n": float(np.linalg.norm(w_r[i])),
            }
    elif normal_arr is not None:
        w_n = normal_arr[0, 0]
        for i, name in enumerate(filter_names):
            per_wall[name] = {
                "normal_n": [float(x) for x in w_n[i]],
                "friction_n": None,
                "resultant_n": None,
                "resultant_norm_n": None,
            }

    total_valid = bool(both_valid and len(errors) == 0)
    passed = total_valid if require_resultant else bool(normal_arr is not None and len(errors) == 0)

    return {
        "passed": passed,
        "status": "COMPLETE_LINEAR_FORCE" if total_valid else "INCOMPLETE_FORCE_TELEMETRY",
        "coordinate_frame": "world",
        "units": "N",
        "filter_names": list(filter_names),
        "normal_available": normal_arr is not None,
        "friction_available": friction_arr is not None,
        "resultant_available": both_valid,
        "net_normal_force_n": net_normal,
        "net_friction_force_n": net_friction,
        "net_resultant_force_n": net_resultant,
        "per_wall_forces_n": per_wall,
        "torque_available": False,
        "wrench_6d_available": False,
        "errors": errors,
    }


def classify_contact_state(
    *,
    contact_pair_generated: bool,
    surface_separation_m: Optional[float],
    resultant_force_norm_n: Optional[float],
    load_threshold_n: float = 0.0,
) -> Dict[str, Any]:
    """Distinguish PhysX contact-shell pair generation from load-bearing contact."""
    if surface_separation_m is None or resultant_force_norm_n is None:
        return {
            "state": "UNVERIFIED",
            "contact_pair_generated": bool(contact_pair_generated),
            "load_bearing_contact": False,
            "penetration_detected": False,
        }
    penetration = float(surface_separation_m) < 0.0
    load_bearing = float(resultant_force_norm_n) > float(load_threshold_n)
    if load_bearing:
        state = "LOAD_BEARING_CONTACT"
    elif contact_pair_generated:
        state = "CONTACT_SHELL_PAIR_ONLY"
    else:
        state = "NO_CONTACT"
    return {
        "state": state,
        "contact_pair_generated": bool(contact_pair_generated),
        "load_bearing_contact": load_bearing,
        "penetration_detected": penetration,
        "surface_separation_m": float(surface_separation_m),
        "contact_offset_m": CONTACT_OFFSET_M,
        "rest_offset_m": REST_OFFSET_M,
    }


def validate_500hz_substep_stream(
    samples: Sequence[Dict[str, Any]],
    *,
    expected_control_steps: int,
    substeps_per_control: int = EXPECTED_SUBSTEPS_PER_CONTROL,
    expected_dt_ns: int = 2_000_000,
    dt_tolerance_ns: int = 100_000,
) -> Dict[str, Any]:
    """Validate strict 500 Hz substep continuity (rejects missing, repeated, out-of-order, 100 Hz downsample)."""
    errors: List[str] = []
    expected_total = int(expected_control_steps) * int(substeps_per_control)
    if len(samples) != expected_total:
        errors.append(
            f"substep count mismatch: got {len(samples)}, expected {expected_total} ({expected_control_steps}x{substeps_per_control})"
        )
    prev_ts: Optional[int] = None
    for idx, s in enumerate(samples):
        ts = s.get("timestamp_ns")
        if not isinstance(ts, int):
            errors.append(f"sample {idx} missing integer timestamp_ns")
            continue
        if prev_ts is not None:
            if ts == prev_ts:
                errors.append(f"sample {idx} has repeated timestamp_ns={ts}")
            elif ts < prev_ts:
                errors.append(f"sample {idx} is out-of-order: {ts} < {prev_ts}")
            elif abs((ts - prev_ts) - expected_dt_ns) > dt_tolerance_ns:
                errors.append(f"sample {idx} dt_ns={ts - prev_ts} outside expected {expected_dt_ns}±{dt_tolerance_ns}")
        prev_ts = ts
        if not s.get("normal_available", False):
            errors.append(f"sample {idx} missing normal force")
        if not s.get("friction_available", False):
            errors.append(f"sample {idx} missing friction force")
    return {
        "valid_500hz_stream": len(errors) == 0,
        "observed_samples": len(samples),
        "expected_samples": expected_total,
        "errors": errors,
    }
