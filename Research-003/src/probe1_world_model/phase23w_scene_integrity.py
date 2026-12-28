"""Phase 2.3W — Unified fail-closed scene-integrity validator.

Verifies the three repaired defects from Phase 2.3V plus the approved initial-state contract:
  - FRANKA_SCENE_READY
  - PEG_HAND_ATTACHMENT_VERIFIED
  - HOLE_GEOMETRY_CONSISTENT
  - PEG_TIP_GEOMETRY_VERIFIED
  - INITIAL_STATE_CONTRACT_VERIFIED
  - SCENE_INTEGRITY_VERIFIED
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.isaac_live_scene import (
    PegHandAttachmentSpec,
    compute_peg_endpoints_w,
    verify_peg_hand_attachment,
)

HOLE_CENTER_CONSISTENCY_TOL_M = 1e-6


def validate_scene_integrity(
    *,
    franka_scene_ready: bool,
    hand_pos_w: Optional[Sequence[float]],
    hand_quat_wxyz: Optional[Sequence[float]],
    peg_pos_w: Optional[Sequence[float]],
    peg_quat_wxyz: Optional[Sequence[float]],
    attachment: PegHandAttachmentSpec,
    physical_hole_center_xy_m: Tuple[float, float],
    controller_hole_center_xy_m: Tuple[float, float],
    peg_length_m: float = 0.060,
    attachment_joint_prim_path: Optional[str] = None,
    initial_state_contract_verified: bool = False,
    require_pointing_down: bool = True,
    hole_tol_m: float = HOLE_CENTER_CONSISTENCY_TOL_M,
) -> Dict[str, Any]:
    """Evaluate all six Phase 2.3W scene-integrity verdicts without inventing loose tolerances."""
    errors: list[str] = []

    # 1. Franka scene readiness
    scene_ok = bool(franka_scene_ready)
    if not scene_ok:
        errors.append("FRANKA_SCENE_READY is False.")

    # 2. Peg-to-hand rigid attachment verification
    att_res: Optional[Dict[str, Any]] = None
    att_ok = False
    if (
        hand_pos_w is not None
        and hand_quat_wxyz is not None
        and peg_pos_w is not None
        and peg_quat_wxyz is not None
    ):
        hp = np.asarray(hand_pos_w, dtype=np.float32).reshape(3)
        hq = np.asarray(hand_quat_wxyz, dtype=np.float32).reshape(4)
        pp = np.asarray(peg_pos_w, dtype=np.float32).reshape(3)
        pq = np.asarray(peg_quat_wxyz, dtype=np.float32).reshape(4)
        if (
            bool(np.all(np.isfinite(hp)))
            and bool(np.all(np.isfinite(hq)))
            and bool(np.all(np.isfinite(pp)))
            and bool(np.all(np.isfinite(pq)))
        ):
            att_res = verify_peg_hand_attachment(hp, hq, pp, pq, attachment)
            att_ok = bool(att_res.get("attached"))
            if not att_ok:
                errors.append(
                    f"Peg-hand attachment drift exceeds tolerance: "
                    f"pos_err_m={att_res.get('pos_err_m'):.6f}, rot_err_rad={att_res.get('rot_err_rad'):.6f}."
                )
        else:
            errors.append("Non-finite hand or peg pose during attachment verification.")
    else:
        errors.append("Missing hand or peg pose for attachment verification.")

    # 3. Single source of truth hole geometry consistency
    px, py = float(physical_hole_center_xy_m[0]), float(physical_hole_center_xy_m[1])
    cx, cy = float(controller_hole_center_xy_m[0]), float(controller_hole_center_xy_m[1])
    hole_discrepancy_m = float(math.hypot(px - cx, py - cy))
    hole_ok = bool(
        math.isfinite(hole_discrepancy_m) and hole_discrepancy_m <= float(hole_tol_m)
    )
    if not hole_ok:
        errors.append(
            f"Physical vs controller hole center mismatch: {hole_discrepancy_m:.6f} m > {hole_tol_m:.6f} m."
        )

    # 4. Peg-tip endpoint verification
    endpoints_info: Optional[Dict[str, Any]] = None
    tip_ok = False
    if peg_pos_w is not None and peg_quat_wxyz is not None:
        pp = np.asarray(peg_pos_w, dtype=np.float32).reshape(3)
        pq = np.asarray(peg_quat_wxyz, dtype=np.float32).reshape(4)
        hq_arg = np.asarray(hand_quat_wxyz, dtype=np.float32).reshape(4) if hand_quat_wxyz is not None else None
        endpoints_info = compute_peg_endpoints_w(
            pp, pq, peg_length_m=peg_length_m, hand_quat_wxyz=hq_arg
        )
        aligned_ok = endpoints_info["aligned_with_hand_z"] is not False
        down_ok = (not require_pointing_down) or bool(endpoints_info["pointing_down_in_world"])
        tip_ok = bool(aligned_ok and down_ok)
        if not aligned_ok:
            errors.append("Peg local +Z axis is not aligned with panda_hand local +Z axis.")
        if not down_ok:
            errors.append("Peg insertion tip (+0.5*L along local +Z) is not pointing downward in world frame.")
    else:
        errors.append("Missing peg pose for peg-tip endpoint verification.")

    # 5. Initial state contract
    init_ok = bool(initial_state_contract_verified)
    if not init_ok:
        errors.append("INITIAL_STATE_CONTRACT_VERIFIED is False.")

    overall_ok = bool(scene_ok and att_ok and hole_ok and tip_ok and init_ok)

    def _to_list(val: Any) -> Optional[list[float]]:
        if val is None:
            return None
        return [round(float(x), 6) for x in np.asarray(val, dtype=np.float64).reshape(-1)]

    return {
        "FRANKA_SCENE_READY": scene_ok,
        "PEG_HAND_ATTACHMENT_VERIFIED": att_ok,
        "HOLE_GEOMETRY_CONSISTENT": hole_ok,
        "PEG_TIP_GEOMETRY_VERIFIED": tip_ok,
        "INITIAL_STATE_CONTRACT_VERIFIED": init_ok,
        "SCENE_INTEGRITY_VERIFIED": overall_ok,
        "errors": errors,
        "measurements": {
            "hand_world_pos_m": _to_list(hand_pos_w),
            "hand_world_quat_wxyz": _to_list(hand_quat_wxyz),
            "peg_root_world_pos_m": _to_list(peg_pos_w),
            "peg_root_world_quat_wxyz": _to_list(peg_quat_wxyz),
            "peg_tip_world_pos_m": _to_list(endpoints_info["insertion_tip_w"]) if endpoints_info else None,
            "peg_local_pos_z_endpoint_w_m": _to_list(endpoints_info["local_pos_z_endpoint_w"]) if endpoints_info else None,
            "peg_local_neg_z_endpoint_w_m": _to_list(endpoints_info["local_neg_z_endpoint_w"]) if endpoints_info else None,
            "insertion_tip_local_sign": endpoints_info["insertion_tip_local_sign"] if endpoints_info else None,
            "peg_pointing_down_in_world": endpoints_info["pointing_down_in_world"] if endpoints_info else None,
            "peg_aligned_with_hand_z": endpoints_info["aligned_with_hand_z"] if endpoints_info else None,
            "peg_length_m": float(peg_length_m),
            "attachment_joint_prim_path": attachment_joint_prim_path,
            "attachment": att_res,
            "physical_hole_center_xy_m": [px, py],
            "controller_hole_center_xy_m": [cx, cy],
            "hole_center_discrepancy_m": round(hole_discrepancy_m, 9),
        },
    }
