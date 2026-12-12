"""Non-privileged 15D state/wrench & action adapter for frozen HCTT-256 Exp 3B on Benchmark v0.1.

Audited against:
- Research-002/src/environment/peg_in_hole_env.py (mm, mm/s, degrees, N/N*m, 50 Hz)
- Research-002/experiments/stage3_production (dt_s=0.01, peg_pos mm, peg_vel mm/s, peg_rot deg, wrench N/N*m)
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from .isaac_peginhole_env import assert_no_privileged_keys


def rotation_matrix_to_rpy_rad(rot: np.ndarray) -> np.ndarray:
    """Converts a 3x3 SO(3) rotation matrix to roll, pitch, yaw (radians, XYZ)."""
    if rot.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {rot.shape}.")
    sy = float(np.hypot(rot[0, 0], rot[1, 0]))
    singular = sy < 1e-6
    if not singular:
        roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    else:
        roll = float(np.arctan2(-rot[1, 2], rot[1, 1]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


class HCTT15DNonPrivilegedAdapter:
    """Converts Benchmark v0.1 observable telemetry into HCTT-256's exact 15D peg_in_hole contract.

    Contract:
      [0:3]   peg-tip position relative to nominal hole frame (mm)
      [3:6]   peg-tip linear velocity in nominal hole frame, including omega x r (mm/s)
      [6:9]   peg-tip relative RPY orientation (degrees)
      [9:15]  six-axis wrench at peg tip in nominal hole frame (N, N*m), with moment-arm transform

    Strictly rejects privileged simulator keys (`peg_pose_se3`, `hole_pose_se3`, `friction_mu`, `mass_kg`).
    """

    def __init__(
        self,
        nominal_hole_pose_se3: Optional[np.ndarray] = None,
        ee_to_peg_tip_se3: Optional[np.ndarray] = None,
    ) -> None:
        if nominal_hole_pose_se3 is None:
            self.nominal_hole_pose_se3 = np.eye(4, dtype=np.float64)
        else:
            mat = np.asarray(nominal_hole_pose_se3, dtype=np.float64)
            if mat.shape != (4, 4):
                raise ValueError(f"Expected (4, 4) nominal_hole_pose_se3, got {mat.shape}.")
            self.nominal_hole_pose_se3 = mat

        if ee_to_peg_tip_se3 is None:
            self.ee_to_peg_tip_se3 = np.eye(4, dtype=np.float64)
            self.ee_to_peg_tip_se3[2, 3] = 0.060  # 60 mm peg length along EE +Z
        else:
            mat2 = np.asarray(ee_to_peg_tip_se3, dtype=np.float64)
            if mat2.shape != (4, 4):
                raise ValueError(f"Expected (4, 4) ee_to_peg_tip_se3, got {mat2.shape}.")
            self.ee_to_peg_tip_se3 = mat2

        self._inv_hole = np.linalg.inv(self.nominal_hole_pose_se3)

    def convert_step(self, obs_dict: Dict[str, Any], *, wrench_in_world_frame: bool = False) -> np.ndarray:
        assert_no_privileged_keys(obs_dict)
        ee_pose = np.asarray(obs_dict["ee_pose_se3"], dtype=np.float64)
        ee_twist = np.asarray(obs_dict["ee_twist"], dtype=np.float64)
        wrench_6d = np.asarray(obs_dict["wrench_6d"], dtype=np.float64)
        if ee_pose.shape != (4, 4) or ee_twist.shape != (6,) or wrench_6d.shape != (6,):
            raise ValueError("Invalid ee_pose_se3, ee_twist, or wrench_6d shape.")

        # 1. Peg-tip pose in nominal hole frame
        peg_pose_world = ee_pose @ self.ee_to_peg_tip_se3
        rel_peg_pose = self._inv_hole @ peg_pose_world
        peg_pos_mm = (rel_peg_pose[:3, 3] * 1000.0).astype(np.float32)

        # 2. Peg-tip linear velocity including rotational lever-arm contribution: v_peg = v_ee + omega x r
        r_ee_to_peg_ee = self.ee_to_peg_tip_se3[:3, 3]
        r_ee_to_peg_w = ee_pose[:3, :3] @ r_ee_to_peg_ee
        v_ee_w = ee_twist[:3]
        omega_ee_w = ee_twist[3:6]
        v_peg_w = v_ee_w + np.cross(omega_ee_w, r_ee_to_peg_w)
        v_peg_hole_mm_s = ((self._inv_hole[:3, :3] @ v_peg_w) * 1000.0).astype(np.float32)

        # 3. Orientation in DEGREES (matching PegInHoleEnv & Stage 3 15D contract)
        rpy_deg = np.rad2deg(rotation_matrix_to_rpy_rad(rel_peg_pose[:3, :3])).astype(np.float32)

        # 4. Wrench transformation to peg tip in nominal hole frame (with moment-arm r x F)
        f_in = wrench_6d[:3]
        tau_in = wrench_6d[3:6]
        if wrench_in_world_frame:
            r_hole_w = self._inv_hole[:3, :3]
            f_hole = r_hole_w @ f_in
            tau_hole = r_hole_w @ (tau_in - np.cross(r_ee_to_peg_w, f_in))
        else:
            r_hole_ee = self._inv_hole[:3, :3] @ ee_pose[:3, :3]
            f_hole = r_hole_ee @ f_in
            tau_hole = r_hole_ee @ (tau_in - np.cross(r_ee_to_peg_ee, f_in))
        wrench_peg_hole = np.concatenate([f_hole, tau_hole], axis=0).astype(np.float32)

        state_15d = np.concatenate([peg_pos_mm, v_peg_hole_mm_s, rpy_deg, wrench_peg_hole], axis=0)
        if state_15d.shape != (15,) or not np.all(np.isfinite(state_15d)):
            raise ValueError("Adapter produced invalid 15D state vector.")
        return state_15d

    def convert_action_100hz_m_rad_to_hctt_mm_deg(self, delta_pose_world_m_rad: np.ndarray) -> np.ndarray:
        """Converts a 10 ms world-frame [m, rad] delta pose to [mm, deg] in nominal hole frame."""
        act = np.asarray(delta_pose_world_m_rad, dtype=np.float64)
        if act.shape != (6,):
            raise ValueError(f"Expected (6,) action, got {act.shape}.")
        dpos_mm = (self._inv_hole[:3, :3] @ act[:3]) * 1000.0
        drot_deg = np.rad2deg(self._inv_hole[:3, :3] @ act[3:6])
        return np.concatenate([dpos_mm, drot_deg], axis=0).astype(np.float32)
