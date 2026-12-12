"""Non-privileged 15D input adapter for frozen HCTT-256 Exp 3B on Benchmark v0.1."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from .isaac_peginhole_env import assert_no_privileged_keys


def rotation_matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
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
    return np.array([roll, pitch, yaw], dtype=np.float32)


class HCTT15DNonPrivilegedAdapter:
    """Converts Benchmark v0.1 observable telemetry into HCTT-256's 15D peg_in_hole state.

    Never reads privileged simulator ground truth (`peg_pose_se3`, `hole_pose_se3`,
    `friction_mu`, `mass_kg`, etc.). Uses observable end-effector pose from robot FK,
    observable EE twist, observable wrist 6-axis wrench, and a calibrated/nominal
    workspace fixture frame `nominal_hole_pose_se3` (from workspace camera calibration).
    """

    def __init__(self, nominal_hole_pose_se3: Optional[np.ndarray] = None) -> None:
        if nominal_hole_pose_se3 is None:
            self.nominal_hole_pose_se3 = np.eye(4, dtype=np.float64)
        else:
            mat = np.asarray(nominal_hole_pose_se3, dtype=np.float64)
            if mat.shape != (4, 4):
                raise ValueError(f"Expected (4, 4) nominal_hole_pose_se3, got {mat.shape}.")
            self.nominal_hole_pose_se3 = mat
        self._inv_hole = np.linalg.inv(self.nominal_hole_pose_se3)

    def convert_step(self, obs_dict: Dict[str, Any]) -> np.ndarray:
        """Maps one observable step dict to a 15D float32 state vector:
        [0:3]  rel_pos_mm (EE/peg tip relative to nominal hole frame, mm)
        [3:6]  rel_vel_mm_s (EE linear velocity, mm/s)
        [6:9]  rel_rpy_rad (EE relative roll, pitch, yaw, rad)
        [9:15] wrench_6d (Fx, Fy, Fz [N], Tx, Ty, Tz [N*m])
        """
        assert_no_privileged_keys(obs_dict)
        ee_pose = np.asarray(obs_dict["ee_pose_se3"], dtype=np.float64)
        ee_twist = np.asarray(obs_dict["ee_twist"], dtype=np.float64)
        wrench_6d = np.asarray(obs_dict["wrench_6d"], dtype=np.float64)
        if ee_pose.shape != (4, 4) or ee_twist.shape != (6,) or wrench_6d.shape != (6,):
            raise ValueError("Invalid ee_pose_se3, ee_twist, or wrench_6d shape.")

        rel_pose = self._inv_hole @ ee_pose
        rel_pos_mm = (rel_pose[:3, 3] * 1000.0).astype(np.float32)
        rel_vel_mm_s = (ee_twist[:3] * 1000.0).astype(np.float32)
        rel_rpy_rad = rotation_matrix_to_rpy(rel_pose[:3, :3])
        wrench_f32 = wrench_6d.astype(np.float32)

        state_15d = np.concatenate([rel_pos_mm, rel_vel_mm_s, rel_rpy_rad, wrench_f32], axis=0)
        if state_15d.shape != (15,) or not np.all(np.isfinite(state_15d)):
            raise ValueError("Adapter produced invalid 15D state vector.")
        return state_15d
