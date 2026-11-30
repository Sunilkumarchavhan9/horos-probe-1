"""HOROS PROBE-1 — Multi-Rate Physical Data Interface & Temporal Resampling.

Bridges the physical data rate hierarchy:
- 1000 Hz (1 ms): Physics simulation & raw tactile taxel streams
- 200 Hz (5 ms): Tactile & reflexive impedance controller loop
- 100 Hz (10 ms): HCTT-N World Model inference and planning loop

Guarantees:
- Strict causal windowing (no future leakage: output at time t depends only on tau <= t)
- Peak normal/shear force preservation via causal sliding envelope
- Incipient slip onset event preservation (catches transient micro-slip events)
- Contact transition edge alignment without anti-causal phase distortion
- Verification utility asserting zero future information leakage
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .contracts import ContractViolationError


class MultiRateTemporalAdapter:
    """Causal multi-rate data resampler for 1000 Hz -> 200 Hz -> 100 Hz."""

    def __init__(
        self,
        physics_rate_hz: int = 1000,
        controller_rate_hz: int = 200,
        model_rate_hz: int = 100,
        slip_velocity_threshold: float = 0.005,
    ):
        if physics_rate_hz % controller_rate_hz != 0:
            raise ContractViolationError(
                f"physics_rate ({physics_rate_hz}) must be divisible by controller_rate ({controller_rate_hz})"
            )
        if controller_rate_hz % model_rate_hz != 0:
            raise ContractViolationError(
                f"controller_rate ({controller_rate_hz}) must be divisible by model_rate ({model_rate_hz})"
            )

        self.physics_rate_hz = physics_rate_hz
        self.controller_rate_hz = controller_rate_hz
        self.model_rate_hz = model_rate_hz
        self.ratio_phys_to_ctrl = physics_rate_hz // controller_rate_hz   # 5
        self.ratio_ctrl_to_model = controller_rate_hz // model_rate_hz  # 2
        self.ratio_total = physics_rate_hz // model_rate_hz             # 10
        self.slip_velocity_threshold = slip_velocity_threshold

    def downsample_1khz_to_100hz(
        self,
        forces_1khz: np.ndarray,
        slip_vels_1khz: np.ndarray,
        states_1khz: np.ndarray,
        actions_200hz: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Causally resamples 1000 Hz physics signals down to 100 Hz HCTT tokens.

        Args:
            forces_1khz: (T_phys, N, 3) normal and shear forces at 1000 Hz
            slip_vels_1khz: (T_phys, N, 2) slip velocities at 1000 Hz
            states_1khz: (T_phys, D_state) kinematics at 1000 Hz
            actions_200hz: (T_ctrl, D_act) controller actions at 200 Hz

        Returns:
            Dictionary containing:
            - 'forces_100hz': instantaneous forces sampled at 100 Hz
            - 'peak_normal_forces_100hz': causal maximum normal force in window
            - 'peak_shear_forces_100hz': causal maximum shear force in window
            - 'slip_onset_flags_100hz': boolean flag indicating slip occurred in window
            - 'states_100hz': instantaneous states at 100 Hz
            - 'actions_100hz': resampled actions at 100 Hz
        """
        T_phys = len(forces_1khz)
        T_model = T_phys // self.ratio_total
        if T_model == 0:
            raise ContractViolationError(f"Sequence length {T_phys} too short for 100 Hz downsampling (min {self.ratio_total})")

        N = forces_1khz.shape[1]
        forces_100hz = np.empty((T_model, N, forces_1khz.shape[2]), dtype=np.float32)
        peak_fn_100hz = np.empty((T_model, N), dtype=np.float32)
        peak_fs_100hz = np.empty((T_model, N), dtype=np.float32)
        slip_onset_100hz = np.empty((T_model, N), dtype=bool)
        states_100hz = np.empty((T_model, states_1khz.shape[1]), dtype=np.float32)

        window = self.ratio_total
        for m_idx in range(T_model):
            # Causal window strictly in the past: [end - window, end]
            end_idx = (m_idx + 1) * window
            start_idx = end_idx - window

            # Instantaneous endpoint observation
            forces_100hz[m_idx] = forces_1khz[end_idx - 1]
            states_100hz[m_idx] = states_1khz[end_idx - 1]

            # Causal envelope preservation
            w_forces = forces_1khz[start_idx:end_idx]  # (10, N, 3)
            peak_fn_100hz[m_idx] = np.max(w_forces[..., 0], axis=0)
            shear_mags = np.hypot(w_forces[..., 1], w_forces[..., 2])
            peak_fs_100hz[m_idx] = np.max(shear_mags, axis=0)

            # Slip event preservation: flag if relative tangential slip exceeded threshold
            w_slips = slip_vels_1khz[start_idx:end_idx]  # (10, N, 2)
            w_slip_mags = np.hypot(w_slips[..., 0], w_slips[..., 1])
            slip_onset_100hz[m_idx] = np.any(w_slip_mags > self.slip_velocity_threshold, axis=0)

        # Resample actions from 200 Hz to 100 Hz if provided
        actions_100hz = None
        if actions_200hz is not None:
            # 200 Hz to 100 Hz: factor of 2
            T_ctrl = len(actions_200hz)
            expected_ctrl_len = T_model * self.ratio_ctrl_to_model
            act_slice = actions_200hz[:expected_ctrl_len]
            # Average action over each 10 ms interval (2 control steps)
            actions_100hz = act_slice.reshape(T_model, self.ratio_ctrl_to_model, -1).mean(axis=1)

        return {
            "forces_100hz": forces_100hz,
            "peak_normal_forces_100hz": peak_fn_100hz,
            "peak_shear_forces_100hz": peak_fs_100hz,
            "slip_onset_flags_100hz": slip_onset_100hz,
            "states_100hz": states_100hz,
            "actions_100hz": actions_100hz,
        }


def assert_zero_future_leakage(
    adapter: MultiRateTemporalAdapter,
    forces_1khz: np.ndarray,
    slip_vels_1khz: np.ndarray,
    states_1khz: np.ndarray,
    cutoff_step_100hz: int,
) -> bool:
    """Empirically verifies that mutating data strictly in the future produces zero change in past downsampled outputs.

    Args:
        adapter: resampler instance
        forces_1khz: baseline 1000 Hz forces
        slip_vels_1khz: baseline slip velocities
        states_1khz: baseline kinematics
        cutoff_step_100hz: test observation cutoff point

    Returns:
        True if zero future leakage is proven.
    Raises:
        ContractViolationError if future contamination is detected.
    """
    baseline = adapter.downsample_1khz_to_100hz(forces_1khz, slip_vels_1khz, states_1khz)

    # Corrupt future 1 kHz data strictly beyond the cutoff window
    cutoff_phys_idx = cutoff_step_100hz * adapter.ratio_total
    mutated_forces = forces_1khz.copy()
    mutated_slips = slip_vels_1khz.copy()
    mutated_states = states_1khz.copy()

    mutated_forces[cutoff_phys_idx:] += 999.0
    mutated_slips[cutoff_phys_idx:] += 50.0
    mutated_states[cutoff_phys_idx:] += 1000.0

    mutated_res = adapter.downsample_1khz_to_100hz(mutated_forces, mutated_slips, mutated_states)

    # Check that outputs at and before cutoff_step_100hz - 1 are bitwise identical
    for key in ["forces_100hz", "peak_normal_forces_100hz", "peak_shear_forces_100hz", "slip_onset_flags_100hz", "states_100hz"]:
        b_past = baseline[key][:cutoff_step_100hz]
        m_past = mutated_res[key][:cutoff_step_100hz]
        if not np.array_equal(b_past, m_past):
            raise ContractViolationError(
                f"Future information leakage detected in temporal adapter for output '{key}'! "
                f"Mutating t > {cutoff_phys_idx} altered past output at step < {cutoff_step_100hz}."
            )

    return True
