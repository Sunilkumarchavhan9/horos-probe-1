"""Deterministic equivalence test: specialized 3x3 cofactor solver vs. full 7x7 CoupledFrankaPlant.

Tests SYNTHETIC randomized trajectories (NOT Smoke evidence) to measure whether
the optimized fitting solver in ``calibrate_coupled_franka_plant.py`` reproduces
``CoupledFrankaPlant.rollout_open_loop()`` across positive/negative couplings,
friction, torque saturation, and joint position/velocity limits.
"""

from __future__ import annotations

import math

import numpy as np

from probe1_3d.coupled_franka_plant import (
    CoupledFrankaPlant,
    CoupledFrankaPlantConfig,
)
from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)


def _cofactor_3x3_rollout(
    cfg: CoupledFrankaPlantConfig,
    q_targets: np.ndarray,
    q0: np.ndarray,
    cfg_mod_per_control_step: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of the optimized 3x3 cofactor loop inside fit_coupled_j0_j2_j6()."""
    c02 = float(cfg.coupling_j0_j2)
    c06 = float(cfg.coupling_j0_j6)
    c26 = float(cfg.coupling_j2_j6)
    cor06 = float(cfg.coriolis_j0_on_j6)
    cor26 = float(cfg.coriolis_j2_on_j6)
    cor60 = float(cfg.coriolis_j6_on_j0)
    kp0, kp2, kp6 = float(cfg.stiffness[0]), float(cfg.stiffness[2]), float(cfg.stiffness[6])
    kd0, kd2, kd6 = float(cfg.damping[0]), float(cfg.damping[2]), float(cfg.damping[6])
    b0, b2, b6 = float(cfg.static_bias[0]), float(cfg.static_bias[2]), float(cfg.static_bias[6])
    c0_f, c2_f, c6_f = float(cfg.coulomb_friction[0]), float(cfg.coulomb_friction[2]), float(cfg.coulomb_friction[6])
    tl0, tl2, tl6 = float(cfg.effort_limits[0]), float(cfg.effort_limits[2]), float(cfg.effort_limits[6])
    vl0, vl2, vl6 = float(cfg.velocity_limits[0]), float(cfg.velocity_limits[2]), float(cfg.velocity_limits[6])
    lo0, hi0 = float(FRANKA_JOINT_LOWER_RAD[0]), float(FRANKA_JOINT_UPPER_RAD[0])
    lo2, hi2 = float(FRANKA_JOINT_LOWER_RAD[2]), float(FRANKA_JOINT_UPPER_RAD[2])
    lo6, hi6 = float(FRANKA_JOINT_LOWER_RAD[6]), float(FRANKA_JOINT_UPPER_RAD[6])
    sdt = float(cfg.physics_dt_s)
    eps = max(float(cfg.friction_tanh_eps), 1e-4)

    a00 = 1.0 + abs(c02) + abs(c06)
    a11 = 1.0 + abs(c02) + abs(c26)
    a22 = 1.0 + abs(c06) + abs(c26)

    qt = q_targets[:, [0, 2, 6]]
    n = qt.shape[0]
    q0_s, q2_s, q6_s = float(q0[0]), float(q0[2]), float(q0[6])
    dq0, dq2, dq6 = 0.0, 0.0, 0.0
    q_sim = np.empty((n, 3), dtype=np.float64)
    dq_sim = np.empty((n, 3), dtype=np.float64)
    for k in range(n):
        q_sim[k] = (q0_s, q2_s, q6_s)
        dq_sim[k] = (dq0, dq2, dq6)
        cm = float(cfg_mod_per_control_step[k])
        m00 = 1.0 + (a00 - 1.0) * cm
        m11 = 1.0 + (a11 - 1.0) * cm
        m22 = 1.0 + (a22 - 1.0) * cm
        m01, m02, m12 = c02 * cm, c06 * cm, c26 * cm
        k00 = m11 * m22 - m12 * m12
        k01 = m02 * m12 - m01 * m22
        k02 = m01 * m12 - m02 * m11
        k11 = m00 * m22 - m02 * m02
        k12 = m01 * m02 - m00 * m12
        k22 = m00 * m11 - m01 * m01
        inv_det = 1.0 / (m00 * k00 + m01 * k01 + m02 * k02)
        t0, t2, t6 = float(qt[k, 0]), float(qt[k, 1]), float(qt[k, 2])
        for _ in range(cfg.decimation):
            tau0 = max(-tl0, min(tl0, kp0 * (t0 - q0_s) - kd0 * dq0))
            tau2 = max(-tl2, min(tl2, kp2 * (t2 - q2_s) - kd2 * dq2))
            tau6 = max(-tl6, min(tl6, kp6 * (t6 - q6_s) - kd6 * dq6))
            r0 = tau0 + b0 - cor60 * dq6 - c0_f * math.tanh(dq0 / eps)
            r2 = tau2 + b2 - c2_f * math.tanh(dq2 / eps)
            r6 = tau6 + b6 - cor06 * dq0 - cor26 * dq2 - c6_f * math.tanh(dq6 / eps)
            dq0 = max(-vl0, min(vl0, dq0 + (k00 * r0 + k01 * r2 + k02 * r6) * inv_det * sdt))
            dq2 = max(-vl2, min(vl2, dq2 + (k01 * r0 + k11 * r2 + k12 * r6) * inv_det * sdt))
            dq6 = max(-vl6, min(vl6, dq6 + (k02 * r0 + k12 * r2 + k22 * r6) * inv_det * sdt))
            q0_s = max(lo0, min(hi0, q0_s + dq0 * sdt))
            q2_s = max(lo2, min(hi2, q2_s + dq2 * sdt))
            q6_s = max(lo6, min(hi6, q6_s + dq6 * sdt))
    return q_sim, dq_sim


def test_cofactor_3x3_matches_full_7x7_for_static_j1_j3() -> None:
    """When J1/J3 stay constant (exact cfg_mod per substep), discrepancy must be machine epsilon."""
    rng = np.random.default_rng(20261226)
    for trial in range(5):
        cfg = CoupledFrankaPlantConfig(
            coupling_j0_j2=float(rng.uniform(-0.6, 0.6)),
            coupling_j0_j6=float(rng.uniform(-0.6, 0.6)),
            coupling_j2_j6=float(rng.uniform(-0.6, 0.6)),
            coriolis_j0_on_j6=float(rng.uniform(-12.0, 12.0)),
            coriolis_j2_on_j6=float(rng.uniform(-12.0, 12.0)),
            coriolis_j6_on_j0=float(rng.uniform(-12.0, 12.0)),
            stiffness=(35.0, 50.0, 22.0, 80.0, 100.0, 100.0, 40.0),
            damping=(3.0, 5.0, 2.5, 8.0, 5.0, 8.0, 4.0),
            static_bias=(0.1, 0.0, -0.1, 0.0, 0.0, 0.0, -0.2),
            coulomb_friction=(0.2, 0.0, 0.15, 0.0, 0.0, 0.0, 0.25),
            effort_limits=(1.5 if trial % 2 == 0 else 87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 1.0 if trial % 2 == 0 else 12.0),
            velocity_limits=(0.4 if trial % 2 == 0 else 2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 0.5 if trial % 2 == 0 else 2.61),
        )
        plant = CoupledFrankaPlant(cfg)
        q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
        qt = np.repeat(q0[None, :], 60, axis=0)
        qt[:, [0, 2, 6]] += rng.uniform(-0.25, 0.25, size=(60, 3))
        qt = np.clip(qt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        ro = plant.rollout_open_loop(qt, q0)
        cm = 1.0 + 0.05 * np.cos(ro["q_rad"][:, 1] - ro["q_rad"][:, 3])
        q3, dq3 = _cofactor_3x3_rollout(cfg, qt, q0, cm)
        assert np.allclose(q3, ro["q_rad"][:, [0, 2, 6]], atol=1e-12, rtol=1e-12)
        assert np.allclose(dq3, ro["dq_rad_s"][:, [0, 2, 6]], atol=1e-12, rtol=1e-12)


def test_cofactor_3x3_bounded_difference_when_j1_j3_move() -> None:
    """When J1/J3 move within a control step, freezing cfg_mod per control step introduces small O(1e-5) drift."""
    rng = np.random.default_rng(777)
    cfg = CoupledFrankaPlantConfig(
        coupling_j0_j2=-0.35,
        coupling_j0_j6=0.25,
        coupling_j2_j6=-0.20,
        coriolis_j0_on_j6=8.0,
        coriolis_j2_on_j6=-6.0,
        coriolis_j6_on_j0=3.0,
        coulomb_friction=(0.15, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2),
    )
    plant = CoupledFrankaPlant(cfg)
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64).copy()
    qt = np.repeat(q0[None, :], 80, axis=0)
    qt += rng.uniform(-0.15, 0.15, size=(80, 7))
    qt = np.clip(qt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
    ro = plant.rollout_open_loop(qt, q0)
    cm = 1.0 + 0.05 * np.cos(ro["q_rad"][:, 1] - ro["q_rad"][:, 3])
    q3, dq3 = _cofactor_3x3_rollout(cfg, qt, q0, cm)
    max_q_err = float(np.max(np.abs(q3 - ro["q_rad"][:, [0, 2, 6]])))
    max_dq_err = float(np.max(np.abs(dq3 - ro["dq_rad_s"][:, [0, 2, 6]])))
    assert max_q_err < 1e-4, f"max_q_err={max_q_err}"
    assert max_dq_err < 1e-3, f"max_dq_err={max_dq_err}"
