"""Offline numerical validation tests for 7-DoF Franka Panda rigid-body dynamics.

Uses multiple deterministically sampled **SYNTHETIC** valid joint configurations
strictly for mathematical verification of Lagrangian mechanics properties.
These tests are NOT live Smoke-22/24/26 experimental evidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from probe1_3d.franka_rigid_body_dynamics import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_NUM_DOF,
    FrankaRigidBodyConfig,
    FrankaRigidBodyDynamics,
)


def _sample_valid_configs(num_configs: int = 12, seed: int = 20261225) -> np.ndarray:
    """Deterministically sample interior joint configurations (SYNTHETIC)."""
    rng = np.random.default_rng(seed)
    margin = 0.15
    lo = FRANKA_JOINT_LOWER_RAD + margin
    hi = FRANKA_JOINT_UPPER_RAD - margin
    return rng.uniform(lo, hi, size=(num_configs, FRANKA_NUM_DOF))


def test_mass_matrix_symmetric_spd_across_random_configs() -> None:
    model = FrankaRigidBodyDynamics(FrankaRigidBodyConfig(armature=(0.01,) * 7))
    assert model.is_physical_urdf_model is True
    assert model.coriolis_method == "christoffel_central_fd"
    for q in _sample_valid_configs(20):
        M = model.mass_matrix(q)
        assert M.shape == (7, 7)
        assert np.all(np.isfinite(M))
        assert np.allclose(M, M.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(M)
        assert np.all(eigvals > 0.0)


def test_mdot_minus_2c_skew_symmetry_across_random_configs() -> None:
    model = FrankaRigidBodyDynamics(FrankaRigidBodyConfig(christoffel_fd_eps=1e-6))
    rng = np.random.default_rng(12345)
    for q in _sample_valid_configs(10, seed=99):
        dq = rng.uniform(-0.8, 0.8, size=7)
        M_dot = model.mass_matrix_time_derivative(q, dq)
        C = model.coriolis_matrix(q, dq)
        skew = M_dot - 2.0 * C
        assert np.allclose(skew + skew.T, 0.0, atol=1e-6)


def test_gravity_matches_potential_energy_gradient() -> None:
    model = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(robot_disable_gravity=False, peg_disable_gravity=False)
    )
    h = 1e-6
    for q in _sample_valid_configs(10, seed=77):
        g_ana = model.gravity_torque(q)
        g_fd = np.zeros(7, dtype=np.float64)
        for j in range(7):
            qp = q.copy()
            qm = q.copy()
            qp[j] += h
            qm[j] -= h
            g_fd[j] = (model.potential_energy(qp) - model.potential_energy(qm)) / (2.0 * h)
        assert np.allclose(g_ana, g_fd, rtol=1e-5, atol=1e-5)


def test_gravity_compensation_equilibrium() -> None:
    model = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(
            robot_disable_gravity=False,
            peg_disable_gravity=False,
            stiffness=(0.0,) * 7,
            damping=(0.0,) * 7,
            coulomb_friction=(0.0,) * 7,
            viscous_friction=(0.0,) * 7,
        )
    )
    dq0 = np.zeros(7, dtype=np.float64)
    for q in _sample_valid_configs(8, seed=42):
        g = model.gravity_torque(q)
        qdd, _, _ = model.compute_acceleration(q, dq0, q, external_torque=g)
        assert np.allclose(qdd, 0.0, atol=1e-10)


def test_total_energy_conservation_under_rk4() -> None:
    model = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(
            robot_disable_gravity=False,
            peg_disable_gravity=False,
            stiffness=(0.0,) * 7,
            damping=(0.0,) * 7,
            coulomb_friction=(0.0,) * 7,
            viscous_friction=(0.0,) * 7,
            christoffel_fd_eps=1e-6,
        )
    )
    q = _sample_valid_configs(1, seed=7)[0]
    dq = np.array([0.05, -0.04, 0.06, -0.03, 0.02, 0.04, -0.05], dtype=np.float64)
    e0 = model.total_energy(q, dq)
    for _ in range(100):
        q, dq, _, _ = model.step_rk4(q, dq, q, dt_s=0.002, enforce_limits=False)
    e1 = model.total_energy(q, dq)
    assert np.isclose(e0, e1, rtol=1e-5, atol=1e-5)


def test_robot_and_peg_gravity_flags_are_independent() -> None:
    m_none = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(robot_disable_gravity=True, peg_disable_gravity=True)
    )
    m_peg = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(robot_disable_gravity=True, peg_disable_gravity=False)
    )
    m_both = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(robot_disable_gravity=False, peg_disable_gravity=False)
    )
    q = _sample_valid_configs(1, seed=11)[0]
    assert np.allclose(m_none.gravity_torque(q), 0.0, atol=1e-12)
    assert np.linalg.norm(m_peg.gravity_torque(q)) > 0.0
    assert np.linalg.norm(m_both.gravity_torque(q)) > np.linalg.norm(m_peg.gravity_torque(q))


def test_deterministic_rollout_saturation_and_limits() -> None:
    model = FrankaRigidBodyDynamics(
        FrankaRigidBodyConfig(
            effort_limits=(1.0,) * 7,
            velocity_limits=(0.2,) * 7,
        )
    )
    q0 = _sample_valid_configs(1, seed=19)[0]
    qt = np.repeat(np.clip(q0 + 0.5, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)[None, :], 15, axis=0)
    r1 = model.rollout_open_loop(qt, q0)
    r2 = model.rollout_open_loop(qt, q0)
    assert np.array_equal(r1["q_rad"], r2["q_rad"])
    assert np.array_equal(r1["dq_rad_s"], r2["dq_rad_s"])
    assert np.all(np.abs(r1["tau_act"]) <= 1.0 + 1e-9)
    assert np.all(np.abs(r1["dq_rad_s"]) <= 0.2 + 1e-9)
    assert np.all(r1["q_rad"] >= FRANKA_JOINT_LOWER_RAD - 1e-9)
    assert np.all(r1["q_rad"] <= FRANKA_JOINT_UPPER_RAD + 1e-9)


def test_rejects_non_finite_inputs() -> None:
    model = FrankaRigidBodyDynamics()
    q = _sample_valid_configs(1, seed=3)[0]
    q_bad = q.copy()
    q_bad[2] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model.mass_matrix(q_bad)
    with pytest.raises(ValueError, match="finite"):
        model.coriolis_matrix(q, np.full(7, np.inf))
