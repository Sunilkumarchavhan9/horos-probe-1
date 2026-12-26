# HOROS PROBE-1 — Phase 1.1 Numerical Validation Report

**Status:** **`BLOCKED_ON_EXECUTION_ENVIRONMENT`** — Tests are implemented in `Research-003/tests/test_franka_rigid_body_dynamics.py` and `Research-003/tests/test_coupled_plant_and_telemetry.py`, but **could not be executed** because Python 3.12 is not installed on this host.

> **Integrity statement:** Zero test outputs were fabricated. All test configurations are **SYNTHETIC** interior samples from the Franka Panda joint range (`seed=20261225`, etc.) strictly for mathematical verification of Lagrangian mechanics properties.

---

## 1. Test Coverage Matrix (`test_franka_rigid_body_dynamics.py`)

| Test Function | Property Verified | Config Count | Execution Status |
| --- | --- | ---: | --- |
| `test_mass_matrix_symmetric_spd_across_random_configs` | `M(q) = M(q)^T`, all eigenvalues `> 0`, finite | 20 random | Pending Python 3.12 |
| `test_mdot_minus_2c_skew_symmetry_across_random_configs` | `(Ṁ - 2C) + (Ṁ - 2C)^T = 0` (`atol=1e-6`) | 10 random | Pending Python 3.12 |
| `test_gravity_matches_potential_energy_gradient` | `g(q) = ∇_q U(q)` vs. central FD (`rtol=1e-5`) | 10 random | Pending Python 3.12 |
| `test_gravity_compensation_equilibrium` | `τ_ext = g(q)`, `dq = 0` ⇒ `q̈ = 0` (`atol=1e-10`) | 8 random | Pending Python 3.12 |
| `test_total_energy_conservation_under_rk4` | `T(q, q̇) + U(q)` conserved over 100 RK4 substeps | 100 steps | Pending Python 3.12 |
| `test_robot_and_peg_gravity_flags_are_independent` | `robot_disable_gravity` / `peg_disable_gravity` toggles | 3 regimes | Pending Python 3.12 |
| `test_deterministic_rollout_saturation_and_limits` | Bit-identical replay, effort/vel/pos clamping | 15 steps | Pending Python 3.12 |
| `test_rejects_non_finite_inputs` | `NaN`/`Inf` raise `ValueError` | 2 cases | Pending Python 3.12 |

---

## 2. Exact Commands to Execute Once Python 3.12 Is Installed

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3
$env:PYTHONPATH = "Research-003/src"
pytest Research-003/tests/test_franka_rigid_body_dynamics.py -v
pytest Research-003/tests/test_coupled_plant_and_telemetry.py -v
pytest Research-003/tests
python Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments --check-only
```
