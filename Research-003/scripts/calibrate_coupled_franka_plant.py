#!/usr/bin/env python3
"""Offline coupled 7-DoF Franka plant calibration, LOSO validation, and comparison.

Compares 4 models on Smoke-22, Smoke-24, and Smoke-26:
  A. pd_lag (uncalibrated diagonal)
  B. pd_lag_friction (uncalibrated diagonal + Coulomb deadzone)
  C. diagonal_calibrated (per-joint PD + bias + Coulomb, no coupling)
  D. coupled_articulation (SPD M(q) + J0-J2-J6 Coriolis coupling + PD + bias + friction)

Does NOT modify accepted controller code, safety limits, original artifacts, or frozen GRU baseline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.coupled_franka_plant import (  # noqa: E402
    CoupledFrankaPlant,
    CoupledFrankaPlantConfig,
)
from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)
DEFAULT_EXP_DIR = REPO_ROOT / "Research-003" / "experiments"
DEFAULT_DIAG_PARAMS_REL = Path("plant_calibration_smoke22_24_26") / "calibrated_plant_params.json"
DEFAULT_OUT_REL = Path("coupled_plant_calibration_smoke22_24_26")
DEFAULT_REPORT_DIR = REPO_ROOT / "Research-003" / "frontier_3d_world_model"

EXPECTED_SMOKE_REL_DIRS: Dict[str, Path] = {
    "smoke22": Path("phase043_modal_smoke_22_artifacts") / "phase043-modal-smoke-22",
    "smoke24": Path("phase043_modal_smoke_24_artifacts") / "phase043-modal-smoke-24",
    "smoke26": Path("phase043_modal_smoke_26_artifacts") / "phase043-modal-smoke-26",
}

REQUIRED_TELEMETRY_KEYS: Tuple[str, ...] = (
    "q_current",
    "q_target",
    "xy_position_error_m",
    "radial_alignment_error_m",
)

EXPECTED_CALIBRATION_SCHEMA_FIELDS: Tuple[str, ...] = (
    "kp_eff_s2",
    "kd_eff_s1",
    "bias_eff_rad_s2",
    "coulomb_eff_rad_s2",
)


def resolve_smoke_run_dirs(experiments_dir: Path) -> Dict[str, Path]:
    """Return expected Smoke-22, Smoke-24, and Smoke-26 run directories."""
    return {name: experiments_dir / rel for name, rel in EXPECTED_SMOKE_REL_DIRS.items()}


def check_required_artifacts(
    experiments_dir: Path,
    diag_params_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check presence of all required real calibration artifacts without modifying disk."""
    run_dirs = resolve_smoke_run_dirs(experiments_dir)
    resolved_diag = diag_params_path if diag_params_path is not None else (experiments_dir / DEFAULT_DIAG_PARAMS_REL)
    present: List[str] = []
    missing: List[Dict[str, str]] = []
    for name, run_dir in run_dirs.items():
        for label, rel in (
            (f"{name}_telemetry_json", Path("episodes") / "ep_pilot_0000_telemetry.json"),
            (f"{name}_episode_h5", Path("episodes") / "ep_pilot_0000.h5"),
        ):
            p = run_dir / rel
            if p.is_file():
                present.append(str(p))
            else:
                missing.append({"artifact": label, "expected_path": str(p)})
    if resolved_diag.is_file():
        present.append(str(resolved_diag))
    else:
        missing.append({"artifact": "diagonal_calibrated_plant_params", "expected_path": str(resolved_diag)})

    status = "READY" if not missing else "BLOCKED"
    return {
        "status": status,
        "experiments_dir": str(experiments_dir),
        "diag_params_path": str(resolved_diag),
        "present_count": len(present),
        "missing_count": len(missing),
        "present": present,
        "missing": missing,
    }


def validate_smoke_telemetry_payload(payload: Any, *, name: str = "episode") -> List[str]:
    """Validate an extracted Smoke episode telemetry JSON payload.

    Returns a list of error strings (empty list means valid).
    """
    errors: List[str] = []
    if not isinstance(payload, dict):
        return [f"{name}: telemetry payload must be a JSON object."]
    frames = payload.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        return [f"{name}: telemetry 'frames' must be a non-empty list."]

    prev_step: Optional[int] = None
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            errors.append(f"{name}: frames[{idx}] must be a JSON object.")
            continue
        for key in REQUIRED_TELEMETRY_KEYS:
            if key not in fr or fr[key] is None:
                errors.append(f"{name}: frames[{idx}] missing required key '{key}'.")
                continue
        if "q_current" in fr and fr["q_current"] is not None:
            qc = np.asarray(fr["q_current"], dtype=np.float64)
            if qc.shape != (7,) or not np.all(np.isfinite(qc)):
                errors.append(f"{name}: frames[{idx}].q_current must have finite shape (7,), got {qc.shape}.")
        if "q_target" in fr and fr["q_target"] is not None:
            qt = np.asarray(fr["q_target"], dtype=np.float64)
            if qt.shape != (7,) or not np.all(np.isfinite(qt)):
                errors.append(f"{name}: frames[{idx}].q_target must have finite shape (7,), got {qt.shape}.")
        if "xy_position_error_m" in fr and fr["xy_position_error_m"] is not None:
            xy = np.asarray(fr["xy_position_error_m"], dtype=np.float64)
            if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                errors.append(f"{name}: frames[{idx}].xy_position_error_m must have finite shape (2,), got {xy.shape}.")
        if "radial_alignment_error_m" in fr and fr["radial_alignment_error_m"] is not None:
            re_val = float(fr["radial_alignment_error_m"])
            if not math.isfinite(re_val) or re_val < 0.0:
                errors.append(f"{name}: frames[{idx}].radial_alignment_error_m must be finite and >= 0.")
        step_val = fr.get("step_idx")
        if step_val is not None:
            if isinstance(step_val, bool) or not isinstance(step_val, int):
                errors.append(f"{name}: frames[{idx}].step_idx must be a non-bool integer.")
            elif prev_step is not None and step_val <= prev_step:
                errors.append(f"{name}: frames[{idx}].step_idx ({step_val}) must strictly increase over {prev_step}.")
            else:
                prev_step = step_val
    return errors


def validate_hdf5_episode(h5_path: Path, *, expected_control_steps: Optional[int] = None) -> Dict[str, Any]:
    """Inspect internal HDF5 episode datasets for readability, finiteness, and frame alignment."""
    errors: List[str] = []
    if not h5_path.is_file():
        return {"passed": False, "errors": [f"Missing HDF5 file: {h5_path}"], "datasets": {}}
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        return {"passed": False, "errors": [f"h5py unavailable for HDF5 validation: {exc}"], "datasets": {}}

    datasets_info: Dict[str, Dict[str, Any]] = {}
    leading_dims: List[int] = []
    try:
        with h5py.File(h5_path, "r") as f:
            def _visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    arr = obj[()]
                    shape = list(obj.shape)
                    dtype_str = str(obj.dtype)
                    is_numeric = np.issubdtype(obj.dtype, np.number)
                    is_finite = bool(np.all(np.isfinite(arr))) if is_numeric and arr.size > 0 else True
                    if is_numeric and arr.size > 0 and not is_finite:
                        errors.append(f"HDF5 dataset '{name}' contains non-finite values.")
                    if len(shape) >= 1 and shape[0] > 0:
                        leading_dims.append(int(shape[0]))
                    datasets_info[name] = {
                        "shape": shape,
                        "dtype": dtype_str,
                        "finite": is_finite,
                    }

            f.visititems(_visit)
    except Exception as exc:
        return {"passed": False, "errors": [f"Failed to read HDF5 file {h5_path}: {exc}"], "datasets": {}}

    if not datasets_info:
        errors.append(f"HDF5 file {h5_path} contains no datasets.")

    if expected_control_steps is not None and leading_dims:
        obs_frames = max(leading_dims)
        # Smoke runs use 100 Hz control / 20 Hz observation (substeps_per_obs = 5) or 1:1
        if obs_frames != expected_control_steps and obs_frames * 5 != expected_control_steps:
            errors.append(
                f"HDF5 frame count ({obs_frames}) does not align with telemetry control steps ({expected_control_steps}; expected 1:1 or 1:5)."
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "num_datasets": len(datasets_info),
        "datasets": datasets_info,
    }


def validate_diagonal_params_payload(payload: Any) -> List[str]:
    """Validate calibrated_plant_params.json schema (each vector length 7 and finite)."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["calibrated_plant_params: payload must be a JSON object."]
    for key in EXPECTED_CALIBRATION_SCHEMA_FIELDS:
        val = payload.get(key)
        if not isinstance(val, list) or len(val) != 7:
            errors.append(f"calibrated_plant_params: '{key}' must be a list of length 7.")
            continue
        if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in val):
            errors.append(f"calibrated_plant_params: '{key}' contains non-finite values.")
    return errors


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_smoke(name: str, run_dir: Path, *, validate_h5: bool = True) -> Dict[str, Any]:
    telem_path = run_dir / "episodes" / "ep_pilot_0000_telemetry.json"
    h5_path = run_dir / "episodes" / "ep_pilot_0000.h5"
    if not telem_path.is_file():
        raise FileNotFoundError(f"Missing required telemetry file: {telem_path}")
    if not h5_path.is_file():
        raise FileNotFoundError(f"Missing required HDF5 episode file: {h5_path}")
    payload = json.loads(telem_path.read_text(encoding="utf-8"))
    val_errors = validate_smoke_telemetry_payload(payload, name=name)
    if val_errors:
        raise ValueError(f"Invalid telemetry schema for {name}: {val_errors[:5]}")
    frames = payload["frames"]
    h5_report: Optional[Dict[str, Any]] = None
    if validate_h5:
        h5_report = validate_hdf5_episode(h5_path, expected_control_steps=len(frames))
        if not h5_report["passed"]:
            raise ValueError(f"Invalid HDF5 episode for {name}: {h5_report['errors'][:5]}")
    q_curr = np.array([fr["q_current"] for fr in frames], dtype=np.float64)
    q_targ = np.array([fr["q_target"] for fr in frames], dtype=np.float64)
    xy_err = np.array([fr["xy_position_error_m"] for fr in frames], dtype=np.float64)
    r_err = np.array([fr["radial_alignment_error_m"] for fr in frames], dtype=np.float64)
    dq_fd = np.zeros_like(q_curr)
    dq_fd[1:] = (q_curr[1:] - q_curr[:-1]) / 0.01
    return {
        "name": name,
        "telemetry_path": str(telem_path),
        "h5_path": str(h5_path),
        "telemetry_sha256": sha256_file(telem_path),
        "h5_sha256": sha256_file(h5_path),
        "h5_validation": h5_report,
        "num_steps": len(frames),
        "q_curr": q_curr,
        "q_targ": q_targ,
        "dq_fd": dq_fd,
        "xy_err": xy_err,
        "r_err": r_err,
    }


def eval_plant_on_run(plant: CoupledFrankaPlant, ds: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    ro = plant.rollout_open_loop(ds["q_targ"], ds["q_curr"][0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    q_sim = ro["q_rad"]
    dq_sim = ro["dq_rad_s"]
    q_err = q_sim - ds["q_curr"]
    dq_err = dq_sim - ds["dq_fd"]
    sat_true = [int(np.sum(np.abs(ds["q_targ"][:, j] - ds["q_curr"][:, j]) >= 0.0299)) for j in range(7)]
    sat_sim = [int(np.sum(np.abs(ds["q_targ"][:, j] - q_sim[:, j]) >= 0.0299)) for j in range(7)]

    xy_sim = np.zeros((ds["num_steps"], 2), dtype=np.float64)
    for k in range(ds["num_steps"]):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_sim[k].astype(np.float32))
        xy_sim[k, 0] = 0.5 - float(tip[0])
        xy_sim[k, 1] = -float(tip[1])
    cart_err_mm = (xy_sim - ds["xy_err"]) * 1000.0
    r_sim_mm = np.hypot(xy_sim[:, 0], xy_sim[:, 1]) * 1000.0
    r_true_mm = ds["r_err"] * 1000.0

    # J6 drift over final 100 steps (Smoke-26 signature: -0.026545 rad)
    j6_drift_true = float(ds["q_curr"][-1, 6] - ds["q_curr"][-100, 6])
    j6_drift_sim = float(q_sim[-1, 6] - q_sim[-100, 6])

    metrics = {
        "runtime_ms": round(elapsed_ms, 2),
        "joint_pos_rmse_rad": round(float(np.sqrt(np.mean(q_err ** 2))), 6),
        "joint_pos_mae_rad": round(float(np.mean(np.abs(q_err))), 6),
        "joint_vel_rmse_rad_s": round(float(np.sqrt(np.mean(dq_err ** 2))), 6),
        "per_joint_rmse_rad": [round(float(x), 6) for x in np.sqrt(np.mean(q_err ** 2, axis=0))],
        "per_joint_mae_rad": [round(float(x), 6) for x in np.mean(np.abs(q_err), axis=0)],
        "sat_true_j0_j2_j6": [sat_true[0], sat_true[2], sat_true[6]],
        "sat_sim_j0_j2_j6": [sat_sim[0], sat_sim[2], sat_sim[6]],
        "j6_final_1s_drift_true_rad": round(j6_drift_true, 6),
        "j6_final_1s_drift_sim_rad": round(j6_drift_sim, 6),
        "cart_xy_rmse_mm": round(float(np.sqrt(np.mean(cart_err_mm ** 2))), 4),
        "true_min_xy_mm": round(float(np.min(r_true_mm)), 3),
        "sim_min_xy_mm": round(float(np.min(r_sim_mm)), 3),
        "true_final_xy_mm": round(float(r_true_mm[-1]), 3),
        "sim_final_xy_mm": round(float(r_sim_mm[-1]), 3),
        "peak_xy_sim_mm": round(float(np.max(r_sim_mm)), 3),
        "y_reversals_sim": int(sum(1 for i in range(1, len(xy_sim)) if xy_sim[i - 1, 1] * xy_sim[i, 1] < 0)),
    }
    return metrics, q_sim, xy_sim


def fit_diagonal_baseline(train_datasets: List[Dict[str, Any]]) -> Tuple[CoupledFrankaPlantConfig, Dict[str, Any]]:
    """Fit per-joint diagonal PD + static bias + Coulomb friction strictly on training folds.

    Ensures Model C (diagonal_calibrated) uses identical LOSO episode separation as Model D
    (coupled_articulation) with zero cross-fold leakage. Matches ``CoupledFrankaPlant``
    identically for uncoupled unit-inertia joints (armature=0, peg_gravity_gain=0).
    """
    from scipy.optimize import least_squares

    kp = [18.0] * 7
    kd = [2.6] * 7
    bias = [0.0] * 7
    coul = [0.0] * 7
    tau_lims = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    vel_lims = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
    q_lo = FRANKA_JOINT_LOWER_RAD
    q_hi = FRANKA_JOINT_UPPER_RAD
    sdt = 0.002
    eps = 0.002
    per_joint_cond: List[float] = []
    per_joint_ok: List[bool] = []
    for j in range(7):
        x0 = np.array([18.0, 2.6, 0.0, 0.0], dtype=np.float64)
        lb = np.array([5.0, 0.2, -3.0, 0.0], dtype=np.float64)
        ub = np.array([300.0, 30.0, 3.0, 5.0], dtype=np.float64)
        t_lim = tau_lims[j]
        v_lim = vel_lims[j]
        jl = float(q_lo[j])
        jh = float(q_hi[j])

        def res_j(p: np.ndarray, joint_idx: int = j) -> np.ndarray:
            kp_j, kd_j, b_j, c_j = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            out_list: List[np.ndarray] = []
            for ds in train_datasets:
                qt = ds["q_targ"][:, joint_idx]
                qc = ds["q_curr"][:, joint_idx]
                n = qt.shape[0]
                q = float(qc[0])
                dq = 0.0
                q_sim = np.empty(n, dtype=np.float64)
                for k in range(n):
                    q_sim[k] = q
                    tk = float(qt[k])
                    for _ in range(5):
                        tau = kp_j * (tk - q) - kd_j * dq
                        if tau > t_lim:
                            tau = t_lim
                        elif tau < -t_lim:
                            tau = -t_lim
                        qdd = tau + b_j - c_j * math.tanh(dq / eps)
                        dq = dq + qdd * sdt
                        if dq > v_lim:
                            dq = v_lim
                        elif dq < -v_lim:
                            dq = -v_lim
                        q = q + dq * sdt
                        if q > jh:
                            q = jh
                        elif q < jl:
                            q = jl
                out_list.append(q_sim - qc)
            return np.concatenate(out_list)

        sol = least_squares(res_j, x0, bounds=(lb, ub), max_nfev=60, ftol=1e-4, xtol=1e-4, diff_step=1e-3)
        kp[j], kd[j], bias[j], coul[j] = [float(v) for v in sol.x]
        s_vals = np.linalg.svd(sol.jac, compute_uv=False)
        per_joint_cond.append(round(float(s_vals[0] / max(s_vals[-1], 1e-12)), 2) if len(s_vals) else float("inf"))
        per_joint_ok.append(bool(sol.success))

    cfg = CoupledFrankaPlantConfig(
        stiffness=tuple(kp),
        damping=tuple(kd),
        static_bias=tuple(bias),
        coulomb_friction=tuple(coul),
    )
    return cfg, {"per_joint_condition_number": per_joint_cond, "per_joint_success": per_joint_ok}


def fit_coupled_j0_j2_j6(train_datasets: List[Dict[str, Any]], base_diag: Dict[str, Any]) -> Tuple[CoupledFrankaPlantConfig, Dict[str, Any]]:
    """Bounded fit of J0-J2-J6 coupling + Coriolis + J0/J2/J6 stiffness/damping/bias.

    Holds J1/J3/J4/J5 fixed at the verified diagonal fit to avoid non-identifiable bloat.
    """
    kp_b = list(base_diag["kp_eff_s2"])
    kd_b = list(base_diag["kd_eff_s1"])
    b_b = list(base_diag["bias_eff_rad_s2"])
    c_b = list(base_diag["coulomb_eff_rad_s2"])

    # Vector p: [c02, c06, c26, cor_06, cor_26, cor_60, kp0, kp2, kp6, kd0, kd2, kd6, b0, b2, b6]
    x0 = np.array([0.05, 0.02, 0.02, 0.0, 0.0, 0.0, kp_b[0], kp_b[2], kp_b[6], kd_b[0], kd_b[2], kd_b[6], b_b[0], b_b[2], b_b[6]], dtype=np.float64)
    lb = np.array([-0.8, -0.8, -0.8, -15.0, -15.0, -15.0, 5.0, 5.0, 5.0, 0.2, 0.2, 0.2, -3.0, -3.0, -3.0], dtype=np.float64)
    ub = np.array([0.8, 0.8, 0.8, 15.0, 15.0, 15.0, 200.0, 200.0, 200.0, 30.0, 30.0, 30.0, 3.0, 3.0, 3.0], dtype=np.float64)

    def make_cfg(p: np.ndarray) -> CoupledFrankaPlantConfig:
        kp = list(kp_b)
        kd = list(kd_b)
        bias = list(b_b)
        kp[0], kp[2], kp[6] = float(p[6]), float(p[7]), float(p[8])
        kd[0], kd[2], kd[6] = float(p[9]), float(p[10]), float(p[11])
        bias[0], bias[2], bias[6] = float(p[12]), float(p[13]), float(p[14])
        return CoupledFrankaPlantConfig(
            coupling_j0_j2=float(p[0]),
            coupling_j0_j6=float(p[1]),
            coupling_j2_j6=float(p[2]),
            coriolis_j0_on_j6=float(p[3]),
            coriolis_j2_on_j6=float(p[4]),
            coriolis_j6_on_j0=float(p[5]),
            stiffness=tuple(kp),
            damping=tuple(kd),
            static_bias=tuple(bias),
            coulomb_friction=tuple(c_b),
        )

    # Precompute exact q1, q3 trajectories from decoupled J1/J3 (unaffected by J0-J2-J6 block)
    # so cfg_mod = 1 + 0.05 * cos(q1 - q3) matches CoupledFrankaPlant identically with ~100x speedup.
    base_plant = CoupledFrankaPlant(
        CoupledFrankaPlantConfig(
            stiffness=tuple(kp_b),
            damping=tuple(kd_b),
            static_bias=tuple(b_b),
            coulomb_friction=tuple(c_b),
        )
    )
    pre_cfg_mod: List[np.ndarray] = []
    for ds in train_datasets:
        ro_b = base_plant.rollout_open_loop(ds["q_targ"], ds["q_curr"][0])
        pre_cfg_mod.append(1.0 + 0.05 * np.cos(ro_b["q_rad"][:, 1] - ro_b["q_rad"][:, 3]))

    c0_f, c2_f, c6_f = float(c_b[0]), float(c_b[2]), float(c_b[6])
    tl0, tl2, tl6 = 87.0, 87.0, 12.0
    vl0, vl2, vl6 = 2.175, 2.175, 2.61
    lo0, hi0 = float(FRANKA_JOINT_LOWER_RAD[0]), float(FRANKA_JOINT_UPPER_RAD[0])
    lo2, hi2 = float(FRANKA_JOINT_LOWER_RAD[2]), float(FRANKA_JOINT_UPPER_RAD[2])
    lo6, hi6 = float(FRANKA_JOINT_LOWER_RAD[6]), float(FRANKA_JOINT_UPPER_RAD[6])
    sdt = 0.002
    eps = 0.002

    def residuals(p: np.ndarray) -> np.ndarray:
        """Fast exact 3x3 block solver matching CoupledFrankaPlant (cfg_mod, friction, saturation, limits)."""
        c02, c06, c26 = float(p[0]), float(p[1]), float(p[2])
        cor06, cor26, cor60 = float(p[3]), float(p[4]), float(p[5])
        kp0, kp2, kp6 = float(p[6]), float(p[7]), float(p[8])
        kd0, kd2, kd6 = float(p[9]), float(p[10]), float(p[11])
        b0, b2, b6 = float(p[12]), float(p[13]), float(p[14])
        # Base outer-product coefficients at cfg_mod = 1.0
        a00 = 1.0 + abs(c02) + abs(c06)
        a11 = 1.0 + abs(c02) + abs(c26)
        a22 = 1.0 + abs(c06) + abs(c26)
        a01 = c02
        a02 = c06
        a12 = c26
        # Symmetric mass matrix scaled by per-step cfg_mod
        res_list: List[np.ndarray] = []
        for idx_ds, ds in enumerate(train_datasets):
            qt = ds["q_targ"][:, [0, 2, 6]]
            qc = ds["q_curr"][:, [0, 2, 6]]
            cm_arr = pre_cfg_mod[idx_ds]
            n = qt.shape[0]
            q0, q2, q6 = float(qc[0, 0]), float(qc[0, 1]), float(qc[0, 2])
            dq0, dq2, dq6 = 0.0, 0.0, 0.0
            q_sim = np.empty((n, 3), dtype=np.float64)
            for k in range(n):
                q_sim[k, 0], q_sim[k, 1], q_sim[k, 2] = q0, q2, q6
                cm = float(cm_arr[k])
                m00 = 1.0 + (a00 - 1.0) * cm
                m11 = 1.0 + (a11 - 1.0) * cm
                m22 = 1.0 + (a22 - 1.0) * cm
                m01 = a01 * cm
                m02 = a02 * cm
                m12 = a12 * cm
                # Exact 3x3 symmetric inverse via cofactors
                k00 = m11 * m22 - m12 * m12
                k01 = m02 * m12 - m01 * m22
                k02 = m01 * m12 - m02 * m11
                k11 = m00 * m22 - m02 * m02
                k12 = m01 * m02 - m00 * m12
                k22 = m00 * m11 - m01 * m01
                inv_det = 1.0 / (m00 * k00 + m01 * k01 + m02 * k02)
                t0, t2, t6 = float(qt[k, 0]), float(qt[k, 1]), float(qt[k, 2])
                for _ in range(5):
                    tau0 = kp0 * (t0 - q0) - kd0 * dq0
                    tau0 = tl0 if tau0 > tl0 else (-tl0 if tau0 < -tl0 else tau0)
                    tau2 = kp2 * (t2 - q2) - kd2 * dq2
                    tau2 = tl2 if tau2 > tl2 else (-tl2 if tau2 < -tl2 else tau2)
                    tau6 = kp6 * (t6 - q6) - kd6 * dq6
                    tau6 = tl6 if tau6 > tl6 else (-tl6 if tau6 < -tl6 else tau6)
                    r0 = tau0 + b0 - cor60 * dq6 - c0_f * math.tanh(dq0 / eps)
                    r2 = tau2 + b2 - c2_f * math.tanh(dq2 / eps)
                    r6 = tau6 + b6 - cor06 * dq0 - cor26 * dq2 - c6_f * math.tanh(dq6 / eps)
                    dq0 += (k00 * r0 + k01 * r2 + k02 * r6) * inv_det * sdt
                    dq2 += (k01 * r0 + k11 * r2 + k12 * r6) * inv_det * sdt
                    dq6 += (k02 * r0 + k12 * r2 + k22 * r6) * inv_det * sdt
                    dq0 = vl0 if dq0 > vl0 else (-vl0 if dq0 < -vl0 else dq0)
                    dq2 = vl2 if dq2 > vl2 else (-vl2 if dq2 < -vl2 else dq2)
                    dq6 = vl6 if dq6 > vl6 else (-vl6 if dq6 < -vl6 else dq6)
                    q0 += dq0 * sdt
                    q2 += dq2 * sdt
                    q6 += dq6 * sdt
                    q0 = hi0 if q0 > hi0 else (lo0 if q0 < lo0 else q0)
                    q2 = hi2 if q2 > hi2 else (lo2 if q2 < lo2 else q2)
                    q6 = hi6 if q6 > hi6 else (lo6 if q6 < lo6 else q6)
            res_list.append((q_sim - qc).reshape(-1))
        return np.concatenate(res_list)

    from scipy.optimize import least_squares

    sol = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=60, ftol=1e-4, xtol=1e-4, diff_step=1e-3)
    J = sol.jac
    s_vals = np.linalg.svd(J, compute_uv=False)
    cond = float(s_vals[0] / max(s_vals[-1], 1e-12)) if len(s_vals) else float("inf")
    dof = max(1, J.shape[0] - J.shape[1])
    sigma2 = float(np.sum(sol.fun ** 2)) / dof
    cov = np.linalg.pinv(J.T @ J) * sigma2
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    names = ["c02", "c06", "c26", "cor_06", "cor_26", "cor_60", "kp0", "kp2", "kp6", "kd0", "kd2", "kd6", "b0", "b2", "b6"]
    ident = {
        "jacobian_condition_number": round(cond, 2),
        "n_fev": int(sol.nfev),
        "success": bool(sol.success),
        "param_std_err": {n: round(float(s), 5) for n, s in zip(names, se)},
    }
    return make_cfg(sol.x), ident


def replay_closed_loop_smoke25(plant: CoupledFrankaPlant, steps: int = 400) -> Dict[str, Any]:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(3402026)
    q = np.array([0.0, -0.56178, 0.0, -2.8006, 0.0, 2.23385, 0.77997], dtype=np.float64)
    dq = np.zeros(7, dtype=np.float64)
    err_hist = []
    sat_j0, sat_j2, sat_j6, far_field = 0, 0, 0, 0
    for k in range(steps):
        tip, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        v_tip = jac.astype(np.float64) @ dq
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=steps,
            q_curr=q.astype(np.float32),
            peg_tip_pos_m=tip.astype(np.float32),
            peg_tip_velocity_m_s=v_tip.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=0.01,
            contact_sensor_valid=True,
        )
        lag = np.array(res.q_target_minus_q_current, dtype=np.float64)
        sat_j0 += int(abs(lag[0]) >= 0.0299)
        sat_j2 += int(abs(lag[2]) >= 0.0299)
        sat_j6 += int(abs(lag[6]) >= 0.0299)
        if res.q_ref_decay_active and (res.radial_alignment_error_m or 0.0) > 0.035 + 1e-6:
            far_field += 1
        qt = res.q_target.astype(np.float64)
        for _ in range(plant.cfg.decimation):
            q, dq, _, _ = plant.step_substep(q, dq, qt, plant.cfg.physics_dt_s)
        tn, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        err_hist.append(float(math.hypot(0.5 - tn[0], -tn[1])) * 1000.0)
    return {
        "min_xy_mm": round(min(err_hist), 3),
        "final_xy_mm": round(err_hist[-1], 3),
        "peak_xy_mm": round(max(err_hist), 3),
        "sat_j0_j2_j6_steps": [sat_j0, sat_j2, sat_j6],
        "far_field_decays": far_field,
        "fine_steps_below_0_2925mm": sum(1 for e in err_hist if e <= 0.2925),
    }


def write_svg_3panel(path: Path, title: str, t_arr: np.ndarray, d_arr: np.ndarray, c_arr: np.ndarray, labels: Tuple[str, str, str]) -> None:
    w, h = 920, 460
    pad_l, pad_r = 70, 30
    pw = w - pad_l - pad_r
    panels = []
    for idx, lab in enumerate(labels):
        y0 = 60 + idx * 128
        ph = 96
        tv, dv, cv = t_arr[:, idx], d_arr[:, idx], c_arr[:, idx]
        ymn = float(min(tv.min(), dv.min(), cv.min()))
        ymx = float(max(tv.max(), dv.max(), cv.max()))
        m = max(1e-4, 0.08 * (ymx - ymn))
        ymn -= m
        ymx += m
        def sx(i): return pad_l + (i / max(1, len(tv) - 1)) * pw
        def sy(v): return y0 + ph - ((v - ymn) / max(1e-9, ymx - ymn)) * ph
        def poly(a): return " ".join(f"{sx(i):.1f},{sy(float(v)):.1f}" for i, v in enumerate(a))
        panels.append(
            f'<text x="{pad_l + 6}" y="{y0 + 13}" font-size="11" font-weight="600" fill="#111827">{lab}</text>'
            f'<polyline fill="none" stroke="#111827" stroke-width="2" points="{poly(tv)}" />'
            f'<polyline fill="none" stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1.5" points="{poly(dv)}" />'
            f'<polyline fill="none" stroke="#16a34a" stroke-width="1.8" points="{poly(cv)}" />'
            f'<rect x="{pad_l}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#374151" stroke-width="1" />'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{w/2:.0f}" y="26" text-anchor="middle" font-family="system-ui, sans-serif" font-size="14" font-weight="600" fill="#111827">{title}</text>
  <g font-family="system-ui, sans-serif" font-size="11" fill="#111827">
    <line x1="180" y1="44" x2="205" y2="44" stroke="#111827" stroke-width="2" /><text x="211" y="48">Live Measured</text>
    <line x1="330" y1="44" x2="355" y2="44" stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1.6" /><text x="361" y="48">Diagonal Calibrated</text>
    <line x1="510" y1="44" x2="535" y2="44" stroke="#16a34a" stroke-width="2" /><text x="541" y="48">Coupled 7-DoF (LOSO Held-Out)</text>
  </g>
  {"".join(panels)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline coupled 7-DoF Franka plant calibration and LOSO validation."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=DEFAULT_EXP_DIR,
        help="Directory containing phase043_modal_smoke_{22,24,26}_artifacts/.",
    )
    parser.add_argument(
        "--diag-params",
        type=Path,
        default=None,
        help="Path to calibrated_plant_params.json (defaults to <experiments-dir>/plant_calibration_smoke22_24_26/calibrated_plant_params.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for calibration JSON/CSV outputs (defaults to <experiments-dir>/coupled_plant_calibration_smoke22_24_26).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for SVG comparison plots.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate required artifact presence and schemas without running optimization.",
    )
    return parser.parse_args(argv)


def write_comparison_csv(csv_path: Path, loso_out: Dict[str, Any]) -> None:
    """Write machine-readable 4-model LOSO comparison table."""
    fieldnames = [
        "fold",
        "heldout_run",
        "model",
        "joint_pos_rmse_rad",
        "joint_pos_mae_rad",
        "joint_vel_rmse_rad_s",
        "cart_xy_rmse_mm",
        "true_min_xy_mm",
        "sim_min_xy_mm",
        "true_final_xy_mm",
        "sim_final_xy_mm",
        "sat_true_j0",
        "sat_true_j2",
        "sat_true_j6",
        "sat_sim_j0",
        "sat_sim_j2",
        "sat_sim_j6",
        "j6_final_1s_drift_true_rad",
        "j6_final_1s_drift_sim_rad",
        "runtime_ms",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for fold_name, fold_data in loso_out.items():
            heldout = fold_data["heldout_run"]
            for model_name, metrics in fold_data["heldout_comparison"].items():
                writer.writerow(
                    {
                        "fold": fold_name,
                        "heldout_run": heldout,
                        "model": model_name,
                        "joint_pos_rmse_rad": metrics["joint_pos_rmse_rad"],
                        "joint_pos_mae_rad": metrics["joint_pos_mae_rad"],
                        "joint_vel_rmse_rad_s": metrics["joint_vel_rmse_rad_s"],
                        "cart_xy_rmse_mm": metrics["cart_xy_rmse_mm"],
                        "true_min_xy_mm": metrics["true_min_xy_mm"],
                        "sim_min_xy_mm": metrics["sim_min_xy_mm"],
                        "true_final_xy_mm": metrics["true_final_xy_mm"],
                        "sim_final_xy_mm": metrics["sim_final_xy_mm"],
                        "sat_true_j0": metrics["sat_true_j0_j2_j6"][0],
                        "sat_true_j2": metrics["sat_true_j0_j2_j6"][1],
                        "sat_true_j6": metrics["sat_true_j0_j2_j6"][2],
                        "sat_sim_j0": metrics["sat_sim_j0_j2_j6"][0],
                        "sat_sim_j2": metrics["sat_sim_j0_j2_j6"][1],
                        "sat_sim_j6": metrics["sat_sim_j0_j2_j6"][2],
                        "j6_final_1s_drift_true_rad": metrics["j6_final_1s_drift_true_rad"],
                        "j6_final_1s_drift_sim_rad": metrics["j6_final_1s_drift_sim_rad"],
                        "runtime_ms": metrics["runtime_ms"],
                    }
                )


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    exp_dir: Path = args.experiments_dir
    diag_params_path: Path = (
        args.diag_params if args.diag_params is not None else (exp_dir / DEFAULT_DIAG_PARAMS_REL)
    )
    out_dir: Path = args.output_dir if args.output_dir is not None else (exp_dir / DEFAULT_OUT_REL)
    report_dir: Path = args.report_dir

    preflight = check_required_artifacts(exp_dir, diag_params_path)
    if preflight["status"] != "READY":
        print(json.dumps(preflight, indent=2))
        return 2

    smoke_runs = resolve_smoke_run_dirs(exp_dir)
    datasets = {name: load_smoke(name, path) for name, path in smoke_runs.items()}
    base_diag = json.loads(diag_params_path.read_text(encoding="utf-8"))
    diag_errors = validate_diagonal_params_payload(base_diag)
    if diag_errors:
        print(json.dumps({"status": "INVALID_SCHEMA", "errors": diag_errors}, indent=2))
        return 2

    if args.check_only:
        manifest = {
            name: {
                "num_steps": ds["num_steps"],
                "telemetry_sha256": ds["telemetry_sha256"],
                "h5_sha256": ds["h5_sha256"],
            }
            for name, ds in datasets.items()
        }
        print(json.dumps({"status": "READY", "datasets": manifest}, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    dataset_manifest = {
        "experiments_dir": str(exp_dir),
        "diag_params_path": str(diag_params_path),
        "diag_params_sha256": sha256_file(diag_params_path),
        "runs": {
            name: {
                "num_steps": ds["num_steps"],
                "telemetry_path": ds["telemetry_path"],
                "h5_path": ds["h5_path"],
                "telemetry_sha256": ds["telemetry_sha256"],
                "h5_sha256": ds["h5_sha256"],
            }
            for name, ds in datasets.items()
        },
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")

    pd_lag = CoupledFrankaPlant(CoupledFrankaPlantConfig(
        stiffness=(18.0,) * 7, damping=(2.6,) * 7, static_bias=(0.0,) * 7, coulomb_friction=(0.0,) * 7
    ))
    pd_fric = CoupledFrankaPlant(CoupledFrankaPlantConfig(
        stiffness=(18.0,) * 7, damping=(2.6,) * 7, static_bias=(0.0,) * 7, coulomb_friction=(0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12)
    ))
    diag_cal = CoupledFrankaPlant(CoupledFrankaPlantConfig(
        stiffness=tuple(base_diag["kp_eff_s2"]),
        damping=tuple(base_diag["kd_eff_s1"]),
        static_bias=tuple(base_diag["bias_eff_rad_s2"]),
        coulomb_friction=tuple(base_diag["coulomb_eff_rad_s2"]),
    ))

    # 4-model comparison on all 3 runs (LOSO for coupled; diag_cal uses provided baseline params)
    loso_splits = [
        ("ExpA_holdout_smoke26", ["smoke22", "smoke24"], "smoke26"),
        ("ExpB_holdout_smoke24", ["smoke22", "smoke26"], "smoke24"),
        ("ExpC_holdout_smoke22", ["smoke24", "smoke26"], "smoke22"),
    ]
    loso_out = {}
    s26_plots = {}
    for exp_name, tr_names, val_name in loso_splits:
        tr_ds = [datasets[n] for n in tr_names]
        # Strict LOSO: refit Model C (diagonal) strictly on fold training runs
        cfg_dc, ident_dc = fit_diagonal_baseline(tr_ds)
        diag_fold_dict = {
            "kp_eff_s2": list(cfg_dc.stiffness),
            "kd_eff_s1": list(cfg_dc.damping),
            "bias_eff_rad_s2": list(cfg_dc.static_bias),
            "coulomb_eff_rad_s2": list(cfg_dc.coulomb_friction),
        }
        plant_dc = CoupledFrankaPlant(cfg_dc)
        cfg_c, ident = fit_coupled_j0_j2_j6(tr_ds, diag_fold_dict)
        plant_c = CoupledFrankaPlant(cfg_c)
        val_ds = datasets[val_name]
        m_c, q_c, xy_c = eval_plant_on_run(plant_c, val_ds)
        m_pd, _, _ = eval_plant_on_run(pd_lag, val_ds)
        m_pf, _, _ = eval_plant_on_run(pd_fric, val_ds)
        m_dc, q_dc, xy_dc = eval_plant_on_run(plant_dc, val_ds)
        tr_metrics = {tn: eval_plant_on_run(plant_c, datasets[tn])[0] for tn in tr_names}
        if val_name == "smoke26":
            s26_plots = {"q_dc": q_dc, "q_c": q_c, "xy_dc": xy_dc, "xy_c": xy_c}
        loso_out[exp_name] = {
            "train_runs": tr_names,
            "heldout_run": val_name,
            "diag_cal_note": "refit_strictly_per_fold_on_train_runs_only",
            "diag_cal_identifiability": ident_dc,
            "identifiability": ident,
            "coupled_params": cfg_c.to_dict(),
            "train_metrics": tr_metrics,
            "heldout_comparison": {
                "A_pd_lag": m_pd,
                "B_pd_lag_friction": m_pf,
                "C_diagonal_calibrated": m_dc,
                "D_coupled_articulation": m_c,
            },
        }

    # Full 3-run fit + closed-loop Smoke-25 replay
    full_cfg, full_ident = fit_coupled_j0_j2_j6(list(datasets.values()), base_diag)
    full_plant = CoupledFrankaPlant(full_cfg)
    cl_smoke25 = replay_closed_loop_smoke25(full_plant)

    (out_dir / "coupled_plant_params.json").write_text(
        json.dumps({"config": full_cfg.to_dict(), "identifiability": full_ident}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "status": "COMPLETED",
        "dataset_manifest_path": str(out_dir / "dataset_manifest.json"),
        "loso_validation": loso_out,
        "full_fit_identifiability": full_ident,
        "closed_loop_smoke25_on_coupled_plant": cl_smoke25,
    }
    (out_dir / "coupled_loso_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_comparison_csv(out_dir / "model_comparison.csv", loso_out)

    # Generate joint-level and Cartesian SVG plots for held-out Smoke-26
    s26 = datasets["smoke26"]
    write_svg_3panel(
        report_dir / "coupled_plant_j0_j2_j6_smoke26.svg",
        "Held-Out Smoke-26 — J0, J2, J6 Trajectories (Exp A: Fit on Smoke-22 + Smoke-24)",
        s26["q_curr"][:, [0, 2, 6]],
        s26_plots["q_dc"][:, [0, 2, 6]],
        s26_plots["q_c"][:, [0, 2, 6]],
        ("J0 Base Yaw (rad)", "J2 Arm Yaw/Roll (rad)", "J6 Wrist Roll (rad)"),
    )
    write_svg_3panel(
        report_dir / "coupled_plant_cartesian_smoke26.svg",
        "Held-Out Smoke-26 — Peg-Tip X/Y Error & Radial Error (mm)",
        np.column_stack([s26["xy_err"] * 1000.0, s26["r_err"] * 1000.0]),
        np.column_stack([s26_plots["xy_dc"] * 1000.0, np.hypot(s26_plots["xy_dc"][:, 0], s26_plots["xy_dc"][:, 1]) * 1000.0]),
        np.column_stack([s26_plots["xy_c"] * 1000.0, np.hypot(s26_plots["xy_c"][:, 0], s26_plots["xy_c"][:, 1]) * 1000.0]),
        ("X Error (mm)", "Y Error (mm)", "Radial XY Error (mm)"),
    )

    print(json.dumps(summary["closed_loop_smoke25_on_coupled_plant"], indent=2))
    print("EXPA_HELD_OUT_COUPLED:", json.dumps(loso_out["ExpA_holdout_smoke26"]["heldout_comparison"]["D_coupled_articulation"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
