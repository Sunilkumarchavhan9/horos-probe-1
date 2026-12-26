#!/usr/bin/env python3
"""Offline PhysX-aligned 7-DoF Franka plant calibration & LOSO validation.

Uses preserved real 100 Hz telemetry from Smoke-22, Smoke-24, and Smoke-26.
Does NOT modify any original artifacts, safety limits, controller code, or frozen GRU baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)
EXP_DIR = REPO_ROOT / "Research-003" / "experiments"
OUT_DIR = EXP_DIR / "plant_calibration_smoke22_24_26"
REPORT_DIR = REPO_ROOT / "Research-003" / "frontier_3d_world_model"
SMOKE_RUNS = {
    "smoke22": EXP_DIR / "phase043_modal_smoke_22_artifacts" / "phase043-modal-smoke-22",
    "smoke24": EXP_DIR / "phase043_modal_smoke_24_artifacts" / "phase043-modal-smoke-24",
    "smoke26": EXP_DIR / "phase043_modal_smoke_26_artifacts" / "phase043-modal-smoke-26",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_smoke_dataset(name: str, run_dir: Path) -> Dict[str, Any]:
    telem_path = run_dir / "episodes" / "ep_pilot_0000_telemetry.json"
    h5_path = run_dir / "episodes" / "ep_pilot_0000.h5"
    telem = json.loads(telem_path.read_text(encoding="utf-8"))
    frames = telem["frames"]
    q_curr = np.array([fr["q_current"] for fr in frames], dtype=np.float64)
    q_targ = np.array([fr["q_target"] for fr in frames], dtype=np.float64)
    has_q_ref_b = all("q_ref_before_decay" in fr and fr["q_ref_before_decay"] is not None for fr in frames)
    q_ref_b = np.array([fr["q_ref_before_decay"] for fr in frames], dtype=np.float64) if has_q_ref_b else None
    tip_vel = np.array([fr["peg_tip_velocity_m_s"] for fr in frames], dtype=np.float64)
    xy_err = np.array([fr["xy_position_error_m"] for fr in frames], dtype=np.float64)
    r_err = np.array([fr["radial_alignment_error_m"] for fr in frames], dtype=np.float64)
    dq_fd = np.zeros_like(q_curr)
    dt = 0.01
    dq_fd[1:] = (q_curr[1:] - q_curr[:-1]) / dt
    with h5py.File(h5_path, "r") as f:
        obs_t = f["observables/timestamps_s"][()].tolist()
        cf_max = float(np.max(np.linalg.norm(f["privileged_targets/contact_net_force_n"][()], axis=-1)))
    return {
        "name": name,
        "run_dir": str(run_dir),
        "telemetry_sha256": sha256_file(telem_path),
        "h5_sha256": sha256_file(h5_path),
        "num_steps": len(frames),
        "dt_s": dt,
        "control_hz": 100,
        "obs_hz": 20,
        "num_obs_frames": len(obs_t),
        "max_contact_force_n": cf_max,
        "joint_efforts_available": False,
        "missing_signals": ["joint_efforts_nm", "raw_joint_vel_100hz"] + ([] if has_q_ref_b else ["q_ref_before_decay"]),
        "q_curr": q_curr,
        "q_targ": q_targ,
        "q_ref_before_decay": q_ref_b,
        "dq_fd": dq_fd,
        "tip_vel": tip_vel,
        "xy_err": xy_err,
        "r_err": r_err,
        "frames": frames,
    }


def simulate_joint_open_loop(
    q_targ: np.ndarray,
    q0: np.ndarray,
    dq0: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    bias: np.ndarray,
    coulomb: np.ndarray,
    dt: float = 0.01,
    substeps: int = 5,
    vel_limit: float = 2.175,
    deadzone_v: float = 0.002,
    c_j0_j6: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate 7-DoF effective second-order actuator model driven by recorded q_target."""
    n = q_targ.shape[0]
    q_sim = np.zeros((n, 7), dtype=np.float64)
    dq_sim = np.zeros((n, 7), dtype=np.float64)
    q = q0.copy()
    dq = dq0.copy()
    sdt = dt / substeps
    for k in range(n):
        q_sim[k] = q
        dq_sim[k] = dq
        qt = q_targ[k]
        for _ in range(substeps):
            acc = kp * (qt - q) - kd * dq + bias
            if abs(c_j0_j6) > 1e-12:
                acc[6] += c_j0_j6 * (qt[0] - q[0])
            # Smooth Coulomb friction approximation: tanh avoids stiff discontinuities
            acc = acc - coulomb * np.tanh(dq / max(deadzone_v, 1e-4))
            dq = np.clip(dq + acc * sdt, -vel_limit, vel_limit)
            q = np.clip(q + dq * sdt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
    return q_sim, dq_sim


def eval_predictions(ds: Dict[str, Any], q_sim: np.ndarray, dq_sim: np.ndarray) -> Dict[str, Any]:
    q_err = q_sim - ds["q_curr"]
    dq_err = dq_sim - ds["dq_fd"]
    per_j_rmse = np.sqrt(np.mean(q_err ** 2, axis=0))
    per_j_mae = np.mean(np.abs(q_err), axis=0)
    # Saturation duration (measured vs simulated)
    sat_true = [int(np.sum(np.abs(ds["q_targ"][:, j] - ds["q_curr"][:, j]) >= 0.0299)) for j in range(7)]
    sat_sim = [int(np.sum(np.abs(ds["q_targ"][:, j] - q_sim[:, j]) >= 0.0299)) for j in range(7)]
    # Cartesian peg-tip error from FK
    xy_sim = np.zeros((ds["num_steps"], 2), dtype=np.float64)
    for k in range(ds["num_steps"]):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_sim[k].astype(np.float32))
        xy_sim[k, 0] = 0.5 - float(tip[0])
        xy_sim[k, 1] = -float(tip[1])
    cart_err_mm = (xy_sim - ds["xy_err"]) * 1000.0
    r_sim_mm = np.hypot(xy_sim[:, 0], xy_sim[:, 1]) * 1000.0
    r_true_mm = ds["r_err"] * 1000.0
    return {
        "joint_pos_rmse_rad": round(float(np.sqrt(np.mean(q_err ** 2))), 6),
        "joint_pos_mae_rad": round(float(np.mean(np.abs(q_err))), 6),
        "joint_vel_rmse_rad_s": round(float(np.sqrt(np.mean(dq_err ** 2))), 6),
        "per_joint_rmse_rad": [round(float(x), 6) for x in per_j_rmse],
        "per_joint_mae_rad": [round(float(x), 6) for x in per_j_mae],
        "sat_steps_true_j0_j2_j6": [sat_true[0], sat_true[2], sat_true[6]],
        "sat_steps_sim_j0_j2_j6": [sat_sim[0], sat_sim[2], sat_sim[6]],
        "cart_xy_rmse_mm": round(float(np.sqrt(np.mean(cart_err_mm ** 2))), 4),
        "true_min_xy_mm": round(float(np.min(r_true_mm)), 3),
        "sim_min_xy_mm": round(float(np.min(r_sim_mm)), 3),
        "true_final_xy_mm": round(float(r_true_mm[-1]), 3),
        "sim_final_xy_mm": round(float(r_sim_mm[-1]), 3),
    }


def fit_joint_params(train_datasets: List[Dict[str, Any]], j: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit [kp_eff, kd_eff, bias_eff, coulomb_eff] for joint j across train_datasets."""
    def residuals(p: np.ndarray) -> np.ndarray:
        kp_j, kd_j, b_j, c_j = p
        res_all = []
        for ds in train_datasets:
            q0 = ds["q_curr"][0, j]
            dq0 = 0.0
            qt = ds["q_targ"][:, j]
            n = qt.shape[0]
            q = q0
            dq = dq0
            q_sim = np.zeros(n, dtype=np.float64)
            sdt = 0.002
            for k in range(n):
                q_sim[k] = q
                for _ in range(5):
                    acc = kp_j * (qt[k] - q) - kd_j * dq + b_j - c_j * math.tanh(dq / 0.002)
                    dq = max(-2.175, min(2.175, dq + acc * sdt))
                    q = max(float(FRANKA_JOINT_LOWER_RAD[j]), min(float(FRANKA_JOINT_UPPER_RAD[j]), q + dq * sdt))
            res_all.append(q_sim - ds["q_curr"][:, j])
        return np.concatenate(res_all)

    x0 = np.array([18.0, 2.6, 0.0, 0.05], dtype=np.float64)
    lb = np.array([1.0, 0.2, -5.0, 0.0], dtype=np.float64)
    ub = np.array([300.0, 60.0, 5.0, 3.0], dtype=np.float64)
    sol = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=250)
    # Parameter covariance / uncertainty & condition number from Jacobian SVD
    J = sol.jac
    s_vals = np.linalg.svd(J, compute_uv=False)
    cond = float(s_vals[0] / max(s_vals[-1], 1e-12)) if len(s_vals) else float("inf")
    dof = max(1, J.shape[0] - J.shape[1])
    sigma2 = float(np.sum(sol.fun ** 2)) / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * sigma2
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(4, np.nan)
    return sol.x, se, cond


def fit_full_plant(train_datasets: List[Dict[str, Any]]) -> Dict[str, Any]:
    kp = np.zeros(7)
    kd = np.zeros(7)
    bias = np.zeros(7)
    coul = np.zeros(7)
    se_all = []
    cond_all = []
    for j in range(7):
        p, se, cond = fit_joint_params(train_datasets, j)
        kp[j], kd[j], bias[j], coul[j] = p
        se_all.append([round(float(x), 5) for x in se])
        cond_all.append(round(cond, 2))
    return {
        "kp_eff_s2": [round(float(x), 4) for x in kp],
        "kd_eff_s1": [round(float(x), 4) for x in kd],
        "bias_eff_rad_s2": [round(float(x), 4) for x in bias],
        "coulomb_eff_rad_s2": [round(float(x), 4) for x in coul],
        "param_std_err_kp_kd_bias_coul": se_all,
        "jacobian_cond_per_joint": cond_all,
    }


def replay_closed_loop_smoke25(params: Dict[str, Any], steps: int = 400) -> Dict[str, Any]:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(3402026)
    q = np.array([0.0, -0.56178, 0.0, -2.8006, 0.0, 2.23385, 0.77997], dtype=np.float64)
    dq = np.zeros(7, dtype=np.float64)
    kp = np.array(params["kp_eff_s2"])
    kd = np.array(params["kd_eff_s1"])
    bias = np.array(params["bias_eff_rad_s2"])
    coul = np.array(params["coulomb_eff_rad_s2"])
    err_hist = []
    sat_j0 = 0
    sat_j6 = 0
    far_field = 0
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
        if abs(lag[0]) >= 0.0299:
            sat_j0 += 1
        if abs(lag[6]) >= 0.0299:
            sat_j6 += 1
        if res.q_ref_decay_active and (res.radial_alignment_error_m or 0.0) > 0.035 + 1e-6:
            far_field += 1
        qt = res.q_target.astype(np.float64)
        for _ in range(5):
            acc = kp * (qt - q) - kd * dq + bias - coul * np.tanh(dq / 0.002)
            dq = np.clip(dq + acc * 0.002, -2.175, 2.175)
            q = np.clip(q + dq * 0.002, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        tn, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        err_hist.append(float(math.hypot(0.5 - tn[0], -tn[1])) * 1000.0)
    return {
        "min_xy_mm": round(min(err_hist), 3),
        "final_xy_mm": round(err_hist[-1], 3),
        "peak_xy_mm": round(max(err_hist), 3),
        "sat_j0_steps": sat_j0,
        "sat_j6_steps": sat_j6,
        "far_field_decays": far_field,
        "fine_steps_below_0_2925mm": sum(1 for e in err_hist if e <= 0.2925),
    }


def write_svg(path: Path, title: str, true_vals: np.ndarray, sim_pd: np.ndarray, sim_cal: np.ndarray, ylabel: str) -> None:
    w, h = 920, 380
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 50
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = len(true_vals)
    y_min = float(min(np.min(true_vals), np.min(sim_pd), np.min(sim_cal)))
    y_max = float(max(np.max(true_vals), np.max(sim_pd), np.max(sim_cal)))
    margin = max(1e-4, 0.08 * (y_max - y_min))
    y_min -= margin
    y_max += margin
    def sx(i): return pad_l + (i / max(1, n - 1)) * pw
    def sy(v): return pad_t + ph - ((v - y_min) / max(1e-9, y_max - y_min)) * ph
    def poly(arr): return " ".join(f"{sx(i):.1f},{sy(float(v)):.1f}" for i, v in enumerate(arr))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{w/2:.0f}" y="28" text-anchor="middle" font-family="system-ui, sans-serif" font-size="14" font-weight="600" fill="#111827">{title}</text>
  <polyline fill="none" stroke="#111827" stroke-width="2.2" points="{poly(true_vals)}" />
  <polyline fill="none" stroke="#9ca3af" stroke-dasharray="5,4" stroke-width="1.6" points="{poly(sim_pd)}" />
  <polyline fill="none" stroke="#16a34a" stroke-width="2.0" points="{poly(sim_cal)}" />
  <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#374151" stroke-width="1.2" />
  <text x="{w/2:.0f}" y="{h-14}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Control Step (100 Hz)</text>
  <text x="18" y="{pad_t+ph/2:.0f}" text-anchor="middle" transform="rotate(-90 18 {pad_t+ph/2:.0f})" font-family="system-ui, sans-serif" font-size="12" fill="#374151">{ylabel}</text>
  <g font-family="system-ui, sans-serif" font-size="11" fill="#111827">
    <line x1="90" y1="68" x2="112" y2="68" stroke="#111827" stroke-width="2.2" /><text x="118" y="72">Live Smoke-26 Measured</text>
    <line x1="290" y1="68" x2="312" y2="68" stroke="#9ca3af" stroke-dasharray="5,4" stroke-width="1.8" /><text x="318" y="72">Uncalibrated pd_lag (kp=18, kd=2.6)</text>
    <line x1="560" y1="68" x2="582" y2="68" stroke="#16a34a" stroke-width="2" /><text x="588" y="72">Calibrated 7-DoF (LOSO Held-Out)</text>
  </g>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline diagonal 7-DoF Franka plant calibration & LOSO validation."
    )
    parser.add_argument("--experiments-dir", type=Path, default=EXP_DIR, help="Root experiments directory.")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Directory for calibration JSON outputs.")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR, help="Directory for SVG comparison plots.")
    args = parser.parse_args(argv)

    exp_dir: Path = args.experiments_dir
    out_dir: Path = args.output_dir
    report_dir: Path = args.report_dir
    smoke_runs = {
        "smoke22": exp_dir / "phase043_modal_smoke_22_artifacts" / "phase043-modal-smoke-22",
        "smoke24": exp_dir / "phase043_modal_smoke_24_artifacts" / "phase043-modal-smoke-24",
        "smoke26": exp_dir / "phase043_modal_smoke_26_artifacts" / "phase043-modal-smoke-26",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_smoke_dataset(name, path) for name, path in smoke_runs.items()}

    # Save machine-readable dataset provenance manifest
    dataset_meta = {
        name: {k: v for k, v in ds.items() if k not in ("q_curr", "q_targ", "q_ref_before_decay", "dq_fd", "tip_vel", "xy_err", "r_err", "frames")}
        for name, ds in datasets.items()
    }
    (out_dir / "calibration_dataset_manifest.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    # Baseline uncalibrated plants
    pd_kp, pd_kd = np.full(7, 18.0), np.full(7, 2.6)
    pd_z = np.zeros(7)
    pd_c = np.zeros(7)
    pd_c[0], pd_c[6] = 0.12, 0.12

    baseline_cmp = {}
    for name, ds in datasets.items():
        qp, dqp = simulate_joint_open_loop(ds["q_targ"], ds["q_curr"][0], np.zeros(7), pd_kp, pd_kd, pd_z, pd_z)
        qf, dqf = simulate_joint_open_loop(ds["q_targ"], ds["q_curr"][0], np.zeros(7), pd_kp, pd_kd, pd_z, pd_c)
        baseline_cmp[name] = {
            "pd_lag": eval_predictions(ds, qp, dqp),
            "pd_lag_friction": eval_predictions(ds, qf, dqf),
        }

    # Leave-one-smoke-out (LOSO)
    loso_splits = [
        ("ExpA_holdout_smoke26", ["smoke22", "smoke24"], "smoke26"),
        ("ExpB_holdout_smoke24", ["smoke22", "smoke26"], "smoke24"),
        ("ExpC_holdout_smoke22", ["smoke24", "smoke26"], "smoke22"),
    ]
    loso_results = {}
    heldout_s26_q = None
    for exp_name, tr_names, val_name in loso_splits:
        tr_ds = [datasets[n] for n in tr_names]
        val_ds = datasets[val_name]
        params = fit_full_plant(tr_ds)
        kp, kd, bias, coul = (
            np.array(params["kp_eff_s2"]),
            np.array(params["kd_eff_s1"]),
            np.array(params["bias_eff_rad_s2"]),
            np.array(params["coulomb_eff_rad_s2"]),
        )
        qv, dqv = simulate_joint_open_loop(val_ds["q_targ"], val_ds["q_curr"][0], np.zeros(7), kp, kd, bias, coul)
        if val_name == "smoke26":
            heldout_s26_q = qv
        loso_results[exp_name] = {
            "train_runs": tr_names,
            "heldout_run": val_name,
            "params": params,
            "heldout_metrics": eval_predictions(val_ds, qv, dqv),
        }

    # Full fit across all 3 runs for calibrated_plant_params.json
    full_params = fit_full_plant([datasets["smoke22"], datasets["smoke24"], datasets["smoke26"]])
    (out_dir / "calibrated_plant_params.json").write_text(json.dumps(full_params, indent=2), encoding="utf-8")

    # Closed-loop replay of accepted Smoke-25 controller on calibrated plant
    cl_smoke25 = replay_closed_loop_smoke25(full_params)

    summary = {
        "baseline_plants_open_loop": baseline_cmp,
        "loso_validation": loso_results,
        "full_fit_params": full_params,
        "closed_loop_smoke25_on_calibrated_plant": cl_smoke25,
    }
    (out_dir / "calibration_loso_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plots for held-out Smoke-26 (Exp A)
    s26 = datasets["smoke26"]
    qp26, _ = simulate_joint_open_loop(s26["q_targ"], s26["q_curr"][0], np.zeros(7), pd_kp, pd_kd, pd_z, pd_z)
    write_svg(report_dir / "calibrated_plant_j0_fit.svg", "Held-Out Smoke-26 — J0 Position (Exp A: Fit on Smoke-22 + Smoke-24)", s26["q_curr"][:, 0], qp26[:, 0], heldout_s26_q[:, 0], "J0 Angle (rad)")
    write_svg(report_dir / "calibrated_plant_j6_fit.svg", "Held-Out Smoke-26 — J6 Position (Exp A: Fit on Smoke-22 + Smoke-24)", s26["q_curr"][:, 6], qp26[:, 6], heldout_s26_q[:, 6], "J6 Angle (rad)")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
