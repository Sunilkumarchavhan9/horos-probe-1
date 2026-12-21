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

import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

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
EXP_DIR = REPO_ROOT / "Research-003" / "experiments"
DIAG_DIR = EXP_DIR / "plant_calibration_smoke22_24_26"
OUT_DIR = EXP_DIR / "coupled_plant_calibration_smoke22_24_26"
REPORT_DIR = REPO_ROOT / "Research-003" / "frontier_3d_world_model"
SMOKE_RUNS = {
    "smoke22": EXP_DIR / "phase043_modal_smoke_22_artifacts" / "phase043-modal-smoke-22",
    "smoke24": EXP_DIR / "phase043_modal_smoke_24_artifacts" / "phase043-modal-smoke-24",
    "smoke26": EXP_DIR / "phase043_modal_smoke_26_artifacts" / "phase043-modal-smoke-26",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_smoke(name: str, run_dir: Path) -> Dict[str, Any]:
    telem_path = run_dir / "episodes" / "ep_pilot_0000_telemetry.json"
    h5_path = run_dir / "episodes" / "ep_pilot_0000.h5"
    frames = json.loads(telem_path.read_text(encoding="utf-8"))["frames"]
    q_curr = np.array([fr["q_current"] for fr in frames], dtype=np.float64)
    q_targ = np.array([fr["q_target"] for fr in frames], dtype=np.float64)
    xy_err = np.array([fr["xy_position_error_m"] for fr in frames], dtype=np.float64)
    r_err = np.array([fr["radial_alignment_error_m"] for fr in frames], dtype=np.float64)
    dq_fd = np.zeros_like(q_curr)
    dq_fd[1:] = (q_curr[1:] - q_curr[:-1]) / 0.01
    return {
        "name": name,
        "telemetry_sha256": sha256_file(telem_path),
        "h5_sha256": sha256_file(h5_path),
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

    def residuals(p: np.ndarray) -> np.ndarray:
        c02, c06, c26 = float(p[0]), float(p[1]), float(p[2])
        cor06, cor26, cor60 = float(p[3]), float(p[4]), float(p[5])
        kp0, kp2, kp6 = float(p[6]), float(p[7]), float(p[8])
        kd0, kd2, kd6 = float(p[9]), float(p[10]), float(p[11])
        b0, b2, b6 = float(p[12]), float(p[13]), float(p[14])
        # Build base 3x3 symmetric positive-definite mass matrix for [J0, J2, J6]
        M3 = np.eye(3, dtype=np.float64)
        for ii, jj, w in ((0, 1, c02), (0, 2, c06), (1, 2, c26)):
            if abs(w) > 1e-12:
                s = math.sqrt(abs(w))
                rv = np.zeros(3, dtype=np.float64)
                rv[ii] = s
                rv[jj] = s if w >= 0.0 else -s
                M3 += np.outer(rv, rv)
        Minv = np.linalg.inv(0.5 * (M3 + M3.T))
        sdt = 0.002
        res_list = []
        for ds in train_datasets:
            qt = ds["q_targ"][:, [0, 2, 6]]
            qc = ds["q_curr"][:, [0, 2, 6]]
            n = qt.shape[0]
            q0, q2, q6 = float(qc[0, 0]), float(qc[0, 1]), float(qc[0, 2])
            dq0, dq2, dq6 = 0.0, 0.0, 0.0
            q_sim = np.zeros((n, 3), dtype=np.float64)
            m00, m01, m02 = Minv[0, 0], Minv[0, 1], Minv[0, 2]
            m10, m11, m12 = Minv[1, 0], Minv[1, 1], Minv[1, 2]
            m20, m21, m22 = Minv[2, 0], Minv[2, 1], Minv[2, 2]
            for k in range(n):
                q_sim[k, 0], q_sim[k, 1], q_sim[k, 2] = q0, q2, q6
                t0, t2, t6 = float(qt[k, 0]), float(qt[k, 1]), float(qt[k, 2])
                for _ in range(5):
                    r0 = kp0 * (t0 - q0) - kd0 * dq0 + b0 - cor60 * dq6
                    r2 = kp2 * (t2 - q2) - kd2 * dq2 + b2
                    r6 = kp6 * (t6 - q6) - kd6 * dq6 + b6 - cor06 * dq0 - cor26 * dq2
                    dq0 = max(-2.175, min(2.175, dq0 + (m00 * r0 + m01 * r2 + m02 * r6) * sdt))
                    dq2 = max(-2.175, min(2.175, dq2 + (m10 * r0 + m11 * r2 + m12 * r6) * sdt))
                    dq6 = max(-2.610, min(2.610, dq6 + (m20 * r0 + m21 * r2 + m22 * r6) * sdt))
                    q0 += dq0 * sdt
                    q2 += dq2 * sdt
                    q6 += dq6 * sdt
            res_list.append((q_sim - qc).reshape(-1))
        return np.concatenate(res_list)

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


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_smoke(name, path) for name, path in SMOKE_RUNS.items()}
    base_diag = json.loads((DIAG_DIR / "calibrated_plant_params.json").read_text(encoding="utf-8"))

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

    # 4-model comparison on all 3 runs (LOSO for coupled)
    loso_splits = [
        ("ExpA_holdout_smoke26", ["smoke22", "smoke24"], "smoke26"),
        ("ExpB_holdout_smoke24", ["smoke22", "smoke26"], "smoke24"),
        ("ExpC_holdout_smoke22", ["smoke24", "smoke26"], "smoke22"),
    ]
    loso_out = {}
    s26_plots = {}
    for exp_name, tr_names, val_name in loso_splits:
        cfg_c, ident = fit_coupled_j0_j2_j6([datasets[n] for n in tr_names], base_diag)
        plant_c = CoupledFrankaPlant(cfg_c)
        val_ds = datasets[val_name]
        m_c, q_c, xy_c = eval_plant_on_run(plant_c, val_ds)
        m_pd, _, _ = eval_plant_on_run(pd_lag, val_ds)
        m_pf, _, _ = eval_plant_on_run(pd_fric, val_ds)
        m_dc, q_dc, xy_dc = eval_plant_on_run(diag_cal, val_ds)
        tr_metrics = {tn: eval_plant_on_run(plant_c, datasets[tn])[0] for tn in tr_names}
        if val_name == "smoke26":
            s26_plots = {"q_dc": q_dc, "q_c": q_c, "xy_dc": xy_dc, "xy_c": xy_c}
        loso_out[exp_name] = {
            "train_runs": tr_names,
            "heldout_run": val_name,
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

    (OUT_DIR / "coupled_plant_params.json").write_text(json.dumps({"config": full_cfg.to_dict(), "identifiability": full_ident}, indent=2), encoding="utf-8")
    summary = {
        "loso_validation": loso_out,
        "full_fit_identifiability": full_ident,
        "closed_loop_smoke25_on_coupled_plant": cl_smoke25,
    }
    (OUT_DIR / "coupled_loso_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate joint-level and Cartesian SVG plots for held-out Smoke-26
    s26 = datasets["smoke26"]
    write_svg_3panel(
        REPORT_DIR / "coupled_plant_j0_j2_j6_smoke26.svg",
        "Held-Out Smoke-26 — J0, J2, J6 Trajectories (Exp A: Fit on Smoke-22 + Smoke-24)",
        s26["q_curr"][:, [0, 2, 6]],
        s26_plots["q_dc"][:, [0, 2, 6]],
        s26_plots["q_c"][:, [0, 2, 6]],
        ("J0 Base Yaw (rad)", "J2 Arm Yaw/Roll (rad)", "J6 Wrist Roll (rad)"),
    )
    write_svg_3panel(
        REPORT_DIR / "coupled_plant_cartesian_smoke26.svg",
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
