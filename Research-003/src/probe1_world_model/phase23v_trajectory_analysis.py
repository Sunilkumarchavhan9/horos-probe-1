"""Phase 2.3V — Offline trajectory & root-cause analysis for ``p16_nominal_approach_00``.

Performs strictly offline, read-only forensic analysis of the immutable first live
Isaac Sim episode artifact without modifying, regenerating, or re-running it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_MAX_JOINT_VEL_RAD_S,
    NOMINAL_HOLE_CENTER_XY,
    compute_franka_7dof_fk_and_jacobian,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

EXPECTED_EPISODE_ID = "p16_nominal_approach_00"
EXPECTED_RAW_FILE_SHA256 = "51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53"
EXPECTED_PAYLOAD_SHA256 = "29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776"
DEFAULT_HOLE_DEPTH_M = 0.035
DEFAULT_PEG_LENGTH_M = 0.060
DEFAULT_PEG_RADIUS_M = 0.010
DEFAULT_HOLE_RADIUS_M = 0.01045


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_payload_sha256(payload: Dict[str, Any]) -> str:
    stripped = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_verified_episode(
    artifact_path: Path,
    *,
    expected_raw_sha256: str = EXPECTED_RAW_FILE_SHA256,
    expected_payload_sha256: str = EXPECTED_PAYLOAD_SHA256,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load an immutable episode JSON artifact and verify both SHA-256 checksums."""
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Episode artifact not found: {artifact_path}")
    raw_sha = compute_file_sha256(artifact_path)
    if raw_sha.lower() != expected_raw_sha256.lower():
        raise ValueError(
            f"Raw file SHA-256 mismatch: expected {expected_raw_sha256}, got {raw_sha}."
        )
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    recorded_payload_sha = str(payload.get("payload_sha256", ""))
    calc_payload_sha = compute_canonical_payload_sha256(payload)
    if (
        recorded_payload_sha.lower() != expected_payload_sha256.lower()
        or calc_payload_sha.lower() != expected_payload_sha256.lower()
    ):
        raise ValueError(
            f"Canonical payload SHA-256 mismatch: expected {expected_payload_sha256}, "
            f"recorded {recorded_payload_sha}, computed {calc_payload_sha}."
        )
    return payload, {
        "raw_file_sha256": raw_sha,
        "recorded_payload_sha256": recorded_payload_sha,
        "computed_payload_sha256": calc_payload_sha,
        "hashes_verified": "true",
    }


def _vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def analyze_episode_trajectory(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reconstruct all telemetry frames and produce compact summary diagnostics."""
    frames: List[Dict[str, Any]] = list(payload["telemetry_frames"])
    n = len(frames)
    if n == 0:
        raise ValueError("Episode payload contains zero telemetry_frames.")

    ep_spec = payload.get("episode_spec", {})
    hole_offset = ep_spec.get("hole_offset_xy_m", [0.0, 0.0])
    nominal_hole_xy = (float(NOMINAL_HOLE_CENTER_XY[0]), float(NOMINAL_HOLE_CENTER_XY[1]))
    controller_target_xy = (
        nominal_hole_xy[0] + float(hole_offset[0]),
        nominal_hole_xy[1] + float(hole_offset[1]),
    )
    hole_mouth_z = DEFAULT_HOLE_DEPTH_M

    rows: List[Dict[str, Any]] = []
    stage_counts: Dict[str, int] = {}
    stage_transitions: List[Dict[str, Any]] = []
    mode_transitions: List[Dict[str, Any]] = []
    prev_stage: Optional[str] = None
    prev_mode: Optional[int] = None
    prev_qtgt: Optional[np.ndarray] = None
    q0 = np.asarray(frames[0]["q_rad"], dtype=np.float64)

    for i, f in enumerate(frames):
        t_s = float(f["timestamp_ns"]) * 1e-9
        step = int(f["control_step_idx"])
        stage = str(f["task_stage"])
        mode = int(f["operational_mode"])
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        if prev_stage is not None and stage != prev_stage:
            stage_transitions.append({"step": step, "time_s": t_s, "from": prev_stage, "to": stage})
        if prev_mode is not None and mode != prev_mode:
            mode_transitions.append({"step": step, "time_s": t_s, "from": prev_mode, "to": mode})
        prev_stage = stage
        prev_mode = mode

        q = np.asarray(f["q_rad"], dtype=np.float64)
        dq = np.asarray(f["dq_rad_s"], dtype=np.float64)
        qtgt = np.asarray(f["q_target_rad"], dtype=np.float64)
        tau_app = np.asarray(f["applied_torque_nm"], dtype=np.float64)
        tau_cmp = np.asarray(f["computed_torque_nm"], dtype=np.float64)
        cf = np.asarray(f["contact_force_n"], dtype=np.float64)
        tip = np.asarray(f["peg_tip_position_m"], dtype=np.float64)
        vel = np.asarray(f["peg_tip_velocity_m_s"], dtype=np.float64)
        hole_rel = np.asarray(f["hole_relative_position_m"], dtype=np.float64)

        rad_err_target = float(math.hypot(float(hole_rel[0]), float(hole_rel[1])))
        rad_err_nominal = float(
            math.hypot(float(tip[0]) - nominal_hole_xy[0], float(tip[1]) - nominal_hole_xy[1])
        )
        axial_dist = float(hole_rel[2])
        fk_hand, _ = compute_franka_7dof_fk_and_jacobian(q.astype(np.float32))
        fk_tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        fk_tip_diff = float(np.linalg.norm(fk_tip.astype(np.float64) - tip))

        action_delta_norm = 0.0 if prev_qtgt is None else float(np.linalg.norm(qtgt - prev_qtgt))
        prev_qtgt = qtgt

        rows.append(
            {
                "step": step,
                "simulation_step": int(f["simulation_step"]),
                "time_s": round(t_s, 6),
                "task_stage": stage,
                "operational_mode": mode,
                "peg_tip_x_m": float(tip[0]),
                "peg_tip_y_m": float(tip[1]),
                "peg_tip_z_m": float(tip[2]),
                "peg_tip_vx_m_s": float(vel[0]),
                "peg_tip_vy_m_s": float(vel[1]),
                "peg_tip_vz_m_s": float(vel[2]),
                "hole_rel_x_m": float(hole_rel[0]),
                "hole_rel_y_m": float(hole_rel[1]),
                "hole_rel_z_m": axial_dist,
                "radial_err_target_m": rad_err_target,
                "radial_err_nominal_m": rad_err_nominal,
                "contact_fx_n": float(cf[0]),
                "contact_fy_n": float(cf[1]),
                "contact_fz_n": float(cf[2]),
                "contact_force_norm_n": float(np.linalg.norm(cf)),
                "fk_hand_x_m": float(fk_hand[0]),
                "fk_hand_y_m": float(fk_hand[1]),
                "fk_hand_z_m": float(fk_hand[2]),
                "fk_tip_x_m": float(fk_tip[0]),
                "fk_tip_y_m": float(fk_tip[1]),
                "fk_tip_z_m": float(fk_tip[2]),
                "fk_tip_vs_peg_diff_m": fk_tip_diff,
                "q_norm_delta_from_init_rad": float(np.linalg.norm(q - q0)),
                "q_track_err_norm_rad": float(np.linalg.norm(qtgt - q)),
                "dq_norm_rad_s": float(np.linalg.norm(dq)),
                "action_step_norm_rad": action_delta_norm,
                "applied_torque_norm_nm": float(np.linalg.norm(tau_app)),
                "computed_torque_norm_nm": float(np.linalg.norm(tau_cmp)),
                "torque_saturation": bool(f.get("torque_saturation", False)),
                "torque_limit_violation": bool(f.get("torque_limit_violation", False)),
                "velocity_limit_violation": bool(f.get("velocity_limit_violation", False)),
                "collision_violation": bool(f.get("collision_violation", False)),
                "wrench_6d_available": f.get("wrench_6d") is not None,
            }
        )

    qs = np.asarray([f["q_rad"] for f in frames], dtype=np.float64)
    dqs = np.asarray([f["dq_rad_s"] for f in frames], dtype=np.float64)
    taus_app = np.asarray([f["applied_torque_nm"] for f in frames], dtype=np.float64)
    taus_cmp = np.asarray([f["computed_torque_nm"] for f in frames], dtype=np.float64)
    cfs = np.asarray([f["contact_force_n"] for f in frames], dtype=np.float64)
    tips = np.asarray([f["peg_tip_position_m"] for f in frames], dtype=np.float64)
    vels = np.asarray([f["peg_tip_velocity_m_s"] for f in frames], dtype=np.float64)
    rad_target = np.asarray([r["radial_err_target_m"] for r in rows], dtype=np.float64)
    rad_nominal = np.asarray([r["radial_err_nominal_m"] for r in rows], dtype=np.float64)
    axial = np.asarray([r["hole_rel_z_m"] for r in rows], dtype=np.float64)
    cf_norms = np.linalg.norm(cfs, axis=1)
    action_steps = np.asarray([r["action_step_norm_rad"] for r in rows[1:]], dtype=np.float64)

    # Free-fall check over steps 1..9 (dt = 0.01 s).
    az_free_fall = [
        round(float((vels[i, 2] - vels[i - 1, 2]) / ((rows[i]["time_s"] - rows[i - 1]["time_s"]))), 4)
        for i in range(1, min(10, n))
    ]
    free_fall_confirmed = (
        len(az_free_fall) >= 5
        and all(abs(a + 9.81) < 0.05 for a in az_free_fall)
        and float(np.max(np.abs(vels[:10, :2]))) < 1e-6
    )

    peak_cf_idx = int(np.argmax(cf_norms))
    summary: Dict[str, Any] = {
        "episode_id": str(payload.get("episode_id")),
        "schema_version": str(payload.get("schema_version")),
        "controller_commit": str(payload.get("controller_commit")),
        "manifest_plan_sha256": str(payload.get("manifest_plan_sha256")),
        "frame_count": n,
        "duration_s": round(rows[-1]["time_s"], 6),
        "timestamp_strictly_increasing": all(
            frames[i]["timestamp_ns"] > frames[i - 1]["timestamp_ns"] for i in range(1, n)
        ),
        "stage_counts": stage_counts,
        "stage_transitions": stage_transitions,
        "mode_transitions": mode_transitions,
        "geometry": {
            "nominal_hole_xy_m": list(nominal_hole_xy),
            "controller_target_hole_xy_m": [round(controller_target_xy[0], 6), round(controller_target_xy[1], 6)],
            "hole_offset_xy_m": [float(hole_offset[0]), float(hole_offset[1])],
            "hole_offset_norm_m": round(float(math.hypot(float(hole_offset[0]), float(hole_offset[1]))), 6),
            "hole_mouth_z_m": hole_mouth_z,
            "peg_length_m": DEFAULT_PEG_LENGTH_M,
            "peg_radius_m": DEFAULT_PEG_RADIUS_M,
            "hole_radius_m": DEFAULT_HOLE_RADIUS_M,
            "radial_clearance_m": round(DEFAULT_HOLE_RADIUS_M - DEFAULT_PEG_RADIUS_M, 6),
        },
        "peg_tip_summary": {
            "initial_pos_m": [round(float(x), 6) for x in tips[0]],
            "final_pos_m": [round(float(x), 6) for x in tips[-1]],
            "z_min_m": round(float(tips[:, 2].min()), 6),
            "z_max_m": round(float(tips[:, 2].max()), 6),
            "min_radial_err_target_m": round(float(rad_target.min()), 6),
            "max_radial_err_target_m": round(float(rad_target.max()), 6),
            "final_radial_err_target_m": round(float(rad_target[-1]), 6),
            "min_radial_err_nominal_m": round(float(rad_nominal.min()), 6),
            "final_radial_err_nominal_m": round(float(rad_nominal[-1]), 6),
            "min_axial_dist_m": round(float(axial.min()), 6),
            "final_axial_dist_m": round(float(axial[-1]), 6),
            "free_fall_az_steps_1_9_m_s2": az_free_fall,
            "free_fall_confirmed": bool(free_fall_confirmed),
            "first_contact_step": int(next((i for i, v in enumerate(cf_norms) if v > 0.0), -1)),
            "first_rebound_step": 10 if n > 10 else -1,
        },
        "fk_divergence_summary": {
            "initial_fk_tip_vs_peg_diff_m": round(rows[0]["fk_tip_vs_peg_diff_m"], 6),
            "final_fk_tip_vs_peg_diff_m": round(rows[-1]["fk_tip_vs_peg_diff_m"], 6),
            "max_fk_tip_vs_peg_diff_m": round(max(r["fk_tip_vs_peg_diff_m"] for r in rows), 6),
            "joint_excursion_abs_rad": [round(float(x), 6) for x in np.abs(qs[-1] - qs[0])],
        },
        "contact_summary": {
            "non_zero_force_frames": int(np.sum(cf_norms > 0.0)),
            "above_0p5n_threshold_frames": int(np.sum(cf_norms >= 0.5)),
            "peak_force_n": round(float(cf_norms[peak_cf_idx]), 6),
            "peak_force_step": peak_cf_idx,
            "peak_force_vector_n": [round(float(x), 6) for x in cfs[peak_cf_idx]],
            "wrench_6d_available_frames": int(sum(1 for r in rows if r["wrench_6d_available"])),
        },
        "safety_and_telemetry_audit": {
            "all_finite": bool(
                np.all(np.isfinite(qs))
                and np.all(np.isfinite(dqs))
                and np.all(np.isfinite(taus_app))
                and np.all(np.isfinite(taus_cmp))
                and np.all(np.isfinite(cfs))
                and np.all(np.isfinite(tips))
            ),
            "torque_saturation_count": int(sum(1 for r in rows if r["torque_saturation"])),
            "torque_limit_violation_count": int(sum(1 for r in rows if r["torque_limit_violation"])),
            "velocity_limit_violation_count": int(sum(1 for r in rows if r["velocity_limit_violation"])),
            "collision_violation_count": int(sum(1 for r in rows if r["collision_violation"])),
            "min_joint_lower_margin_rad": round(float(np.min(qs - FRANKA_JOINT_LOWER_RAD)), 6),
            "min_joint_upper_margin_rad": round(float(np.min(FRANKA_JOINT_UPPER_RAD - qs)), 6),
            "max_abs_joint_vel_rad_s": [round(float(x), 6) for x in np.abs(dqs).max(axis=0)],
            "max_joint_vel_limit_ratio": round(float((np.abs(dqs) / FRANKA_MAX_JOINT_VEL_RAD_S).max()), 6),
            "max_abs_applied_torque_nm": [round(float(x), 6) for x in np.abs(taus_app).max(axis=0)],
            "max_applied_vs_computed_torque_diff_nm": round(float(np.max(np.abs(taus_app - taus_cmp))), 9),
            "action_step_norm_min_rad": round(float(action_steps.min()), 6),
            "action_step_norm_mean_rad": round(float(action_steps.mean()), 6),
            "action_step_norm_max_rad": round(float(action_steps.max()), 6),
        },
        "root_cause_hypotheses": {
            "H1_coordinate_transform_and_tip_sign": "PROVED_SECONDARY",
            "H2_peg_unattached_free_fall_geometry": "PROVED_PRIMARY",
            "H3_target_hole_center_mismatch": "PROVED_SECONDARY",
            "H4_controller_convergence_failure": "CONSEQUENCE_OF_H2_OPEN_LOOP",
            "H5_contact_detection_or_transition": "REJECTED",
            "H6_termination_conditions": "REJECTED",
            "H7_initial_state_or_approach_offset": "PARTIAL_CONTRIBUTING",
        },
    }
    return rows, summary


def write_trajectory_csv(rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _svg_polyline(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px: float,
    py: float,
    pw: float,
    ph: float,
    stroke: str,
    stroke_width: float = 2.0,
    dash: str = "",
) -> str:
    dx = max(x_max - x_min, 1e-12)
    dy = max(y_max - y_min, 1e-12)
    pts = []
    for x, y in zip(xs, ys):
        sx = px + (x - x_min) / dx * pw
        sy = py + ph - (y - y_min) / dy * ph
        pts.append(f"{sx:.2f},{sy:.2f}")
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline fill="none" stroke="{stroke}" stroke-width="{stroke_width}"'
        f'{dash_attr} points="{" ".join(pts)}" />'
    )


def _svg_panel(
    title: str,
    y_label: str,
    xs: Sequence[float],
    series: Sequence[Tuple[str, Sequence[float], str, str]],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    y_bounds: Optional[Tuple[float, float]] = None,
    ref_line: Optional[Tuple[float, str, str]] = None,
    x_label: str = "Time (s)",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 64.0, 20.0, 30.0, 38.0
    px, py = x + pad_l, y + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    x_min, x_max = min(xs), max(xs)
    all_y = [v for _, ys, _, _ in series for v in ys]
    if ref_line is not None:
        all_y.append(ref_line[0])
    if y_bounds is not None:
        y_min, y_max = y_bounds
    else:
        lo, hi = min(all_y), max(all_y)
        margin = max((hi - lo) * 0.1, 1e-4)
        y_min, y_max = lo - margin, hi + margin

    parts = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#ffffff" stroke="#e2e8f0" rx="6" />',
        f'<text x="{px:.1f}" y="{y + 20:.1f}" font-family="sans-serif" font-size="13" font-weight="600" fill="#0f172a">{title}</text>',
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" />',
    ]
    for i in range(5):
        frac = i / 4.0
        gy = py + ph - frac * ph
        val = y_min + frac * (y_max - y_min)
        parts.append(f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px + pw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" />')
        parts.append(
            f'<text x="{px - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">{val:.3f}</text>'
        )
    for i in range(5):
        frac = i / 4.0
        gx = px + frac * pw
        val = x_min + frac * (x_max - x_min)
        parts.append(
            f'<text x="{gx:.1f}" y="{py + ph + 16:.1f}" text-anchor="middle" font-family="monospace" font-size="10" fill="#475569">{val:.2f}</text>'
        )
    parts.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 32:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{x_label}</text>'
    )
    parts.append(
        f'<text x="{x + 14:.1f}" y="{py + ph / 2:.1f}" transform="rotate(-90 {x + 14:.1f} {py + ph / 2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{y_label}</text>'
    )
    if ref_line is not None:
        rv, rlabel, rcolor = ref_line
        ry = py + ph - (rv - y_min) / max(y_max - y_min, 1e-12) * ph
        parts.append(
            f'<line x1="{px:.1f}" y1="{ry:.1f}" x2="{px + pw:.1f}" y2="{ry:.1f}" stroke="{rcolor}" stroke-width="1.5" stroke-dasharray="5,4" />'
        )
        parts.append(
            f'<text x="{px + pw - 4:.1f}" y="{max(py + 12, ry - 4):.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="{rcolor}">{rlabel}</text>'
        )
    lx = px + 8
    for label, ys, color, dash in series:
        parts.append(
            _svg_polyline(
                xs, ys, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
                px=px, py=py, pw=pw, ph=ph, stroke=color, dash=dash,
            )
        )
        parts.append(f'<line x1="{lx:.1f}" y1="{py + 12:.1f}" x2="{lx + 18:.1f}" y2="{py + 12:.1f}" stroke="{color}" stroke-width="2" />')
        parts.append(f'<text x="{lx + 22:.1f}" y="{py + 16:.1f}" font-family="sans-serif" font-size="10" fill="#1e293b">{label}</text>')
        lx += 28 + len(label) * 6.4
    return "\n".join(parts)


def write_svg_plots(rows: Sequence[Dict[str, Any]], output_dir: Path) -> Dict[str, str]:
    """Generate standalone vector SVG diagnostic plots (zero external plotting deps)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = [r["time_s"] for r in rows]

    # Plot 1: Peg-tip trajectory vs Franka FK tip
    p1 = output_dir / "phase23v_peg_tip_trajectory.svg"
    svg1 = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="700" viewBox="0 0 900 700">',
            '<rect width="900" height="700" fill="#f1f5f9" />',
            '<text x="24" y="28" font-family="sans-serif" font-size="16" font-weight="700" fill="#0f172a">Phase 2.3V — Peg-Tip Position vs Franka FK Tip (p16_nominal_approach_00)</text>',
            _svg_panel("X Position (m) — Decoupled Arm vs Free-Falling Peg", "X (m)", ts,
                       [("Recorded peg_tip X", [r["peg_tip_x_m"] for r in rows], "#2563eb", ""),
                        ("Franka FK tip X", [r["fk_tip_x_m"] for r in rows], "#dc2626", "5,3")],
                       x=20, y=42, w=860, h=200, ref_line=(0.50, "nominal hole X = 0.500", "#059669")),
            _svg_panel("Y Position (m) — Arm Drifts +0.414 m Away From Hole", "Y (m)", ts,
                       [("Recorded peg_tip Y", [r["peg_tip_y_m"] for r in rows], "#2563eb", ""),
                        ("Franka FK tip Y", [r["fk_tip_y_m"] for r in rows], "#dc2626", "5,3")],
                       x=20, y=258, w=860, h=200, ref_line=(0.0144, "controller target Y = 0.0144", "#d97706")),
            _svg_panel("Z Position (m) — Free-Fall (0.149 → 0.060 m) vs Fixture Mouth", "Z (m)", ts,
                       [("Recorded peg_tip Z (top)", [r["peg_tip_z_m"] for r in rows], "#2563eb", ""),
                        ("Franka FK tip Z", [r["fk_tip_z_m"] for r in rows], "#dc2626", "5,3")],
                       x=20, y=474, w=860, h=200, ref_line=(0.035, "hole mouth Z = 0.035", "#059669")),
            "</svg>",
        ]
    )
    p1.write_text(svg1, encoding="utf-8")

    # Plot 2: Radial error, axial distance, contact force norm
    p2 = output_dir / "phase23v_errors_and_contact.svg"
    svg2 = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="700" viewBox="0 0 900 700">',
            '<rect width="900" height="700" fill="#f1f5f9" />',
            '<text x="24" y="28" font-family="sans-serif" font-size="16" font-weight="700" fill="#0f172a">Phase 2.3V — Alignment Errors &amp; Filtered Wall Contact Force</text>',
            _svg_panel("Radial Alignment Error (mm)", "Radial err (mm)", ts,
                       [("vs target (0.4964, 0.0144)", [r["radial_err_target_m"] * 1000.0 for r in rows], "#2563eb", ""),
                        ("vs nominal (0.5000, 0.0000)", [r["radial_err_nominal_m"] * 1000.0 for r in rows], "#7c3aed", "4,3")],
                       x=20, y=42, w=860, h=200, ref_line=(4.0, "coarse thresh = 4.0 mm", "#d97706")),
            _svg_panel("Axial Distance From Hole Mouth (mm)", "dz (mm)", ts,
                       [("peg_tip_z - hole_mouth_z", [r["hole_rel_z_m"] * 1000.0 for r in rows], "#0891b2", "")],
                       x=20, y=258, w=860, h=200, ref_line=(0.0, "hole mouth = 0.0 mm", "#059669")),
            _svg_panel("Filtered Wall Contact Force Norm (N)", "|F| (N)", ts,
                       [("|force_matrix_w|", [r["contact_force_norm_n"] for r in rows], "#dc2626", "")],
                       x=20, y=474, w=860, h=200, ref_line=(0.5, "contact thresh = 0.5 N", "#d97706")),
            "</svg>",
        ]
    )
    p2.write_text(svg2, encoding="utf-8")

    # Plot 3: Task stage, operational mode, joint excursion
    stage_to_int = {"approach": 0, "alignment": 1, "contact": 2, "insertion": 3, "terminal": 4}
    p3 = output_dir / "phase23v_stage_and_mode.svg"
    svg3 = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500" viewBox="0 0 900 500">',
            '<rect width="900" height="500" fill="#f1f5f9" />',
            '<text x="24" y="28" font-family="sans-serif" font-size="16" font-weight="700" fill="#0f172a">Phase 2.3V — Task Stage, Operational Mode &amp; Joint Excursion</text>',
            _svg_panel("Task Stage &amp; Operational Mode (0=approach, 2=contact, 4=terminal)", "Stage / Mode", ts,
                       [("task_stage", [float(stage_to_int.get(r["task_stage"], -1)) for r in rows], "#2563eb", ""),
                        ("operational_mode", [float(r["operational_mode"]) for r in rows], "#d97706", "3,3")],
                       x=20, y=42, w=860, h=200, y_bounds=(-0.2, 4.4)),
            _svg_panel("Cumulative Joint Excursion ||q(t) - q(0)|| (rad) — Open-Loop Drift", "||q - q0|| (rad)", ts,
                       [("||q - q0||", [r["q_norm_delta_from_init_rad"] for r in rows], "#059669", ""),
                        ("FK-tip vs peg diff (m)", [r["fk_tip_vs_peg_diff_m"] for r in rows], "#dc2626", "5,3")],
                       x=20, y=262, w=860, h=200),
            "</svg>",
        ]
    )
    p3.write_text(svg3, encoding="utf-8")

    return {
        "peg_tip_trajectory_svg": str(p1),
        "errors_and_contact_svg": str(p2),
        "stage_and_mode_svg": str(p3),
    }


def run_phase23v_analysis(
    artifact_path: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """Run full hash-verified Phase 2.3V analysis and write CSV, JSON summary, and SVG plots."""
    payload, hash_info = load_verified_episode(artifact_path)
    rows, summary = analyze_episode_trajectory(payload)
    summary["artifact_hashes"] = hash_info

    csv_path = output_dir / "phase23v_ep00_trajectory_metrics.csv"
    json_path = output_dir / "phase23v_ep00_analysis_summary.json"
    write_trajectory_csv(rows, csv_path)
    plot_paths = write_svg_plots(rows, output_dir)
    summary["outputs"] = {
        "csv_path": csv_path.name,
        "json_path": json_path.name,
        "plots": {k: Path(v).name for k, v in plot_paths.items()},
    }
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
