"""Phase 2.3AC.32 — Offline Force Telemetry Analysis Utility.

Computes reproducible contact-force diagnostics from either:
1. ``probe1_p23p_single_episode_v1.1`` payloads containing 500 Hz
   ``substep_contact_forces`` with 4 ``HoleFixture`` wall filters
   (``wall_pos_x``, ``wall_neg_x``, ``wall_pos_y``, ``wall_neg_y``).
2. Legacy 100 Hz payloads such as historical ``ep01``
   (``p16_nominal_approach_01.json``) containing only frame-level
   ``contact_force_n``.

Pure offline analysis: zero simulator calls, zero writes to datasets.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_WALL_FILTERS = ("wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y")


def _safe_float(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _is_valid_vec3(v: Any) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 3
        and all(_safe_float(c) is not None for c in v)
    )


def _stats_summary(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None}
    return {
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "mean": round(statistics.fmean(values), 6),
        "median": round(statistics.median(values), 6),
    }


def analyze_force_telemetry_payload(
    payload: Dict[str, Any],
    *,
    contact_threshold_n: float = 0.5,
    expected_frame_name: str = "world",
    expected_units: str = "N",
    spike_report_threshold_n: float = 25.0,
) -> Dict[str, Any]:
    """Analyze force magnitude, axes, wall filters, impulse, and spikes."""
    frames = payload.get("telemetry_frames")
    if not isinstance(frames, list):
        raise ValueError("payload must contain a list 'telemetry_frames'")

    has_substeps = any(
        isinstance(fr.get("substep_contact_forces"), list) and len(fr["substep_contact_forces"]) > 0
        for fr in frames
        if isinstance(fr, dict)
    )

    norms: List[float] = []
    fx_vals: List[float] = []
    fy_vals: List[float] = []
    fz_vals: List[float] = []
    nonzero_count = 0
    contact_sample_count = 0
    invalid_count = 0
    missing_count = 0
    frame_mismatch_count = 0
    units_mismatch_count = 0
    non_monotonic_ts_count = 0
    force_time_integral_ns = 0.0
    contact_duration_s = 0.0
    prev_ts: Optional[int] = None
    per_filter_norms: Dict[str, List[float]] = {name: [] for name in EXPECTED_WALL_FILTERS}
    per_filter_nonzero: Dict[str, int] = {name: 0 for name in EXPECTED_WALL_FILTERS}
    spikes: List[Dict[str, Any]] = []
    state_force_inconsistencies = 0

    for fr in frames:
        if not isinstance(fr, dict):
            invalid_count += 1
            continue
        stage = str(fr.get("task_stage", ""))
        tip = fr.get("peg_tip_position_m")
        tip_z = _safe_float(tip[2]) if _is_valid_vec3(tip) else None

        if has_substeps:
            substeps = fr.get("substep_contact_forces")
            if not isinstance(substeps, list) or len(substeps) == 0:
                missing_count += 1
                continue
            for sub in substeps:
                if not isinstance(sub, dict):
                    invalid_count += 1
                    continue
                if sub.get("status") != "AVAILABLE":
                    missing_count += 1
                    continue
                if sub.get("coordinate_frame") != expected_frame_name:
                    frame_mismatch_count += 1
                if sub.get("units") != expected_units:
                    units_mismatch_count += 1

                ts = sub.get("timestamp_ns")
                if isinstance(ts, int) and not isinstance(ts, bool):
                    if prev_ts is not None and ts <= prev_ts:
                        non_monotonic_ts_count += 1
                    prev_ts = ts

                dt_s = _safe_float(sub.get("dt_s")) or 0.002
                vec = sub.get("contact_force_n")
                if not _is_valid_vec3(vec):
                    invalid_count += 1
                    continue
                fx, fy, fz = float(vec[0]), float(vec[1]), float(vec[2])
                norm = math.sqrt(fx * fx + fy * fy + fz * fz)
                norms.append(norm)
                fx_vals.append(fx)
                fy_vals.append(fy)
                fz_vals.append(fz)
                if norm > 0.0:
                    nonzero_count += 1
                if norm >= contact_threshold_n:
                    contact_sample_count += 1
                    contact_duration_s += dt_s
                force_time_integral_ns += norm * dt_s

                f_names = sub.get("filter_names")
                f_norms = sub.get("per_filter_norms_n")
                if isinstance(f_names, list) and isinstance(f_norms, list) and len(f_names) == len(f_norms):
                    for fn, fv in zip(f_names, f_norms):
                        sf = _safe_float(fv)
                        if fn in per_filter_norms and sf is not None:
                            per_filter_norms[fn].append(sf)
                            if sf > 0.0:
                                per_filter_nonzero[fn] += 1

                if norm >= spike_report_threshold_n:
                    spikes.append(
                        {
                            "control_step_idx": fr.get("control_step_idx"),
                            "simulation_step": sub.get("simulation_step"),
                            "stage": stage,
                            "norm_n": round(norm, 6),
                            "vector_n": [round(fx, 6), round(fy, 6), round(fz, 6)],
                            "peg_tip_z_m": round(tip_z, 6) if tip_z is not None else None,
                            "torque_saturation": fr.get("torque_saturation"),
                            "velocity_limit_violation": fr.get("velocity_limit_violation"),
                        }
                    )
        else:
            ts = fr.get("timestamp_ns")
            if isinstance(ts, int) and not isinstance(ts, bool):
                if prev_ts is not None and ts <= prev_ts:
                    non_monotonic_ts_count += 1
                prev_ts = ts
            dt_s = _safe_float(fr.get("dt_s")) or (1.0 / float(payload.get("control_hz") or 100.0))
            vec = fr.get("contact_force_n")
            if vec is None:
                missing_count += 1
                continue
            if not _is_valid_vec3(vec):
                invalid_count += 1
                continue
            fx, fy, fz = float(vec[0]), float(vec[1]), float(vec[2])
            norm = math.sqrt(fx * fx + fy * fy + fz * fz)
            norms.append(norm)
            fx_vals.append(fx)
            fy_vals.append(fy)
            fz_vals.append(fz)
            if norm > 0.0:
                nonzero_count += 1
            if norm >= contact_threshold_n:
                contact_sample_count += 1
                contact_duration_s += dt_s
            force_time_integral_ns += norm * dt_s

            if stage.lower() == "contact" and norm < contact_threshold_n:
                state_force_inconsistencies += 1

            if norm >= spike_report_threshold_n:
                spikes.append(
                    {
                        "control_step_idx": fr.get("control_step_idx"),
                        "simulation_step": fr.get("simulation_step"),
                        "stage": stage,
                        "norm_n": round(norm, 6),
                        "vector_n": [round(fx, 6), round(fy, 6), round(fz, 6)],
                        "peg_tip_z_m": round(tip_z, 6) if tip_z is not None else None,
                        "torque_saturation": fr.get("torque_saturation"),
                        "velocity_limit_violation": fr.get("velocity_limit_violation"),
                    }
                )

    spikes_sorted = sorted(spikes, key=lambda s: float(s["norm_n"]), reverse=True)
    return {
        "schema_version": payload.get("schema_version"),
        "episode_id": payload.get("episode_id"),
        "sampling_mode": "500hz_substep_force_matrix_w" if has_substeps else "100hz_frame_contact_force_n",
        "control_frames_total": len(frames),
        "samples_valid": len(norms),
        "nonzero_samples": nonzero_count,
        "contact_samples_ge_threshold": contact_sample_count,
        "contact_threshold_n": contact_threshold_n,
        "invalid_samples": invalid_count,
        "missing_samples": missing_count,
        "frame_mismatch_count": frame_mismatch_count,
        "units_mismatch_count": units_mismatch_count,
        "non_monotonic_timestamp_count": non_monotonic_ts_count,
        "state_force_inconsistencies": state_force_inconsistencies,
        "force_norm_stats_n": _stats_summary(norms),
        "axis_stats_n": {
            "fx": _stats_summary(fx_vals),
            "fy": _stats_summary(fy_vals),
            "fz": _stats_summary(fz_vals),
        },
        "force_time_integral_ns": round(force_time_integral_ns, 6),
        "contact_duration_s": round(contact_duration_s, 6),
        "per_wall_filter_summary": {
            fn: {
                "samples": len(per_filter_norms[fn]),
                "nonzero_samples": per_filter_nonzero[fn],
                "stats_n": _stats_summary(per_filter_norms[fn]),
            }
            for fn in EXPECTED_WALL_FILTERS
        }
        if has_substeps
        else None,
        "spike_count_ge_threshold": len(spikes_sorted),
        "top_spikes": spikes_sorted[:10],
    }


def analyze_force_telemetry_file(path: Path, **kwargs: Any) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return analyze_force_telemetry_payload(payload, **kwargs)
