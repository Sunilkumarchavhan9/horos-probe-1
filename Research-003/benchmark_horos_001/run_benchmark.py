#!/usr/bin/env python3
"""HOROS 0.0.1 Reproducible Benchmark Package for PROBE-1 Franka Peg-in-Hole.

Evaluates real recorded Isaac Sim HDF5 episodes (+ optional 100 Hz telemetry sidecar)
using identical metric definitions, frozen GRU baseline hash verification, and
reusable primitives from ``probe1_3d.probe1_evaluation``.

Never fabricates scores or claims superiority over external closed-source models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.probe1_data_adapter import (  # noqa: E402
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.probe1_evaluation import (  # noqa: E402
    SimpleLinearDynamicsBaseline,
    evaluate_predictions_full,
    evaluate_split_against_baselines,
    load_probe1_checkpoint,
    predict_persistence_baseline,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402

EXPECTED_FROZEN_GRU_SHA256 = "b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468"
DEFAULT_FINE_ALIGN_THRESHOLD_MM = 0.2925


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_baseline() -> Dict[str, Any]:
    cfg = Probe1ModelConfig()
    actual = cfg.config_sha256()
    if actual != EXPECTED_FROZEN_GRU_SHA256:
        raise ValueError(
            f"Frozen GRU baseline SHA-256 mismatch: expected {EXPECTED_FROZEN_GRU_SHA256}, got {actual}"
        )
    return {
        "architecture": cfg.architecture,
        "history_len": cfg.history_len,
        "horizon": cfg.horizon,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "seed": cfg.seed,
        "config_sha256": actual,
        "verified": True,
    }


def classify_failure(outcome: str, termination_reason: str, max_contact_n: float, insertion_qualified: bool) -> str:
    if insertion_qualified or outcome == "SUCCESS":
        return "none"
    if termination_reason == "high_contact_jam" or max_contact_n > 20.0:
        return "high_contact_jam"
    if termination_reason == "horizon_reached_no_insertion":
        return "alignment_or_horizon_exhausted"
    if outcome == "INTERRUPTED":
        return "interrupted"
    return termination_reason or "unknown_failure"


def extract_episode_metrics(artifact_dir: Path, hole_xy: tuple[float, float] = (0.5, 0.0)) -> Dict[str, Any]:
    h5_files = sorted(artifact_dir.rglob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {artifact_dir}")
    h5_path = h5_files[0]
    run_dir = h5_path.parent.parent

    manifest_path = run_dir / "collection_manifest.json"
    ep_meta: Dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("episodes"):
            ep_meta = manifest["episodes"][0]

    telem_candidates = sorted(run_dir.rglob("*_telemetry.json"))
    telem_frames: List[Dict[str, Any]] = []
    if telem_candidates:
        telem = json.loads(telem_candidates[0].read_text(encoding="utf-8"))
        telem_frames = telem.get("frames", [])

    with h5py.File(h5_path, "r") as f:
        timestamps = f["observables/timestamps_s"][()]
        ee_pos = f["observables/ee_pos_m"][()]
        ee_vel = f["observables/ee_vel_m_s"][()]
        obj_pos = f["privileged_targets/obj_pos_m"][()]
        cf = f["privileged_targets/contact_net_force_n"][()]
        cf_mag = np.linalg.norm(cf, axis=-1)
        max_contact_n = float(np.max(cf_mag)) if cf_mag.size else 0.0
        control_hz = int(f.attrs.get("control_hz", 100))
        obs_hz = int(f.attrs.get("observation_hz", 20))
        group_id = str(f.attrs.get("group_id", "unknown"))
        episode_id = str(f.attrs.get("episode_id", h5_path.stem))
        num_obs = int(timestamps.shape[0])

    if telem_frames:
        errs_mm = [float(fr["radial_alignment_error_m"]) * 1000.0 for fr in telem_frames]
        vels = [
            math.hypot(float(fr["peg_tip_velocity_m_s"][0]), float(fr["peg_tip_velocity_m_s"][1]))
            for fr in telem_frames
        ]
        fine_thr_mm = float(telem_frames[0].get("fine_alignment_threshold_m", DEFAULT_FINE_ALIGN_THRESHOLD_MM / 1000.0)) * 1000.0
        fine_steps = sum(1 for e in errs_mm if e <= fine_thr_mm)
        fine_crossings = sum(1 for i in range(1, len(errs_mm)) if errs_mm[i - 1] > fine_thr_mm and errs_mm[i] <= fine_thr_mm)
        hover_steps = sum(1 for fr in telem_frames if fr.get("controller_state") == "SAFE_HOVER")
        ins_allowed = sum(1 for fr in telem_frames if fr.get("insertion_allowed"))
        acc_clipped = sum(1 for fr in telem_frames if fr.get("joint_acc_clipped"))
        far_field_decays = sum(
            1 for fr in telem_frames if fr.get("q_ref_decay_active") and float(fr["radial_alignment_error_m"]) > 0.035
        )
        num_control_steps = len(telem_frames)
        metric_source = "telemetry_100hz_measured"
    else:
        # Fallback to HDF5 20 Hz object/peg center distance when no telemetry sidecar exists.
        errs_mm = [
            float(math.hypot(p[0] - hole_xy[0], p[1] - hole_xy[1]) * 1000.0)
            for p in obj_pos
        ]
        vels = [float(math.hypot(v[0], v[1])) for v in ee_vel]
        fine_thr_mm = DEFAULT_FINE_ALIGN_THRESHOLD_MM
        fine_steps = sum(1 for e in errs_mm if e <= fine_thr_mm)
        fine_crossings = sum(1 for i in range(1, len(errs_mm)) if errs_mm[i - 1] > fine_thr_mm and errs_mm[i] <= fine_thr_mm)
        hover_steps = 0
        ins_allowed = int((ep_meta.get("geometry_summary") or {}).get("insertion_allowed_steps", 0))
        acc_clipped = -1  # unavailable without 100 Hz telemetry
        far_field_decays = -1
        num_control_steps = int(ep_meta.get("num_control_steps", num_obs * (control_hz // max(obs_hz, 1))))
        metric_source = "hdf5_20hz_obj_center_fallback"

    outcome = str(ep_meta.get("episode_outcome", "UNKNOWN"))
    termination_reason = str(ep_meta.get("termination_reason", "unknown"))
    insertion_qualified = bool(ep_meta.get("success", False))
    collision_detected = bool(max_contact_n > 1e-3)

    return {
        "source_job": run_dir.name,
        "episode_id": episode_id,
        "group_id": group_id,
        "h5_sha256": sha256_file(h5_path),
        "metric_source": metric_source,
        "num_obs_frames": num_obs,
        "num_control_steps": num_control_steps,
        "control_hz": control_hz,
        "obs_hz": obs_hz,
        "initial_xy_err_mm": round(errs_mm[0], 4),
        "min_xy_err_mm": round(min(errs_mm), 4),
        "final_xy_err_mm": round(errs_mm[-1], 4),
        "peak_xy_err_mm": round(max(errs_mm), 4),
        "max_xy_vel_m_s": round(max(vels), 4),
        "fine_align_threshold_mm": round(fine_thr_mm, 4),
        "fine_align_crossings": int(fine_crossings),
        "fine_align_steps": int(fine_steps),
        "safe_hover_steps": int(hover_steps),
        "insertion_allowed_steps": int(ins_allowed),
        "joint_acc_clipped_steps": int(acc_clipped),
        "far_field_decay_steps": int(far_field_decays),
        "max_contact_force_n": round(max_contact_n, 4),
        "collision_detected": collision_detected,
        "outcome": outcome,
        "termination_reason": termination_reason,
        "insertion_qualified": insertion_qualified,
        "failure_category": classify_failure(outcome, termination_reason, max_contact_n, insertion_qualified),
    }


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def stats(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in rows if r[key] is not None and r[key] >= 0]
        if not vals:
            return {"count": 0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    cats: Dict[str, int] = {}
    for r in rows:
        c = r["failure_category"]
        cats[c] = cats.get(c, 0) + 1

    return {
        "num_episodes": len(rows),
        "insertion_success_count": sum(1 for r in rows if r["insertion_qualified"]),
        "insertion_success_rate": round(sum(1 for r in rows if r["insertion_qualified"]) / max(1, len(rows)), 4),
        "initial_xy_err_mm": stats("initial_xy_err_mm"),
        "min_xy_err_mm": stats("min_xy_err_mm"),
        "final_xy_err_mm": stats("final_xy_err_mm"),
        "peak_xy_err_mm": stats("peak_xy_err_mm"),
        "max_xy_vel_m_s": stats("max_xy_vel_m_s"),
        "max_contact_force_n": stats("max_contact_force_n"),
        "failure_categories": cats,
    }


def evaluate_world_model_baselines(
    h5_paths: List[Path],
    checkpoint_path: Optional[Path],
    cfg_info: Dict[str, Any],
) -> Dict[str, Any]:
    episodes = [load_hdf5_episode_for_probe1(p) for p in h5_paths]
    all_ds = build_causal_training_windows(
        episodes,
        history_len=cfg_info["history_len"],
        horizon=cfg_info["horizon"],
    )
    n_win = int(all_ds.inputs.obs_history.shape[0])
    result: Dict[str, Any] = {
        "frozen_gru_sha256": cfg_info["config_sha256"],
        "frozen_gru_checkpoint_status": "NOT_TRAINED_YET",
        "num_causal_windows_total": n_win,
        "history_len": cfg_info["history_len"],
        "horizon": cfg_info["horizon"],
        "persistence_baseline_all_windows": None,
        "checkpoint_evaluation": None,
    }
    if n_win > 0:
        p_mean, p_std = predict_persistence_baseline(
            all_ds.inputs.obs_history,
            cfg_info["horizon"],
            state_dim=all_ds.target_states.shape[-1],
        )
        result["persistence_baseline_all_windows"] = evaluate_predictions_full(
            pred_mean=p_mean,
            pred_std=p_std,
            target=all_ds.target_states,
            horizons=(1, 3, 5, 10),
            config_hashes=list(all_ds.config_ids),
        )

    if checkpoint_path is not None and checkpoint_path.exists():
        model, normalizer, _ = load_probe1_checkpoint(checkpoint_path, device="cpu")
        splits = split_episodes_by_config(episodes)
        train_ds = build_causal_training_windows(splits["train"], history_len=model.config.history_len, horizon=model.config.horizon)
        lin = SimpleLinearDynamicsBaseline().fit(train_ds) if train_ds.inputs.obs_history.shape[0] > 0 else None
        result["frozen_gru_checkpoint_status"] = "EVALUATED"
        result["checkpoint_evaluation"] = {
            name: evaluate_split_against_baselines(
                split_name=name,
                dataset=build_causal_training_windows(eps, history_len=model.config.history_len, horizon=model.config.horizon),
                model=model,
                normalizer=normalizer,
                linear_baseline=lin,
                device="cpu",
            )
            for name, eps in splits.items()
        }
    return result


def write_markdown_report(output_path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# HOROS 0.0.1 Benchmark Report — PROBE-1 Franka Peg-in-Hole",
        "",
        "> **Scope & Integrity Notice:** All numbers below are directly measured from real recorded Isaac Sim artifacts.",
        "> No external closed-source competitor scores are fabricated or claimed superior without access to their models and a common evaluation.",
        "",
        "## Frozen Baseline Identification",
        "",
        f"- **Architecture:** `{report['frozen_baseline']['architecture']}`",
        f"- **Config SHA-256:** `{report['frozen_baseline']['config_sha256']}` (verified: `{report['frozen_baseline']['verified']}`)",
        f"- **History / Horizon:** `{report['frozen_baseline']['history_len']}` / `{report['frozen_baseline']['horizon']}`",
        f"- **Hidden dim / Layers / Seed:** `{report['frozen_baseline']['hidden_dim']}` / `{report['frozen_baseline']['num_layers']}` / `{report['frozen_baseline']['seed']}`",
        f"- **Trained GRU Checkpoint Status:** `{report['world_model_evaluation']['frozen_gru_checkpoint_status']}`",
        "",
        "## Per-Episode Results",
        "",
        "| Job | Source | Steps | Init XY (mm) | Min XY (mm) | Final XY (mm) | Peak XY (mm) | Max Vel (m/s) | Max F (N) | Far-Field Decay | Acc Clips | Outcome | Failure Category |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in report["episodes"]:
        lines.append(
            f"| `{r['source_job']}` | `{r['metric_source']}` | {r['num_control_steps']} | "
            f"{r['initial_xy_err_mm']:.2f} | {r['min_xy_err_mm']:.2f} | {r['final_xy_err_mm']:.2f} | "
            f"{r['peak_xy_err_mm']:.2f} | {r['max_xy_vel_m_s']:.4f} | {r['max_contact_force_n']:.2f} | "
            f"{r['far_field_decay_steps']} | {r['joint_acc_clipped_steps']} | `{r['outcome']}` | `{r['failure_category']}` |"
        )
    agg = report["aggregate"]
    lines.extend([
        "",
        "## Aggregate Summary",
        "",
        f"- **Episodes evaluated:** `{agg['num_episodes']}`",
        f"- **Verified insertion successes:** `{agg['insertion_success_count']}/{agg['num_episodes']}` (`{agg['insertion_success_rate']:.2%}`)",
        f"- **Min XY error (mm):** mean `{agg['min_xy_err_mm'].get('mean')}`, std `{agg['min_xy_err_mm'].get('std')}`, min `{agg['min_xy_err_mm'].get('min')}`, max `{agg['min_xy_err_mm'].get('max')}`",
        f"- **Final XY error (mm):** mean `{agg['final_xy_err_mm'].get('mean')}`, std `{agg['final_xy_err_mm'].get('std')}`, min `{agg['final_xy_err_mm'].get('min')}`, max `{agg['final_xy_err_mm'].get('max')}`",
        f"- **Failure categories:** `{json.dumps(agg['failure_categories'])}`",
        "",
        "## World-Model Causal-Window Evaluation",
        "",
        f"- **Causal windows (`history_len={report['frozen_baseline']['history_len']}`, `horizon={report['frozen_baseline']['horizon']}`):** `{report['world_model_evaluation']['num_causal_windows_total']}`",
        f"- **Frozen GRU checkpoint:** `{report['world_model_evaluation']['frozen_gru_checkpoint_status']}` (no GRU predictions fabricated)",
    ])
    pb = report["world_model_evaluation"].get("persistence_baseline_all_windows")
    if pb:
        h_mse = pb.get("horizon_mse", {})
        lines.append(f"- **Persistence baseline horizon MSE:** `{json.dumps(h_mse)}`")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS 0.0.1 PROBE-1 Benchmark Runner")
    parser.add_argument("--artifact-dir", type=Path, action="append", required=True, help="Recorded episode artifact dir (repeatable)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional trained frozen-GRU checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args(argv)

    cfg_info = verify_frozen_baseline()
    rows: List[Dict[str, Any]] = []
    h5_paths: List[Path] = []
    for ad in args.artifact_dir:
        rows.append(extract_episode_metrics(ad))
        h5_paths.extend(sorted(ad.rglob("*.h5")))

    wm_eval = evaluate_world_model_baselines(h5_paths, args.checkpoint, cfg_info)
    report: Dict[str, Any] = {
        "benchmark_id": "HOROS-0.0.1-PROBE1-PEG-IN-HOLE",
        "frozen_baseline": cfg_info,
        "episodes": rows,
        "aggregate": aggregate_metrics(rows),
        "world_model_evaluation": wm_eval,
        "external_competitor_note": (
            "No closed-source competitor scores are included or compared here because their weights "
            "and common evaluation harness are unavailable."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "benchmark_results.json"
    csv_path = args.output_dir / "per_episode_metrics.csv"
    md_path = args.output_dir / "BENCHMARK_REPORT.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown_report(md_path, report)

    print(json.dumps({"status": "BENCHMARK_COMPLETE", "json": str(json_path), "csv": str(csv_path), "md": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
