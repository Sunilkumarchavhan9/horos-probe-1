#!/usr/bin/env python3
"""HOROS 0.0.1 Technical Demo — PROBE-1 Franka Peg-in-Hole Replay & Visualization.

Replays an actual recorded Isaac Sim execution artifact (HDF5 + optional 100 Hz telemetry)
to display:
1. Initial robot and peg/hole state
2. Observation inputs and action commands
3. Peg-tip trajectory and XY error over time
4. Contact and safety telemetry
5. Final task outcome (honestly reported; never fabricates success)
6. Comparison status against the frozen GRU baseline
"""

from __future__ import annotations

import argparse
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

from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402

EXPECTED_GRU_HASH = "b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468"


def _write_svg_plot(out_path: Path, steps: List[int], radial_mm: List[float], x_mm: List[float], y_mm: List[float], decay_steps: List[int], title: str) -> None:
    w, h = 920, 420
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 55
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_step = max(steps) if steps else 1
    y_min = min(min(x_mm), min(y_mm), 0.0) - 5.0
    y_max = max(max(radial_mm), max(x_mm), max(y_mm), 10.0) + 5.0

    def sx(s: float) -> float:
        return pad_l + (s / max(1, max_step)) * pw

    def sy(v: float) -> float:
        return pad_t + ph - ((v - y_min) / max(1e-6, y_max - y_min)) * ph

    def poly(vals: List[float]) -> str:
        return " ".join(f"{sx(st):.1f},{sy(val):.1f}" for st, val in zip(steps, vals))

    decay_marks = "".join(
        f'<line x1="{sx(s):.1f}" y1="{pad_t}" x2="{sx(s):.1f}" y2="{pad_t + ph}" stroke="#f59e0b" stroke-opacity="0.18" stroke-width="2" />'
        for s in decay_steps
    )
    y_ticks = []
    for t_val in np.linspace(y_min, y_max, 6):
        yy = sy(float(t_val))
        y_ticks.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1" />'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#374151">{t_val:.0f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{w / 2:.0f}" y="28" text-anchor="middle" font-family="system-ui, sans-serif" font-size="15" font-weight="600" fill="#111827">{title}</text>
  {"".join(y_ticks)}
  {decay_marks}
  <line x1="{pad_l}" y1="{sy(0.0):.1f}" x2="{pad_l + pw}" y2="{sy(0.0):.1f}" stroke="#9ca3af" stroke-dasharray="4,4" stroke-width="1" />
  <polyline fill="none" stroke="#111827" stroke-width="2.2" points="{poly(radial_mm)}" />
  <polyline fill="none" stroke="#2563eb" stroke-width="1.6" points="{poly(x_mm)}" />
  <polyline fill="none" stroke="#dc2626" stroke-width="1.6" points="{poly(y_mm)}" />
  <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#374151" stroke-width="1.2" />
  <text x="{w / 2:.0f}" y="{h - 14}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Control Step (100 Hz)</text>
  <text x="18" y="{pad_t + ph / 2:.0f}" text-anchor="middle" transform="rotate(-90 18 {pad_t + ph / 2:.0f})" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Error (mm)</text>
  <g font-family="system-ui, sans-serif" font-size="11" fill="#111827">
    <line x1="{pad_l + 15}" y1="{pad_t + 16}" x2="{pad_l + 35}" y2="{pad_t + 16}" stroke="#111827" stroke-width="2.2" /><text x="{pad_l + 40}" y="{pad_t + 20}">Radial XY Error</text>
    <line x1="{pad_l + 145}" y1="{pad_t + 16}" x2="{pad_l + 165}" y2="{pad_t + 16}" stroke="#2563eb" stroke-width="1.8" /><text x="{pad_l + 170}" y="{pad_t + 20}">X Error</text>
    <line x1="{pad_l + 235}" y1="{pad_t + 16}" x2="{pad_l + 255}" y2="{pad_t + 16}" stroke="#dc2626" stroke-width="1.8" /><text x="{pad_l + 260}" y="{pad_t + 20}">Y Error</text>
    <rect x="{pad_l + 325}" y="{pad_t + 10}" width="12" height="12" fill="#f59e0b" fill-opacity="0.3" /><text x="{pad_l + 342}" y="{pad_t + 20}">Gated q_ref Decay Active</text>
  </g>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def run_demo(artifact_dir: Path, output_dir: Path) -> Dict[str, Any]:
    h5_path = sorted(artifact_dir.rglob("*.h5"))[0]
    run_dir = h5_path.parent.parent
    manifest = json.loads((run_dir / "collection_manifest.json").read_text(encoding="utf-8"))
    ep_meta = manifest["episodes"][0]
    telem_path = sorted(run_dir.rglob("*_telemetry.json"))[0]
    telem = json.loads(telem_path.read_text(encoding="utf-8"))
    frames = telem["frames"]

    gru_cfg = Probe1ModelConfig()
    assert gru_cfg.config_sha256() == EXPECTED_GRU_HASH, "Frozen GRU config hash mismatch"

    with h5py.File(h5_path, "r") as f:
        ee_pos = f["observables/ee_pos_m"][()]
        actions = f["observables/action_values"][()]
        q_obs = f["observables/joint_positions_rad"][()]
        cf = f["privileged_targets/contact_net_force_n"][()]
        max_contact_n = float(np.max(np.linalg.norm(cf, axis=-1)))

    steps = [int(fr["step_idx"]) for fr in frames]
    radial_mm = [float(fr["radial_alignment_error_m"]) * 1000.0 for fr in frames]
    x_mm = [float(fr["xy_position_error_m"][0]) * 1000.0 for fr in frames]
    y_mm = [float(fr["xy_position_error_m"][1]) * 1000.0 for fr in frames]
    decay_steps = [int(fr["step_idx"]) for fr in frames if fr.get("q_ref_decay_active")]
    acc_clips = sum(1 for fr in frames if fr.get("joint_acc_clipped"))
    min_idx = int(np.argmin(radial_mm))

    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / "smoke26_peg_tip_error.svg"
    _write_svg_plot(
        svg_path,
        steps,
        radial_mm,
        x_mm,
        y_mm,
        decay_steps,
        f"HOROS PROBE-1 — {run_dir.name} Real Peg-Tip Error (Outcome: {ep_meta.get('episode_outcome')})",
    )

    summary = {
        "demo_id": "HOROS-0.0.1-PROBE1-DEMO",
        "source_job": run_dir.name,
        "h5_sha256": hashlib.sha256(h5_path.read_bytes()).hexdigest(),
        "telemetry_sha256": hashlib.sha256(telem_path.read_bytes()).hexdigest(),
        "initial_state": {
            "ee_pos_m": [round(float(v), 5) for v in ee_pos[0]],
            "joint_positions_rad": [round(float(v), 5) for v in q_obs[0]],
            "hole_mouth_pos_m": ep_meta["geometry_summary"]["hole_mouth_pos_m"],
            "initial_xy_err_mm": round(radial_mm[0], 3),
        },
        "controller_io": {
            "num_control_steps": len(frames),
            "num_obs_frames_20hz": int(ee_pos.shape[0]),
            "sample_step0_action_delta_m": frames[0]["commanded_cartesian_delta_m"],
            "action_shape_hdf5": list(actions.shape),
        },
        "trajectory_summary": {
            "min_xy_err_mm": round(radial_mm[min_idx], 3),
            "min_xy_err_step": steps[min_idx],
            "final_xy_err_mm": round(radial_mm[-1], 3),
            "final_x_err_mm": round(x_mm[-1], 3),
            "final_y_err_mm": round(y_mm[-1], 3),
            "decay_active_steps": len(decay_steps),
        },
        "safety_and_contact": {
            "max_contact_force_n": round(max_contact_n, 4),
            "collisions": int(max_contact_n > 1e-3),
            "joint_acc_clipped_steps": acc_clips,
            "insertion_allowed_steps": int(ep_meta["geometry_summary"]["insertion_allowed_steps"]),
        },
        "final_outcome": {
            "episode_outcome": ep_meta["episode_outcome"],
            "termination_reason": ep_meta["termination_reason"],
            "insertion_qualified": bool(ep_meta["success"]),
        },
        "frozen_gru_baseline": {
            "config_sha256": gru_cfg.config_sha256(),
            "checkpoint_status": "NOT_TRAINED_YET (requires multi-config dataset)",
        },
        "visualization_svg": str(svg_path),
    }

    (output_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS 0.0.1 PROBE-1 Technical Demo")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase043_modal_smoke_26_artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    args = parser.parse_args(argv)
    run_demo(args.artifact_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
