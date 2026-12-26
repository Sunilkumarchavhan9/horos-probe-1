"""Reproducible CLI for HOROS PROBE-1 v0.0.1 action-conditioned inference.

Usage:
    python -m probe1_world_model.predict \
      --model diagonal_effective \
      --input path/to/state_and_actions.json \
      --horizon 20 \
      --output-dir outputs/probe1_v0_0_1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from probe1_world_model.baselines_and_eval import build_predictor, estimate_ensemble_uncertainty


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_svg(path: Path, pred_tip: np.ndarray, obs_tip: Optional[np.ndarray]) -> None:
    w, h = 760, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    py_pred = pred_tip[:, 1] * 1000.0
    all_v = py_pred if obs_tip is None else np.concatenate([py_pred, obs_tip[:, 1] * 1000.0])
    ymn, ymx = float(all_v.min()), float(all_v.max())
    m = max(1.0, 0.1 * (ymx - ymn))
    ymn -= m
    ymx += m
    n = len(py_pred)
    sx = lambda i: pad_l + (i / max(1, n - 1)) * pw
    sy = lambda v: pad_t + ph - ((v - ymn) / max(1e-9, ymx - ymn)) * ph
    poly = lambda arr: " ".join(f"{sx(i):.1f},{sy(float(v)):.1f}" for i, v in enumerate(arr))
    obs_line = (
        f'<polyline fill="none" stroke="#111827" stroke-width="2" points="{poly(obs_tip[:, 1] * 1000.0)}" />'
        if obs_tip is not None
        else ""
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        '<rect width="100%" height="100%" fill="#ffffff" />'
        '<text x="380" y="22" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="600">Peg-Tip Y Prediction vs Observation (mm)</text>'
        f'{obs_line}'
        f'<polyline fill="none" stroke="#16a34a" stroke-width="2" stroke-dasharray="5,3" points="{poly(py_pred)}" />'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#374151" />'
        '</svg>\n'
    )
    path.write_text(svg, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 v0.0.1 inference CLI")
    parser.add_argument(
        "--model",
        default="diagonal_effective",
        choices=("constant_velocity", "diagonal_effective", "coupled_effective", "lagrangian_franka"),
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON with hist_q_rad, hist_dq_rad_s, future_q_target_rad.")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    raw_bytes = args.input.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    hist_q = np.asarray(data["hist_q_rad"], dtype=np.float64)
    hist_dq = np.asarray(data["hist_dq_rad_s"], dtype=np.float64)
    fqt = np.asarray(data["future_q_target_rad"], dtype=np.float64)[: args.horizon]
    if hist_q.ndim != 2 or hist_q.shape[1] != 7 or hist_dq.shape != hist_q.shape:
        raise ValueError("hist_q_rad and hist_dq_rad_s must have matching shape (H_hist, 7).")
    if fqt.ndim != 2 or fqt.shape[1] != 7 or fqt.shape[0] < 1:
        raise ValueError("future_q_target_rad must have shape (H_fut, 7) with H_fut >= 1.")
    if not (np.all(np.isfinite(hist_q)) and np.all(np.isfinite(hist_dq)) and np.all(np.isfinite(fqt))):
        raise ValueError("Non-finite values in inference input.")

    predictor = build_predictor(args.model)
    pred = predictor(hist_q, hist_dq, fqt)
    unc = estimate_ensemble_uncertainty(hist_q, hist_dq, fqt)

    # Optional evaluation-only held-out future (never passed to predictor)
    obs_q = np.asarray(data["eval_only_target_q_rad"], dtype=np.float64)[: fqt.shape[0]] if "eval_only_target_q_rad" in data else None
    obs_tip = np.asarray(data["eval_only_target_peg_tip_pos_m"], dtype=np.float64)[: fqt.shape[0]] if "eval_only_target_peg_tip_pos_m" in data else None
    metrics: Dict[str, Any] = {"evaluation_available": obs_q is not None}
    if obs_q is not None:
        metrics["joint_pos_rmse_rad"] = round(float(np.sqrt(np.mean((pred["q_rad"] - obs_q) ** 2))), 6)
    if obs_tip is not None:
        metrics["peg_tip_rmse_mm"] = round(float(np.sqrt(np.mean((pred["peg_tip_pos_m"] - obs_tip) ** 2)) * 1000.0), 4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_json = {
        "model": args.model,
        "horizon": int(fqt.shape[0]),
        "units": {"q_rad": "rad", "dq_rad_s": "rad/s", "peg_tip_pos_m": "m", "hole_rel_pos_m": "m"},
        "q_rad": pred["q_rad"].tolist(),
        "dq_rad_s": pred["dq_rad_s"].tolist(),
        "peg_tip_pos_m": pred["peg_tip_pos_m"].tolist(),
        "hole_rel_pos_m": pred["hole_rel_pos_m"].tolist(),
    }
    (args.output_dir / "predicted_states.json").write_text(json.dumps(pred_json, indent=2), encoding="utf-8")
    with (args.output_dir / "predicted_trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step"] + [f"q{i}_rad" for i in range(7)] + ["tip_x_m", "tip_y_m", "tip_z_m"])
        for k in range(fqt.shape[0]):
            w.writerow([k + 1] + [round(float(x), 6) for x in pred["q_rad"][k]] + [round(float(x), 6) for x in pred["peg_tip_pos_m"][k]])
    (args.output_dir / "uncertainty.json").write_text(json.dumps(unc, indent=2), encoding="utf-8")
    (args.output_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_svg(args.output_dir / "prediction_vs_observation.svg", pred["peg_tip_pos_m"], obs_tip)
    manifest = {
        "schema_version": "probe1_inference_manifest_v0.0.1",
        "model": args.model,
        "checkpoint_used": None,
        "input_sha256": _sha256_bytes(raw_bytes),
        "horizon": int(fqt.shape[0]),
        "future_observations_accessed_by_model": False,
        "outputs": [
            "predicted_states.json",
            "predicted_trajectory.csv",
            "uncertainty.json",
            "evaluation_metrics.json",
            "prediction_vs_observation.svg",
        ],
    }
    (args.output_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK", "model": args.model, "horizon": int(fqt.shape[0]), "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
