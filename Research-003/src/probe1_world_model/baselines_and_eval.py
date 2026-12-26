"""Physics baselines, multi-horizon evaluation, uncertainty spread, and action-conditioning suite."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.coupled_franka_plant import CoupledFrankaPlant, CoupledFrankaPlantConfig
from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_3d.franka_rigid_body_dynamics import FrankaRigidBodyConfig, FrankaRigidBodyDynamics
from probe1_world_model.dataset_adapter import DEFAULT_HORIZONS, HOLE_MOUTH_XYZ, CanonicalWindow


def _fk_batch(q_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute peg-tip world position and hole-relative position for (H, 7) trajectory."""
    h = q_seq.shape[0]
    tips = np.zeros((h, 3), dtype=np.float64)
    for k in range(h):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_seq[k].astype(np.float32))
        tips[k] = tip.astype(np.float64)
    return tips, tips - HOLE_MOUTH_XYZ[None, :]


def _predict_constant_velocity(
    hist_q: np.ndarray,
    hist_dq: np.ndarray,
    future_q_target: np.ndarray,
    dt_s: float = 0.01,
) -> Dict[str, np.ndarray]:
    """Baseline A: constant-velocity extrapolation (deliberately ignores actions)."""
    _ = future_q_target
    h = future_q_target.shape[0]
    q0 = hist_q[-1].astype(np.float64)
    dq0 = hist_dq[-1].astype(np.float64)
    steps = np.arange(1, h + 1, dtype=np.float64)[:, None]
    q_pred = np.clip(q0[None, :] + dq0[None, :] * (steps * dt_s), FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
    dq_pred = np.repeat(dq0[None, :], h, axis=0)
    tips, hole_rel = _fk_batch(q_pred)
    return {"q_rad": q_pred, "dq_rad_s": dq_pred, "peg_tip_pos_m": tips, "hole_rel_pos_m": hole_rel}


def build_predictor(
    model_name: str,
    *,
    coupled_cfg: Optional[CoupledFrankaPlantConfig] = None,
    rigid_cfg: Optional[FrankaRigidBodyConfig] = None,
    dt_s: float = 0.01,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, np.ndarray]]:
    """Build a causal action-conditioned predictor returning (H, *) state dicts."""
    if model_name == "constant_velocity":
        return lambda hq, hdq, fqt: _predict_constant_velocity(hq, hdq, fqt, dt_s=dt_s)

    if model_name == "diagonal_effective":
        cfg = CoupledFrankaPlantConfig(
            coupling_j0_j2=0.0,
            coupling_j0_j6=0.0,
            coupling_j2_j6=0.0,
            coriolis_j0_on_j6=0.0,
            coriolis_j2_on_j6=0.0,
            coriolis_j6_on_j0=0.0,
        ) if coupled_cfg is None else coupled_cfg
        plant = CoupledFrankaPlant(cfg)

        def _pred_diag(hq: np.ndarray, hdq: np.ndarray, fqt: np.ndarray) -> Dict[str, np.ndarray]:
            ro = plant.rollout_open_loop(fqt, hq[-1], hdq[-1])
            tips, hole_rel = _fk_batch(ro["q_rad"])
            return {"q_rad": ro["q_rad"], "dq_rad_s": ro["dq_rad_s"], "peg_tip_pos_m": tips, "hole_rel_pos_m": hole_rel}

        return _pred_diag

    if model_name == "coupled_effective":
        plant = CoupledFrankaPlant(coupled_cfg if coupled_cfg is not None else CoupledFrankaPlantConfig())

        def _pred_coupled(hq: np.ndarray, hdq: np.ndarray, fqt: np.ndarray) -> Dict[str, np.ndarray]:
            ro = plant.rollout_open_loop(fqt, hq[-1], hdq[-1])
            tips, hole_rel = _fk_batch(ro["q_rad"])
            return {"q_rad": ro["q_rad"], "dq_rad_s": ro["dq_rad_s"], "peg_tip_pos_m": tips, "hole_rel_pos_m": hole_rel}

        return _pred_coupled

    if model_name == "lagrangian_franka":
        model = FrankaRigidBodyDynamics(rigid_cfg if rigid_cfg is not None else FrankaRigidBodyConfig())

        def _pred_rb(hq: np.ndarray, hdq: np.ndarray, fqt: np.ndarray) -> Dict[str, np.ndarray]:
            ro = model.rollout_open_loop(fqt, hq[-1], hdq[-1])
            tips, hole_rel = _fk_batch(ro["q_rad"])
            return {"q_rad": ro["q_rad"], "dq_rad_s": ro["dq_rad_s"], "peg_tip_pos_m": tips, "hole_rel_pos_m": hole_rel}

        return _pred_rb

    raise ValueError(f"Unknown model_name: {model_name!r}")


def estimate_ensemble_uncertainty(
    hist_q: np.ndarray,
    hist_dq: np.ndarray,
    future_q_target: np.ndarray,
    *,
    base_cfg: Optional[CoupledFrankaPlantConfig] = None,
    gain_scale_factors: Sequence[float] = (0.85, 1.0, 1.15),
) -> Dict[str, Any]:
    """Uncalibrated exploratory epistemic spread via small gain-perturbed ensemble.

    Explicitly NOT a calibrated conformal interval or trained HCTT variance head.
    """
    cfg0 = CoupledFrankaPlantConfig() if base_cfg is None else base_cfg
    q_samples: List[np.ndarray] = []
    tip_samples: List[np.ndarray] = []
    for scale in gain_scale_factors:
        cfg_s = CoupledFrankaPlantConfig(
            stiffness=tuple(float(k) * scale for k in cfg0.stiffness),
            damping=tuple(float(d) * scale for d in cfg0.damping),
            static_bias=cfg0.static_bias,
            coulomb_friction=cfg0.coulomb_friction,
            coupling_j0_j2=cfg0.coupling_j0_j2,
            coupling_j0_j6=cfg0.coupling_j0_j6,
            coupling_j2_j6=cfg0.coupling_j2_j6,
            coriolis_j0_on_j6=cfg0.coriolis_j0_on_j6,
            coriolis_j2_on_j6=cfg0.coriolis_j2_on_j6,
            coriolis_j6_on_j0=cfg0.coriolis_j6_on_j0,
        )
        pred = build_predictor("coupled_effective", coupled_cfg=cfg_s)(hist_q, hist_dq, future_q_target)
        q_samples.append(pred["q_rad"])
        tip_samples.append(pred["peg_tip_pos_m"])
    q_stack = np.stack(q_samples, axis=0)
    tip_stack = np.stack(tip_samples, axis=0)
    return {
        "uncertainty_type": "epistemic_gain_perturbation_spread_uncalibrated",
        "calibrated": False,
        "ensemble_size": len(gain_scale_factors),
        "q_std_rad": np.std(q_stack, axis=0).tolist(),
        "peg_tip_std_m": np.std(tip_stack, axis=0).tolist(),
    }


def run_counterfactual_action_suite(
    predictor: Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, np.ndarray]],
    hist_q: np.ndarray,
    hist_dq: np.ndarray,
    *,
    horizon: int = 10,
) -> Dict[str, Any]:
    """Run all 8 counterfactual action-conditioning tests from identical initial state/history."""
    q0 = hist_q[-1].astype(np.float64)
    hold = np.repeat(q0[None, :], horizon, axis=0)
    scenarios: Dict[str, np.ndarray] = {
        "zero_action_hold": hold.copy(),
        "pos_j0": hold.copy(),
        "neg_j0": hold.copy(),
        "j2_only": hold.copy(),
        "j6_only": hold.copy(),
        "multi_joint": hold.copy(),
        "contact_approach": hold.copy(),
        "retraction": hold.copy(),
    }
    scenarios["pos_j0"][:, 0] += 0.05
    scenarios["neg_j0"][:, 0] -= 0.05
    scenarios["j2_only"][:, 2] += 0.05
    scenarios["j6_only"][:, 6] += 0.05
    scenarios["multi_joint"] += np.array([0.04, -0.03, 0.03, 0.03, -0.02, 0.03, 0.04])
    scenarios["contact_approach"] += np.array([0.0, 0.04, 0.0, 0.05, 0.0, -0.02, 0.0])
    scenarios["retraction"] += np.array([0.0, -0.04, 0.0, -0.05, 0.0, 0.02, 0.0])

    preds = {
        name: predictor(
            hist_q,
            hist_dq,
            np.clip(act, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD),
        )
        for name, act in scenarios.items()
    }
    ref = preds["zero_action_hold"]["q_rad"][-1]
    diffs = {name: float(np.linalg.norm(p["q_rad"][-1] - ref)) for name, p in preds.items()}
    j0_dir_ok = bool(
        preds["pos_j0"]["q_rad"][-1, 0] > preds["zero_action_hold"]["q_rad"][-1, 0]
        and preds["neg_j0"]["q_rad"][-1, 0] < preds["zero_action_hold"]["q_rad"][-1, 0]
    )
    all_responsive = all(diffs[k] > 1e-4 for k in scenarios if k != "zero_action_hold")
    return {
        "action_conditioned": bool(j0_dir_ok and all_responsive),
        "j0_directional_ok": j0_dir_ok,
        "all_scenarios_responsive": all_responsive,
        "final_l2_diff_vs_hold_rad": {k: round(v, 6) for k, v in diffs.items()},
    }


def evaluate_multi_horizon(
    predictor: Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, np.ndarray]],
    windows: Sequence[CanonicalWindow],
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> Dict[str, Any]:
    """Evaluate causal multi-horizon RMSE over windows without leaking future state inputs."""
    if not windows:
        raise ValueError("windows must be non-empty.")
    max_h = int(windows[0].future_q_target_rad.shape[0])
    valid_h = [int(h) for h in horizons if 1 <= int(h) <= max_h]
    q_sq: Dict[int, List[np.ndarray]] = {h: [] for h in valid_h}
    dq_sq: Dict[int, List[np.ndarray]] = {h: [] for h in valid_h}
    tip_sq: Dict[int, List[np.ndarray]] = {h: [] for h in valid_h}
    hole_sq: Dict[int, List[np.ndarray]] = {h: [] for h in valid_h}

    for w in windows:
        # Strictly pass ONLY causal history + future action targets
        pred = predictor(w.hist_q_rad, w.hist_dq_rad_s, w.future_q_target_rad)
        for h in valid_h:
            q_sq[h].append((pred["q_rad"][h - 1] - w.target_q_rad[h - 1]) ** 2)
            dq_sq[h].append((pred["dq_rad_s"][h - 1] - w.target_dq_rad_s[h - 1]) ** 2)
            tip_sq[h].append((pred["peg_tip_pos_m"][h - 1] - w.target_peg_tip_pos_m[h - 1]) ** 2)
            hole_sq[h].append((pred["hole_rel_pos_m"][h - 1] - w.target_hole_rel_pos_m[h - 1]) ** 2)

    out: Dict[str, Any] = {"num_windows": len(windows), "horizons": {}}
    for h in valid_h:
        out["horizons"][str(h)] = {
            "joint_pos_rmse_rad": round(float(np.sqrt(np.mean(q_sq[h]))), 6),
            "joint_vel_rmse_rad_s": round(float(np.sqrt(np.mean(dq_sq[h]))), 6),
            "peg_tip_rmse_mm": round(float(np.sqrt(np.mean(tip_sq[h])) * 1000.0), 4),
            "hole_rel_rmse_mm": round(float(np.sqrt(np.mean(hole_sq[h])) * 1000.0), 4),
            "per_joint_pos_rmse_rad": [round(float(x), 6) for x in np.sqrt(np.mean(q_sq[h], axis=0))],
        }
    return out
