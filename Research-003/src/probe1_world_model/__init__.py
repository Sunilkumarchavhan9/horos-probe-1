"""HOROS PROBE-1 v0.0.1 — Action-conditioned physical world-model package.

Integrates Research-003 physical dynamics (effective diagonal, effective coupled,
and Lagrangian 7-DoF Franka Panda models) with canonical causal dataset windowing,
counterfactual action-conditioning checks, multi-horizon evaluation, uncertainty
estimation, and a reproducible CLI.
"""

from probe1_world_model.dataset_adapter import (
    CANONICAL_SCHEMA_VERSION,
    DEFAULT_HISTORY_LEN,
    DEFAULT_HORIZONS,
    CanonicalWindow,
    build_causal_windows,
    load_smoke_episode_canonical,
    qualify_episode,
)
from probe1_world_model.baselines_and_eval import (
    build_predictor,
    evaluate_multi_horizon,
    run_counterfactual_action_suite,
)

__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "DEFAULT_HISTORY_LEN",
    "DEFAULT_HORIZONS",
    "CanonicalWindow",
    "build_causal_windows",
    "load_smoke_episode_canonical",
    "qualify_episode",
    "build_predictor",
    "evaluate_multi_horizon",
    "run_counterfactual_action_suite",
]
