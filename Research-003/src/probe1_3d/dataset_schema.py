"""Versioned dataset infrastructure, group-based split assignment, and split firewall for PROBE-1 3D."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DATASET_SCHEMA_VERSION = "probe1_3d_benchmark_v0.1"
ALLOWED_SPLITS = ("train", "val", "calib", "test")
DEFAULT_SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "calib": 0.10, "test": 0.10}


@dataclass(frozen=True)
class EpisodeManifestRecord:
    episode_id: str
    group_id: str  # Counterfactual pair ID (or episode_id if standalone)
    seed: int
    task: str
    stratum: str
    control_hz: int
    observation_hz: int
    num_obs_frames: int
    num_control_steps: int
    action_representation: str
    obs_payload_sha256: str
    priv_payload_sha256: str
    counterfactual_pair_id: Optional[str] = None
    intervention_type: Optional[str] = None
    schema_version: str = DATASET_SCHEMA_VERSION


def validate_timestamp_alignment(
    obs_timestamps_s: Sequence[float],
    ctrl_timestamps_s: Sequence[float],
    *,
    control_hz: int = 100,
    observation_hz: int = 20,
) -> None:
    """Validates exact 100 Hz control / 20 Hz observation alignment (5:1 ratio)."""
    if len(obs_timestamps_s) < 2:
        raise ValueError("Need at least 2 observation frames to validate alignment.")
    ratio = control_hz // observation_hz
    if control_hz % observation_hz != 0 or ratio != 5:
        raise ValueError(f"Expected 100 Hz / 20 Hz (5:1), got {control_hz}/{observation_hz}.")
    expected_obs_dt = 1.0 / observation_hz
    expected_ctrl_dt = 1.0 / control_hz
    for i in range(1, len(obs_timestamps_s)):
        dt = obs_timestamps_s[i] - obs_timestamps_s[i - 1]
        if abs(dt - expected_obs_dt) > 1e-5:
            raise ValueError(f"Observation step {i} dt={dt:.6f} != {expected_obs_dt:.6f}.")
    expected_ctrl_len = (len(obs_timestamps_s) - 1) * ratio
    if len(ctrl_timestamps_s) != expected_ctrl_len:
        raise ValueError(f"Expected {expected_ctrl_len} control steps, got {len(ctrl_timestamps_s)}.")
    for j in range(1, len(ctrl_timestamps_s)):
        dt = ctrl_timestamps_s[j] - ctrl_timestamps_s[j - 1]
        if abs(dt - expected_ctrl_dt) > 1e-6:
            raise ValueError(f"Control step {j} dt={dt:.6f} != {expected_ctrl_dt:.6f}.")


def compute_record_integrity_sha256(record: EpisodeManifestRecord) -> str:
    payload = asdict(record)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def assign_grouped_splits(
    records: Sequence[EpisodeManifestRecord],
    *,
    seed: int = 3402026,
    ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, List[EpisodeManifestRecord]]:
    """Assigns episodes deterministically by `group_id` so counterfactual pairs never split across splits."""
    r = ratios or DEFAULT_SPLIT_RATIOS
    if abs(sum(r.values()) - 1.0) > 1e-6 or set(r.keys()) != set(ALLOWED_SPLITS):
        raise ValueError(f"Invalid split ratios: {r}")

    groups: Dict[str, List[EpisodeManifestRecord]] = {}
    for rec in records:
        if rec.schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version={rec.schema_version!r}.")
        groups.setdefault(rec.group_id, []).append(rec)

    # Deterministic hash sort by (seed, group_id)
    ordered_group_ids = sorted(
        groups.keys(),
        key=lambda gid: hashlib.sha256(f"{seed}:{gid}".encode("utf-8")).hexdigest(),
    )
    n = len(ordered_group_ids)
    n_train = int(round(n * r["train"]))
    n_val = int(round(n * r["val"]))
    n_calib = int(round(n * r["calib"]))

    assigned: Dict[str, List[EpisodeManifestRecord]] = {s: [] for s in ALLOWED_SPLITS}
    for idx, gid in enumerate(ordered_group_ids):
        if idx < n_train:
            sp = "train"
        elif idx < n_train + n_val:
            sp = "val"
        elif idx < n_train + n_val + n_calib:
            sp = "calib"
        else:
            sp = "test"
        assigned[sp].extend(groups[gid])

    # Verify zero group overlap across splits
    seen_groups: Dict[str, str] = {}
    for sp, recs in assigned.items():
        for rec in recs:
            prev = seen_groups.get(rec.group_id)
            if prev is not None and prev != sp:
                raise RuntimeError(f"Group leakage detected for {rec.group_id}: {prev} and {sp}.")
            seen_groups[rec.group_id] = sp
    return assigned


class SplitFirewall:
    """Enforces strict access control over calib and test splits."""

    def __init__(self, *, allow_calib: bool = False, allow_test: bool = False) -> None:
        self.allow_calib = bool(allow_calib)
        self.allow_test = bool(allow_test)

    def assert_split_access_permitted(self, split_name: str) -> None:
        if split_name not in ALLOWED_SPLITS:
            raise ValueError(f"Unknown split {split_name!r}.")
        if split_name == "calib" and not self.allow_calib:
            raise PermissionError("Access to 'calib' split is blocked by SplitFirewall.")
        if split_name == "test" and not self.allow_test:
            raise PermissionError("Access to 'test' split is blocked by SplitFirewall.")

    def filter_inputs_for_model(self, episode_payload: Dict[str, Any], *, split_name: str) -> Dict[str, Any]:
        self.assert_split_access_permitted(split_name)
        from .isaac_peginhole_env import assert_no_privileged_keys
        obs = dict(episode_payload["observables"])
        assert_no_privileged_keys(obs)
        return obs
