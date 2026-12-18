"""Chunked HDF5 multimodal dataset storage and round-trip integrity for PROBE-1 3D."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import h5py
import numpy as np

from .dataset_schema import DATASET_SCHEMA_VERSION, EpisodeManifestRecord
from .isaac_peginhole_env import ACTION_REPRESENTATION_ID, CONTROL_HZ, OBSERVATION_HZ


@dataclass
class MultimodalEpisodePayload:
    episode_id: str
    group_id: str
    seed: int
    task: str
    stratum: str
    asset_revision: str
    simulator_version: str
    camera_calibration: Dict[str, Any]
    observables: Dict[str, np.ndarray]
    privileged_targets: Dict[str, np.ndarray]
    counterfactual_pair_id: Optional[str] = None
    intervention_type: Optional[str] = None


def _hash_array_dict(arr_dict: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arr_dict.keys()):
        arr = np.ascontiguousarray(arr_dict[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_episode_hdf5(path: Path | str, payload: MultimodalEpisodePayload) -> EpisodeManifestRecord:
    """Serializes observables and privileged targets into separate HDF5 groups with SHA-256 provenance."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    obs_sha = _hash_array_dict(payload.observables)
    priv_sha = _hash_array_dict(payload.privileged_targets)

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with h5py.File(tmp_path, "w") as f:
            f.attrs["schema_version"] = DATASET_SCHEMA_VERSION
            f.attrs["episode_id"] = payload.episode_id
            f.attrs["group_id"] = payload.group_id
            f.attrs["seed"] = int(payload.seed)
            f.attrs["task"] = payload.task
            f.attrs["stratum"] = payload.stratum
            f.attrs["asset_revision"] = payload.asset_revision
            f.attrs["simulator_version"] = payload.simulator_version
            f.attrs["action_representation"] = ACTION_REPRESENTATION_ID
            f.attrs["control_hz"] = CONTROL_HZ
            f.attrs["observation_hz"] = OBSERVATION_HZ
            f.attrs["obs_payload_sha256"] = obs_sha
            f.attrs["priv_payload_sha256"] = priv_sha
            f.attrs["camera_calibration_json"] = json.dumps(payload.camera_calibration, sort_keys=True)
            if payload.counterfactual_pair_id is not None:
                f.attrs["counterfactual_pair_id"] = payload.counterfactual_pair_id
            if payload.intervention_type is not None:
                f.attrs["intervention_type"] = payload.intervention_type

            g_obs = f.create_group("observables")
            for k, arr in payload.observables.items():
                g_obs.create_dataset(k, data=arr, compression="gzip", compression_opts=4)

            g_priv = f.create_group("privileged_targets")
            for k, arr in payload.privileged_targets.items():
                g_priv.create_dataset(k, data=arr, compression="gzip", compression_opts=4)
            f.flush()
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    n_obs = int(payload.observables["timestamps_s"].shape[0])
    n_ctrl = int(payload.observables["control_subactions"].shape[0] * payload.observables["control_subactions"].shape[1])
    return EpisodeManifestRecord(
        episode_id=payload.episode_id,
        group_id=payload.group_id,
        seed=int(payload.seed),
        task=payload.task,
        stratum=payload.stratum,
        control_hz=CONTROL_HZ,
        observation_hz=OBSERVATION_HZ,
        num_obs_frames=n_obs,
        num_control_steps=n_ctrl,
        action_representation=ACTION_REPRESENTATION_ID,
        obs_payload_sha256=obs_sha,
        priv_payload_sha256=priv_sha,
        counterfactual_pair_id=payload.counterfactual_pair_id,
        intervention_type=payload.intervention_type,
    )


def load_observables_only_hdf5(path: Path | str, *, expected_obs_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Loads ONLY `/observables/` after verifying schema version and SHA-256 integrity."""
    with h5py.File(Path(path), "r") as f:
        if f.attrs.get("schema_version") != DATASET_SCHEMA_VERSION:
            raise ValueError(f"Unexpected schema_version={f.attrs.get('schema_version')!r}.")
        obs = {k: f["observables"][k][:] for k in f["observables"].keys()}
        actual_sha = _hash_array_dict(obs)
        stored_sha = str(f.attrs["obs_payload_sha256"])
        if actual_sha != stored_sha:
            raise ValueError(f"Observables SHA-256 mismatch: actual={actual_sha}, stored={stored_sha}.")
        if expected_obs_sha256 is not None and actual_sha != expected_obs_sha256:
            raise ValueError(f"Observables SHA-256 != manifest expected ({expected_obs_sha256}).")
        return {
            "episode_id": str(f.attrs["episode_id"]),
            "schema_version": str(f.attrs["schema_version"]),
            "camera_calibration": json.loads(str(f.attrs["camera_calibration_json"])),
            "observables": obs,
            "obs_payload_sha256": actual_sha,
        }


def load_privileged_targets_hdf5(path: Path | str, *, expected_priv_sha256: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Loads `/privileged_targets/` for authorized audit/evaluation only."""
    with h5py.File(Path(path), "r") as f:
        priv = {k: f["privileged_targets"][k][:] for k in f["privileged_targets"].keys()}
        actual_sha = _hash_array_dict(priv)
        stored_sha = str(f.attrs["priv_payload_sha256"])
        if actual_sha != stored_sha:
            raise ValueError(f"Privileged targets SHA-256 mismatch: actual={actual_sha}, stored={stored_sha}.")
        if expected_priv_sha256 is not None and actual_sha != expected_priv_sha256:
            raise ValueError(f"Privileged targets SHA-256 != manifest expected ({expected_priv_sha256}).")
        return priv
