"""Variable-contact HCTT-N dataset adapter and causal temporal windowing (P63.2 / P63.2.1).

Strictly separate from the frozen HCTT-256 fixed-dimension dataset loader (dataset.py).
Canonical HCTT-N model-visible schema:
- states: (T, 23)
- actions: (T, 12)
- wrenches: (T, 6)
- contact_tokens: (T, 5, 21)  [ContactToken v1.1.0 21D representation]
- contact_mask: (T, 5)        [bool active mask supporting 0 or N in {3, 4, 5}]
- next_states: (T, 23)
- next_wrenches: (T, 6)
- sample_id: opaque scalar str
- task: scalar str

Never manufactures contact tokens from global wrenches and never zero-pads,
repeats, or silently transforms 5D/6D legacy actions into 12D actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .contact_tokens import (
    CONTACT_TOKEN_DIM_V2,
    MAX_SUPPORTED_CONTACTS,
    assert_no_privileged_contact_data,
)
from .contracts import (
    COMPROMISED_HOLDOUT_ID,
    COMPROMISED_HOLDOUT_STATUS,
    CompromisedHoldoutError,
    ContractViolationError,
    assert_no_privileged_keys_in_inputs,
    is_compromised_holdout_file_content,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
)

HCTTN_STATE_DIM: int = 23
HCTTN_ACTION_DIM: int = 12
HCTTN_WRENCH_DIM: int = 6
HCTTN_MAX_CONTACTS: int = MAX_SUPPORTED_CONTACTS  # 5
HCTTN_CONTACT_TOKEN_DIM: int = CONTACT_TOKEN_DIM_V2  # 21
HCTTN_HISTORY_HORIZON: int = 10
HCTTN_FUTURE_HORIZON: int = 20

_DEFAULT_PATH1_PRIOR = np.array([0.5, 0.5, 2.5, 0.0, 1.0], dtype=np.float32)
_DEFAULT_PATH2_PRIOR = np.array([0.5, 0.5, 0.0025, 0.0025, 0.0025], dtype=np.float32)

REQUIRED_HCTTN_NPZ_KEYS: Tuple[str, ...] = (
    "sample_id",
    "task",
    "states",
    "actions",
    "wrenches",
    "contact_tokens",
    "contact_mask",
    "next_states",
    "next_wrenches",
)


class ActionSchemaMismatchError(ContractViolationError):
    """Raised when an episode's action dimension does not match canonical 12D HCTT-N actions."""


@dataclass(frozen=True)
class HCTTNWindowIndex:
    """Identifies one causal temporal anchor window inside an HCTT-N episode."""

    episode_idx: int
    sample_id: str
    task: str
    anchor_step: int
    valid_hist_len: int
    valid_future_len: int


@dataclass
class HCTTNEpisodeRecord:
    """In-memory non-privileged trajectory arrays for one HCTT-N episode."""

    sample_id: str
    task: str
    states: np.ndarray          # (T, 23)
    actions: np.ndarray         # (T, 12)
    wrenches: np.ndarray        # (T, 6)
    contact_tokens: np.ndarray  # (T, 5, 21)
    contact_mask: np.ndarray    # (T, 5) bool
    next_states: np.ndarray     # (T, 23)
    next_wrenches: np.ndarray   # (T, 6)
    episode_length: int
    probing_path1_features: Optional[np.ndarray] = None  # (T, 5, 5) or (5, 5)
    probing_path2_features: Optional[np.ndarray] = None  # (T, 5) or (5,)


def _scalar_str(val: Any, field_name: str = "identifier") -> str:
    """Validates that `val` is a scalar string (Python str or 0-D numpy string/bytes)."""
    if isinstance(val, str):
        return val
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray):
        if val.ndim != 0:
            raise ContractViolationError(
                f"Field '{field_name}' must be a scalar string, got array with shape {val.shape}."
            )
        item = val.item()
        if isinstance(item, bytes):
            return item.decode("utf-8")
        if isinstance(item, str):
            return item
        raise ContractViolationError(
            f"Field '{field_name}' must be a scalar string, got scalar of type {type(item).__name__}."
        )
    if isinstance(val, np.str_):
        return str(val)
    raise ContractViolationError(
        f"Field '{field_name}' must be a scalar string, got {type(val).__name__}."
    )


def _validate_bool_mask_values(raw_mask: Any, field_name: str) -> np.ndarray:
    """Validates that mask entries are boolean or {0, 1} before converting to bool."""
    arr = np.asarray(raw_mask)
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ContractViolationError(f"Non-finite values in mask '{field_name}'.")
    if not np.all((arr == 0) | (arr == 1)):
        raise ContractViolationError(
            f"Mask '{field_name}' must contain only boolean or {{0, 1}} values."
        )
    return arr.astype(bool)


def _refuse_colocated_audit_files(training_dir: Path) -> None:
    if is_compromised_holdout_path(training_dir):
        raise CompromisedHoldoutError(
            f"Directory '{training_dir}' matches quarantined dataset '{COMPROMISED_HOLDOUT_ID}' "
            f"(status: {COMPROMISED_HOLDOUT_STATUS}). Access prohibited."
        )
    if not training_dir.is_dir():
        raise ContractViolationError(f"Training directory does not exist: {training_dir}")
    for entry in training_dir.iterdir():
        name = entry.name.lower()
        if (
            name.endswith(".privileged.json")
            or name.endswith(".rejected.json")
            or "audit" in name
            or "seed_registry" in name
            or "accepted_manifest" in name
        ):
            raise ContractViolationError(
                f"Training directory contains prohibited audit/registry artifact: {entry.name}"
            )


def validate_hcttn_episode(
    payload: Mapping[str, Any] | HCTTNEpisodeRecord,
    source_path: Optional[Path] = None,
) -> HCTTNEpisodeRecord:
    """Validates and normalizes one HCTT-N episode against the canonical 23D/12D/6D/21D contract."""
    if source_path is not None and is_compromised_holdout_path(source_path):
        raise CompromisedHoldoutError(
            f"Archive '{source_path.name}' matches quarantined dataset '{COMPROMISED_HOLDOUT_ID}'."
        )

    if isinstance(payload, HCTTNEpisodeRecord):
        raw: Dict[str, Any] = {
            "sample_id": payload.sample_id,
            "task": payload.task,
            "states": payload.states,
            "actions": payload.actions,
            "wrenches": payload.wrenches,
            "contact_tokens": payload.contact_tokens,
            "contact_mask": payload.contact_mask,
            "next_states": payload.next_states,
            "next_wrenches": payload.next_wrenches,
        }
        if payload.probing_path1_features is not None:
            raw["probing_path1_features"] = payload.probing_path1_features
        if payload.probing_path2_features is not None:
            raw["probing_path2_features"] = payload.probing_path2_features
    else:
        raw = dict(payload)

    assert_no_privileged_keys_in_inputs(raw)
    assert_no_privileged_contact_data(raw)

    missing = [k for k in REQUIRED_HCTTN_NPZ_KEYS if k not in raw]
    if missing:
        raise ContractViolationError(f"Missing required HCTT-N episode keys: {missing}")

    sample_id = _scalar_str(raw["sample_id"], field_name="sample_id").strip()
    task = _scalar_str(raw["task"], field_name="task").strip()
    if not sample_id or not task:
        raise ContractViolationError("sample_id and task must be non-empty strings.")
    if is_compromised_holdout_sample_id(sample_id):
        raise CompromisedHoldoutError(
            f"Sample ID '{sample_id}' belongs to quarantined dataset '{COMPROMISED_HOLDOUT_ID}'."
        )

    states = np.asarray(raw["states"], dtype=np.float32)
    actions = np.asarray(raw["actions"], dtype=np.float32)
    wrenches = np.asarray(raw["wrenches"], dtype=np.float32)
    contact_tokens = np.asarray(raw["contact_tokens"], dtype=np.float32)
    contact_mask = _validate_bool_mask_values(raw["contact_mask"], field_name="contact_mask")
    next_states = np.asarray(raw["next_states"], dtype=np.float32)
    next_wrenches = np.asarray(raw["next_wrenches"], dtype=np.float32)

    if states.ndim != 2 or states.shape[1] != HCTTN_STATE_DIM:
        raise ContractViolationError(
            f"STATE_SCHEMA_MISMATCH: expected states shape (T, {HCTTN_STATE_DIM}), got {states.shape}."
        )
    T = int(states.shape[0])
    if T < 1:
        raise ContractViolationError("Episode length T must be >= 1.")

    if actions.ndim != 2 or actions.shape != (T, HCTTN_ACTION_DIM):
        got_dim = actions.shape[1] if actions.ndim == 2 else actions.shape
        raise ActionSchemaMismatchError(
            f"ACTION_SCHEMA_MISMATCH: expected canonical ({T}, {HCTTN_ACTION_DIM}) actions, "
            f"got {actions.shape} (action_dim={got_dim}). Legacy 5D/6D actions are rejected without an approved mapping."
        )

    if wrenches.shape != (T, HCTTN_WRENCH_DIM):
        raise ContractViolationError(f"Expected wrenches shape ({T}, {HCTTN_WRENCH_DIM}), got {wrenches.shape}.")
    if next_states.shape != (T, HCTTN_STATE_DIM):
        raise ContractViolationError(f"Expected next_states shape ({T}, {HCTTN_STATE_DIM}), got {next_states.shape}.")
    if next_wrenches.shape != (T, HCTTN_WRENCH_DIM):
        raise ContractViolationError(f"Expected next_wrenches shape ({T}, {HCTTN_WRENCH_DIM}), got {next_wrenches.shape}.")
    if contact_tokens.shape != (T, HCTTN_MAX_CONTACTS, HCTTN_CONTACT_TOKEN_DIM):
        raise ContractViolationError(
            f"CONTACT_TOKEN_SCHEMA_MISMATCH: expected ({T}, {HCTTN_MAX_CONTACTS}, {HCTTN_CONTACT_TOKEN_DIM}), "
            f"got {contact_tokens.shape}."
        )
    if contact_mask.shape != (T, HCTTN_MAX_CONTACTS):
        raise ContractViolationError(
            f"Expected contact_mask shape ({T}, {HCTTN_MAX_CONTACTS}), got {contact_mask.shape}."
        )

    for arr_name, arr in (
        ("states", states),
        ("actions", actions),
        ("wrenches", wrenches),
        ("contact_tokens", contact_tokens),
        ("next_states", next_states),
        ("next_wrenches", next_wrenches),
    ):
        if not np.all(np.isfinite(arr)):
            raise ContractViolationError(f"Non-finite values in '{arr_name}' for sample_id='{sample_id}'.")

    # Active contact count per step must be 0 (uncontacted) or in {3, 4, 5}
    active_counts = np.sum(contact_mask, axis=-1)
    invalid_counts = (active_counts == 1) | (active_counts == 2) | (active_counts > HCTTN_MAX_CONTACTS)
    if np.any(invalid_counts):
        bad_vals = sorted(set(int(v) for v in active_counts[invalid_counts]))
        raise ContractViolationError(
            f"Unsupported active contact count(s) {bad_vals}: must be 0 or in {{3, 4, 5}}."
        )

    p1 = raw.get("probing_path1_features")
    p1_arr = np.asarray(p1, dtype=np.float32) if p1 is not None else None
    if p1_arr is not None:
        if p1_arr.shape not in ((T, HCTTN_MAX_CONTACTS, 5), (HCTTN_MAX_CONTACTS, 5)) or not np.all(np.isfinite(p1_arr)):
            raise ContractViolationError(f"Invalid probing_path1_features shape/values: {p1_arr.shape}")

    p2 = raw.get("probing_path2_features")
    p2_arr = np.asarray(p2, dtype=np.float32) if p2 is not None else None
    if p2_arr is not None:
        if p2_arr.shape not in ((T, 5), (5,)) or not np.all(np.isfinite(p2_arr)):
            raise ContractViolationError(f"Invalid probing_path2_features shape/values: {p2_arr.shape}")

    return HCTTNEpisodeRecord(
        sample_id=sample_id,
        task=task,
        states=states,
        actions=actions,
        wrenches=wrenches,
        contact_tokens=contact_tokens,
        contact_mask=contact_mask,
        next_states=next_states,
        next_wrenches=next_wrenches,
        episode_length=T,
        probing_path1_features=p1_arr,
        probing_path2_features=p2_arr,
    )


def load_hcttn_episode(npz_path: Path) -> HCTTNEpisodeRecord:
    """Loads and validates one HCTT-N .npz archive (rejecting compromised holdouts pre-load)."""
    if is_compromised_holdout_path(npz_path):
        raise CompromisedHoldoutError(
            f"Archive '{npz_path.name}' matches quarantined dataset '{COMPROMISED_HOLDOUT_ID}'."
        )
    if is_compromised_holdout_file_content(npz_path):
        raise CompromisedHoldoutError(
            f"Archive '{npz_path.name}' content SHA-256 matches quarantined dataset '{COMPROMISED_HOLDOUT_ID}'."
        )
    with np.load(npz_path, allow_pickle=False) as data:
        payload = {k: data[k] for k in data.files}
    return validate_hcttn_episode(payload, source_path=npz_path)


def build_hcttn_temporal_windows(
    episodes: Sequence[HCTTNEpisodeRecord],
    history_horizon: int = HCTTN_HISTORY_HORIZON,
    future_horizon: int = HCTTN_FUTURE_HORIZON,
    min_history_steps: int = 1,
    min_future_steps: int = 1,
    window_mode: str = "allow_left_padding",
) -> List[HCTTNWindowIndex]:
    """Builds causal temporal window indices for validated HCTT-N episodes."""
    if history_horizon <= 0 or future_horizon <= 0:
        raise ContractViolationError(
            f"history_horizon ({history_horizon}) and future_horizon ({future_horizon}) must be positive."
        )
    if min_history_steps <= 0 or min_future_steps <= 0:
        raise ContractViolationError(
            f"min_history_steps ({min_history_steps}) and min_future_steps ({min_future_steps}) must be positive."
        )
    if window_mode not in ("allow_left_padding", "strict_unpadded"):
        raise ContractViolationError(f"Unsupported window_mode: {window_mode}")
    req_hist = history_horizon if window_mode == "strict_unpadded" else min_history_steps
    req_fut = future_horizon if window_mode == "strict_unpadded" else min_future_steps

    windows: List[HCTTNWindowIndex] = []
    for ep_idx, ep in enumerate(episodes):
        T = ep.episode_length
        for t in range(T):
            valid_hist = min(history_horizon, t + 1)
            valid_fut = min(future_horizon, T - t)
            if valid_hist < req_hist or valid_fut < req_fut:
                continue
            windows.append(
                HCTTNWindowIndex(
                    episode_idx=ep_idx,
                    sample_id=ep.sample_id,
                    task=ep.task,
                    anchor_step=t,
                    valid_hist_len=valid_hist,
                    valid_future_len=valid_fut,
                )
            )
    return windows


class HCTTNDataset:
    """Causal sliding-window dataset for HCTT-N (23D state, 12D action, 21D ContactToken)."""

    def __init__(
        self,
        training_dirs: Optional[Sequence[Path | str]] = None,
        episodes: Optional[Sequence[HCTTNEpisodeRecord]] = None,
        allowed_sample_ids: Optional[Set[str]] = None,
        task_filter: Optional[str] = None,
        history_horizon: int = HCTTN_HISTORY_HORIZON,
        future_horizon: int = HCTTN_FUTURE_HORIZON,
        min_history_steps: int = 1,
        min_future_steps: int = 1,
        window_mode: str = "allow_left_padding",
    ):
        if int(history_horizon) <= 0 or int(future_horizon) <= 0:
            raise ContractViolationError(
                f"history_horizon ({history_horizon}) and future_horizon ({future_horizon}) must be positive."
            )
        self.history_horizon = int(history_horizon)
        self.future_horizon = int(future_horizon)
        self.min_history_steps = int(min_history_steps)
        self.min_future_steps = int(min_future_steps)
        self.window_mode = window_mode
        self.allowed_sample_ids = set(allowed_sample_ids) if allowed_sample_ids is not None else None
        self.task_filter = task_filter

        self.episodes: List[HCTTNEpisodeRecord] = []
        self.sample_id_to_episode_idx: Dict[str, int] = {}

        seen_ids: Set[str] = set()
        if episodes is not None:
            for ep in episodes:
                rec = validate_hcttn_episode(ep)
                self._register_episode(rec, seen_ids)

        if training_dirs is not None:
            for d in training_dirs:
                t_dir = Path(d)
                _refuse_colocated_audit_files(t_dir)
                for path in sorted(t_dir.glob("*.npz")):
                    rec = load_hcttn_episode(path)
                    self._register_episode(rec, seen_ids)

        # Verify source completeness against seen_ids unconditionally (even when task_filter is set)
        if self.allowed_sample_ids is not None:
            missing = self.allowed_sample_ids - seen_ids
            if missing:
                raise ContractViolationError(
                    f"Split requested {len(missing)} sample_ids absent from dataset: {sorted(missing)[:5]}"
                )

        self.windows: List[HCTTNWindowIndex] = build_hcttn_temporal_windows(
            self.episodes,
            history_horizon=self.history_horizon,
            future_horizon=self.future_horizon,
            min_history_steps=self.min_history_steps,
            min_future_steps=self.min_future_steps,
            window_mode=self.window_mode,
        )

    def _register_episode(self, rec: HCTTNEpisodeRecord, seen_ids: Set[str]) -> None:
        if rec.sample_id in seen_ids:
            raise ContractViolationError(f"Duplicate sample_id '{rec.sample_id}' in HCTTNDataset.")
        seen_ids.add(rec.sample_id)
        if self.task_filter is not None and rec.task != self.task_filter:
            return
        if self.allowed_sample_ids is not None and rec.sample_id not in self.allowed_sample_ids:
            return
        idx = len(self.episodes)
        self.episodes.append(rec)
        self.sample_id_to_episode_idx[rec.sample_id] = idx

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w = self.windows[idx]
        ep = self.episodes[w.episode_idx]
        t = w.anchor_step
        H_hist = self.history_horizon
        H_fut = self.future_horizon
        T = ep.episode_length

        hist_start = max(0, t - H_hist + 1)
        hist_end = t + 1
        n_hist = hist_end - hist_start
        pad_left = H_hist - n_hist

        hist_states = np.zeros((H_hist, HCTTN_STATE_DIM), dtype=np.float32)
        hist_actions = np.zeros((H_hist, HCTTN_ACTION_DIM), dtype=np.float32)
        hist_wrenches = np.zeros((H_hist, HCTTN_WRENCH_DIM), dtype=np.float32)
        hist_contact_tokens = np.zeros((H_hist, HCTTN_MAX_CONTACTS, HCTTN_CONTACT_TOKEN_DIM), dtype=np.float32)
        hist_contact_mask = np.zeros((H_hist, HCTTN_MAX_CONTACTS), dtype=bool)
        hist_mask = np.zeros((H_hist,), dtype=bool)

        hist_states[pad_left:] = ep.states[hist_start:hist_end]
        hist_wrenches[pad_left:] = ep.wrenches[hist_start:hist_end]
        hist_contact_tokens[pad_left:] = ep.contact_tokens[hist_start:hist_end]
        hist_contact_mask[pad_left:] = ep.contact_mask[hist_start:hist_end]
        hist_mask[pad_left:] = True

        # Causal past-executed actions: step tau receives actions[tau - 1] (0 at tau == 0).
        for offset, tau in enumerate(range(hist_start, hist_end)):
            if tau > 0:
                hist_actions[pad_left + offset] = ep.actions[tau - 1]

        # Future candidate actions & targets [t .. min(T, t + H_fut))
        fut_end = min(T, t + H_fut)
        n_fut = fut_end - t

        future_actions = np.zeros((H_fut, HCTTN_ACTION_DIM), dtype=np.float32)
        future_valid_mask = np.zeros((H_fut,), dtype=bool)
        future_contact_mask = np.zeros((H_fut, HCTTN_MAX_CONTACTS), dtype=bool)
        target_delta_state = np.zeros((H_fut, HCTTN_STATE_DIM), dtype=np.float32)
        target_next_states = np.zeros((H_fut, HCTTN_STATE_DIM), dtype=np.float32)
        target_net_wrench = np.zeros((H_fut, HCTTN_WRENCH_DIM), dtype=np.float32)

        future_actions[:n_fut] = ep.actions[t:fut_end]
        future_valid_mask[:n_fut] = True
        future_contact_mask[:n_fut] = ep.contact_mask[t:fut_end]
        target_next_states[:n_fut] = ep.next_states[t:fut_end]
        target_net_wrench[:n_fut] = ep.next_wrenches[t:fut_end]

        # Incremental state residual: delta_state[k] = s_{t+k+1} - s_{t+k}
        prev_seq = np.concatenate([ep.states[t : t + 1], ep.next_states[t : fut_end - 1]], axis=0)
        target_delta_state[:n_fut] = ep.next_states[t:fut_end] - prev_seq

        item: Dict[str, Any] = {
            "sample_id": ep.sample_id,
            "task": ep.task,
            "anchor_step": t,
            "valid_hist_len": n_hist,
            "valid_future_len": n_fut,
            "hist_states": hist_states,
            "hist_actions": hist_actions,
            "hist_wrenches": hist_wrenches,
            "hist_contact_tokens": hist_contact_tokens,
            "contact_mask": hist_contact_mask,
            "hist_mask": hist_mask,
            "future_actions": future_actions,
            "future_valid_mask": future_valid_mask,
            "future_contact_mask": future_contact_mask,
            "target_delta_state": target_delta_state,
            "target_next_states": target_next_states,
            "target_net_wrench": target_net_wrench,
        }
        if ep.probing_path1_features is not None:
            p1 = ep.probing_path1_features[t] if ep.probing_path1_features.ndim == 3 else ep.probing_path1_features
            item["probing_path1_features"] = p1
        if ep.probing_path2_features is not None:
            p2 = ep.probing_path2_features[t] if ep.probing_path2_features.ndim == 2 else ep.probing_path2_features
            item["probing_path2_features"] = p2
        return item


class HCTTNBatchCollator:
    """Collates HCTT-N windows into strictly separated model inputs and supervision targets."""

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not batch:
            raise ContractViolationError("Cannot collate empty batch.")

        inputs: Dict[str, Any] = {
            "hist_states": torch.from_numpy(np.stack([b["hist_states"] for b in batch], axis=0)),
            "hist_actions": torch.from_numpy(np.stack([b["hist_actions"] for b in batch], axis=0)),
            "hist_contact_tokens": torch.from_numpy(np.stack([b["hist_contact_tokens"] for b in batch], axis=0)),
            "contact_mask": torch.from_numpy(np.stack([b["contact_mask"] for b in batch], axis=0)),
            "future_actions": torch.from_numpy(np.stack([b["future_actions"] for b in batch], axis=0)),
        }
        if any("probing_path1_features" in b for b in batch):
            p1_rows = [
                np.asarray(b["probing_path1_features"], dtype=np.float32)
                if "probing_path1_features" in b
                else np.broadcast_to(_DEFAULT_PATH1_PRIOR[None, :], (HCTTN_MAX_CONTACTS, 5)).copy()
                for b in batch
            ]
            inputs["probing_path1_features"] = torch.from_numpy(np.stack(p1_rows, axis=0))
        if any("probing_path2_features" in b for b in batch):
            p2_rows = [
                np.asarray(b["probing_path2_features"], dtype=np.float32)
                if "probing_path2_features" in b
                else _DEFAULT_PATH2_PRIOR.copy()
                for b in batch
            ]
            inputs["probing_path2_features"] = torch.from_numpy(np.stack(p2_rows, axis=0))

        assert_no_privileged_keys_in_inputs(inputs)
        assert_no_privileged_contact_data(inputs)

        targets: Dict[str, Any] = {
            "delta_state": np.stack([b["target_delta_state"] for b in batch], axis=0),
            "net_wrench": np.stack([b["target_net_wrench"] for b in batch], axis=0),
        }

        return {
            "inputs": inputs,
            "targets": targets,
            "sample_ids": [str(b["sample_id"]) for b in batch],
            "tasks": [str(b["task"]) for b in batch],
            "anchor_steps": [int(b["anchor_step"]) for b in batch],
            "hist_mask": np.stack([b["hist_mask"] for b in batch], axis=0),
            "future_valid_mask": np.stack([b["future_valid_mask"] for b in batch], axis=0),
            "future_contact_mask": np.stack([b["future_contact_mask"] for b in batch], axis=0),
        }
