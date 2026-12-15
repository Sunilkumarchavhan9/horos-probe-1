# HOROS PROBE-1 — Label Semantics & Loss Masking Specification

---

## 1. Semantic Separation
1. **Operational Task Stage (`task_stages`, `operational_mode` `0..4`):** Controller state machine phase (`approach | alignment | contact | insertion | recovery | terminal`). **Not** treated as physical contact-mode ground truth.
2. **Physical Contact Event (`contact_events`):** Available **only** when verified `ContactSensor` / `contact_events` arrays exist in HDF5 `privileged_targets`. Otherwise `NOT_AVAILABLE` and `mode_mask == 0.0`.
3. **Failure Outcome (`failure_labels`):** Available **only** when verified binary failure labels exist in HDF5 `privileged_targets`. Otherwise `NOT_AVAILABLE` and `failure_mask == 0.0`.
4. **Recovery Outcome (`recovery_labels`):** **`NOT_IMPLEMENTED`** until recovery-labelled trajectories are collected.

## 2. Masked Loss Guarantees (`Probe1PyTorchWorldModel.compute_loss`)
- `state_nll`: Masked Gaussian NLL over `target_states` (`state_mask`).
- `mode_ce`: Cross-entropy over `mode_logits` **only** where `mode_mask > 0`; strictly `0.0` when `mode_mask.sum() == 0`.
- `failure_bce`: BCEWithLogits **only** where `failure_mask > 0`; strictly `0.0` when `failure_mask.sum() == 0`.
- Unavailable targets **never** contribute fabricated supervision.
