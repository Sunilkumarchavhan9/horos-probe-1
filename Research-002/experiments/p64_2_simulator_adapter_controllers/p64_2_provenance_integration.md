# P64.2 Provenance Integration (`horos_active_probe_dataset_v1.0`)

## 1. Backward-Compatible Extension to `ActiveProbeEventRecord`

`Research-002/src/world_model_vnext/active_probe_simulator.py` was extended with three optional fields on `ActiveProbeEventRecord` and `compute_active_probe_provenance_hash`:
- `controller_arm: Optional[str] = None` (`"P0"` or `"P1"`)
- `controller_version: Optional[str] = None`
- `controller_config_sha256: Optional[str] = None`

When omitted (`None`), existing P64.1 and P64.1.1 provenance hashes remain bit-for-bit identical. When any controller field is supplied, all three must be non-empty, `controller_arm` must be `"P0"` or `"P1"`, and all three are included in the canonical SHA-256 `provenance_hash`.

## 2. Decision-Record Cross-Verification

`ActiveProbeEventRecord.verify_integrity(decision_record)` additionally verifies:
- `decision_record.arm_id == self.controller_arm`
- `decision_record.config_hash == self.controller_config_sha256`

`build_controller_event_record()` enforces these invariants and propagates `probe_contaminated` from both `FrozenDecisionRecord` and `BaseProbeController`.
