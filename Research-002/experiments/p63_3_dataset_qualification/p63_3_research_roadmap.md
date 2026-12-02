# HOROS PROBE-1 — P63.3 Research Roadmap

## Phase Ordering & Dependencies

| Phase | Objective | Prerequisites / Dependencies | Key Risks | Acceptance Criteria |
|---|---|---|---|---|
| **P63.3 (Current)** | Dataset qualification, architecture reconciliation, canonical data contract | P63.2.1 merged (`c5a6af3`) | Premature training on incompatible/unverified data | All 7 audit/contract deliverables verified; `TRAINING_PERMITTED = 0` preserved |
| **P63.4 (Decision & Sign-Off)** | Resolve open scientific decisions (`Macro-F1`, mass conditioning, `HCTT-256` vs `HCTT-N` training priority, 3-term vs 4-term loss) | P63.3 complete + human Research Lead sign-off | Unresolved gate ambiguity blocking Stage 4 | Signed decision register locking gates and target track |
| **P64.0 (Data Generation / Acquisition)** | Either (a) authorized Stage 4 training of `HCTT-256` on existing 1,500 episodes + private blind holdout (`N=240`), OR (b) variable-contact 12D/21D simulator data generation for `HCTT-N`, AND/OR (c) GR00T-G1 local acquisition | Formal user authorization (`NEW_HOLDOUT_GENERATION` / dataset generation) | Sim-to-real gap; GR00T lacks tactile/F-T | SHA-256 verified dataset passing `HCTTNBenchmarkRunner.audit_dataset()` (`hcttn_compatible=True`) |
| **P64.1 (Authorized Training & Calibration)** | Train authorized model weights (`TRAINING_PERMITTED = 1`) + split-conformal calibration (`N_calib >= 60`) | P64.0 verified datasets + formal authorization | Overfitting / calibration undercoverage | Zero NaN/Inf, frozen checkpoint SHA-256 pinned, `coverage >= 90%` |
| **P64.2 (Blind Isolated Evaluation)** | One-time evaluation on private blind holdout via `DurableHoldoutLock` + `HCTTNReadOnlyEvaluator` | P64.1 frozen checkpoint + Gate 4.5 Ed25519 manifest | Holdout leakage / premature burn | Pass pre-registered $\text{LCB}_{95\%}$ gates; holdout marked `CONSUMED` |
| **P65+ (Humanoid RGB-D World Model)** | Spatial/3D RGB-D encoder + 29-DoF whole-body + tactile simulator (`E1`–`E4`) | External Gates `E1` (GR00T) & `E2` (Isaac Sim / MuJoCo) | Modality rate mismatch (30 Hz vs 100 Hz vs 1000 Hz) | Causal multimodal sync + closed-loop humanoid validation |
