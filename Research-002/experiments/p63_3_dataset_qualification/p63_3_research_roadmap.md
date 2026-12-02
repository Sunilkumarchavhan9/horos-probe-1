# HOROS PROBE-1 — P63.3 Research Roadmap

## 1. Three Distinct Research Tracks

1. **Track 1 — Single-Gripper Contact-Dynamics Baseline (`HCTT-256`):** Fixed `23D/5D` (`compliant_prelift`) and `15D/6D` (`peg_in_hole`) interfaces; `1,500` compatible simulated episodes already exist on disk; frozen `B1`–`B4` baselines.
2. **Track 2 — Variable-Contact Dynamics (`HCTT-N`):** Canonical `23D` state, `12D` action, `21D ContactToken` v1.1.0 across `N in {3, 4, 5}` contacts; `0` compatible episodes on disk.
3. **Track 3 — Humanoid Visual-Spatial World Model (`GR00T-G1` + Future 3D/Tactile Simulation):** Unitree G1 29-DoF joints, 26D actions, 3x RGB at 30 Hz (`0` local `.h5` files; zero tactile/F-T in GR00T-G1).

None of these tracks is an already completed full humanoid physical world model.

---

## 2. Phase Ordering & Track-Specific Gates

| Phase | Objective | Prerequisites / Dependencies | Key Risks | Acceptance Criteria |
|---|---|---|---|---|
| **P63.3 / P63.3.1 (Current)** | Dataset qualification, architecture reconciliation, canonical data contract, track-specific gates | P63.2.1 merged (`c5a6af3`) | Premature training on incompatible/unverified data | Deliverables verified; `TRAINING_PERMITTED = 0` preserved |
| **P63.4 (Decision & Sign-Off)** | Resolve open scientific decisions (`D-01`–`D-07`) and select the active track **and its corresponding evaluator** | P63.3.1 complete + human Research Lead sign-off | Unresolved gate ambiguity blocking Stage 4 | Signed decision register locking track, gates, and evaluator |
| **P64.0 (Data Generation / Acquisition)** | Prepare & qualify track-specific data (requires formal authorization) | P63.4 sign-off + `NEW_HOLDOUT_GENERATION` / dataset auth | Sim-to-real gap; GR00T lacks tactile/F-T | **Track-specific P64.0 gates (Section 3 below)** |
| **P64.1 (Authorized Training & Calibration)** | Train authorized model weights (`TRAINING_PERMITTED = 1`) + split-conformal calibration (`N_calib >= 60`) | P64.0 verified datasets + formal authorization | Overfitting / calibration undercoverage | Zero NaN/Inf, frozen checkpoint SHA-256 pinned, `coverage >= 90%` |
| **P64.2 (Blind Isolated Evaluation)** | One-time evaluation on private blind holdout via `DurableHoldoutLock` | P64.1 frozen checkpoint + Gate 4.5 Ed25519 manifest | Holdout leakage / premature burn | **Track-specific P64.2 evaluator (Section 4 below)**; pass $\text{LCB}_{95\%}$ gates; holdout marked `CONSUMED` |
| **P65+ (Humanoid RGB-D World Model)** | Spatial/3D RGB-D encoder + 29-DoF whole-body + tactile simulator (`E1`–`E4`) | External Gates `E1` (GR00T) & `E2` (Isaac Sim / MuJoCo) | Modality rate mismatch (30 Hz vs 100 Hz vs 1000 Hz) | Causal multimodal sync + closed-loop humanoid validation |

---

## 3. Track-Specific P64.0 Acceptance Criteria

- **Track 1 — `HCTT-256`:**
  - Validate against the `HCTTWorldModel` input contract (`23D/5D` Prelift, `15D/6D` Peg-in-Hole) via `HCTTTemporalDataset` + `AuditTargetLoader`.
  - Verify state/action dimensions, temporal windows (`H_hist = 10`, `H_fut = 20`), split disjointness, SHA-256 provenance, and privileged-data isolation.
  - **Do not** require `hcttn_compatible = true`.
- **Track 2 — `HCTT-N`:**
  - Retain `HCTTNBenchmarkRunner.audit_dataset()` and require `hcttn_compatible = true`.
  - Require the exact canonical `23D` state, `12D` action, and `21D ContactToken` v1.1.0 contract across `N in {3, 4, 5}`.
  - **Do not** fabricate contact labels or adapt incompatible actions via padding or truncation.
- **Track 3 — `GR00T-G1`:**
  - Local HDF5 acquisition is a separate prerequisite gate (`0` `.h5` files currently on disk; loader/manifest alone does not mean acquired).
  - Verify actual HDF5 availability, pinned source revision (`a78f30b2c89d81d227448378d3885e7836171ef9`), license (`CC-BY-4.0`), file hashes, modality availability, 29-DoF joint / 26D action contracts, and 30 Hz RGB vs. 100 Hz proprioception timestamp alignment.
  - Keep this track explicitly **visual-kinematic** while tactile and wrist F/T remain absent.

---

## 4. Track-Specific P64.2 Evaluator Mapping

- **Track 1 (`HCTT-256`):** `HCTTReadOnlyEvaluator` (`Research-002/src/world_model_vnext/evaluator.py`), which accepts `HCTTWorldModel`.
- **Track 2 (`HCTT-N`):** `HCTTNReadOnlyEvaluator` (`Research-002/src/world_model_vnext/hctt_n_evaluator.py`), which accepts `HCTTNWorldModel`.
- **Track 3 (`GR00T-G1`):** A separate **visual-kinematic evaluator** must be specified and implemented in a later authorized phase. **Never** assign `HCTTNReadOnlyEvaluator` to `GR00T-G1`.

The **P63.4** decision must explicitly select both the active research track and its corresponding evaluator.
