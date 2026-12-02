# HOROS PROBE-1 — P63.3 Architecture Reconciliation

## 1. Diagnosing the Three Divergent Contracts

The repository currently contains three distinct model/dataset contracts that **cannot** be merged via zero-padding, truncation, or label fabrication:

1. **Track 1 — `HCTTWorldModel` (`hctt.py`, Stage 3.4/3.5 Locked Baseline):**
   - **Embodiment/Scope:** Fixed single-gripper `compliant_prelift` (23D state, 5D action, 6D resultant wrench) and `peg_in_hole` (15D state, 6D action, 6D resultant wrench) at 100 Hz.
   - **Status:** Fully implemented, `1,500` compatible simulated episodes (`stage3_production` + `prelift_long`) already exist on disk, frozen `B1`–`B4` checkpoints exist for comparison. Untrained (`TRAINING_PERMITTED = 0`).
2. **Track 2 — `HCTTNWorldModel` (`hctt_n.py`, P62.1–P63.2 Variable-Contact Core):**
   - **Embodiment/Scope:** Variable-topology dexterous hand (`N in {3, 4, 5}` contacts) using 21D `ContactToken` v1.1.0, 23D state, 12D action, Path 1/Path 2 active probing, and 12 physical heads (`inertia` unsupported).
   - **Status:** Fully implemented and software-verified on synthetic fixtures, **but 0 compatible episodes exist on disk** (`0 / 1,500` in P63.2.1 audit).
3. **Track 3 — `GrootTeleopG1Dataset` (`datasets/groot_teleop_g1.py`, Humanoid Visual-Kinematic Pretraining):**
   - **Embodiment/Scope:** Full Unitree G1 Humanoid (29-DoF joint pos/vel at 100 Hz, 26D arm+hand actions, 3x RGB at 30 Hz; **zero tactile/F-T**).
   - **Status:** Loader + manifest only (`0` local `.h5` episodes).

**Verdict:** These represent **three distinct model generations / embodiment scopes**, NOT an accidental bug that can be patched by adapter padding.

---

## 2. Canonical PROBE-1 Humanoid Physical World Model Architecture

To achieve the long-term PROBE-1 objective (predicting physical consequences of humanoid actions across body movement, 3D scene/objects, contact formation/forces, slip, and uncertainty), HOROS should adopt a **two-tier modular architecture** with strict explicit boundaries:

| Module | Role | Current Repository Status | Required Future Work |
|---|---|---|---|
| **1. Robot State Encoder** | Encodes joint positions/velocities + base pose/twist | Partial (`state_proj` for 23D/15D; 29-DoF in GR00T loader) | Unified humanoid proprioceptive + floating-base SE(3) encoder |
| **2. Action Encoder** | Encodes candidate action sequences with explicit embodiment spec | Split (`5D/6D` in `hctt.py`, `12D` in `hctt_n.py`, `26D` in GR00T) | Embodiment-tagged action projection (never zero-pad across embodiments) |
| **3. Temporal History Encoder** | Causal RoPE Transformer over `H_hist` unpadded steps | **Implemented** (`hctt.py`, `hctt_n.py` 6-layer RoPE, `d_model=256`) | Extend to multi-rate 30 Hz vision + 100 Hz proprio + 1000 Hz tactile alignment |
| **4. Contact Dynamics Model** | Permutation-equivariant/invariant contact encoder & mode/force heads | **Implemented** (`contact_encoder.py`, `hctt_n.py`, `contact_tokens.py`) | Ground with variable-contact (`N in {3,4,5}`) sim/hardware training data |
| **5. Physical Parameter Identification** | Friction, compliance, mass, and inertia estimation with identifiability gating | **Implemented** (`active_probing.py`, P62.3–P62.3.2); inertia head missing in `HCTTNWorldModel` | Add explicit `inertia` head to `HCTTNWorldModel` if required, or evaluate via Path 2 estimator |
| **6. Spatial / 3D Scene Encoder** | Encodes RGB-D / point clouds / 3D object & environment geometry | **Not Implemented** (spec only in `05-benchmark-design.md`) | Design RGB-D + 3D object-centric encoder (requires External Gates E1/E2) |
| **7. Action-Conditioned Future Dynamics Predictor** | Multi-horizon rollout (`delta_state`, `net_wrench`, `contact_forces`, object motion) | **Implemented for proprio-tactile** (`hctt.py`, `hctt_n.py`) | Add object-trajectory & bipedal balance heads for full humanoid track |
| **8. Uncertainty & Calibration Heads** | Aleatoric/epistemic uncertainty, `trust_score`, conformal calibration | **Implemented** (`hctt_n.py`, `evaluator.py`, `hctt_n_evaluator.py`, `B4`) | Calibrate on real post-training validation/calibration splits |

---

## 3. Recommended Execution Strategy

1. **Immediate Track Separation:**
   - **Track 1 (`HCTT-256` baseline, `hctt.py`):** Single-gripper contact-dynamics baseline compatible with existing `1,500` Stage 3/3.5 episodes; evaluated by `HCTTReadOnlyEvaluator`.
   - **Track 2 (`HCTT-N`, `hctt_n.py`):** Variable-contact (`N in {3, 4, 5}`) dynamics; requires genuine `12D/21D` data (`hcttn_compatible=True`) and is evaluated by `HCTTNReadOnlyEvaluator` (never fake compatibility with `5D/6D` archives).
2. **Track 3 — Humanoid Visual-Spatial World Model (`GR00T-G1` + Future 3D/Tactile Simulation):** Gate RGB-D + 29-DoF whole-body world modeling behind External Gates `E1` (local GR00T HDF5 acquisition, visual-kinematic only) and `E2` (Isaac Sim / PhysX 5 / MuJoCo tactile humanoid simulation), with a dedicated future visual-kinematic evaluator. None of Tracks 1–3 is an already completed full humanoid world model.
