# HOROS PROBE-1 — Locked Research Direction
## Adaptive, Action-Conditioned 3D Physical World Model for Humanoid and Dexterous Robotics

**Decision date:** 2026-12-17  
**Status:** LOCKED RESEARCH DIRECTION — design and roadmap approved; implementation and compute remain separately gated  
**Program:** HOROS PROBE-1, Research-003 — Frontier 3D Physical World Model

---

## 1. Decision

HOROS PROBE-1 remains a frontier, action-conditioned physical world model and simulation/training research program for **humanoid robots and dexterous robotic arms/hands**.

We are **not replacing** the existing PROBE-1 mission. We are retaining its core capabilities and adding one central research capability:

> **PROBE-1 must learn and update its understanding of changing physical dynamics while a robot interacts with the world, then use that updated understanding to predict, evaluate, and correct subsequent actions.**

The research direction is:

**Adaptive Physical World Modeling under Changing Dynamics and Contact-Rich Distribution Shift.**

The research platform should let robotics teams represent and simulate robot embodiments; train, fine-tune, and evaluate robot policies/controllers and world-model candidates using simulator-grounded trajectories and carefully qualified model-generated rollouts; predict multi-step consequences of candidate actions; identify when predictions become unreliable; adapt to changed physical conditions; and support replanning and recovery.

This is a research objective and architecture direction. It is not a claim that all capabilities are already implemented or validated.

## 2. Core capabilities — retained

The following remain first-class PROBE-1 capabilities:

1. **Robot and environment simulation:** construct controllable physical environments with articulated robot embodiments, objects, fixtures, contact, and physical parameters.
2. **Robot-policy and world-model training:** train, fine-tune, and evaluate robot policies/controllers in simulation, and train/compare action-conditioned world-model candidates using governed simulator and recorded trajectories. Keep the learned policy/controller and predictive world model as separate components. Model-generated rollouts are synthetic, uncertainty-qualified training data—not ground truth—and policies trained with them must still be validated in the physics simulator.
3. **Future prediction:** predict multi-step robot, object, scene, and contact outcomes under proposed action sequences.
4. **Candidate-action evaluation:** roll out alternative action sequences in the learned model and estimate task progress, physical consequences, and risk.
5. **Mistake detection and correction:** compare predictions against subsequent observations, identify divergence, and support replanning or recovery.
6. **Embodiment-aware physical representation:** represent robot morphology, kinematics, actuators, objects, contacts, and environment state in a form that can eventually support multiple robot embodiments.

The model predicts physical consequences. A separate planner/controller consumes those predictions to choose and execute actions. PROBE-1 may provide candidate next actions and recovery recommendations through that planning interface, but model prediction, action selection, and low-level control must remain explicitly separable and independently testable.

### Complete end-to-end robot intelligence loop — required system behavior

PROBE-1 must ultimately support the following connected loop for humanoid robots and dexterous arms/hands. These are system-level capabilities, not seven unrelated optional features:

1. **Understand the robot and physical scene.** Build and maintain an embodiment-aware representation of the robot's morphology, links, joints, kinematics, available actuator state/limits, and current configuration, together with the surrounding scene, object geometry, surfaces, materials, contact relationships, and relevant physical context. Fuse the sensor modalities that are actually available and calibrated. Track uncertainty and explicitly mark unobserved or unsupported quantities.
2. **Simulate candidate actions and predict consequences.** Given the current robot/scene state and candidate action sequences, roll out possible futures in the simulator and learned world model. Predict multi-step robot and object motion, contact transitions, forces where supported, task outcomes, and uncertainty. Support both controlled simulation/training workflows and inference-time candidate-action evaluation.
3. **Detect prediction-versus-reality mismatch.** After an action is executed and new observations arrive, align the observations with the prior prediction and quantify residuals. Detect when the observed trajectory, contact event, force, or task outcome differs materially from what the model predicted. Distinguish likely physical change from sensing, timing, calibration, and execution faults where evidence allows.
4. **Identify what changed.** Infer the most likely changed physical or operational factors from available evidence: object/payload mass or center of mass, friction/traction, compliance/stiffness/damping, geometry/clearance, support surface, contact state, external disturbance, or robot/actuator response. Report uncertainty and ambiguity; do not assert a uniquely identified cause when observations cannot distinguish alternatives.
5. **Update physical understanding without full retraining.** Adapt a bounded physical-context or latent-dynamics representation so subsequent predictions reflect the newly observed conditions. Preserve model weights/checkpoints by default in the first implementation; log updates, constrain their magnitude, support reset/rollback, and test retention. Full-model online weight updates are a later research option, not a prerequisite for the first demonstration.
6. **Evaluate alternatives and support next-action/recovery selection.** Re-roll candidate action sequences using the updated representation, compare predicted task progress and risk, and expose the best-supported alternatives to a separate planner/controller. Include recovery candidates when the task has failed or is at risk. The world model predicts outcomes; the planner/controller owns action selection and execution.
7. **Verify the correction.** Compare the executed corrective action's predicted result with the new observed result. Determine whether the task recovered, whether the physical mismatch decreased, and whether safety/task constraints were respected. Record the result as a governed trajectory with prediction, adaptation, planning, and execution provenance.

The loop must be closed: a predicted future is not considered a successful correction until an action has been executed and its outcome verified. The first implementation may validate the complete loop in simulation before any real-robot claim.


## 3. Added differentiator — continuous physical adaptation

A robot's physical operating conditions can change after training. PROBE-1 must recognize and adapt to such changes rather than silently trusting a stale model.

The added capability has six linked steps:

### 3.1 Predict
Predict future physical states, object motion, contact transitions, forces/wrenches, and task-relevant outcomes under candidate action sequences.

### 3.2 Detect prediction mismatch
Compare predicted outcomes with new observations. Measure residuals and detect when the current model no longer explains the observed dynamics. Distinguish physical-model mismatch from sensor noise, timing errors, and ordinary stochastic variation where the data permits.

### 3.3 Identify what changed
Estimate changes in latent physical context, including applicable quantities such as:
- object or payload mass and center of mass;
- surface friction and available traction;
- contact stiffness, compliance, and damping;
- object geometry, clearance, and contact location;
- support-surface conditions;
- external disturbances;
- actuator response, delay, or saturation.

Not every variable must be estimated in the first experiment. Each estimated quantity requires an explicit observability and ground-truth contract.

### 3.4 Adapt
Update a compact, explicit representation of the current physical context/dynamics so subsequent predictions improve. The default first approach is **bounded context/latent adaptation**, not unrestricted online modification of the full model weights. Preserve the pre-adaptation model, log every update, define reset/rollback behavior, and test retention on reference conditions.

### 3.5 Replan and recover
Evaluate alternative action sequences using the updated model. Support safer next-action selection and recovery proposals when an action is predicted to fail or has already diverged. Recovery claims require labeled recovery trajectories and baseline comparisons.

### 3.6 Verify
After execution, compare the predicted and observed result. Record whether the model's adaptation and the planner's correction actually improved the physical outcome. Feed the verified transition into future training/evaluation data under dataset governance rules.

## 4. System boundary and conceptual architecture

The intended end-to-end loop is:

1. Robot embodiment + physical-scene understanding.
2. Candidate-action simulation and action-conditioned multi-step prediction.
3. Execution/observation alignment and prediction-versus-reality mismatch detection.
4. Physical-change identification with uncertainty and ambiguity reporting.
5. Bounded online physical-context adaptation without full-model retraining.
6. Updated candidate-action evaluation, planner/controller selection, and recovery execution.
7. Post-action verification, outcome assessment, and governed trajectory recording.

The seven steps form one closed operational cycle. The learned world model supplies physical predictions; the adaptation layer updates its current physical context; the planner/controller chooses and executes actions; and the verifier measures the actual result.

The world model must expose predictions and uncertainty; the shift/adaptation module must expose what changed and how confidently; the planner must expose why it selected a candidate action. These interfaces must be separately measurable.

### Required model outputs over the program's evolution

- Multi-horizon physical state and object/scene trajectories.
- Contact geometry and contact-mode probabilities.
- Contact force/wrench predictions when supported by sensors and labels.
- Physical-context estimates with uncertainty.
- Prediction residuals and shift indicators.
- Calibrated predictive uncertainty / risk estimates.
- Candidate-action outcome estimates for downstream planning.
- Explicit availability/status for outputs not yet implemented or supported by data.

## 5. Embodiment scope

PROBE-1 is for **humanoid robots and dexterous arms/hands**. The current Franka Panda peg-in-hole environment is the initial controlled benchmark and runtime/data-collection vehicle; it is not the final product boundary.

Use a staged expansion:

- **Stage A — current controlled arm benchmark:** continue the existing Franka Panda / peg-in-hole Research-003 path. Establish action-conditioned predictions, contact-aware outputs, uncertainty, and controlled physical changes.
- **Stage B — dexterous manipulation:** extend to multi-fingered hands and dexterous arms, including changing grasp contacts, slip, object compliance, regrasping, and recovery.
- **Stage C — humanoid whole-body interaction:** extend the embodiment representation and experiments to coupled locomotion/manipulation, balance, foot-ground contact, hand-object contact, payload shifts, and external disturbances.

A shared representation should account for morphology and embodiment-specific kinematics/dynamics without assuming that a Franka model transfers directly to a humanoid. Cross-embodiment transfer is a hypothesis to test, not an assumed capability.

## 6. Sensing and data direction

Retain the current causal observation/action/context data contract and extend it through versioned, backward-compatible adapters as evidence and runtime support become available.

Target modalities include:
- RGB and depth / RGB-D, point clouds, object and scene geometry;
- joint position, velocity, commanded action, and available actuator telemetry;
- force/torque and contact-wrench measurements;
- tactile/contact sensing for dexterous manipulation;
- IMU, foot-contact and ground-reaction signals for humanoid tasks;
- timestamps, calibration metadata, embodiment description, and physical-context metadata.

Do not mark a modality as supported merely because it appears in a design. The current Research-003 specification explicitly says wrench_6d and tactile_forces are not yet wired into the first pipeline. Their implementation and validation must be tracked as separate gates.

Where applicable, every episode should record:
- embodiment and robot configuration;
- initial and changed physical parameters;
- observation/action timestamps and synchronization quality;
- commanded and executed actions;
- predicted outcomes and uncertainty before execution;
- observed outcomes and residuals after execution;
- detected shift, inferred parameter change, and adaptation update;
- planner decision, recovery action, and final task outcome;
- split, seed, simulator/version, and artifact provenance.

## 7. Benchmark and scientific validation

The central test is not whether an adaptive model has a lower training loss. It is whether adaptation improves closed-loop task performance under held-out physical changes compared with a frozen model and simple identification/adaptation baselines.

Start with controlled, isolated shifts, then test combinations:
1. payload/object mass and center-of-mass changes;
2. friction / traction changes;
3. contact stiffness, compliance, and damping changes;
4. geometry and clearance changes;
5. external perturbations;
6. actuator response or latency changes, where the simulator and measurement contract support them;
7. combinations of previously unseen changes.

### Required evaluation dimensions

- Multi-step state, geometry, force, and contact prediction error.
- Time/steps required to detect a physical-model mismatch.
- Physical-parameter identification error and uncertainty.
- Prediction error before versus after adaptation.
- Closed-loop task success under held-out shifts.
- Recovery success and time/cost to recover.
- Uncertainty calibration, risk-coverage, and false-safe rate.
- Adaptation latency and compute cost.
- Retention/regression on unchanged reference environments.
- Cross-task and, later, cross-embodiment generalization.

Report frozen-model, simple parameter-estimation, non-adaptive learned-model, and adaptive-model baselines. Use held-out combinations to prevent the benchmark from becoming memorization of a known perturbation list.

## 8. Primary research hypothesis

**H1:** Under controlled, previously unseen changes to physical dynamics, a world model that detects prediction mismatch and performs bounded online physical-context adaptation will reduce post-adaptation multi-step prediction error and improve closed-loop task success relative to an otherwise identical frozen world model, while retaining performance on unchanged reference conditions.

Secondary hypotheses:
- Explicit physical-context estimation improves adaptation sample efficiency over an unstructured latent update.
- Calibrated uncertainty and mismatch detection reduce unsafe reliance on stale predictions.
- Adaptation plus candidate-action replanning improves recovery after contact-rich failures compared with prediction-only and reactive-only baselines.
- An embodiment-aware representation can support transfer across selected dexterous-arm and humanoid tasks after each embodiment is independently validated.

These hypotheses must be preregistered with metrics, baselines, splits, and stopping criteria before confirmatory experiments.

## 9. Execution sequence — add to the current work, do not restart it

1. **Preserve the current Research-003 runtime qualification and data/benchmark foundation.** Continue the existing qualification sequence under its separate approval. This direction does not authorize cloud provisioning, GPU execution, or spending.
2. **Audit what already exists.** Map every capability in this charter to code, tests, data, and evidence. Mark each as IMPLEMENTED_AND_TESTED, IMPLEMENTED_NOT_VALIDATED, SPECIFIED_ONLY, or NOT_IMPLEMENTED.
3. **Freeze the adaptive benchmark specification.** Define perturbation controls, ground-truth physical parameters, train/validation/test splits, episode metadata, baselines, and metrics before implementing the adaptive method.
4. **Establish a frozen world-model baseline.** Use the existing Research-003 action-conditioned model interface and current Franka environment. Do not modify frozen Research-002 HCTT-256 checkpoints.
5. **Implement mismatch detection and physical-context estimation as independently testable modules.** Start with a small set of identifiable changes such as payload mass and friction.
6. **Implement bounded context adaptation and compare it against frozen and simple system-identification baselines.** Include rollback, retention, calibration, and leakage tests.
7. **Connect candidate-action evaluation and recovery only after suitable prediction and recovery labels exist.** Keep planner and controller interfaces explicit.
8. **Expand to dexterous arms/hands, then humanoid whole-body tasks.** Do not claim cross-embodiment capability before held-out evaluation on the target embodiments.

## 10. Non-negotiable research and execution controls

- This charter locks the research direction; it does **not** authorize model training, cloud GPU provisioning, paid compute, or changes to existing budget/authorization controls.
- Preserve the active Research-003 runtime qualification path and its safety/budget gates. Do not bypass or weaken them to accelerate this research direction.
- Keep Research-002 frozen baselines/checkpoints reproducible and separate from Research-003 frontier-model experiments.
- Preserve causal timestamp rules, split isolation, provenance, and immutable evaluation artifacts.
- Distinguish implementation, simulation validation, and real-robot validation. Never describe one as evidence for another.
- Do not claim that competitors lack a capability without a current, specific prior-art review. The novelty claim must be the experimentally demonstrated combination and measurable benefit, not a broad unsupported assertion.
- Do not expand every modality or embodiment at once. Stage implementation according to runtime readiness, observability, data availability, and benchmark evidence.

## 11. Definition of success

PROBE-1 succeeds at this research direction when it can demonstrate, on a reproducible held-out benchmark, the complete seven-step loop:

1. represent the robot embodiment and surrounding physical scene with measured state and explicit uncertainty;
2. simulate candidate actions and predict multi-step physical consequences;
3. detect material divergence between predicted and observed outcomes;
4. identify supported changes in physical or operational conditions, with calibrated uncertainty;
5. improve subsequent predictions through bounded adaptation without retraining the full model;
6. use updated predictions to evaluate alternatives and support next-action/recovery selection; and
7. execute and verify that the corrective action improved the actual outcome.

The demonstration must also report retention on unchanged tasks and then progressively validate the same principles on dexterous and humanoid embodiments.

**Locked positioning:** HOROS PROBE-1 is an adaptive, action-conditioned 3D physical world model and simulation/training platform for humanoid robots and dexterous manipulators — predicting what will happen, detecting when its physical assumptions are wrong, adapting to the changed dynamics, and supporting better actions.
