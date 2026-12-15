# HOROS PROBE-1 — Model Architecture Design

**Implementation:** `Research-003/src/probe1_3d/probe1_pytorch_world_model.py` (`Probe1ModelConfig`, `Probe1PyTorchWorldModel`)  
**Interface Compatibility:** Implements `WorldModelProtocol` (`WorldModelInput` -> `WorldModelPrediction`) from `world_model_interface.py`.

---

## 1. Architecture Family Comparison

| Architecture Family | Strengths | Weaknesses | Compute & Data Fit | Generalization Limits |
|---|---|---|---|---|
| **Persistence Zero-Delta** | Zero parameters, exact trivial baseline | Cannot model action/contact dynamics | None | Fails on all non-static steps |
| **Residual MLP** (`residual_mlp`) | Fast, low variance on short windows | Fixed flattened history `k * h`, no variable-length inductive bias | Very low CPU/GPU | Weak long-horizon extrapolation |
| **GRU Dynamics** (`gru`, **Primary Baseline**) | Causal recurrence, compact state, strong on 20–100 Hz proprioceptive/contact sequences | Sequential step bottleneck at very long `k` | Low–medium (1× GPU) | Drift over long open-loop rollouts (`H > 20`) |
| **Transformer Encoder** (`transformer`, **Scaling Candidate**) | Parallel sequence encoding, attention over multi-modal tokens | Higher data requirement, quadratic in sequence length | Medium–high (DDP-ready) | Overfits small datasets without regularization |
| **Latent RSSM / Multimodal 3D** (Long-term) | Combines RGB-D/point-cloud + proprioception in compact latent dynamics | Complex KL/reconstruction balancing, requires verified RGB-D | High (multi-GPU Modal) | Requires diverse visual/physical domain coverage |

---

## 2. Selected Progression
1. **Simple Baseline:** `PersistenceZeroDeltaBaseline` + `residual_mlp` (`Probe1ModelConfig(architecture="residual_mlp")`).
2. **Primary Research Architecture (v0.1):** `Probe1PyTorchWorldModel(architecture="gru")` with residual state-delta prediction ($\hat{s}_{t+h} = s_t + \Delta_\theta$), strictly positive Gaussian std head ($\sigma_\theta = \text{softplus}(\cdot) + \epsilon$), 5-way contact-mode logits (`operational_mode` 0..4), and failure-probability logit head.
3. **Longer-Term Scaling Direction:** `architecture="transformer"` + multimodal RGB-D/point-cloud encoder tokens once Brev Operation B/C datasets are collected.

---

## 3. Training Objectives
- **State Transition Loss (Gaussian NLL):** $\mathcal{L}_{\text{state}} = \frac{1}{2}\left(\log \sigma_\theta^2 + \frac{(s - \mu_\theta)^2}{\sigma_\theta^2}\right)$, jointly supervising position, orientation, and velocity targets with heteroscedastic uncertainty.
- **Contact-Mode Loss:** Cross-entropy over `operational_mode` ($0\dots4$) when mode labels are present.
- **Failure Classification Loss:** Binary cross-entropy with logits (`BCEWithLogitsLoss`) **only** when failure labels exist.
- **Future Recovery Objective (Deferred):** Offline/RL recovery policy optimization conditioned on world-model failure risk $\hat{p}_{\text{fail}}$ once recovery-labelled episodes exist.
