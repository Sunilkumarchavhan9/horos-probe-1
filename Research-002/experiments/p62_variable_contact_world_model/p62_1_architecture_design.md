# HOROS PROBE-1 — HCTT-N Architecture Design Document
## Permutation-Aware Variable-Contact Temporal Transformer

### 1. Architectural Overview

HCTT-N unifies three key components into a single coherent model:
1. **Permutation-Aware Contact Encoder**: Maps variable-count contact tokens into order-equivariant per-contact representations and an order-invariant pooled representation.
2. **Causal Temporal Transformer Backbone**: Processes fused history tokens ($T_{\text{hist}} = 10$) and proposed future action tokens ($H_{\text{fut}} \le 20$) with 1D Rotary Position Embeddings (RoPE).
3. **Decoupled 12-Head Physical Output Branch**: Decouples global kinematics/wrench and per-contact forces, slip, and stability parameters.

```
       [Raw Tactile & Kinematics]
                   │
         [Multi-Rate Adapter]  (1000 Hz -> 200 Hz -> 100 Hz, Causal Envelope)
                   │
         [Contact Tokenizer]   (18D non-privileged feature descriptor)
                   │
    ┌──────────────┴─────────────────────────┐
    ▼                                        ▼
[Equivariant Set Attention]       [Masked Invariant Pooling]
  (Per-Contact Tokens Z_i)         (Global Contact Context Z_pool)
    │                                        │
    │                              [Fuse State + Action]
    │                                        │
    │                           [Temporal Transformer Backbone]
    │                                (RoPE + Causal Attention)
    │                                        │
    └──────────────────┬─────────────────────┘
                       │
          [12 Physical Prediction Heads]
```

### 2. Permutation Equivariance & Invariance Formulation

Given $N$ contact tokens $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_N]^T \in \mathbb{R}^{N \times 18}$ and a permutation matrix $\mathbf{P} \in \{0, 1\}^{N \times N}$:
- **Equivariance**: The contact self-attention block contains no positional encodings:
  $$\mathbf{Z}(\mathbf{P}\mathbf{X}) = \mathbf{P} \mathbf{Z}(\mathbf{X})$$
- **Invariance**: The pooled global contact token uses masked average pooling:
  $$\mathbf{z}_{\text{pool}}(\mathbf{P}\mathbf{X}) = \frac{1}{\sum_i m_i} \sum_{i=1}^N m_i \mathbf{z}_i = \mathbf{z}_{\text{pool}}(\mathbf{X})$$

### 3. Dual Active Probing Pathways

- **Path 1 (Tangential Micro-Probing)**: Perturbs tangential force $\Delta \mathbf{F}_s$ while keeping $\|\mathbf{F}_s\| < \mu F_n$. Inferred outputs:
  $$\mu_i \approx \frac{\|\mathbf{F}_s\|}{0.85 F_n}, \quad k_c = \frac{\Delta F_s}{\Delta x}, \quad S_{\text{margin}} = 1.0 - \frac{\|\mathbf{F}_s\|}{\mu F_n}$$
- **Path 2 (Controlled Micro-Lift)**: Perturbs vertical load $\Delta F_z$. Inferred outputs:
  $$\hat{m} = \frac{\sum_{i=1}^N F_{zi}}{g + a_z}, \quad \alpha_i = \frac{F_{ni}}{\sum_k F_{nk}}, \quad \mathbf{I}_{\text{diag}} = \sum_{i=1}^N \alpha_i \hat{m} r_i^2$$
