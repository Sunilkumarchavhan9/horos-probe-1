# HOROS PROBE-1 — P63.0 Research Specification
## Variable-Contact World-Model Benchmark & Evaluation Readiness

**Document Identifier:** `HOROS-P1-R002-P63-SPEC-001`  
**Milestone:** `P63.0`  
**Model Target:** `HCTT-N` (`HCTTNWorldModel`, `Research-002/src/world_model_vnext/hctt_n.py`)  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## 1. Objective

P63.0 establishes the reproducible, non-privileged, fail-closed evaluation protocol for **HCTT-N** across variable contact topologies ($N \in \{3, 4, 5\}$), transient physical events, active physical system identification, and uncertainty/OOD calibration. P63.0 is strictly a benchmark design, evaluation contract, and software-verification milestone; **no model training or weight updates are authorized**.

---

## 2. Benchmark Scope: Five Integrated Tracks

### Track A — Variable Contact Topology
- Contact counts $N \in \{3, 4, 5\}$ with active contact masking (`contact_mask`).
- Dynamic contact making and breaking across temporal windows.
- Per-contact permutation equivariance error $< 10^{-5}$ across all equivariant heads (`contact_forces`, `contact_mode_probs`, `time_to_slip`, `contact_loss_prob`, `friction_estimates`, `compliance_estimates`).
- Global physical-state permutation invariance error $< 10^{-5}$ across all invariant heads (`delta_state`, `net_wrench`, `dynamic_mass`, `stability_margin`, `recovery_feasibility`, `trust_score`).

### Track B — Physical Dynamics Prediction
- Multi-horizon future-state and wrench prediction ($\hat{\Delta s}_{t+1:t+H}$, $\hat{w}_{t+1:t+H}$) over HCTT-vNext horizons $H \in \{1, 3, 5, 10, 20\}$ (100 Hz, 10 ms/step).
- Per-contact force and 5-class operational contact mode (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`) prediction; safety modes `Jamming` (5) and `Release` (6) tracked separately per Stage 3.7A.
- Mass, inertia, friction, and compliance coupling without privileged state leakage.

### Track C — Transient Event Prediction
- 100% capture of impact force peaks lasting $> 1\text{ ms}$ across the `1000 Hz -> 200 Hz -> 100 Hz` `MultiRateTemporalAdapter` pipeline.
- Incipient slip onset flag preservation and contact transition edge alignment with strict zero anti-causal leakage.

### Track D — System Identification
- **Friction ($\mu$):** Controlled tangential loading and sticking-to-incipient-slip transition continuity (`ActivePhysicalProbingEstimator.estimate_tangential_path`).
- **Mass ($m$):** Physically observable dynamic acceleration segments (proposed conditioning $|\ddot{x}| > 0.05\text{ m/s}^2$, flagged for sign-off).
- **Inertia ($I$):** Informative multi-axis angular excitation with condition-number gating.
- **Compliance ($k_c$):** Complete two-step measured deformation increments (or explicitly flagged `PRIOR_OR_FALLBACK` when commanded displacement is used); single-snapshot or partial-prior calls must remain `UNIDENTIFIABLE`.

### Track E — Uncertainty and OOD Generalization
- Mode probability calibration (ECE, Brier score) and conformal coverage at $1 - \alpha = 0.90$.
- Unseen friction (`OOD-LowMu`), unseen payload (`OOD-HighMass`), and nonstationary shifts (`Regime A` friction collapse, `Regime B` mass influx).
- OOD discrimination AUROC ($\ge 0.85$) and epistemic trust score (`trust_score`) ranking.

---

## 3. Preserved Quantitative Targets & Frozen Baselines

- **P62.1 Structural Invariants:** $N \in \{3, 4, 5\}$, permutation equivariance/invariance error $< 10^{-5}$, 100% $> 1\text{ ms}$ impact peak capture, strict zero anti-causal leakage, 12 decoupled physical heads, `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- **HCTT-vNext Locked Targets (`contracts.BENCHMARK_ACCEPTANCE_TARGETS`):**
  - Multi-horizon MSE reduction $\ge 40.0\%$ vs. frozen baseline $B3$.
  - Friction identification $R^2 \ge 0.60$.
  - Mass identification $R^2 \ge 0.60$.
  - Contact-mode Macro-F1 acceptance gate (see Section 4 decision matrix regarding `0.85` vs. `0.80 / 0.85` dual gate).
  - OOD discrimination AUROC $\ge 0.85$.
  - Conformal calibration coverage $\ge 90.0\%$.
- **Frozen Baselines:** $B1$ (Deterministic MLP), $B2$ (Probabilistic Gaussian MLP), $B3$ (5-Member Ensemble), $B4$ (Contact-Stratified Conformal WM) in `Research-002/checkpoints/phase3_4/`.

---

## 4. Unresolved Benchmark Decisions Matrix

No locked threshold is altered by P63.0. The following unresolved tensions between specifications are formally recorded for human sign-off:

| # | Decision Item | Option A (Locked / Earlier Spec) | Option B (Stage 3.7 / Broader Spec) | Current Disposition | Sign-Off Required |
|---|---|---|---|---|---|
| 1 | **Contact-Mode Macro-F1 Gate** | `0.85` single mandatory gate (`contracts.py`, `horos_vnext_locked_training_spec.md`) | `0.800` mandatory gate + `0.850` stretch target (`stage37_stage4_gate_matrix.md`, `stage37_statistical_analysis_plan.md`) | **UNRESOLVED (FLAGGED)** — `0.85` remains in `contracts.BENCHMARK_ACCEPTANCE_TARGETS` until human approval adopts `0.800 / 0.850`. | Yes — Research Lead |
| 2 | **Mass Identification Conditioning** | Unconditional `latent_mass_r2_min = 0.60` (`contracts.py`) | Condition mass $R^2 \ge 0.60$ on physically observable dynamic segments ($|\ddot{x}| > 0.05\text{ m/s}^2$) (`stage37_stage4_gate_matrix.md`) | **UNRESOLVED (FLAGGED)** — $|\ddot{x}| > 0.05\text{ m/s}^2$ recorded as proposed condition; requires formal sign-off before freezing. | Yes — Research Lead |
| 3 | **Prediction Horizons Reconciliation** | HCTT-vNext $H \in \{1, 3, 5, 10, 20\}$ at 100 Hz (`horos_vnext_locked_training_spec.md`, `HCTTNConfig.max_future_horizon = 20`) | Broader PROBE-1 benchmark $H \in \{10, 25, 50\}$ (`05-benchmark-design.md` Track 3) | **RECONCILED BY SCOPE** — HCTT-N core evaluation uses $H \in \{1, 3, 5, 10, 20\}$ (10–200 ms); $H \in \{25, 50\}$ (250–500 ms) applies only to closed-loop/broader humanoid rollout benchmarks (`53-p28` / `05-benchmark-design.md`). | Yes — Confirm scope boundary |
| 4 | **HCTT-N vs. Broader Humanoid Benchmark** | Variable-contact tactile-proprioceptive HCTT-N ($N \in \{3, 4, 5\}$, pure-Python sims + ATI Nano17 baseline) | Full-body Unitree G1/H1 RGB-D + locomotion + hardware twin (`05-benchmark-design.md`, External Gates E1–E4) | **SEPARATED BY EXTERNAL GATES E1–E4** — HCTT-N simulation benchmarks must never be reported as humanoid/hardware capability until External Gates E1–E4 pass. | Informational / Enforced |
