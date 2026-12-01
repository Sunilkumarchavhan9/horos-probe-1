# HOROS PROBE-1 — P63.0 Existing Benchmark Gap Audit

## 1. Completed Infrastructure Audited

- **HCTT-256 & HCTT-N Models:** `HCTTWorldModel` (`hctt.py`, frozen) and `HCTTNWorldModel` (`hctt_n.py`, 12 decoupled physical heads, variable $N \in \{3, 4, 5\}$ masking, causal RoPE decoder, Path 1 & Path 2 probing integration).
- **Physical Identifiability & Contact Geometry:** `ActivePhysicalProbingEstimator` (`active_probing.py`) and `ContactToken` (`contact_tokens.py`, schema v1.0.0 18D / v1.1.0 21D), hardened through P62.3, P62.3.1, and P62.3.2.
- **Multi-Rate Adapter:** `MultiRateTemporalAdapter` (`multi_rate_adapter.py`) bridging 1000 Hz -> 200 Hz -> 100 Hz with causal peak force and slip-event preservation.
- **Read-Only Evaluator & Security Guards:** `HCTTReadOnlyEvaluator` (`evaluator.py`), `DurableHoldoutLock` (`evaluation_lock.py`), `ed25519_manifest.py`, `ipc_filter.py`, and Stage 3.6 quarantine registry (`contracts.py`).
- **Frozen Baselines:** `Research-002/checkpoints/phase3_4/` (B1–B4) and `Research-002/experiments/stage3_production/` (1,000 scenarios) + `stage35_production/prelift_long/` (500 Prelift $T=40$ episodes).

## 2. Benchmark Gaps Discovered

1. **No HCTT-N Evaluator Harness:** `HCTTReadOnlyEvaluator` (`evaluator.py`) currently targets fixed-dimension `HCTTWorldModel` (`hctt.py`) and does not yet evaluate `HCTTNWorldModel`'s 12 variable-contact heads (`contact_forces`, `contact_mode_probs` per contact, `time_to_slip`, `contact_loss_prob`, `compliance_estimates`, `stability_margin`, `recovery_feasibility`, `trust_score`) across $N \in \{3, 4, 5\}$.
2. **Threshold & Horizon Divergences:** `contracts.BENCHMARK_ACCEPTANCE_TARGETS` locks `contact_mode_macro_f1_min = 0.85` and unconditional `latent_mass_r2_min = 0.60`, whereas Stage 3.7 SAP/Gate Matrix flags a `0.800 / 0.850` dual F1 gate and $|\ddot{x}| > 0.05\text{ m/s}^2$ conditioning for mass $R^2$. Meanwhile `05-benchmark-design.md` specifies $H \in \{10, 25, 50\}$ vs. HCTT-vNext $H \in \{1, 3, 5, 10, 20\}$.
3. **Unavailable External Datasets & Simulators:** Per `53-p28-world-model-evaluation-protocol.md` and workspace inspection, `GrootTeleopG1Dataset` HDF5 files, Isaac Sim 5.1 / Isaac Lab v2.3 / PhysX 5, and physical robot hardware are **not present** in the workspace.
4. **Compromised Stage 3.5 Holdout:** `stage35_production/final_holdout/` (120 episodes) is permanently quarantined (`COMPROMISED_PUBLIC_EXPOSURE`); no replacement private blind holdout ($N=240$) is authorized or generated (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`).
5. **Untrained HCTT-N Weights:** Both HCTT-256 and HCTT-N remain untrained (`TRAINING_PERMITTED = 0`); no empirical model accuracy claims can be made yet.
6. **Variable-Contact Dataset Coverage:** Existing Stage 3 / Stage 3.5 archives were generated for fixed task dimensions (`PegInHole` 15D, `CompliantPrelift` 23D) rather than variable $N \in \{3, 4, 5\}$ 21D `ContactToken` streams.
