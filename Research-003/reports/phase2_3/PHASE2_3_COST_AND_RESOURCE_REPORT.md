# HOROS PROBE-1 — Phase 2.3 Cost and Resource Report

- **Status:** `OWNER_APPROVAL_REQUIRED`
- **Actual Costs Incurred:** `\$0.00` (zero paid compute provisioned)

| Item | Estimate (USD) | Notes |
|---|---|---|
| One-time cold image build (`Dockerfile.isaaclab23`) | `~\$0.35` | CPU/build time; cached for subsequent runs |
| Modal `L40S 48 GB` GPU runtime (`~\$1.95/hr`, 15 min) | `~\$0.49` | Startup, scene load, actuator inspection, 5-step smoke test, shutdown |
| Persistent storage (`~26 GB` total cache + image layers) | `~\$0.15/mo` | Reuses `horos-probe1-kit-cache` and `horos-probe1-sim-outputs` |
| **Expected Total (first qualification)** | **`~\$0.84`** | Excluding monthly storage |
| **Actual Spent This Phase** | **`\$0.00`** | No Modal job launched |
