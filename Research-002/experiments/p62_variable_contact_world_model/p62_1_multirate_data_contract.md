# HOROS PROBE-1 — Multi-Rate Physical Data Contract
## Sampling Hierarchy, Temporal Alignment & Causal Envelope Guarantees

### 1. Sampling Rate Hierarchy

| Rate Domain | Frequency | Period $\Delta t$ | Purpose | Primary Signals |
| :--- | :--- | :--- | :--- | :--- |
| **Physics Simulation** | $1000\text{ Hz}$ | $1.0\text{ ms}$ | Rigid body integration, penalty contact | $F_n, \mathbf{F}_s, \mathbf{v}_{\text{slip}}, \delta$ |
| **Reflexive Controller** | $200\text{ Hz}$ | $5.0\text{ ms}$ | High-rate tactile balancing & reflex loop | Commanded delta pose, impedance gains |
| **World Model (HCTT)** | $100\text{ Hz}$ | $10.0\text{ ms}$ | Physical consequence prediction & planning | Contact tokens, state residuals, net wrench |

### 2. Causal Resampling & Peak Force Preservation

Conventional downsampling (decimating every $K$-th sample) misses sharp contact transients such as impact spikes or sudden micro-slips occurring within the 10 ms window.

The HCTT-N Multi-Rate Adapter enforces causal envelope windowing:
1. **Instantaneous Endpoint**: $F(t) = F_{1\text{kHz}}(10 \cdot t)$
2. **Peak Envelope**:
   $$F_{\text{peak}}(t) = \max_{\tau \in [10(t-1), 10t]} F_{1\text{kHz}}(\tau)$$
3. **Slip Event Preservation**:
   $$\text{SlipOnset}(t) = \bigvee_{\tau \in [10(t-1), 10t]} \left( \|\mathbf{v}_{\text{slip}}(\tau)\| > v_{\text{threshold}} \right)$$

### 3. Verification of Zero Future Leakage

The contract enforces an empirical anti-causal leakage test:
$$\frac{\partial \mathbf{Y}_{\le t}}{\partial \mathbf{X}_{> t}} = 0$$
Any modification of future simulation states $\tau > t$ must yield bitwise identical downsampled outputs for all observations at or before step $t$.
