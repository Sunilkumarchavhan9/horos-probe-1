# HOROS PROBE-1 — P63.4.1 HCTT-N 12D Action Contract Review (D-06)

**Contract Status:** **`NOT_FROZEN`** (`PENDING_HUMAN_SIGN_OFF` — `HCTT-N` remains **`BLOCKED`**)

## 1. Resolving Channels 6–10 (A2)

- **Selected Physical Quantity (Uniform Across All 5 Slots):** **Normal preload force target $F_{N,\text{cmd},i}$ in Newtons ($\text{N}$)** (rejecting displacement mixing).
- **Physical Justification:** `CompliantPreLiftContactEnv` regulates normal preload (`12–20 N`), and Path 1/Path 2 active probing (`active_probing.py`) relies on controlled normal-force regulation to prevent slip or crush across unknown object compliance.
- **Contract Specification:**
  - **Actuator interpretation:** Desired inward normal contact force at finger slot $i \in \{0, 1, 2, 3, 4\}$.
  - **Control limits & saturation:** $[0.0, 25.0]\text{ N}$ (hard-saturated at actuator level).
  - **Normalization:** $u_i = \frac{F_{N,\text{cmd},i}}{12.5} - 1.0 \in [-1.0, +1.0]$.
  - **Sign convention:** Positive physical force ($F_N > 0$) = compressive inward normal load onto the object surface.
  - **Sampling interval:** $100\text{ Hz}$ ($\Delta t = 0.01\text{ s}$).
  - **Inactive-slot behavior:** Slots with `contact_mask[:, i] == False` MUST be masked to `0.0` (zero physical preload command).

## 2. Resolving Channel 11 (A3)

- **Selected Command:** **Tangential micro-probe velocity $\dot{\delta}_{\text{probe}}$ in $\text{mm/s}$** (rejecting redundant "grip squeeze" since Channels 6–10 already command per-slot normal preload).
- **Contract Specification:**
  - **Units & Frame:** $\text{mm/s}$ along the primary tangential loading axis $\hat{t}_1$ in `OBJECT_ORIGIN`.
  - **Limits & Normalization:** $[-10.0, +10.0]\text{ mm/s}$, normalized linearly to $[-1.0, +1.0]$.
  - **Sign convention:** Positive = $+\hat{t}_1$ tangential probe motion; negative = $-\hat{t}_1$ reversal.
  - **Actuator & Contact Loading Relationship:** Commands low-amplitude tangential excitation orthogonal to Channels 6–10 normal preload, directly driving Path 1 tangential shear/deformation increments for friction and compliance identification (`active_probing.py`).
- **Disposition:** Marked **`NOT_FROZEN` / `UNRESOLVED_EMBODIMENT_SIM`** until an embodied 12D simulator implements and validates these channels.
