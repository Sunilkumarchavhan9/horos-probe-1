# P63.4.2 — HCTT-N Action Normalization & Contact-Mask Reconciliation

**Base Commit:** `9fbe905` (`origin/main`)  
**Prior Review:** `Research-002/experiments/p63_4_1_review_and_qualification/p63_4_1_hcttn_action_contract_review.md`  
**Contract Status:** `NOT_FROZEN` (`HCTT-N` remains **BLOCKED**)  
**Governance:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`

---

## 1. Identified Inconsistency in P63.4.1

In P63.4.1 (`p63_4_1_hcttn_action_contract_review.md`), Channels `6..10` (normal preload force commands $F_{N,\text{cmd},i}$ for contact slots $i \in \{0,\dots,4\}$) had a mathematical ambiguity between:

1. **Physical command range:** $[0.0,\; 25.0]\text{ N}$ (non-negative normal preload force).
2. **Signed normalization formula:** $u_i = F_{N,\text{cmd},i} / 12.5 - 1.0 \in [-1.0,\; +1.0]$, under which:
   - $F_{N,\text{cmd},i} = 0.0\text{ N} \implies u_i = -1.0$
   - $F_{N,\text{cmd},i} = 12.5\text{ N} \implies u_i = 0.0$
   - $F_{N,\text{cmd},i} = 25.0\text{ N} \implies u_i = +1.0$
3. **Inactive-slot rule:** "inactive slots masked to `0.0`."

**Why this was inconsistent:** Under $u_i \in [-1.0, +1.0]$, setting an inactive slot to $u_i = 0.0$ collides with the midpoint force $F_{N,\text{cmd},i} = 12.5\text{ N}$. Without an explicit ordering between `contact_mask` suppression and inverse decoding, an unmasked inverse decoder $12.5 \cdot (u_i + 1.0)$ maps an inactive slot ($0.0$) to **$12.5\text{ N}$** instead of **$0.0\text{ N}$**.

---

## 2. Reconciled Contract Specification (Channels 6–11)

### 2.1 Recommended Primary Formulation for Channels 6–10 (`[0.0, 1.0]` Unit-Interval Preload)

Because normal preload forces are physically non-negative ($F_{N,\text{cmd},i} \in [0.0, 25.0]\text{ N}$), the clean, physically consistent normalization is **`[0.0, 1.0]`**:

- **Forward normalization (active slot $m_i = 1$):**
  $$u_i = \text{clip}\!\left(\frac{F_{N,\text{cmd},i}}{25.0},\; 0.0,\; 1.0\right) \in [0.0,\; 1.0]$$
- **Inactive-slot masking ($m_i = 0$):**
  $$u_i = 0.0 \quad \text{when } m_i = 0$$
- **Inverse physical command mapping:**
  $$\hat{F}_{N,\text{cmd},i} = m_i \cdot 25.0 \cdot \text{clip}(u_i,\; 0.0,\; 1.0) \in [0.0,\; 25.0]\text{ N}$$

Under this `[0.0, 1.0]` mapping, $u_i = 0.0$ unambiguously represents $0.0\text{ N}$ both for an active zero-preload command and for a masked inactive contact slot ($m_i = 0$).

### 2.2 Alternative Signed `[-1.0, +1.0]` Mapping (Only If Symmetric Bounded Range Is Required)

If a downstream network interface strictly requires all action channels to share $[-1.0, +1.0]$, `contact_mask` suppression MUST be defined relative to both encoding and decoding:

- **Forward normalization:**
  $$u_i = \begin{cases} \text{clip}\!\left(\dfrac{F_{N,\text{cmd},i}}{12.5} - 1.0,\; -1.0,\; +1.0\right), & m_i = 1 \\[6pt] 0.0, & m_i = 0 \end{cases}$$
- **Inverse physical command mapping (mask applied AFTER/WITH inverse):**
  $$\hat{F}_{N,\text{cmd},i} = m_i \cdot 12.5 \cdot \big(\text{clip}(u_i,\; -1.0,\; +1.0) + 1.0\big)$$

Here, **masking occurs at input encoding (`u_i = 0.0` when `m_i = 0`) AND `contact_mask` zeroing MUST be re-applied to the decoded physical force** so that $m_i = 0 \implies \hat{F}_{N,\text{cmd},i} = 0.0\text{ N}$ (never $12.5\text{ N}$).

### 2.3 Channel 11 (`v_z_cmd`, Gripper Vertical Velocity)

Channel 11 remains signed and symmetric around zero:

- **Physical range:** $v_{z,\text{cmd}} \in [-10.0,\; +10.0]\text{ mm/s}$
- **Forward normalization:** $u_{11} = \text{clip}(v_{z,\text{cmd}} / 10.0,\; -1.0,\; +1.0) \in [-1.0,\; +1.0]$
- **Inverse physical mapping:** $\hat{v}_{z,\text{cmd}} = 10.0 \cdot \text{clip}(u_{11},\; -1.0,\; +1.0)\text{ mm/s}$

---

## 3. Freeze & Track Status

| Item | Status | Notes |
|---|---|---|
| Channels 6–10 preferred normalization | `[0.0, 1.0]` (mask-consistent at `0.0 N`) | Alternative `[-1, +1]` requires post-inverse `contact_mask` multiplication |
| Channel 11 normalization | `[-1.0, +1.0]` (`10.0 mm/s` scale) | Symmetric signed velocity |
| HCTT-N Action Contract | **`NOT_FROZEN`** | Candidate specification only; no dataset or adapter implements it |
| HCTT-N Track | **`BLOCKED`** | Remains blocked pending dedicated variable-$N$ dataset generation and adapter sign-off |
