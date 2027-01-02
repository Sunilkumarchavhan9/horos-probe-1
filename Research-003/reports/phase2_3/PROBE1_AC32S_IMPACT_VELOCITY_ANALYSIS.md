# HOROS PROBE-1 — AC.32S Impact Velocity Analysis

**Date:** 2027-01-01  
**Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`**  
**Source Artifact:** `Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json` (unmodified)

## 1. Finite-Difference Kinematics vs Reported Velocity & Force (`ep01`)
Computed independently from `peg_tip_position_m[2]`, `peg_tip_velocity_m_s[2]`, and `timestamp_ns` (`dt = 0.0100 s`):

### Spike 1 — `496.850404 N` (Step `212`, Sim `1065`, `+Z`)
| Step | `dt` (s) | `z` (m) | `dz` (m) | `dz/dt` (m/s) | Reported `vz` (m/s) | `az` (m/s²) | `fz` (N) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `208` | `0.0100` | `0.038221` | `-0.001079` | `-0.107921` | `-0.105824` | `+0.339` | `0.0000` |
| `209` | `0.0100` | `0.037176` | `-0.001045` | `-0.104463` | `-0.102387` | `+0.344` | `0.0000` |
| `210` | `0.0100` | `0.036166` | `-0.001010` | `-0.101043` | **`-0.098906`** | `+0.348` | `0.0000` |
| `211` | `0.0100` | `0.035355` | `-0.000811` | `-0.081060` | **`-0.000795`** | **`+9.811`** | `0.0000` |
| `212` | `0.0100` | `0.035419` | `+0.000064` | `+0.006360` | `+0.011793` | `+1.259` | **`496.8504`** |
| `213` | `0.0100` | `0.035558` | `+0.000139` | `+0.013850` | `+0.016022` | `+0.423` | `0.0000` |

### Spike 2 — `52.165146 N` (Step `239`, Sim `1200`)
| Step | `z` (m) | `dz/dt` (m/s) | Reported `vz` (m/s) | `az` (m/s²) | `fz` (N) | Norm (N) |
|---:|---:|---:|---:|---:|---:|---:|
| `237` | `0.035348` | `-0.038649` | **`-0.039473`** | `-0.293` | `0.0000` | `0.0000` |
| `238` | `0.035020` | `-0.032765` | `-0.000083` | **`+3.939`** | `0.0000` | `0.0000` |
| `239` | `0.035018` | `-0.000265` | `+0.000043` | `+0.013` | `40.9917` | **`52.1651`** |
| `240` | `0.035016` | `-0.000205` | `+0.000068` | `+0.003` | `4.5931` | `4.5932` |

### Spike 3 — `38.336617 N` (Step `386`, Sim `1935`)
| Step | `z` (m) | `dz/dt` (m/s) | Reported `vz` (m/s) | `az` (m/s²) | `fz` (N) | Norm (N) |
|---:|---:|---:|---:|---:|---:|---:|
| `384` | `0.035032` | `-0.021781` | **`-0.022908`** | `-0.341` | `0.0000` | `0.0000` |
| `385` | `0.034846` | `-0.018543` | `-0.000670` | **`+2.224`** | `0.0000` | `0.0000` |
| `386` | `0.034846` | `-0.000034` | `-0.000340` | `+0.033` | `38.3252` | **`38.3366`** |
| `387` | `0.034846` | `-0.000021` | `-0.000060` | `+0.028` | `5.8591` | `5.8609` |

## 2. Key Conclusions (Strictly Evidence-Bounded)
1. **Finite-difference agreement:** Before every impact, `dz/dt` matches reported `vz` closely (`-0.101` vs `-0.099 m/s`, `-0.039` vs `-0.039 m/s`, `-0.022` vs `-0.023 m/s`).
2. **1-frame (`10 ms`) force-report lag in `v1.0`:** In all three events, `vz` dropped to `~0 m/s` on the frame *before* the nonzero force appeared (`211`, `238`, `385`). This confirms `100 Hz` decimation cannot observe exact contact onset or intra-step peak force.
3. **Consistency vs causality:** All three spikes are strongly **consistent** with rigid-body rim-impact dynamics whose peak `+Z` reaction increases with pre-impact downward speed. However, causal proof (and single-wall vs multi-wall decomposition) requires a `500 Hz` live contact run using `v1.1` `substep_contact_forces`.
