# HOROS PROBE-1 — AC.32R Historical Force Spike Forensic Report

**Date:** 2027-01-01  
**Original Artifact Analyzed:** `Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json` (unmodified)  
**Comparison Artifact:** `ac31_contact_diagnostic_payload.json` (`1,462,969 B`, unmodified)  
**Status:** `READY_FOR_OWNER_DECISIONS`

## 1. Provenance of Historical `ep01`
- **Schema:** `probe1_p23p_single_episode_v1.0`
- **Controller commit:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (legacy V1)
- **Episode config:** `cfg_nominal_approach_01_m350_mu45` (`peg_mass_kg = 0.35`, `static_friction = 0.45`, `dynamic_friction = 0.38`, `hole_offset_xy_m = [-0.0074, -0.01173]`, `physics_dt_s = 0.002 s` / `500 Hz`, `decimation = 5`, `control_hz = 100 Hz`)
- **Sensor limitations:** `substep_contact_forces` is **absent** in `v1.0`. Forces are sampled only once per 5 physics substeps (`100 Hz`) and contain no per-wall filter breakdown (`per_filter_vectors_n` / `per_filter_norms_n` unavailable).

## 2. Independent Raw-Frame Sequence Around All Three Spikes

### Spike 1 — `496.850404 N` (Control Step `212`, Sim Step `1065`)
| Step | Sim Step | Stage | `peg_tip_z` (m) | `vz` (m/s) | Force `[fx, fy, fz]` (N) | Interpretation |
|---:|---:|---|---:|---:|---|---|
| `209` | `1050` | `approach` | `0.037176` | `-0.102387` | `[0.0, 0.0, 0.0]` | Fast downward approach |
| `210` | `1055` | `approach` | `0.036166` | **`-0.098906`** | `[0.0, 0.0, 0.0]` | Still moving downward at **~10 cm/s** |
| `211` | `1060` | `approach` | `0.035355` | **`-0.000795`** | `[0.0, 0.0, 0.0]` | **Impact arrested between substeps 1055–1060!** |
| `212` | `1065` | `recovery` | `0.035419` | **`+0.011793`** | **`[0.0091, 0.0350, 496.8504]`** | Peak `+Z` rim-impact reaction + upward rebound |
| `213` | `1070` | `recovery` | `0.035558` | `+0.016022` | `[0.0, 0.0, 0.0]` | Separated above rim |

### Spike 2 — `52.165146 N` (Control Step `239`, Sim Step `1200`)
| Step | Sim Step | Stage | `peg_tip_z` (m) | `vz` (m/s) | Force `[fx, fy, fz]` (N) |
|---:|---:|---|---:|---:|---|
| `237` | `1190` | `approach` | `0.035348` | **`-0.039473`** | `[0.0, 0.0, 0.0]` |
| `238` | `1195` | `approach` | `0.035020` | `-0.000083` | `[0.0, 0.0, 0.0]` |
| `239` | `1200` | `recovery` | `0.035018` | `+0.000043` | `[0.1105, -32.2625, 40.9917]` |
| `240` | `1205` | `recovery` | `0.035016` | `+0.000068` | `[0.0329, 0.0, 4.5931]` |
| `241` | `1210` | `recovery` | `0.035014` | `-0.000043` | `[0.0332, 0.0, 4.5110]` |
| `242` | `1215` | `recovery` | `0.035012` | `-0.000081` | `[0.0193, 0.0, 2.5526]` |

### Spike 3 — `38.336617 N` (Control Step `386`, Sim Step `1935`)
| Step | Sim Step | Stage | `peg_tip_z` (m) | `vz` (m/s) | Force `[fx, fy, fz]` (N) |
|---:|---:|---|---:|---:|---|
| `384` | `1925` | `alignment` | `0.035032` | **`-0.022908`** | `[0.0, 0.0, 0.0]` |
| `385` | `1930` | `alignment` | `0.034846` | `-0.000670` | `[0.0, 0.0, 0.0]` |
| `386` | `1935` | `recovery` | `0.034846` | `-0.000340` | `[0.9365, -0.0009, 38.3252]` |
| `387` | `1940` | `recovery` | `0.034846` | `-0.000060` | `[0.1443, -0.0001, 5.8591]` |
| `388` | `1945` | `recovery` | `0.034843` | `-0.000779` | `[0.0928, -0.0001, 3.7523]` |

## 3. Root-Cause Assessment (Evidence vs Hypotheses)
| Hypothesis | Verdict | Evidence |
|---|---|---|
| **Genuine rigid-body rim collision / impulse** | **Strongly supported** | All 3 spikes occur at `z = 0.0348–0.0354 m` (right at the `0.035 m` rim), with `+Z` reaction force monotonic in pre-impact downward velocity (`-0.0989 → 496.9 N`, `-0.0395 → 41.0 N`, `-0.0229 → 38.3 N`) and physically realistic settling decay on Spikes 2 & 3. |
| **100 Hz decimation aliasing / phase lag** | **Partially supported** | In all 3 events, `vz` dropped to `~0 m/s` on the frame *before* the nonzero force appeared (`211`, `238`, `385`), proving `100 Hz` misses intra-step contact onset and peak dynamics. |
| **Sensor-frame transformation error** | **Not supported** | Dominant force is `+Z` opposing downward motion (`-Z`), matching `world` frame convention. |
| **Torque saturation / velocity violation** | **Ruled out** | `torque_saturation = False` and `velocity_limit_violation = False` on all 3 spikes. |
| **Single-wall vs multi-wall summed load** | **Unverifiable from `ep01`** | `v1.0` lacks `per_filter_vectors_n` / `per_filter_norms_n`. |

## 4. Direct Consequence for AC.32
AC.32's default `descent_step_m = 0.0010 m` at `100 Hz` commands **`v_z = -0.10 m/s`**, matching `ep01` step 210 (`-0.098906 m/s`). Unless lowered before live execution, AC.32 should be expected to reproduce a high-amplitude impact spike exceeding the `25.0 N` abort limit immediately upon touching the rim.
