# HOROS PROBE-1 — AC.31 Contact Diagnostic Execution Report

**Date:** 2027-01-01  
**Job ID:** `phase23ac31-v21-contact-01` (`fc-01MB8CE3ZS2RP3Y0VTVRMYGRP9`, `task-3837`)  
**Repository / HEAD:** `Sunilkumarchavhan9/horos-probe-1` (`research/probe1-p23-live-isaac-qualification`) / `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Frozen Config SHA-256:** `c269b95a522ae0b5eb73f407f4e33277ffe1c4b79a4f7113ab4ba39ac2d02442`  
**Runtime / Cost:** **`55 s`** wall-clock (**`~$0.0351 USD`** est. at `$2.30/hr`; well below `$1.00` client-side guard)  
**Retries:** `0` | **Training:** `0` | **Persistence:** `0` | **Authorization Status:** **EXPIRED** after single run

## 1. Distinct Outcomes
| Outcome | Result | Evidence |
|---|---|---|
| **Simulator execution success** | **YES** | `NVIDIA L40S` (`45508 MiB`, Driver `620.70.10`, CUDA `true`, Vulkan ICD `true`), image `im-wL9XuJayzChwRHFFcTmd43`, `260/260` control steps, `1,300/1,300` physics substeps (`500 Hz`), `COMPLETE_APPROACH` |
| **`PAYLOAD_GENERATED`** | **YES** | `1,462,969 B` raw JSON (`probe1_p23p_single_episode_v1.1`, `260` frames, `1,300` substep entries) |
| **`ARTIFACT_RETURNED`** | **YES** | Returned via `modal_rpc_zlib_b64_v1` (`204,821 B` zlib-compressed; completely bypassed `20,000`-byte stdout cap) |
| **`ARTIFACT_INTEGRITY_VERIFIED`** | **YES** | Both SHA-256 digests independently verified: `compressed_sha256 = 17202fb1cabcaea8f10e643f9e0873fa9ee407622a311faf348cdf7fe605fbd9`, `payload_sha256 = fa2500934dcb852013d8cf428cf57ff2b72f0af544589dc9a51069d00df2a120`, `errors = []` |
| **`CONTACT_DETECTED`** | **NO** | `0 / 1,300` nonzero `500 Hz` samples (`peak = 0.0 N`, `integral = 0.0 N*s`) |
| **`FORCE_TELEMETRY_VALID`** | **PARTIAL** | All `1,300 / 1,300` substep records & 4 wall filters captured cleanly (`AVAILABLE`), physically consistent with no contact; response **under load** still untested |
| **`CONTACT_DIAGNOSTIC_ACCEPTED`** | **NO** *(no contact occurred)* | Peg stayed `>= 12.7 mm` above `z = 0.035 m` rim |

## 2. Live Scientific Measurements (All 260 Raw Frames Verified Locally)
- **Live FK vs Simulator agreement:** **`mean = 0.000000 m`, `max = 0.000001 m` (1 µm!)** — historical `ep00` `0.3454 m` discrepancy is **fully resolved** on live Isaac Sim 5.1.0.
- **Continuous peg orientation (`peg_axis_error_rad`):** `260 / 260` valid finite samples, `min = 0.000112 rad`, `max = 0.106401 rad`.
- **Post-step altitude error (`post_step_altitude_error_m`):** `260 / 260` valid finite samples, `min = 0.009969 m`, `max = 0.124354 m`.
- **Radial alignment error:** `init = 0.153657 m`, **`min = 0.000865 m`**, `final = 0.009138 m`.
- **Peg-tip altitude (`z`):** `init = 0.199354 m`, **`min = 0.047703 m`** (`step 211`), `final = 0.064364 m`.
- **Stage counts:** `{'approach': 210, 'alignment': 50}` — V2.1 never entered `contact` or `insertion`.
- **Why contact did not occur (smoking gun):** At steps `208`–`215`, `target_altitude_m = 0.075 m` (`approach_hover_clearance_m = 0.040 m` above the `0.035 m` rim). V2.1's altitude hold deliberately pulled the peg **upward** from `0.04770 m` toward `0.075 m`, ending at `0.064364 m` (`29.4 mm` above the rim).

## 3. Historical `ep01` `496.85 N` Anomaly
- **Remains unresolved:** because V2.1 held `target_altitude_m = 0.075 m` and never touched the `z = 0.035 m` rim, no live rim-impact force occurred during this run.

## 4. Shutdown Status
- `shutdown_mode = "SHUTDOWN_INCOMPLETE"`, `shutdown_timed_out = true` (`15.007 s`, `stop_duration_seconds = null`, `close_duration_seconds = null`, `returncode = 1`). Zero impact on the `260` captured frames or verified RPC artifact bundle.

## 5. Remaining Blockers & Next Milestone (Do NOT Start Automatically)
- To validate `force_matrix_w` **under actual load** and resolve the historical `ep01` `496.85 N` rim-impact spike, the next diagnostic needs a **deliberate contact-touch test** (either allowing V2.1 to complete `alignment` into `contact`/`insertion`, or a small owner-approved scripted vertical touch down to `z = 0.035 m`).
- Single-run authorization is now expired; zero additional jobs launched.
