# HOROS PROBE-1 — Modal vs. NVIDIA Brev Runtime Decision Report

- **Date:** 2026-12-28
- **Phase:** 2.3K
- **Branch:** `research/probe1-p23-live-isaac-qualification`

## 12-Dimension Comparison

| Dimension | Modal (`sunilkumarchavhan9`, `modal 1.7.1`) | NVIDIA Brev (Audit `2026-12-17`) | Evidence Class |
|---|---|---|---|
| **1. Runtime compatibility** | Isaac Sim `5.1.0.0` + Isaac Lab `0.54.2` (`v2.3.2`) + Franka scene + 25 substeps verified live | Native Linux (`6.8.0-aws`) + Docker verified; R580 physics-only **unverified** | Modal: **VERIFIED**; Brev: **UNVERIFIED** |
| **2. Graceful shutdown** | `SimulationApp.close()` hangs at `15.0s` under `4.19.0-gvisor` (handled via subprocess forced exit) | Not yet tested live with `AppLauncher` physics-only | Modal: **VERIFIED (HANG)**; Brev: **UNKNOWN** |
| **3. GPU VRAM** | `NVIDIA L40S` (`46,068 MB` / `45,508.6 MiB`) | AWS `g6e.2xlarge` `L40S` (`48 GB`) | Modal: **VERIFIED**; Brev: **DOCUMENTED** |
| **4. GPU availability** | Authenticated, available now (`0` running apps) | **WSL not installed on this Windows host**; `brev` CLI not installed | Modal: **VERIFIED**; Brev: **BLOCKED** |
| **5. Startup time** | `~5.5s` `AppLauncher` + `~1.7s` scene/25 steps (`~58s` total container wall-clock cached) | Unknown for cold/warm VM boot + Docker start | Modal: **VERIFIED**; Brev: **UNKNOWN** |
| **6. Hourly price** | `L40S $1.99/hr`, CPU `$0.0473/core-hr`, RAM `$0.0080/GiB-hr` (live `modal billing rates`) | `$2.69/hr` (per `2026-12-17` audit; live CLI unavailable) | Modal: **VERIFIED**; Brev: **ESTIMATE/STALE** |
| **7. Short diagnostic cost** | **`~\$0.04`** observed (`~60s` cached); `$0.2341` max under `360s` deadline | Unknown (minimum VM boot + teardown overhead) | Modal: **VERIFIED/EST**; Brev: **UNKNOWN** |
| **8. Storage** | Persistent volumes `horos-probe1-kit-cache` + `horos-probe1-sim-outputs` (`$0.09/GiB-mo`) | `~$0.12/GB/mo` (per `2026-12-17` audit) | Modal: **VERIFIED**; Brev: **ESTIMATE/STALE** |
| **9. Network access** | Outbound verified (PyPI, git, Modal volumes) | SSH/copy supported once CLI installed | Modal: **VERIFIED**; Brev: **DOCUMENTED** |
| **10. Isaac Sim support** | Physics-only verified live; RTX Hydra segfaults under gVisor | R580 pinnable for both physics-only & RTX (unverified) | Modal: **VERIFIED**; Brev: **UNVERIFIED** |
| **11. Operational reliability** | Bit-for-bit reproducible telemetry across Phase 2.3I & 2.3J | Native kernel avoids gVisor; requires VM lifecycle management | Modal: **VERIFIED**; Brev: **UNKNOWN** |
| **12. Suitability for episode collection** | Ready for physics-only episodes with explicit subprocess forced-exit accounting | Preferred long-term if RTX/RGB-D or graceful shutdown is required | Recommendation below |

## Recommendation
- **Primary (immediate physics-only diagnostics & episodes):** **Modal L40S** — verified live (`5/6` verdicts `true`, bit-for-bit reproducible `25/25` substeps, **`~\$0.04`** per run, authenticated today) using explicit, honestly labeled `BOUNDED_SHUTDOWN_FORCED_EXIT` inside the simulator subprocess.
- **Fallback / Long-term RGB-D & graceful-shutdown target:** **NVIDIA Brev (native Linux + R580)** once WSL is installed on this workstation (or run from an existing Linux host) and the `brev` CLI is installed and authenticated.
