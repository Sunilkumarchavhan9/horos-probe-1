# HOROS PROBE-1 — HCTT-256 15D Input & Action Compatibility Audit

**Audited Sources:**
- `Research-002/src/environment/peg_in_hole_env.py`
- `Research-002/src/selection_aware/counterfactual_rollout.py`
- `Research-002/src/integrated/phase34_pipeline.py`
- `Research-002/experiments/stage3_production/` (`val` `peg_in_hole` `.npz`)
- `Research-003/src/probe1_3d/hctt_adapter.py` (`HCTT15DNonPrivilegedAdapter`)

---

## 1. Exact Original HCTT-256 `peg_in_hole` Contract

Inspection of `PegInHoleEnv` and Stage 3 `val` `peg_in_hole` episodes (`27000cd0a62a...`) confirms:
- `[0:3]` **Peg-tip position** relative to hole center in **mm** (`z_init ~ 15.5 mm`).
- `[3:6]` **Peg-tip linear velocity** in **mm/s**.
- `[6:9]` **Peg orientation** `[roll, pitch, yaw]` in **degrees** (`deg`).
- `[9:15]` **Six-axis wrench** `[Fx, Fy, Fz, Tx, Ty, Tz]` in **N, N·m**.
- **Original Action Contract:** `[dx, dy, dz, droll, dpitch, dyaw]` in **mm and deg** per step (`PegInHoleEnv` defaults to `dt = 0.02 s` / `50 Hz`, `stage3_production` `env_metadata` logs `dt_s = 0.01 s` / `100 Hz`).

## 2. Phase 0.2.1 Adapter Transformations Implemented

`HCTT15DNonPrivilegedAdapter` resolves all Phase 0.2 semantic mismatches without touching privileged simulator ground truth:
1. Applies rigid flange-to-peg-tip transform $T_{\text{ee}}^{\text{peg}}$ (`z = +0.060 m`) to observable `ee_pose_se3` from Franka Panda FK and expresses it in `nominal_hole_pose_se3` (`mm`).
2. Computes peg-tip linear velocity $v_{\text{peg}} = v_{\text{ee}} + \omega_{\text{ee}} \times r_{\text{ee}\to\text{peg}}$ in the hole frame (`mm/s`).
3. Converts relative `SO(3)` rotation to Euler XYZ **degrees**.
4. Transforms wrist wrench into the hole/peg-tip frame with moment-arm $\tau_{\text{peg}} = R(\tau_{\text{ee}} - r_{\text{ee}\to\text{peg}} \times F_{\text{ee}})$.
5. Provides `convert_action_100hz_m_rad_to_hctt_mm_deg()` for `[m, rad] -> [mm, deg]` unit conversion.

## 3. Compatibility Verdict

- **State & Wrench Representation:** **MATHEMATICALLY_ADAPTED** (verified by unit tests including $\omega \times r$, moment-arm wrench, and $\pm 90^\circ$ pitch singularity).
- **Full Benchmark v0.1 Checkpoint Compatibility:** **`INCOMPATIBLE_REFERENCE_FOR_VARYING_MASS_AND_RGBD`** — Frozen HCTT-256 Exp 3B was trained on constant-mass (`0.35 kg`) `peg_in_hole` trajectories with peg-centered `[mm, deg]` actions and zero RGB-D inputs. It is retained strictly as a **frozen 1D reference** (not a drop-in 3D/varying-mass baseline).
