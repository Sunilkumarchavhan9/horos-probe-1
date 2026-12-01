# HOROS PROBE-1 — P62.3.1 Review Findings Audit (PR #55)

## 1. Audit Summary

- **PR Audited:** `Sunilkumarchavhan9/horos-probe-1#55` (merged into `main` at `dee15ed25bcd76d3bb5774fc9cc190a6892396d6`)
- **Total CodeRabbit Findings:** 29 (11 actionable inline + 18 minor)
- **Fixed:** 29 / 29 (all 11 actionable and all 18 minor findings verified valid against `dee15ed` and resolved)
- **Skipped:** 0

## 2. Actionable Findings (11 / 11 Valid & Fixed)

| # | Location | Finding | Status | Verification & Resolution |
|---|---|---|---|---|
| **A1** | `active_probing.py:371` | Do not identify static friction after an intervening gross-slip sample (`[0, 0.02, 0.004]`). | Fixed | `identify_friction()` now requires an uninterrupted sticking segment immediately preceding candidate onset `first_inc`. |
| **A2** | `active_probing.py:593` | Do not label a failed linear compliance fit (`locally_linear=False`) as `IDENTIFIED`. | Fixed | Nonlinear fits ($R^2 < 0.70$) with `measured_deformations` now return `PARTIALLY_IDENTIFIABLE` (`Failed linearity check`); nonlinear fits using `commanded_displacements` return `PRIOR_OR_FALLBACK` (`Measured pad deformation unavailable; commanded displacement fallback used`). |
| **A3** | `active_probing.py:868` | Reject material force-balance residuals before identifying mass (including single-timestep `[100, 0, 9.80665]`). | Fixed | Added force-balance residual check (`force_noise_std_n` or 15% relative / 0.25 N floor) before returning `IDENTIFIED`. |
| **A4** | `active_probing.py:1035` | Require one validity flag per contact and timestep in `identify_inertia`; reject `(T, 1)`. | Fixed | `geometry_valid_mask` accepts only `(N,)` or `(T, N)` matching `f_c.shape[:2]`. |
| **A5** | `active_probing.py:1220` | Require both prior readings (`prev_shear_forces` + `prev_measured_deformations` or `prev_displacements`) in `estimate_tangential_path`. | Fixed | `has_prev_step` split into `has_measured_priors` and `has_fallback_priors`; partial priors return `UNIDENTIFIABLE`. |
| **A6** | `active_probing.py:1392` | Do not report `LOWER_BOUND` in `friction_results` when `slip_velocities` is absent. | Fixed | Appends `UNIDENTIFIABLE` when `slip_velocities is None`; retains `LOWER_BOUND` for measured sticking. |
| **A7** | `active_probing.py:1520` | Keep mass identification independent of lever-arm conditioning in `estimate_microlift_path`. | Fixed | Runs `identify_mass()` independently of `lever_arms`; `geom_ok` gates only inertia proxy / `lift_identifiable`. |
| **A8** | `active_probing.py:1530` | Do not pass missing/empty `vertical_accelerations` to `identify_mass` as measured `0.0`. | Fixed | Passes `object_accelerations=None` when `vertical_accelerations` is `None` or empty, returning `UNIDENTIFIABLE`. |
| **A9** | `contact_tokens.py:101` | Preserve an explicitly supplied `CoordinateFrame.UNKNOWN` in `ContactToken`. | Fixed | Changed default `coordinate_frame: Optional[CoordinateFrame] = None`; `OBJECT_ORIGIN` default applies only when omitted. |
| **A10** | `contact_tokens.py:202` | Keep legacy metadata-free `contact_position=[0,0,0]` placeholders marked `MISSING` in `from_dict`. | Fixed | `from_dict()` marks metadata-free `[0,0,0]` as `MISSING`; preserves explicit `VALID_MEASURED`. |
| **A11** | `contact_tokens.py:311` | Validate `com_offset_in_object_mm` and `object_origin_world_mm` as finite 3-component vectors. | Fixed | Added `_validate_vec3` rejecting scalars, wrong-sized vectors, and non-finite entries. |

## 3. Minor Findings (18 / 18 Valid & Fixed)

| # | Location | Finding | Resolution |
|---|---|---|---|
| **M1** | `active_probing.py:279` | Reject negative/non-finite `force_noise_std_n`. | Validated `< 0` or non-finite -> `INVALID_MEASUREMENT`. |
| **M2** | `active_probing.py:910` | Accept `CoordinateFrame` enum members via `.value`. | Normalized `frame.value if isinstance(frame, CoordinateFrame) else str(frame)` in `identify_mass` & `identify_inertia`. |
| **M3** | `active_probing.py:783` | Exclude inactive contact NaNs before summing batched forces. | Replaced `f_raw * cm[..., None]` with `np.where(cm[..., None], f_raw, 0.0)`. |
| **M4** | `active_probing.py:456,513` | Validate compliance array ranks before indexing `.shape[0]`. | Checked `ndim in (1, 2)` for both `fs_raw` and `disp_raw_arr`. |
| **M5** | `active_probing.py:992` | Reject malformed torque, kinematic, force, and arm shapes before reshaping/broadcasting. | Added rank & shape validation before `.reshape` / `np.broadcast_to`. |
| **M6** | `active_probing.py:209` | Reject 0D scalar friction arrays before indexing `.shape[0]`. | Checked `fn_raw.ndim == 1`, `fs_raw.ndim in (1, 2)`, `v_raw.ndim in (1, 2)`. |
| **M7** | `active_probing.py:226-228` | Require supplied, finite, strictly increasing `timestamps_s` before returning `IDENTIFIED` friction. | `timestamps_s is None` now returns `PARTIALLY_IDENTIFIABLE`. |
| **M8** | `active_probing.py:1316` | Report unclipped measured stiffness ratio in `compliance_results`. | `compliance_results` stores `raw_kc`; legacy `kc_est` keeps `[0.01, 1000.0]` clamp. |
| **M9** | `active_probing.py:756` | Validate `object_accelerations` and `external_forces` shapes before reshaping. | Explicit `(3,)`, `(1, 3)`, `(T, 3)` validation returning `INVALID_MEASUREMENT`. |
| **M10** | `active_probing.py:725` | Do not rotate `WORLD` forces; reject contradictory non-identity rotation. | Rejects non-identity `sensor_to_world_rotation` when `frame="WORLD"`. |
| **M11** | `active_probing.py:421` | Average only sliding samples in sliding-ratio fallback and distinguish slow vs gross sliding. | Uses `ratios[v_mag >= 0.001]` with explicit slow/gross description. |
| **M12** | `contact_tokens.py:197-198` | Reject unsupported `schema_version` in `ContactToken.from_dict`. | Enforces `sv in ("1.0.0", "1.1.0")` before field parsing. |
| **M13** | `contact_tokens.py:421-425` | Check `pos_arr.shape == (3,)` before indexing components in raw producer. | Marks malformed rows `GeometryValidity.INVALID` without raising `IndexError`. |
| **M14** | `contact_tokens.py:226` | Validate dict `contact_position` has exactly 3 components without truncation. | Enforces `len(raw_pos) == 3` in `from_dict()`. |
| **M15** | `contact_tokens.py:159` | Do not accept valid geometry/frame metadata on 18D `from_vector`. | Raises `ContractViolationError` on contradictory metadata; forces `MISSING`/`UNKNOWN`. |
| **M16** | `contact_tokens.py:319,342` | Reject reflections (`det != +1`) in `transform_contact_position`. | Added `_validate_so3` checking `R.T @ R == I` and `det(R) == +1`. |
| **M17** | `contact_tokens.py:432-433` | Do not mark absent raw positions (`contact_positions=None`) as `VALID_MEASURED`. | Rejects contradictory valid/frame metadata when `contact_positions is None`. |
| **M18** | `test_p62_3_physical_identifiability.py:282-288` | Make missing-geometry inertia test use full-rank motion that passes with valid mask and fails when invalidated. | Updated `test_p62_3_07` with full-rank 2-contact torque fixture. |
