# HOROS PROBE-1 — AC.21 NGC Gate Correction Proposal & Diagnostic Finalization

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Decision:** **`PATCH PROPOSAL READY — OWNER APPROVAL REQUIRED`**  
**Mode:** Read-only except creating this report (patch **NOT** applied, no source/test/config edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
- `modal_sim_app.py:243-249,297` attaches `horos-ngc-credentials` **only** when `HOROS_USE_NGC_RUNTIME_SECRET == "1"` (defaults unset → `secrets: []`). No other runtime module requires NGC credentials.
- `phase23ac15_launch_gate.py:165-179` checks `ngc_secret_confirmed` **unconditionally** — blocking the default runtime path even though it attaches zero secrets.
- A minimal, strict, fail-closed unified diff is proposed below (**NOT applied**; awaits owner approval).

## 2. Verified Repository State
- Branch: `research/probe1-p23-live-isaac-qualification` | HEAD: `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`
- Uncommitted modification noted (left untouched): `M Research-003/src/probe1_world_model/phase23p_single_episode_collector.py`
- Untracked local paths (preserved untouched): `.venv-torch/`, `Research-003/experiments/`, `Research-003/reports/baseline_feasibility/`, `Research-003/reports/existing_work_audit/`, AC.19 and AC.20 reports.

## 3. NGC Credential Dependency Analysis
- `Research-003/scripts/modal_sim_app.py:243-249`:
  - Checks `os.environ.get("HOROS_USE_NGC_RUNTIME_SECRET") == "1"`.
  - Any other value (unset, `"0"`, etc.) results in `ngc_secret = None` → `"secrets": []` at line `297`.
- `Research-003/docker/Dockerfile.isaaclab23`: installs `isaacsim[all,extscache]==5.1.0` from public `https://pypi.nvidia.com`.
- Zero other `NGC_` runtime references exist in `Research-003/src/` or `Research-003/scripts/`.
- **Strict validation note:** `modal_sim_app.py` currently treats non-`"1"` values (including typos like `"true"` or `"yes"`) as disabled. The proposed AC.15 gate strictly accepts only `None`, `""`, `"0"`, or `"1"` and fails closed on any other value.

## 4. AC.15 Current vs Proposed Behavior
- **Current:** Unconditionally requires `ngc_secret_confirmed is True` (blocks default path).
- **Proposed:**
  - `HOROS_USE_NGC_RUNTIME_SECRET` unset / `""` / `"0"` → `ngc_secret_confirmed` gate returns `PASS` (`not required when disabled`).
  - `HOROS_USE_NGC_RUNTIME_SECRET == "1"` → requires `ngc_secret_confirmed is True`; missing/unknown fails closed (`BLOCKED`).
  - Any other value → fails closed (`FAIL`: invalid value).
  - All other AC.15 gates remain unchanged and fail-closed.

## 5. Proposed Unified Diff (**PROPOSAL ONLY — NOT APPLIED**)
```diff
--- a/Research-003/src/probe1_world_model/phase23ac15_launch_gate.py
+++ b/Research-003/src/probe1_world_model/phase23ac15_launch_gate.py
@@ -16,6 +16,7 @@ from __future__ import annotations
 
 import argparse
 import importlib.util
 import json
+import os
 from pathlib import Path
 from typing import Any, Callable, Dict, List, Optional
 
@@ -87,6 +88,7 @@ def evaluate_ac15_launch_gate(
     eula_record: Optional[NvidiaEulaAcceptanceRecord] = None,
     approver_identity: Optional[str] = None,
     ngc_secret_confirmed: Optional[bool] = None,
+    use_ngc_runtime_secret: Optional[str] = None,
     modal_sdk_available: Optional[bool] = None,
     runtime_probe: Optional[Callable[[], Dict[str, Any]]] = None,
 ) -> Dict[str, Any]:
@@ -161,22 +163,40 @@ def evaluate_ac15_launch_gate(
             blocker="Install Modal SDK and authenticate in the launch environment (do not run without owner authorization).",
         )
 
-    # NGC secret presence confirmation (boolean only; never inspects or prints secret values).
-    if ngc_secret_confirmed is True:
-        add_gate("ngc_secret_confirmed", "PASS", f"Secret reference {MODAL_NGC_SECRET_NAME!r} confirmed present.")
-    elif ngc_secret_confirmed is False:
+    # Conditional NGC secret check matching modal_sim_app.py (strict validation on env flag).
+    raw_ngc_flag = (
+        os.environ.get("HOROS_USE_NGC_RUNTIME_SECRET")
+        if use_ngc_runtime_secret is None
+        else use_ngc_runtime_secret
+    )
+    if raw_ngc_flag in (None, "", "0"):
         add_gate(
             "ngc_secret_confirmed",
-            "BLOCKED",
-            f"Secret reference {MODAL_NGC_SECRET_NAME!r} reported missing.",
-            blocker=f"Configure Modal secret {MODAL_NGC_SECRET_NAME!r} with NGC_API_KEY and NGC_ORG.",
+            "PASS",
+            "HOROS_USE_NGC_RUNTIME_SECRET disabled; NGC runtime secret not attached by modal_sim_app.py.",
+        )
+    elif raw_ngc_flag == "1":
+        if ngc_secret_confirmed is True:
+            add_gate("ngc_secret_confirmed", "PASS", f"Secret reference {MODAL_NGC_SECRET_NAME!r} confirmed present.")
+        elif ngc_secret_confirmed is False:
+            add_gate(
+                "ngc_secret_confirmed",
+                "BLOCKED",
+                f"Secret reference {MODAL_NGC_SECRET_NAME!r} reported missing.",
+                blocker=f"Configure Modal secret {MODAL_NGC_SECRET_NAME!r} with NGC_API_KEY and NGC_ORG.",
+            )
+        else:
+            add_gate(
+                "ngc_secret_confirmed",
+                "BLOCKED",
+                f"Secret reference {MODAL_NGC_SECRET_NAME!r} not yet verified on Modal.",
+                blocker=f"Confirm Modal secret {MODAL_NGC_SECRET_NAME!r} exists before launch.",
+            )
+    else:
+        add_gate(
+            "ngc_secret_confirmed",
+            "FAIL",
+            f"Invalid HOROS_USE_NGC_RUNTIME_SECRET value {raw_ngc_flag!r}; expected unset, '0', or '1'.",
+            blocker="Set HOROS_USE_NGC_RUNTIME_SECRET to '0', '1', or unset.",
         )
-    else:
-        add_gate(
-            "ngc_secret_confirmed",
-            "BLOCKED",
-            f"Secret reference {MODAL_NGC_SECRET_NAME!r} not yet verified on Modal.",
-            blocker=f"Confirm Modal secret {MODAL_NGC_SECRET_NAME!r} exists before launch.",
-        )
```

## 6. Unit-Test & Regression-Test Plan (Not Executed Here)
Target file: `Research-003/tests/test_phase23ac15_launch_gate.py`.

| Scenario | Expected Result |
|---|---|
| `HOROS_USE_NGC_RUNTIME_SECRET` unset | `ngc_secret_confirmed == "PASS"` (not required) |
| `HOROS_USE_NGC_RUNTIME_SECRET == "0"` | `ngc_secret_confirmed == "PASS"` (not required) |
| `HOROS_USE_NGC_RUNTIME_SECRET == "1"`, `ngc_secret_confirmed=True` | `ngc_secret_confirmed == "PASS"` |
| `HOROS_USE_NGC_RUNTIME_SECRET == "1"`, `ngc_secret_confirmed=False` or `None` | `BLOCKED` (fail closed) |
| Invalid value (e.g. `"true"`, `"yes"`) | `FAIL` (fail closed) |
| Unrelated AC.15 prerequisite missing (e.g. EULA / auth / image ID) | Still `BLOCKED` |

## 7. Exact Diagnostic Configuration Verification (`phase23ac13-v21-telemetry-01`)
- Steps: `200` control (`100 Hz`) / `1000` physics substeps (`500 Hz`, `5`/step) | Isaac Sim: `5.1.0` | GPU: `L40S` | Retries: `0`
- Timeout: `--max-duration-seconds 900` (`startup_timeout = min(300, timeout_seconds) = 300 s`, server-side enforced)
- Spend estimate guard: `--max-spend-usd 1.00` (**client-side estimate guard only**; `(900/3600) * 2.30 = $0.5750` est.; **not** a guaranteed server-side billing cap)
- Training: disabled (`TRAINING_PERMITTED=0`) | Persistence: disabled (`PERSISTENCE_ENABLED=0`) | Multi-seed: disabled

## 8. Telemetry Acceptance Checklist
- **Contact telemetry:** `force_matrix_w`, `5` substep samples per control step (`1000` total), world frame, units `N`, `per_filter_vectors_n` / `per_filter_norms_n`, explicit `UNAVAILABLE` on missing data.
- **Peg orientation:** continuous `peg_root_quat_wxyz` (unit-normalized), `peg_axis_z_world`, `peg_axis_error_rad`.
- **Altitude:** post-step `post_step_altitude_error_m = abs(post_step_peg_tip_z - target_altitude_m)`.
- **FK vs Sim:** confirm `fk_vs_sim ≈ 0.0 m` (matching `ep01`, resolving historical `ep00` `0.3454 m` discrepancy). Formal tolerance: `REQUIRES_OWNER_APPROVAL`.
- **Force anomaly (`ep01` `496.85 N` at `step=212`, `z=0.03542 m`):** classify via 500 Hz per-substep and per-filter vectors; historical 100 Hz sample is **not** assumed ground truth.

## 9. Modal Image Decision (`im-wL9XuJayzChwRHFFcTmd43`)
- **Path A:** Owner authorizes attempting existing pinned image `im-wL9XuJayzChwRHFFcTmd43`.
- **Path B:** If Modal rejects that image ID at runtime, **stop** and obtain separate explicit owner authorization before rebuilding from `Dockerfile.isaaclab23`.

## 10. Owner Approval Checklist
1. NVIDIA Isaac Sim 5.1.0 EULA acceptance with authentic timestamped evidence.
2. NGC credentials policy approval.
3. Approval of the proposed AC.15 conditional check diff (Section 5).
4. Approval of diagnostic resources & billing risk (`1 × L40S`, `900 s` timeout, `$0.5750` est.).
5. Authorization to attempt existing pinned image `im-wL9XuJayzChwRHFFcTmd43` (Path A).
6. Separate authorization for a fresh image build if needed (Path B).
7. Explicit authorization for exactly one 200-step diagnostic (`owner_authorized=True`, `execution_authorized=1`).

*(All 7 qualification safety thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`. Controls remain `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`.)*

## 11. Final Recommendation
**`PATCH PROPOSAL READY — OWNER APPROVAL REQUIRED`** — The proposed AC.15 diff cleanly aligns the launch gate with `modal_sim_app.py`'s actual conditional NGC secret behavior without weakening any fail-closed check. Apply and test only after owner approval.
