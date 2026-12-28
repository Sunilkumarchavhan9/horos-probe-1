# HOROS PROBE-1 — Phase 2.3I Live Franka Physics Qualification Evidence

- **Overall Status:** `BLOCKED` (5/6 verdicts `true`; `CLEAN_SHUTDOWN_VERIFIED = false` due to `sim_ctx.stop()` timeout at `15.006s`)
- **Modal App ID:** `ap-2Ma5qxdaU6OjWo1ljsVvhK` (`horos-probe1-sim-infra`, stopped cleanly `tasks: 0`)
- **Function Call ID:** `fc-01MAXXJ1Q7JTR10GNES0B8WQWD`
- **Wall-Clock Duration:** `58s` (`2026-12-28T08:51:12Z` → `08:52:10Z`, `~\$0.04` est.)
- **Environment:** `NVIDIA L40S` (`45,508.6 MiB` VRAM), `902.81 GB` RAM, driver `620.70.10`, Ubuntu `22.04.5`, kernel `4.19.0-gvisor`, Isaac Sim `5.1.0.0`, Isaac Lab `0.54.2` (`v2.3.2` @ `37ddf626871758333d6ed89cf64ad702aef127d0`)

## Live Verdicts
- `ISAAC_SIM_RUNTIME_READY`: **`true`**
- `FRANKA_SCENE_READY`: **`true`**
- `FRANKA_BACKEND_READY`: **`true`**
- `PHYSICS_SMOKE_TEST_READY`: **`true`** (`25/25` substeps in `0.219s`, `~8.8 ms`/substep)
- `TELEMETRY_LIVE_VERIFIED`: **`true`**
- `CLEAN_SHUTDOWN_VERIFIED`: **`false`** (`sim_ctx.stop()` timed out at `15.006s` inside bounded daemon thread)

## Live Scene & Ground-Truth Configuration
- **Joints (9 DoF):** `panda_joint1..7`, `panda_finger_joint1`, `panda_finger_joint2`
- **Resolved `arm_joint_ids`:** `[0, 1, 2, 3, 4, 5, 6]`
- **Hold-target tensor:** shape `(1, 7)`, `torch.float32` on `cuda:0`
- **Actuators (`ImplicitActuator`):**
  - `panda_shoulder` (0–3): `stiffness=[80]*4`, `damping=[4]*4`, `armature=[0]*4`, `effort_limit=[87]*4`, `velocity_limit=[2.175]*4`
  - `panda_forearm` (4–6): `stiffness=[80]*3`, `damping=[4]*3`, `armature=[0]*3`, `effort_limit=[12]*3`, `velocity_limit=[2.61]*3`
  - `panda_hand` (7–8): `stiffness=[2000]*2`, `damping=[100]*2`, `armature=[0]*2`, `effort_limit=[200]*2`, `velocity_limit=[0.2]*2`
- **Solver & physics:** `solver_position_iteration_count=8`, `solver_velocity_iteration_count=0`, `enabled_self_collisions=true`, `disable_gravity=true`, `physics_dt_s=0.002`, `decimation=5`

## Live Torque Telemetry Observations (Step 5 → Step 25)
- Frame 0 (step 5, `10 ms`): `applied_torque_nm=[0.681, 5.088, -0.886, 10.407, 12.0, -6.479, -3.027]` vs. `computed_torque_nm=[0.681, 5.088, -0.886, 10.407, 12.029, -6.479, -3.027]`
- Frame 4 (step 25, `50 ms`): `applied_torque_nm=[1.619, 2.292, -6.612, 3.947, 12.0, -12.0, -12.0]` vs. `computed_torque_nm=[1.619, 2.292, -6.612, 3.947, 21.494, -12.279, -20.467]`

## Governance Confirmation
- `task_controller_invoked: false` (no Smoke-25, no `FrankaPegInHoleController`)
- No episode collected, no dataset created, no training executed, no persistent Modal volume writes (`INLINE_ONLY`).
