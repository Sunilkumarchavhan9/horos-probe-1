# HOROS PROBE-1 — Phase 1.3 Payload & `panda_hand` Inertial Provenance

**Status:** **`PHYSICAL_CONFIGURATION_PARTIALLY_RECOVERED`**

---

## 1. Peg Payload (Recovered from Code)

| Property | Value | Source |
| --- | --- | --- |
| Geometry | Solid cylinder | `isaac_live_scene.py:452–464` |
| Mass | `0.350 kg` | `PegRigidBodySpec.mass_kg` |
| Radius | `0.010 m` | `PegRigidBodySpec.radius_m` |
| Length | `0.060 m` | `PegRigidBodySpec.length_m` |
| Gravity flag | `disable_gravity = False` (default inherited) | `isaac_live_scene.py:457–458` |
| Mount joint | `UsdPhysics.FixedJoint` to `panda_hand` | `isaac_live_scene.py:286–307` |
| Mount offset | `(0.0, 0.0, 0.1334) m`, quat `(1, 0, 0, 0)` | `PegHandAttachmentSpec` |
| Offset from `panda_link7` | `(0.0, 0.0, 0.107 + 0.1334) = (0.0, 0.0, 0.2404) m` | `panda_link8` flange (`0.107 m`) + mount |
| Analytical CoM inertia | `I_xx = I_yy = 1.1375e-4 kg·m²`, `I_zz = 1.75e-5 kg·m²` | Solid cylinder formula (`franka_rigid_body_dynamics.py`) |

*No double-counting: `peg_payload` is added once to joint 6 (`panda_link7`) in `FrankaRigidBodyDynamics._build_bodies()` and is absent from `PANDA_INERTIALS`.*

---

## 2. `panda_hand` Inertials (Unresolved)

| Property | Status |
| --- | --- |
| `panda_hand` mass | **UNKNOWN** (not in `sim_assets.PANDA_INERTIALS`) |
| `panda_hand` CoM | **UNKNOWN** |
| `panda_hand` inertia tensor | **UNKNOWN** |
| Isaac Lab USD asset SHA-256 | **UNKNOWN** (requires reading USD asset inside Isaac Lab `37ddf626871758333d6ed89cf64ad702aef127d0` / Modal image `im-wL9XuJayzChwRHFFcTmd43`) |

*Kept explicitly unknown and omitted rather than fabricated or substituted.*
