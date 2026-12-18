# HOROS PROBE-1 — Physics-Only Franka Peg-in-Hole Dataset Collection Plan

**Date:** 2026-12-18  
**Baseline Qualification:** `phase03g-modal-phys-03` (`8/8` physics checks `PASS`, `physics_only_status: "PASS"`, pinned image `im-wL9XuJayzChwRHFFcTmd43`)  
**Status:** Prepared offline (`$0.00` spent; awaiting separate founder authorization for live collection)

---

## 1. Experiment Design & Schema Contract
- **Runner:** `Research-003/scripts/run_phase043_collection.py` via `Research-003/scripts/modal_sim_app.py`
- **Collector & Schema:** `Research-003/src/probe1_3d/trajectory_collector.py`, `dataset_schema.py` (`EXP01_SCHEMA_VERSION`), `data_storage.py` (HDF5 + detached SHA-256 manifest)
- **Recorded Per-Step & Per-Episode Data:**
  - Joint positions (`7`-DoF arm + gripper) & joint velocities
  - Joint actions (`action_type="joint_position_target"`, frame, control frequency, units)
  - End-effector pose (`panda_hand` resolved via `resolve_body_index()`)
  - Peg & 4-wall `HoleFixture` geometry (`PegRigidBodySpec`, `HoleFixtureSpec`)
  - Contact forces & contact states (`peg_contact_sensor` with 4 explicit wall paths: `wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`)
  - Strictly monotonic simulation timestamps (`timestamp_s`)
  - Task success/failure labels, termination reasons, alignment offsets, insertion depth, and live-queried PhysX friction & mass (`extract_live_physx_effective_config()`)
  - Dataset provenance: `environment_config_hash`, random seeds, pinned software versions (`Isaac Sim 5.1.0`, `Isaac Lab v2.3.2` / `0.54.2`, `37ddf62`), and `Experiment01Episode` validation (`SUCCESS`, `FAILED`, `INTERRUPTED`, `INVALID` separated in `DatasetQualityReport`; model rollouts are never treated as ground-truth observations).

---

## 2. Smoke & Pilot Configurations + Cost Estimates

| Run | `job_kind` | Episodes | Physics Mode | Max Deadline | Est. Runtime | Est. Compute Cost (Modal L40S @ `$0.000553/s` + CPU/RAM) |
|---|---|---|---|---|---|---|
| **Smoke Collection** | `phase043_smoke_collection` | `1` (`specs[:1]`) | `--physics-only` (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`) | `900s` | `~20-40s` | **`~$0.013` – `$0.026`** (max under 900s: `$0.5852`) |
| **Pilot Collection** | `phase043_pilot_collection` | `12` (`mode="pilot"`) | `--physics-only` (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`) | `900s` | `~120-240s` | **`~$0.078` – `$0.156`** (max under 900s: `$0.5852`) |

---

## 3. Exact Commands

### Dry-Run (`$0.00`)
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/modal_sim_app.py \
  --job-id phase043-modal-smoke-01 \
  --job-kind phase043_smoke_collection \
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 \
  --max-duration-seconds 900 \
  --max-spend-usd 5.0
```

### Proposed Live Smoke Collection (Requires Separate Founder Authorization)
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/modal_sim_app.py \
  --job-id phase043-modal-smoke-01 \
  --job-kind phase043_smoke_collection \
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 \
  --max-duration-seconds 900 \
  --max-spend-usd 5.0 \
  --execute \
  --accept-nvidia-eula \
  --eula-accepted-at <FOUNDER_UTC_ISO8601_TIMESTAMP> \
  --eula-source founder_explicit_authorization \
  --approve-existing-image-use \
  --approve-gpu-provisioning \
  --approve-paid-job-execution \
  --approve-remote-artifact-write \
  --approver <FOUNDER_APPROVER_IDENTITY>
```
