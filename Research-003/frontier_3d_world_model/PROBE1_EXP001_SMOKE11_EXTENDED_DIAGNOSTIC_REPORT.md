# PROBE-1 EXP-001 — Smoke-11 Extended Diagnostic Report (250 Steps)

**Conclusion:** **`PASS_APPROACH_AND_CONTACT`**  
*(Approach, free-air sanity, real filtered wall contact, peg-tip geometry, and honest jam/failure detection all verified; true insertion was not achieved because Z descent outpaced XY alignment, causing the peg to contact the outer fixture wall at `y = -0.071 m`.)*

---

## 1. Repository & Execution Identity

1. **Branch & Commit:** `research/probe1-exp001-smoke04-remediation` at `fb8905ab6a3676b42d85ff57e19ce51f63af6052`
2. **Job ID / FunctionCall ID:** `phase043-modal-smoke-11` / `fc-01MA52G4C19GWSJWT021XK08BR`
3. **Exact Execution Command:**
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase043-modal-smoke-11 `
  --job-kind phase043_smoke_collection `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --episode-steps 250 `
  --max-duration-seconds 900 `
  --max-spend-usd 5.0 `
  --execute `
  --accept-nvidia-eula `
  --eula-accepted-at "2026-12-17T18:51:02Z" `
  --eula-source founder_explicit_authorization `
  --approve-existing-image-use `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "Sunil Kumar Chavhan"
```

---

## 2. Modal GPU, Runtime & Cost

- **GPU:** `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, CUDA `true`, Vulkan ICD `true`, Physics-only (`ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`)
- **Pinned Image:** `im-wL9XuJayzChwRHFFcTmd43` (warm cache reuse, no image build)
- **Runtime:** `elapsed_seconds = 57.544`, `returncode = 0`, `timed_out = false`
- **Actual Modal Cost (`modal billing summary --json`):** `metered_cost` increased from `$2.82361742` to `$2.89361781` -> **`$0.0700 USD`** (`billed_cost = $0`, covered by workspace credits)

---

## 3. Scientific Trajectory & Contact Analysis (`ep_pilot_0000.h5`, 50 Frames / 2.50 s)

- **Free-Air Contact-Force Sanity:** Frames `0..14` (`0.00 s`–`0.75 s`, `approach` mode `0`) recorded `|F| = 0.0 N` across all 15 frames (`free_air_contact_sanity.passed = true`, `violations = 0`).
- **EE & Peg Trajectory:**
  - `ee_pos_m`: `[0.3414, ..., 0.3638]` -> `[0.5331, -0.0664, 0.1630]` m
  - `peg_tip_pos_m`: `[0.3403, ..., 0.2004]` -> `[0.5084, -0.0710, 0.0015]` m
  - Radial alignment error `err_xy`: `0.1597 m` (initial) -> `0.0202 m` (minimum) -> `0.0715 m` (final)
- **Peg-Tip Geometry & Insertion-Depth Analysis:**
  - `hole_mouth_pos_m = [0.500, 0.000, 0.035]`.
  - `insertion_depth_m` progressed from `-0.165401 m` (above hole) to `max = 0.034689 m` (`final = 0.033481 m`), **however** `radial_alignment_error_m = 0.071462 m` (`7.15 cm`) shows the peg tip descended along the **outside** of the HoleFixture (`y = -0.0710 m`, outside `outer_half_width = 0.060 m`) down to table height, not inside the hole aperture (`r = 0.01045 m`).
- **Contact-Force Trace & Persistence:**
  - `real_contact_episodes = 1`, `real_contact_frames_total = 24` (`>= 0.5 N`).
  - First contact at frame `15` (`22.4544 N`), sustained frames `15..19` (`[22.45, 10.61, 12.11, 15.07, 17.46]` N), separated frames `20..29` (`0.0 N`), re-contacted frames `30..35` (`[18.96, 21.06, 20.00, 17.70, 18.46, 17.55]` N) and `37..49` (peak **`33.0486 N`** at frame `39`, longest consecutive run `13` frames).
  - Zero `false_controller_contact_episodes` and zero `measured_contact_without_transition_episodes`.
- **Controller Transitions & Outcome:**
  - `modes`: `0 (approach, 15f) -> 2 (contact, 5f) -> 1 (alignment, 10f) -> 4 (recovery) -> 2 (contact) -> 1 -> 4 -> 2 -> 4 (recovery/terminal)`.
  - `episode_outcome = FAILED`, `termination_reason = high_contact_jam` (triggered honestly by `max_force = 33.05 N > 25.0 N` and `radial_err = 0.0715 m > 0.002 m`).

---

## 4. Artifact Integrity & Shutdown

- **HDF5 & Manifest Integrity:** `ep_pilot_0000.h5` opened cleanly, all tensors finite, `operational_mode` loaded (`50` frames, `2.5 s`), `collection_manifest.json` (`4586` bytes) SHA-256 verified (`06ae9a505610043346fb2e08a69e542f67a177955448aee70822d15598273838`), `quality_report.passed = true`.
- **Shutdown:** `hdf5_serialization_complete` at `35.817s`; bounded `simulation_shutdown_timeout` at `15.007s` (`50.849s`); `manifest_creation_complete` & `process_complete` at `51.331s`; supervisor exited cleanly (`returncode: 0`, `timed_out: false`).

---

## 5. Deviations & Next Action Before Pilot-03

- **Root Cause of Non-Insertion:** During `approach` (`frac < 0.30`), `-Z` descent (`-0.005 m`/step) outpaced XY convergence, bringing the peg tip down to fixture height before `err_xy` converged below `2.5 mm`.
- **Next Action (Offline Fix Before Pilot-03):** Gate/attenuate `-Z` descent in `FrankaPegInHoleController` until radial XY error above `hole_mouth_z` converges (`<= 0.003–0.005 m`), then descend into the hole. Do **not** launch `Pilot-03` until this controller alignment-before-descent fix is verified.
