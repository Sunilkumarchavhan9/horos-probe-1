# HOROS PROBE-1 — Multimodal Data Storage Specification

**Schema Version:** `probe1_3d_benchmark_v0.1`  
**Implementation:** `Research-003/src/probe1_3d/data_storage.py`

---

## 1. Format Selection: Chunked Gzip HDF5 (`h5py 3.16.0`) vs. Zarr

- **Selected Format:** Chunked, gzip-compressed **HDF5** (`h5py 3.16.0`, already installed in the verified Python 3.12 environment with zero new dependency risk).
- **Tradeoff vs. Zarr:** Zarr offers native cloud object-store chunking and is used by ContactWorld, but `zarr` is not installed locally. HDF5 provides single-file atomic episode storage, strict group-level separation (`/observables/` vs `/privileged_targets/`), and deterministic SHA-256 verification.

## 2. Storage Layout & Integrity Contract

- **File Attributes:** `schema_version`, `episode_id`, `group_id`, `seed`, `task`, `stratum`, `asset_revision`, `simulator_version`, `action_representation`, `control_hz`, `observation_hz`, `obs_payload_sha256`, `priv_payload_sha256`, `camera_calibration_json`, `counterfactual_pair_id`, `intervention_type`.
- **Group `/observables/`:** `timestamps_s`, `wrist_rgb`, `wrist_depth`, `workspace_rgb`, `workspace_depth`, `q`, `dq`, `ee_pose_se3`, `ee_twist`, `wrench_6d`, `taxel_forces_3d`, `control_subactions`.
- **Group `/privileged_targets/` (isolated):** `peg_pose_se3`, `hole_pose_se3`, `contact_points_w`, `contact_normals_w`, `contact_mode`, `friction_mu`, `mass_kg`, `clearance_mm`, `compliance_stiffness_n_m`.
- **Verification:** `load_observables_only_hdf5()` never reads `/privileged_targets/` and verifies `obs_payload_sha256` on every read. Round-trip integrity verified by `test_hdf5_multimodal_round_trip_and_firewall`.
