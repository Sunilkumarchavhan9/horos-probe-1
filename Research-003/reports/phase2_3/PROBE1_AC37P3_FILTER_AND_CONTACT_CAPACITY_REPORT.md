# HOROS PROBE-1 — AC.37P3 Filter and Contact Capacity Report

**Date:** 2027-01-02

## Verified Filter Prim Paths (`isaac_live_scene.py:473–480`)
- `{ENV_REGEX_NS}/HoleFixture/wall_pos_x` (index `0`)
- `{ENV_REGEX_NS}/HoleFixture/wall_neg_x` (index `1`)
- `{ENV_REGEX_NS}/HoleFixture/wall_pos_y` (index `2`)
- `{ENV_REGEX_NS}/HoleFixture/wall_neg_y` (index `3`)

(Resolved at `env_index = 0` under `/World/envs/env_0/...`.)

## Contact-Data Capacity Gap
- **4 filters != 4 contact points.** A cylindrical peg near a rectangular wall rim can generate multiple manifold contact points per wall.
- `max_contact_data_count_per_prim` is **not** set in `isaac_live_scene.py`. No capacity number is invented here; `compute_linear_contact_force_accounting()` explicitly fails closed on truncation (`observed_contact_count > max_reported_contacts_per_prim`).
