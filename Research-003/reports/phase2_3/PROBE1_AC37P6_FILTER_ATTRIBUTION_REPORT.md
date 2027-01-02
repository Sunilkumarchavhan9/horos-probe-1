# HOROS PROBE-1 — AC.37P6 Filter Attribution Report

**Date:** 2027-01-02

Verified offline filter mapping in `isaac_live_scene.py`:
- Index `0`: `wall_pos_x`
- Index `1`: `wall_neg_x`
- Index `2`: `wall_pos_y`
- Index `3`: `wall_neg_y`

Expected tensor shape: `[1, 1, 4, 3]` for both `force_matrix_w` and `friction_forces_w`. Missing/wrong filter count fails closed. Live 4-wall confirmation awaits explicit owner authorization.
