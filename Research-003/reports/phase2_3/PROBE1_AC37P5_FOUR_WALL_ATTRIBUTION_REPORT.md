# HOROS PROBE-1 — AC.37P5 Four-Wall Attribution Report

**Date:** 2027-01-02

## Verified Filter Paths & Indices (`[1, 1, 4, 3]`)
| Index | Wall Name | USD Filter Prim Pattern |
|---|---|---|
| `0` | `wall_pos_x` | `{ENV_REGEX_NS}/HoleFixture/wall_pos_x` |
| `1` | `wall_neg_x` | `{ENV_REGEX_NS}/HoleFixture/wall_neg_x` |
| `2` | `wall_pos_y` | `{ENV_REGEX_NS}/HoleFixture/wall_pos_y` |
| `3` | `wall_neg_y` | `{ENV_REGEX_NS}/HoleFixture/wall_neg_y` |

- Missing filter count (e.g., `3` instead of `4`) fails closed.
- Per-wall normal (`per_filter_vectors_n`), friction (`per_filter_friction_vectors_n`), and resultant (`per_filter_resultant_vectors_n`) are preserved independently without substituting aggregate `net_forces_w`.
- **Residual live gap:** Multi-wall `[1, 1, 4, 3]` attribution has been verified **offline**; live 4-wall verification awaits separate owner authorization.
