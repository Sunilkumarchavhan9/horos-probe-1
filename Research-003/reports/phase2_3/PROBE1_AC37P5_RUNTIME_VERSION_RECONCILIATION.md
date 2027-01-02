# HOROS PROBE-1 — AC.37P5 Runtime Version Reconciliation

**Date:** 2027-01-02

## Reconciled Version Nomenclature
- **Git commit pinned in `Dockerfile.isaaclab23`:** `37ddf626871758333d6ed89cf64ad702aef127d0`
- **Live `git -C /opt/IsaacLab rev-parse HEAD` (AC.37P4):** **`37ddf626871758333d6ed89cf64ad702aef127d0`** (exact 100% commit match!)
- **Live `isaaclab.__version__` (Python package metadata):** **`0.54.2`**
- **Repository release tag:** **Isaac Lab `v2.3.2`** (`v2.3.2` is the GitHub release version of the IsaacLab monorepo, whose internal Python package `source/isaaclab/pyproject.toml` reports package version `0.54.2` at that exact commit).
- **Conclusion:** **Source and runtime are identical** (verified exact commit SHA `37ddf626871758333d6ed89cf64ad702aef127d0`).
