# HOROS PROBE-1 — AC.36R2 Remote Image Verification

**Date:** 2027-01-02  
**Image ID:** `im-wL9XuJayzChwRHFFcTmd43`  
**Verification Method:** Read-only Modal SDK `1.7.1` (`.venv-modal`; zero builds, zero launches, zero GPU allocations)

## Findings
| Check | Result | Evidence |
|---|---|---|
| `modal.Image.from_id(...)` | `Image` handle created | `object_id = im-wL9XuJayzChwRHFFcTmd43` |
| `modal image logs im-wL9XuJayzChwRHFFcTmd43` | No build logs available | `"No build logs found for Image im-wL9XuJayzChwRHFFcTmd43."` |
| Immutable digest | **`NOT_VERIFIABLE_READ_ONLY`** | Modal SDK `1.7.1` does not expose a read-only digest inspection command without launching/hydrating |
| Prior live execution evidence | Previously ran cleanly | AC.27 (`task-3652`, 200 steps) and AC.31 (`task-3837`, 260 steps) on `L40S` |

## Launch Safeguard (Path A)
If Modal rejects `im-wL9XuJayzChwRHFFcTmd43` during the owner-authorized lifecycle run, **STOP immediately** — do not automatically rebuild or substitute an image.
