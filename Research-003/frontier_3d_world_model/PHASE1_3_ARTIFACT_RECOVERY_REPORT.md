# HOROS PROBE-1 — Phase 1.3 Artifact Recovery Report

**Status:** **`ARTIFACTS_NOT_FOUND`** / **`BLOCKED_ON_EXTERNAL_ACCESS`** *(Modal CLI not installed/authenticated on this host)*  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950` (uncommitted, no push)

---

## 1. Local Storage Search

Searched `Documents`, `Downloads`, `Desktop`, and `OneDrive` on `C:\`:
- `ep_pilot_0000_telemetry.json`: **Not found**
- `ep_pilot_0000.h5`: **Not found**
- `calibrated_plant_params.json`: **Not found**
- `collection_manifest.json`: **Not found**
- Only `arxiv_submission/probe1_arxiv_*.{tar.gz,zip}` archives exist locally (paper source bundles, not Smoke episode artifacts).

---

## 2. GitHub Repository & Release Inspection

- **Git history (`git log --all`):** Zero commits contain `ep_pilot_0000*`, `calibrated_plant_params*`, or `Research-003/experiments/*`.
- **Git tags:** None (`git tag -l` returned empty).
- **GitHub Releases API (`https://api.github.com/repos/Sunilkumarchavhan9/horos-probe-1/releases`):** `NO_RELEASES`.
- **`gh` CLI:** Not installed on this host (so private/authenticated GitHub Actions workflow artifact downloads could not be inspected).

---

## 3. Modal Artifact Volume (`horos-probe1-sim-outputs` → `/vol/sim_outputs`)

- **Access status:** **`BLOCKED_ON_EXTERNAL_ACCESS`**.
- Neither global `modal` CLI nor `.venv\Scripts\modal.exe` is installed on this host.
- No Modal function, image build, GPU job, or volume write was executed.
- **Read-only command to run on an authenticated workstation** (owner-executed):
  ```powershell
  modal volume ls horos-probe1-sim-outputs /
  ```

---

## 4. Expected Reference Hashes (From Committed Report Only — Not Recovered Bytes)

From [PROBE1_EXP001_SMOKE26_LIVE_DIAGNOSTIC_REPORT.md](PROBE1_EXP001_SMOKE26_LIVE_DIAGNOSTIC_REPORT.md) (for future verification once recovered):

| Smoke-26 File | Reported Size (bytes) | Reported SHA-256 |
| --- | ---: | --- |
| `collection_manifest.json` | `7,445` | `eeed3f74f117002ef9adc26896ea00e5df50048aa9772f30c8ce9e20434010c8` |
| `episodes/ep_pilot_0000.h5` | `78,060` | `769bcdd2e9981d7ef497bf89ca2470298585a2366f765b1559ebf099c38cf203` |
| `episodes/ep_pilot_0000_telemetry.json` | `933,603` | `0d4c0248a541028f3285d4e07947f54a4ea1beca5cc355f09e58240de5f97983` |

*(No summary report was used to reconstruct raw observations.)*
