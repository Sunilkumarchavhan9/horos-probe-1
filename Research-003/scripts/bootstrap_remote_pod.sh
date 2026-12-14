#!/usr/bin/env bash
# HOROS PROBE-1 — One-Command Remote Pod Bootstrap & Phase 0.3B Smoke Test
# Usage (on qualified Ubuntu 22.04 RTX 4090 / L40S host or container):
#   bash Research-003/scripts/bootstrap_remote_pod.sh [--isaaclab-repo /opt/IsaacLab] [--output-dir Research-003/experiments/phase0_3b_smoke_test]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

ISAACLAB_REPO="${ISAACLAB_PATH:-/opt/IsaacLab}"
if [[ ! -d "${ISAACLAB_REPO}" && -d "${HOME}/IsaacLab" ]]; then
  ISAACLAB_REPO="${HOME}/IsaacLab"
fi
OUTPUT_DIR="Research-003/experiments/phase0_3b_smoke_test"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --isaaclab-repo)
      ISAACLAB_REPO="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONPATH="${REPO_ROOT}/Research-003/src:${PYTHONPATH:-}"
export ACCEPT_EULA="Y"
export OMNI_KIT_ACCEPT_EULA="YES"

echo "=== [1/4] Stage 0: Fail-Closed Runtime Preflight ==="
PREFLIGHT_JSON="$(python -m probe1_3d.runtime_preflight --isaaclab-repo "${ISAACLAB_REPO}")"
echo "${PREFLIGHT_JSON}"

python - <<'PY' "${PREFLIGHT_JSON}"
import json, sys
payload = json.loads(sys.argv[1])
if payload.get("status") != "READY_FOR_SMOKE_TEST":
    print("BLOCKED: Runtime preflight did not return READY_FOR_SMOKE_TEST.", file=sys.stderr)
    for b in payload.get("blockers", []):
        print(f"  - {b}", file=sys.stderr)
    sys.exit(1)
PY

echo "=== [2/4] Stage 1: CPU & Static Scene Validation Suite ==="
pytest Research-003/tests -v

echo "=== [3/4] Stages 2-5: Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 Smoke Test (Checks A-K) ==="
python Research-003/scripts/run_phase03b_smoke_test.py \
  --isaaclab-repo "${ISAACLAB_REPO}" \
  --output-dir "${OUTPUT_DIR}"

echo "=== [4/4] Smoke Test Complete ==="
echo "Artifacts written to: ${OUTPUT_DIR}"
echo "Zero task trajectories or benchmark episodes were recorded."
