"""Phase 1.7 read-only training preflight & authorization-gate validator.

Does NOT modify TRAINING_PERMITTED or EXECUTION_AUTHORIZED and NEVER starts training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from probe1_world_model.franka_task_contract import LOCKED_FRANKA_TASK_CONTRACT


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_research002_auth_locks(runner_path: Path) -> Dict[str, Any]:
    """Read-only inspection of Research-002 runner.py hard-lock constants."""
    if not runner_path.is_file():
        return {"ok": False, "error": f"Missing runner.py at {runner_path}"}
    text = runner_path.read_text(encoding="utf-8")
    m_tp = re.search(r"^TRAINING_PERMITTED(?:\s*:\s*int)?\s*=\s*(\d+)", text, flags=re.MULTILINE)
    m_ea = re.search(r"^EXECUTION_AUTHORIZED(?:\s*:\s*int)?\s*=\s*(\d+)", text, flags=re.MULTILINE)
    tp = int(m_tp.group(1)) if m_tp else None
    ea = int(m_ea.group(1)) if m_ea else None
    return {
        "ok": (tp == 0 and ea == 0),
        "TRAINING_PERMITTED": tp,
        "EXECUTION_AUTHORIZED": ea,
    }


def detect_runtime_stack() -> Dict[str, Any]:
    """Read-only detection of PyTorch, CUDA, Isaac Sim, and Isaac Lab availability."""
    has_torch = importlib.util.find_spec("torch") is not None
    cuda_ok = False
    torch_ver: Optional[str] = None
    if has_torch:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
    return {
        "torch_available": has_torch,
        "torch_version": torch_ver,
        "cuda_available": cuda_ok,
        "isaacsim_available": importlib.util.find_spec("isaacsim") is not None,
        "isaaclab_available": importlib.util.find_spec("isaaclab") is not None,
    }


def verify_pilot_plan_manifest_sha256(
    manifest_path: Path,
    expected_configured_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Independently recompute canonical SHA-256 of a pilot plan manifest.

    Uses the exact serialization of ``pilot_collector.write_pilot_plan_manifest``:
    remove ``plan_sha256`` from the loaded JSON object, then dump with
    ``json.dumps(payload, indent=2, sort_keys=True)`` and hash as UTF-8.
    Verifies the recomputed digest against BOTH the embedded ``plan_sha256``
    and (when supplied) the configured ``pilot_plan_manifest_sha256``.
    """
    errors: List[str] = []
    if not manifest_path.is_file():
        return {
            "ok": False,
            "recomputed_sha256": None,
            "embedded_sha256": None,
            "configured_sha256": expected_configured_sha256,
            "errors": [f"Missing pilot_plan_manifest_path: {manifest_path}"],
        }
    raw_plan = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_plan, dict):
        return {
            "ok": False,
            "recomputed_sha256": None,
            "embedded_sha256": None,
            "configured_sha256": expected_configured_sha256,
            "errors": ["Pilot plan manifest root must be a JSON object."],
        }
    embedded_sha = raw_plan.get("plan_sha256")
    if not isinstance(embedded_sha, str) or not embedded_sha:
        errors.append("Manifest missing valid embedded 'plan_sha256' string.")
    payload_without_hash = {k: v for k, v in raw_plan.items() if k != "plan_sha256"}
    canonical = json.dumps(payload_without_hash, indent=2, sort_keys=True)
    recomputed_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    if isinstance(embedded_sha, str) and embedded_sha and recomputed_sha != embedded_sha:
        errors.append(
            f"Embedded plan_sha256 mismatch: recomputed={recomputed_sha} != embedded={embedded_sha}"
        )
    if expected_configured_sha256 is not None and recomputed_sha != expected_configured_sha256:
        errors.append(
            f"Configured pilot_plan_manifest_sha256 mismatch: recomputed={recomputed_sha} != configured={expected_configured_sha256}"
        )
    return {
        "ok": len(errors) == 0,
        "recomputed_sha256": recomputed_sha,
        "embedded_sha256": embedded_sha,
        "configured_sha256": expected_configured_sha256,
        "errors": errors,
    }


def validate_training_config(
    config_path: Path,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate Phase 1.7 training config against locked Phase 1.6 contract and auth gates."""
    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    errors: List[str] = []
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    gov = cfg.get("governance", {})
    if gov.get("training_permitted") is not False or gov.get("execution_authorized") is not False:
        errors.append("Governance flags in config must remain strictly false during preflight.")

    tc = cfg.get("task_contract", {})
    if tc.get("version") != LOCKED_FRANKA_TASK_CONTRACT.version:
        errors.append(f"Contract version mismatch: {tc.get('version')!r} != {LOCKED_FRANKA_TASK_CONTRACT.version!r}")
    if tc.get("state_dim") != LOCKED_FRANKA_TASK_CONTRACT.state_dim:
        errors.append(f"state_dim mismatch: {tc.get('state_dim')} != {LOCKED_FRANKA_TASK_CONTRACT.state_dim}")
    if tc.get("action_dim") != LOCKED_FRANKA_TASK_CONTRACT.action_dim:
        errors.append(f"action_dim mismatch: {tc.get('action_dim')} != {LOCKED_FRANKA_TASK_CONTRACT.action_dim}")
    if tc.get("history_horizon") != LOCKED_FRANKA_TASK_CONTRACT.history_horizon:
        errors.append("history_horizon mismatch.")
    if tuple(tc.get("prediction_horizons", ())) != LOCKED_FRANKA_TASK_CONTRACT.prediction_horizons:
        errors.append("prediction_horizons mismatch.")

    ds = cfg.get("dataset", {})
    manifest_rel = ds.get("pilot_plan_manifest_path")
    manifest_path = root / manifest_rel if manifest_rel else None
    manifest_check = verify_pilot_plan_manifest_sha256(
        manifest_path if manifest_path is not None else Path("<missing>"),
        expected_configured_sha256=ds.get("pilot_plan_manifest_sha256"),
    )
    manifest_hash_ok = bool(manifest_check["ok"])
    errors.extend(manifest_check["errors"])

    auth = check_research002_auth_locks(root / "Research-002" / "src" / "world_model_vnext" / "runner.py")
    if not auth.get("ok"):
        errors.append(f"Research-002 auth lock check failed: {auth}")

    runtime = detect_runtime_stack()
    qual_ev = cfg.get("qualification_evidence", {})
    evidence = {
        "cuda_qualified": bool(qual_ev.get("cuda_qualified", False)),
        "hctt_fwdbwd_qualified": bool(qual_ev.get("hctt_fwdbwd_qualified", False)),
        "checkpoint_qualified": bool(qual_ev.get("checkpoint_qualified", False)),
    }
    all_evidence_ready = all(evidence.values())
    config_ok = len(errors) == 0
    return {
        "schema_version": "probe1_p17_preflight_report_v1.0",
        "config_valid": config_ok,
        "auth_locks": auth,
        "manifest_hash_verified": manifest_hash_ok,
        "manifest_integrity": manifest_check,
        "qualification_evidence": evidence,
        "runtime": runtime,
        "real_pilot_collected": bool(ds.get("real_pilot_collected", False)),
        "status": (
            "TRAINING_PREFLIGHT_READY"
            if (config_ok and runtime["torch_available"] and all_evidence_ready and ds.get("real_pilot_collected"))
            else ("RUNTIME_BLOCKED" if config_ok else "CONFIG_INVALID")
        ),
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 1.7 read-only training preflight.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("Research-003/configs/probe1_p17_franka_hctt256_training_config.json"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    rep = validate_training_config(args.config)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["config_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
