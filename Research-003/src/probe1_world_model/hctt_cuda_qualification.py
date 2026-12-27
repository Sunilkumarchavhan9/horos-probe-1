"""Phase 1.8B — Real HCTT-256 CUDA runtime, forward/backward & checkpoint qualification.

Reuses ``Research-002/src/world_model_vnext/hctt.py`` (``HCTTWorldModel``) directly
without modifying any Research-002 contract or creating a duplicate Transformer.

Uses explicitly labeled SYNTHETIC tensors strictly for software runtime qualification —
NOT collected simulator data or evidence of learned dynamics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional


def _ensure_research002_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    r002_src = repo_root / "Research-002" / "src"
    if str(r002_src) not in sys.path:
        sys.path.insert(0, str(r002_src))


def check_cuda_runtime() -> Dict[str, Any]:
    """Verify PyTorch import, CUDA availability, tensor math, sync, and peak VRAM."""
    if importlib.util.find_spec("torch") is None:
        return {"status": "PYTORCH_RUNTIME_BLOCKED", "reason": "torch is not installed in active Python runtime."}
    import torch  # type: ignore

    if not torch.cuda.is_available():
        return {
            "status": "PYTORCH_RUNTIME_BLOCKED",
            "torch_version": str(torch.__version__),
            "reason": "torch.cuda.is_available() is False.",
        }

    device = torch.device("cuda:0")
    torch.empty(1, device=device)  # initialize CUDA caching allocator before peak-stat reset
    torch.cuda.reset_peak_memory_stats(device)
    a = torch.randn((256, 256), device=device, dtype=torch.float32)
    b = torch.randn((256, 256), device=device, dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize(device)
    if c.device.type != "cuda" or not bool(torch.isfinite(c).all()):
        return {"status": "IMPLEMENTATION_FAILED", "reason": "CUDA matmul produced non-finite or CPU tensor."}

    cap = torch.cuda.get_device_capability(device)
    return {
        "status": "CUDA_RUNTIME_READY",
        "torch_version": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "matmul_device": str(c.device),
        "matmul_finite": True,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 3),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 3),
    }


def run_hctt_cuda_qualification(
    checkpoint_dir: Path,
    *,
    task: str = "peg_in_hole",
    batch_size: int = 2,
    future_horizon: int = 20,
    seed: int = 3402026,
) -> Dict[str, Any]:
    """Run full CUDA forward/backward, optimizer step, and checkpoint round-trip on HCTTWorldModel."""
    cuda_info = check_cuda_runtime()
    if cuda_info["status"] != "CUDA_RUNTIME_READY":
        return {
            "cuda_verdict": cuda_info["status"],
            "hctt_fwdbwd_verdict": "PYTORCH_RUNTIME_BLOCKED",
            "checkpoint_verdict": "PYTORCH_RUNTIME_BLOCKED",
            "cuda": cuda_info,
        }

    _ensure_research002_on_path()
    import torch  # type: ignore
    from world_model_vnext.contracts import LOCKED_HCTT_CONFIG, get_task_interface  # type: ignore
    from world_model_vnext.hctt import HCTTWorldModel  # type: ignore

    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)

    spec = get_task_interface(task)
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    # Explicitly labeled SYNTHETIC tensors strictly for software runtime qualification
    H_hist = LOCKED_HCTT_CONFIG.history_horizon
    hist_states = torch.randn((batch_size, H_hist, spec.state_dim), device=device)
    hist_prev_actions = torch.randn((batch_size, H_hist, spec.action_dim), device=device)
    hist_wrenches = torch.randn((batch_size, H_hist, spec.wrench_dim), device=device)
    hist_mask = torch.ones((batch_size, H_hist), dtype=torch.bool, device=device)
    future_actions = torch.randn((batch_size, future_horizon, spec.action_dim), device=device)
    future_action_mask = torch.ones((batch_size, future_horizon), dtype=torch.bool, device=device)
    target_states = torch.randn((batch_size, future_horizon, spec.state_dim), device=device)

    model.train()
    out1 = model(
        task=task,
        hist_states=hist_states,
        hist_prev_actions=hist_prev_actions,
        hist_wrenches=hist_wrenches,
        hist_mask=hist_mask,
        future_actions=future_actions,
        future_action_mask=future_action_mask,
    )
    pred1 = out1["pred_next_states"]
    assert pred1.shape == (batch_size, future_horizon, spec.state_dim)
    assert pred1.device.type == "cuda"
    loss1 = torch.mean((pred1 - target_states) ** 2)
    assert bool(torch.isfinite(loss1).item())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad()
    loss1.backward()

    grad_norms = []
    nonzero_grad_params = 0
    all_grads_finite = True
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            if not bool(torch.isfinite(p.grad).all().item()):
                all_grads_finite = False
            gn = float(p.grad.detach().norm().item())
            grad_norms.append(gn)
            if gn > 0.0:
                nonzero_grad_params += 1
    assert all_grads_finite and nonzero_grad_params > 0

    opt.step()
    out2 = model(
        task=task,
        hist_states=hist_states,
        hist_prev_actions=hist_prev_actions,
        hist_wrenches=hist_wrenches,
        hist_mask=hist_mask,
        future_actions=future_actions,
        future_action_mask=future_action_mask,
    )
    loss2 = torch.mean((out2["pred_next_states"] - target_states) ** 2)
    torch.cuda.synchronize(device)

    # Checkpoint save & reload round-trip
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "hctt256_cuda_qual_synthetic.pt"
    model.eval()
    with torch.no_grad():
        eval_ref = model(
            task=task,
            hist_states=hist_states,
            hist_prev_actions=hist_prev_actions,
            hist_wrenches=hist_wrenches,
            hist_mask=hist_mask,
            future_actions=future_actions,
            future_action_mask=future_action_mask,
        )["pred_next_states"]
    torch.save({"state_dict": model.state_dict(), "task": task, "synthetic_qualification": True}, ckpt_path)

    reloaded = HCTTWorldModel(LOCKED_HCTT_CONFIG).to(device)
    loaded_obj = torch.load(ckpt_path, map_location=device, weights_only=True)
    reloaded.load_state_dict(loaded_obj["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        eval_reloaded = reloaded(
            task=task,
            hist_states=hist_states,
            hist_prev_actions=hist_prev_actions,
            hist_wrenches=hist_wrenches,
            hist_mask=hist_mask,
            future_actions=future_actions,
            future_action_mask=future_action_mask,
        )["pred_next_states"]

    max_eval_diff = float(torch.max(torch.abs(eval_ref - eval_reloaded)).item())
    ckpt_ok = max_eval_diff <= 1e-6

    return {
        "cuda_verdict": "CUDA_RUNTIME_READY",
        "hctt_fwdbwd_verdict": "HCTT_FORWARD_BACKWARD_READY",
        "checkpoint_verdict": "CHECKPOINT_ROUNDTRIP_READY" if ckpt_ok else "IMPLEMENTATION_FAILED",
        "task_qualified": task,
        "parameter_count": param_count,
        "loss_step1": float(loss1.detach().item()),
        "loss_step2": float(loss2.detach().item()),
        "all_grads_finite": all_grads_finite,
        "nonzero_grad_params": nonzero_grad_params,
        "max_grad_norm": max(grad_norms) if grad_norms else 0.0,
        "max_checkpoint_eval_diff": max_eval_diff,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 3),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 3),
        "cuda": cuda_info,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1.8B HCTT-256 CUDA qualification runner.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("Research-003/reports/phase1_8b/tmp_ckpt"))
    args = parser.parse_args(argv)
    res = run_hctt_cuda_qualification(args.checkpoint_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["cuda_verdict"] == "CUDA_RUNTIME_READY" and res["checkpoint_verdict"] == "CHECKPOINT_ROUNDTRIP_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
