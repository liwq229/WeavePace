"""AdamW + ZeRO-1 optimizer, cosine LR schedule with warmup, and RNG checkpoint helpers."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer


def is_sharded(optimizer) -> bool:
    return isinstance(optimizer, ZeroRedundancyOptimizer)


def local_optimizer(optimizer):
    return optimizer.optim if is_sharded(optimizer) else optimizer


def create_optimizer(groups, kind: str = "zero1"):
    kwargs = dict(betas=(0.9, 0.95), eps=1e-8, foreach=False)
    if kind == "zero1":
        if not dist.is_initialized():
            raise ValueError("ZeRO-1 requires an initialized distributed process group")
        return ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, **kwargs)
    if kind == "adamw":
        return torch.optim.AdamW(groups, **kwargs)
    raise ValueError(f"Unknown optimizer kind: {kind!r}")


def shard_signature(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [
        [(names[id(p)], tuple(p.shape), str(p.dtype)) for p in group["params"]]
        for group in local_optimizer(optimizer).param_groups
    ]


def lr_factor(update: int, *, total_steps: int = 15000, warmup: int = 500, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay down to ``min_ratio``."""
    if update < warmup:
        return (update + 1) / warmup
    progress = min(1.0, (update - warmup) / max(total_steps - warmup, 1))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        if isinstance(state["cuda"], list):
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            torch.cuda.set_rng_state(state["cuda"])


def audit_adam_state(optimizer, *, device, require_gradients: bool = False, expected_state_entries: int | None = None) -> dict:
    """Validate that local/sharded Adam moments are allocated and match parameter shapes."""
    local = local_optimizer(optimizer)
    parameters = [p for group in local.param_groups for p in group["params"]]
    errors = []
    active = 0
    moments = 0
    state_bytes = 0
    for idx, p in enumerate(parameters):
        st = local.state.get(p, {})
        requires_state = (p.grad is not None) if require_gradients else bool(st)
        active += int(p.grad is not None)
        if requires_state and not all(k in st for k in ("exp_avg", "exp_avg_sq", "step")):
            errors.append(f"parameter {idx}: missing Adam moments/step")
        for key in ("exp_avg", "exp_avg_sq"):
            if key in st:
                val = st[key]
                if not torch.is_tensor(val) or val.shape != p.shape:
                    errors.append(f"parameter {idx}: malformed {key}")
                else:
                    moments += 1
        state_bytes += sum(v.numel() * v.element_size() for v in st.values() if torch.is_tensor(v))
    if expected_state_entries is not None and len(local.state) != expected_state_entries:
        errors.append("restored Adam state entry count differs from saved shard")
    aggregate = torch.tensor([state_bytes, moments, len(errors), active], dtype=torch.int64, device=device)
    if dist.is_initialized():
        dist.all_reduce(aggregate)
    global_bytes, global_moments, global_errors, global_active = aggregate.tolist()
    if global_errors or not global_moments:
        raise AssertionError(f"Adam state audit failed: errors={errors}, global_moments={global_moments}")
    return {
        "state_bytes": state_bytes,
        "moment_tensors": moments,
        "state_entries": len(local.state),
        "global_state_bytes": global_bytes,
        "global_moment_tensors": global_moments,
        "global_parameters_with_grad": global_active,
        "passed": True,
    }
