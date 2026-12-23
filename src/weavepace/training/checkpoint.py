"""Checkpointing for WeavePace: ZeRO-1 training resume and inference-precision BF16 export/load."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
import safetensors.torch
import torch
import torch.distributed as dist

from weavepace.models.config import WeavePaceConfig, pusht_3d_config, sim_pour_config
from weavepace.models.weavepace_pytorch import WeavePaceFlowPytorch, build_model
from weavepace.training.hashing import file_sha256, sha256_json
from weavepace.training.optimization import is_sharded, local_optimizer, restore_rng, rng_state, shard_signature

FP32_SENSITIVE_SUBSTRINGS = (
    "vision_tower.vision_model.embeddings.patch_embedding.",
    "vision_tower.vision_model.embeddings.position_embedding.",
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
)


def should_keep_fp32_for_inference(key: str) -> bool:
    """Keep all WeavePace heads/buffers plus vision embeddings and RMSNorm/adaRMS layers in FP32."""
    if not key.startswith("paligemma_with_expert."):
        return True
    return any(sel in key for sel in FP32_SENSITIVE_SUBSTRINGS)


def convert_checkpoint_to_bf16(
    src_safetensors: str | Path,
    dst_safetensors: str | Path,
) -> dict[str, Any]:
    """Convert an FP32 training ``model.safetensors`` to inference-precision BF16 safetensors.

    Backbone linear/conv weights become ``bfloat16`` while vision embeddings, RMSNorm/adaRMSNorm
    layers, and all WeavePace heads/adapters/buffers (including ``spectral_path_mix``) stay ``float32``.
    """
    src_safetensors = Path(src_safetensors)
    dst_safetensors = Path(dst_safetensors)
    dst_safetensors.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    bf16_count = 0
    fp32_count = 0
    with safe_open(str(src_safetensors), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for key in f.keys():
            t = f.get_tensor(key)
            if t.is_floating_point() and not should_keep_fp32_for_inference(key):
                tensors[key] = t.to(dtype=torch.bfloat16)
                bf16_count += 1
            else:
                tensors[key] = t.to(dtype=torch.float32) if t.is_floating_point() else t
                fp32_count += 1

    tmp_path = dst_safetensors.with_suffix(".safetensors.tmp")
    safetensors.torch.save_file(tensors, str(tmp_path), metadata=metadata)
    tmp_path.replace(dst_safetensors)
    return {
        "source_bytes": src_safetensors.stat().st_size,
        "output_bytes": dst_safetensors.stat().st_size,
        "bf16_tensors": bf16_count,
        "fp32_tensors": fp32_count,
        "sha256": file_sha256(dst_safetensors),
    }


def save_training_checkpoint(
    directory: str | Path,
    model: WeavePaceFlowPytorch,
    optimizer,
    scheduler,
    *,
    step: int,
    binding: dict[str, Any],
    stats: dict[str, Any],
    global_batch: int,
    world_size: int,
) -> None:
    """Save distributed training state (per-rank ZeRO-1/RNG shards + rank-0 model/metadata)."""
    directory = Path(directory)
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()

    sharded = is_sharded(optimizer)
    shard_path = directory / f"rank{rank}.pt"
    torch.save(
        {
            "version": 1,
            "rank": rank,
            "world_size": world_size,
            "sharded": sharded,
            "signature": shard_signature(model, optimizer),
            "optimizer": local_optimizer(optimizer).state_dict() if sharded else None,
            "groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
            "rng": rng_state(),
        },
        shard_path,
    )

    if dist.is_initialized():
        hashes = [None] * world_size
        dist.all_gather_object(hashes, {shard_path.name: file_sha256(shard_path)})
    else:
        hashes = [{shard_path.name: file_sha256(shard_path)}]

    if rank == 0:
        safetensors.torch.save_model(model, str(directory / "model.safetensors"))
        torch.save(
            {
                "step": step,
                "scheduler": scheduler.state_dict(),
                "optimizer": None if sharded else optimizer.state_dict(),
                "sharded": sharded,
                "binding": binding,
                "world_size": world_size,
                "committed_global_origin_offset": step * global_batch,
            },
            directory / "training.pt",
        )
        (directory / "normalization.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "task": model.config.task,
                    "step": step,
                    "model_config": dataclasses.asdict(model.config),
                    "binding_sha256": sha256_json(binding),
                    "model_sha256": file_sha256(directory / "model.safetensors"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        files = {p.name: file_sha256(p) for p in directory.iterdir() if p.is_file() and not p.name.startswith("rank")}
        for item in hashes:
            files.update(item)
        (directory / "complete.json").write_text(
            json.dumps({"step": step, "binding_sha256": sha256_json(binding), "files": files}, indent=2) + "\n"
        )
    if dist.is_initialized():
        dist.barrier()


def restore_training_checkpoint(
    directory: str | Path,
    model: WeavePaceFlowPytorch,
    optimizer,
    scheduler,
    *,
    binding: dict[str, Any],
) -> int:
    """Restore model weights, ZeRO-1/AdamW optimizer shard, LR scheduler, and per-rank RNG."""
    directory = Path(directory)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    complete = json.loads((directory / "complete.json").read_text())
    if complete["binding_sha256"] != sha256_json(binding):
        raise ValueError("Resume checkpoint binding differs from current training run")

    rank_name = f"rank{rank}.pt"
    required = {rank_name, "model.safetensors", "training.pt", "normalization.json"}
    if not required.issubset(complete["files"]):
        raise ValueError("Incomplete training checkpoint")
    for name in required:
        if file_sha256(directory / name) != complete["files"][name]:
            raise ValueError(f"Corrupted checkpoint file: {name}")

    safetensors.torch.load_model(model, str(directory / "model.safetensors"), strict=True)
    record = torch.load(directory / "training.pt", map_location="cpu", weights_only=False)
    shard = torch.load(directory / rank_name, map_location="cpu", weights_only=False)

    if record["binding"] != binding or record["world_size"] != world_size:
        raise ValueError("Checkpoint binding or world_size mismatch")
    if shard["sharded"] != is_sharded(optimizer):
        raise ValueError("Optimizer sharding mode mismatch")
    if shard["signature"] != shard_signature(model, optimizer):
        raise ValueError("Optimizer shard parameter layout mismatch")

    if shard["sharded"]:
        local_optimizer(optimizer).load_state_dict(shard["optimizer"])
        for group, saved in zip(optimizer.param_groups, shard["groups"], strict=True):
            group.update(saved)
    else:
        optimizer.load_state_dict(record["optimizer"])

    scheduler.load_state_dict(record["scheduler"])
    for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr(), strict=True):
        group["lr"] = lr
    restore_rng(shard["rng"])
    return int(record["step"])


def load_inference_checkpoint(
    checkpoint_dir: str | Path,
    *,
    task: str | None = None,
    dtype: str = "bfloat16",
    device: str | torch.device = "cuda",
    verify_hash: bool = True,
    require_ramped_pace: bool = True,
) -> tuple[WeavePaceFlowPytorch, dict[str, Any], dict[str, Any]]:
    """Load an inference checkpoint (BF16 or FP32 ``model.safetensors`` + ``normalization.json``)."""
    checkpoint_dir = Path(checkpoint_dir)
    weight_path = checkpoint_dir / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {checkpoint_dir}")

    meta_path = checkpoint_dir / "config.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if verify_hash and "model_sha256" in meta:
        actual = file_sha256(weight_path)
        if actual != meta["model_sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: expected {meta['model_sha256']}, got {actual}")

    resolved_task = task or meta.get("task")
    if resolved_task not in ("pusht_3d", "sim_pour"):
        raise ValueError(f"Unable to determine task for checkpoint {checkpoint_dir}; pass task='pusht_3d' or 'sim_pour'")

    effective_dtype = "float32" if str(device) == "cpu" else dtype
    if "model_config" in meta and isinstance(meta["model_config"], dict):
        cfg_dict = dict(meta["model_config"])
        cfg_dict["dtype"] = effective_dtype
        for tuple_key in ("motor_indices", "pace_indices"):
            if tuple_key in cfg_dict and isinstance(cfg_dict[tuple_key], list):
                cfg_dict[tuple_key] = tuple(cfg_dict[tuple_key])
        # Ignore metadata keys written by other WeavePace revisions so older checkpoints stay loadable.
        known = {field.name for field in dataclasses.fields(WeavePaceConfig)}
        config = WeavePaceConfig(**{k: v for k, v in cfg_dict.items() if k in known})
    elif resolved_task == "pusht_3d":
        config = pusht_3d_config(dtype=effective_dtype)
    else:
        config = sim_pour_config(dtype=effective_dtype)

    model = build_model(config)
    safetensors.torch.load_model(model, str(weight_path), strict=True)
    if require_ramped_pace and abs(float(model.spectral_path_mix.item()) - 1.0) > 1e-6:
        raise ValueError(f"Inference requires fully ramped pace clock (spectral_path_mix=1.0), got {float(model.spectral_path_mix.item())}")

    model = model.to(device).eval()

    norm_path = checkpoint_dir / "normalization.json"
    if not norm_path.is_file():
        raise FileNotFoundError(f"Missing normalization.json in {checkpoint_dir}")
    stats = json.loads(norm_path.read_text())
    return model, stats, meta
