#!/usr/bin/env python3
"""Distributed PyTorch DDP (+ ZeRO-1) training for WeavePace on MuJoCo Simulated Fluid Pouring."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from weavepace.data.sim_pour import (
    OriginBatchSampler,
    SimPourBudgetSampler,
    SimPourDataset,
    make_sim_pour_observation,
)
from weavepace.data.tokenizer import TaskTokenizer
from weavepace.models.config import sim_pour_config
from weavepace.models.weavepace_pytorch import SIM_POUR_NEW_PREFIXES, SimPourWeavePacePytorch, initialize_from_pi05_base
from weavepace.training.checkpoint import restore_training_checkpoint, save_training_checkpoint
from weavepace.training.hashing import file_sha256, sha256_json
from weavepace.training.optimization import audit_adam_state, create_optimizer, lr_factor, shard_signature


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True, help="Path to datasets/sim_pour/assets directory (contains manifest.json)")
    p.add_argument("--base", type=Path, required=True, help="Path to pretrained pi05_base_pytorch directory or model.safetensors")
    p.add_argument("--tokenizer", type=Path, required=True, help="Path to paligemma_tokenizer.model")
    p.add_argument("--output", type=Path, required=True, help="Output run directory")
    p.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from")
    p.add_argument("--expected-world-size", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--global-batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--save-steps", type=int, nargs="+", default=[3000, 6000, 9000, 12000, 15000])
    p.add_argument("--stop-after", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--optimizer", choices=["zero1", "adamw"], default="zero1")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.expected_world_size or args.microbatch < 1 or args.global_batch % (world * args.microbatch):
        raise ValueError(f"Invalid rank/batch layout: world={world}, expected={args.expected_world_size}, mb={args.microbatch}, gb={args.global_batch}")

    end = args.stop_after if args.stop_after is not None else args.steps
    if not 0 < end <= args.steps:
        raise ValueError("Invalid stop step")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=45))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dataset = SimPourDataset(args.assets, split="train", verify=(rank == 0))
    dist.barrier()

    config = sim_pour_config(dtype="float32")
    model = SimPourWeavePacePytorch(config)
    base_weight = args.base / "model.safetensors" if args.base.is_dir() else args.base
    if not args.resume:
        initialize_from_pi05_base(model, base_weight)

    model.float().to(device)
    model.gradient_checkpointing_enable()
    model.train()

    groups = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(SIM_POUR_NEW_PREFIXES) == is_new],
            "lr": args.lr,
            "weight_decay": 0.01,
            "group": "new" if is_new else "backbone",
        }
        for is_new in (False, True)
    ]
    optimizer = create_optimizer(groups, args.optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, total_steps=args.steps, warmup=args.warmup)
    )
    tokenizer = TaskTokenizer(max_len=config.max_token_len, path=args.tokenizer)

    binding = None
    if rank == 0:
        binding = json.loads(
            json.dumps(
                {
                    "task": "sim_pour",
                    "data_sha256": sha256_json(dataset.record),
                    "normalization_sha256": sha256_json(dataset.stats),
                    "base_sha256": file_sha256(base_weight),
                    "tokenizer_sha256": tokenizer.sha256,
                    "model_config": dataclasses.asdict(config),
                    "world_size": world,
                    "recipe": {
                        k: getattr(args, k)
                        for k in ("seed", "microbatch", "global_batch", "steps", "warmup", "lr", "save_steps", "optimizer")
                    },
                }
            )
        )
    msg = [binding]
    dist.broadcast_object_list(msg, src=0)
    binding = msg[0]

    if rank == 0:
        if args.output.exists() and not args.resume:
            raise FileExistsError(f"Output directory exists; pass --resume to continue: {args.output}")
        args.output.mkdir(parents=True, exist_ok=True)
        run_json = args.output / "run.json"
        if run_json.exists() and json.loads(run_json.read_text()) != binding:
            raise ValueError("Output directory belongs to a different training configuration")
        run_json.write_text(json.dumps(binding, indent=2) + "\n")
        for fname in ("manifest.json", "schema.json", "normalization.json", "evaluation_config.json"):
            src = args.assets / fname
            if src.is_file():
                shutil.copyfile(src, args.output / f"data_{fname}")
    dist.barrier()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    start = restore_training_checkpoint(args.resume, model, optimizer, scheduler, binding=binding) if args.resume else 0
    if start >= end:
        raise ValueError(f"Resume step ({start}) already reached target end ({end})")

    base_sampler = OriginBatchSampler(
        len(dataset),
        seed=args.seed,
        rank=rank,
        world_size=world,
        microbatch=args.microbatch,
        global_batch=args.global_batch,
        start_step=start,
        end_step=end,
    )
    sampler = SimPourBudgetSampler(base_sampler, dataset.probabilities, dataset=dataset)
    loader = iter(
        DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=args.workers,
            pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed + rank + 12345),
            persistent_workers=args.workers > 0,
        )
    )
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=True, gradient_as_bucket_view=True)

    # Verify ZeRO-1 partitions every trainable parameter exactly once across ranks.
    signatures = [None] * world
    dist.all_gather_object(signatures, shard_signature(model, optimizer))
    names = [[item[0] for group in sig for item in group] for sig in signatures]
    flat = [n for shard in names for n in shard]
    if len(flat) != len(set(flat)) or set(flat) != {n for n, p in model.named_parameters() if p.requires_grad}:
        raise AssertionError("Optimizer parameter partition mismatch across ranks")

    accum = args.global_batch // (world * args.microbatch)
    save_steps = set(args.save_steps)
    torch.cuda.reset_peak_memory_stats()

    for step in range(start, end):
        model.set_training_step(step)
        begun = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        alpha_sums = torch.zeros((len(dataset.alphas), 3), device=device, dtype=torch.float64)

        for _ in range(accum):
            batch_data = next(loader)
            obs = make_sim_pour_observation(batch_data, tokenizer, device)
            actions = torch.as_tensor(batch_data["actions"], device=device).float()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, metrics = ddp(obs, actions)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
                (loss / accum).backward()
            for k, alpha in enumerate(dataset.alphas):
                sel = obs.alpha_condition == float(alpha)
                alpha_sums[k, 0] += sel.sum()
                alpha_sums[k, 1] += metrics["robot_fm_per_sample"][sel].sum().double()
                alpha_sums[k, 2] += metrics["nu_fm_per_sample"][sel].sum().double()
            loss_sum += float(loss.detach()) / accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient norm at step {step + 1}")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        dist.all_reduce(alpha_sums)

        opt_audit = audit_adam_state(optimizer, device=device, require_gradients=True)
        if rank == 0:
            alpha_metrics = {
                str(alpha): {
                    "count": int(vals[0]),
                    "robot_fm": float(vals[1] / vals[0]) if vals[0] else None,
                    "nu_fm": float(vals[2] / vals[0]) if vals[0] else None,
                }
                for alpha, vals in zip(dataset.alphas, alpha_sums.cpu().tolist(), strict=True)
            }
            event = {
                "step": step + 1,
                "loss": loss_sum,
                "grad_norm": grad_norm,
                "lr": optimizer.param_groups[0]["lr"],
                "path_mix": float(model.spectral_path_mix.item()),
                "gate_L_mean": float(model.spectral_cross_causal.last_gate_L_mean.item()),
                "gate_H_mean": float(model.spectral_cross_causal.last_gate_H_mean.item()),
                "seconds": time.monotonic() - begun,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "optimizer_moments": opt_audit["global_moment_tensors"],
                "alpha_metrics": alpha_metrics,
            }
            print(json.dumps(event), flush=True)
            with (args.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")

        if (step + 1) in save_steps or (step + 1) == end:
            save_training_checkpoint(
                args.output / "checkpoints" / f"{step + 1:06d}",
                model,
                optimizer,
                scheduler,
                step=step + 1,
                binding=binding,
                stats=dataset.stats,
                global_batch=args.global_batch,
                world_size=world,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
