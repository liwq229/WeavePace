#!/usr/bin/env python3
"""Distributed PyTorch DDP (+ ZeRO-1) training for WeavePace on ManiSkill3 3D Push-T."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from weavepace.data.pusht_3d import BudgetBatchSampler, PushT3DDataset, make_pusht_3d_observation
from weavepace.data.tokenizer import TaskTokenizer
from weavepace.models.config import pusht_3d_config
from weavepace.models.weavepace_pytorch import PushT3DWeavePacePytorch, initialize_from_pi05_base
from weavepace.training.checkpoint import restore_training_checkpoint, save_training_checkpoint
from weavepace.training.hashing import file_sha256, sha256_json
from weavepace.training.optimization import create_optimizer, local_optimizer, lr_factor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Path to 3D Push-T dataset directory (contains manifest.json)")
    p.add_argument("--base", type=Path, required=True, help="Path to pretrained pi05_base_pytorch directory or model.safetensors")
    p.add_argument("--tokenizer", type=Path, required=True, help="Path to paligemma_tokenizer.model")
    p.add_argument("--output", type=Path, required=True, help="Output run directory")
    p.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from")
    p.add_argument("--expected-world-size", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--global-batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--cosine-end", type=int, default=5000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--stop-after", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimizer", choices=["zero1", "adamw"], default="zero1")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.expected_world_size or args.microbatch < 1 or args.global_batch % (world * args.microbatch):
        raise ValueError(f"Invalid rank/batch layout: world={world}, expected={args.expected_world_size}, mb={args.microbatch}, gb={args.global_batch}")

    end = args.stop_after if args.stop_after is not None else args.steps
    if not 0 < end <= args.steps or not 0 < args.warmup < args.cosine_end <= args.steps:
        raise ValueError("Invalid training/warmup/cosine schedule")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=40))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dataset = PushT3DDataset(args.data, split="train", verify=(rank == 0))
    dist.barrier()

    config = pusht_3d_config(dtype="float32")
    model = PushT3DWeavePacePytorch(config)
    base_weight = args.base / "model.safetensors" if args.base.is_dir() else args.base
    if not args.resume:
        initialize_from_pi05_base(model, base_weight)

    model.float().to(device)
    model.gradient_checkpointing_enable()
    model.train()

    tokenizer = TaskTokenizer(max_len=config.max_token_len, path=args.tokenizer)
    optimizer = create_optimizer([{"params": list(model.parameters()), "lr": args.lr, "weight_decay": 0.01}], args.optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, total_steps=args.cosine_end, warmup=args.warmup)
    )

    binding = None
    if rank == 0:
        binding = json.loads(
            json.dumps(
                {
                    "task": "pusht_3d",
                    "data_sha256": dataset.manifest_sha256,
                    "normalization_sha256": sha256_json(dataset.stats),
                    "base_sha256": file_sha256(base_weight),
                    "tokenizer_sha256": tokenizer.sha256,
                    "model_config": dataclasses.asdict(config),
                    "world_size": world,
                    "recipe": {
                        k: getattr(args, k)
                        for k in ("seed", "microbatch", "global_batch", "steps", "warmup", "cosine_end", "lr", "save_every", "optimizer")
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
        print(
            json.dumps(
                {
                    "event": "initialized",
                    "task": "pusht_3d",
                    "origins": len(dataset),
                    "world_size": world,
                    "microbatch": args.microbatch,
                    "global_batch": args.global_batch,
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
            ),
            flush=True,
        )
    dist.barrier()

    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=True, gradient_as_bucket_view=True)
    torch.manual_seed(args.seed + rank + 1000)
    np.random.seed(args.seed + rank + 1000)
    random.seed(args.seed + rank + 1000)

    start = restore_training_checkpoint(args.resume, model, optimizer, scheduler, binding=binding) if args.resume else 0
    if start >= end:
        raise ValueError(f"Resume step ({start}) already reached target end ({end})")

    sampler = BudgetBatchSampler(
        dataset.sampling_weights(),
        seed=args.seed,
        rank=rank,
        world_size=world,
        microbatch=args.microbatch,
        global_batch=args.global_batch,
        start_step=start,
        end_step=end,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
        **({"prefetch_factor": 2, "multiprocessing_context": "spawn"} if args.workers else {}),
    )
    batches = iter(loader)
    accum = args.global_batch // (world * args.microbatch)

    for step in range(start, end):
        begun = time.monotonic()
        optimizer.zero_grad(set_to_none=False)
        model.set_training_step(step)
        stats_vec = torch.zeros(5, device=device, dtype=torch.float32)

        for _ in range(accum):
            batch = next(batches)
            obs = make_pusht_3d_observation(batch, tokenizer, device)
            actions = batch["actions"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, step_metrics = ddp(obs, actions)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
            (loss / accum).backward()
            stats_vec[0] += loss.detach().float() / accum
            stats_vec[1] += step_metrics["joint_fm"].detach().float() / accum
            stats_vec[2] += step_metrics["nu_fm"].detach().float() / accum
            if "gate_L_mean" in step_metrics:
                stats_vec[3] += step_metrics["gate_L_mean"].detach().float() / accum
                stats_vec[4] += step_metrics["gate_H_mean"].detach().float() / accum
            del loss, step_metrics

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        used_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        dist.all_reduce(stats_vec)

        if rank == 0:
            event = {
                "step": step + 1,
                "loss": stats_vec[0].item() / world,
                "joint_fm": stats_vec[1].item() / world,
                "nu_fm": stats_vec[2].item() / world,
                "path_mix": float(model.spectral_path_mix.item()),
                "gate_L_mean": stats_vec[3].item() / world,
                "gate_H_mean": stats_vec[4].item() / world,
                "grad_norm": float(grad_norm.item()),
                "lr": used_lr,
                "seconds": time.monotonic() - begun,
                "max_allocated_gib_rank0": torch.cuda.max_memory_allocated() / 2**30,
                "optimizer_states_rank0": len(local_optimizer(optimizer).state),
            }
            print(json.dumps(event), flush=True)
            with (args.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")

        if (step + 1) % args.save_every == 0 or (step + 1) == end:
            save_training_checkpoint(
                args.output / f"step_{step + 1:06d}",
                model,
                optimizer,
                scheduler,
                step=step + 1,
                binding=binding,
                stats=dataset.stats,
                global_batch=args.global_batch,
                world_size=world,
            )

    dataset.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
