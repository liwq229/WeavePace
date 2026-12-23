#!/usr/bin/env python3
"""Convert an FP32 WeavePace checkpoint to inference-precision BF16 safetensors."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import shutil

from weavepace.models.config import pusht_3d_config, sim_pour_config
from weavepace.training.checkpoint import convert_checkpoint_to_bf16
from weavepace.training.hashing import file_sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["pusht_3d", "sim_pour"], required=True)
    p.add_argument("--src", type=Path, required=True, help="Source FP32 model.safetensors or checkpoint directory")
    p.add_argument("--normalization", type=Path, required=True, help="Path to normalization.json")
    p.add_argument("--dst", type=Path, required=True, help="Destination inference checkpoint directory")
    p.add_argument("--step", type=int, required=True, help="Training step number")
    args = p.parse_args()

    src_weights = args.src / "model.safetensors" if args.src.is_dir() else args.src
    args.dst.mkdir(parents=True, exist_ok=True)
    dst_weights = args.dst / "model.safetensors"

    info = convert_checkpoint_to_bf16(src_weights, dst_weights)
    shutil.copyfile(args.normalization, args.dst / "normalization.json")

    cfg = pusht_3d_config(dtype="bfloat16") if args.task == "pusht_3d" else sim_pour_config(dtype="bfloat16")
    meta = {
        "task": args.task,
        "step": args.step,
        "precision": "bfloat16_backbone_fp32_sensitive_and_heads",
        "model_config": dataclasses.asdict(cfg),
        "source_fp32_sha256": file_sha256(src_weights),
        "model_sha256": info["sha256"],
        "normalization_sha256": file_sha256(args.dst / "normalization.json"),
        "bf16_tensors": info["bf16_tensors"],
        "fp32_tensors": info["fp32_tensors"],
    }
    (args.dst / "config.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
