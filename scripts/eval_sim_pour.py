#!/usr/bin/env python3
"""Closed-loop MuJoCo Simulated Fluid Pouring evaluation using an isolated fluid worker over pipes."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from weavepace.data.tokenizer import TaskTokenizer
from weavepace.policies.sim_pour_policy import SimPourPolicy
from weavepace.training.checkpoint import load_inference_checkpoint
from weavepace.training.hashing import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_exact(stream, count: int) -> bytes:
    chunks = []
    while count:
        part = stream.read(count)
        if not part:
            raise EOFError("Fluid simulator worker exited unexpectedly")
        chunks.append(part)
        count -= len(part)
    return b"".join(chunks)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True, help="Path to datasets/sim_pour/assets directory (contains manifest.json)")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to WeavePace sim_pour checkpoint directory")
    p.add_argument("--tokenizer", type=Path, required=True, help="Path to paligemma_tokenizer.model")
    p.add_argument("--output", type=Path, required=True, help="Output evaluation directory")
    p.add_argument(
        "--simulator-dir",
        type=Path,
        default=REPO_ROOT / "simulators" / "mujoco_pour",
        help="Path to MuJoCo pouring simulator directory",
    )
    p.add_argument(
        "--fluid-python",
        type=Path,
        default=Path(sys.executable),
        help="Python binary with mujoco>=3.3.7, numba, scikit-image, h5py, imageio",
    )
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--alpha", type=float, required=True, help="Speed scaling factor (1.0 or 2.5)")
    p.add_argument("--prefix", type=int, choices=[4, 8], default=None)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--strict-runtime", action="store_true")
    p.add_argument("--skip-hash-check", action="store_true")
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f"Output directory already exists: {a.output}")
    if not a.fluid_python.is_file():
        raise FileNotFoundError(f"Fluid worker Python not found: {a.fluid_python}")

    record = json.loads((a.assets / "manifest.json").read_text())
    schema = json.loads((a.assets / "schema.json").read_text())
    if a.alpha not in record["alphas"]:
        raise ValueError(f"Requested alpha={a.alpha} not in supported alphas {record['alphas']}")
    action_steps = a.prefix if a.prefix is not None else int(schema["execution_prefix"])

    model, stats, _ = load_inference_checkpoint(
        a.checkpoint,
        task="sim_pour",
        dtype=a.dtype,
        device=a.device,
        verify_hash=not a.skip_hash_check,
    )
    tokenizer = TaskTokenizer(max_len=model.config.max_token_len, path=a.tokenizer)
    policy = SimPourPolicy(
        model,
        tokenizer,
        stats,
        alphas=record["alphas"],
        action_steps=action_steps,
        device=a.device,
        sampling_seed=a.seed,
    )

    episodes = [r for r in record["episodes"] if r["split"] == a.split]
    if a.max_episodes is not None:
        episodes = episodes[: a.max_episodes]

    a.output.mkdir(parents=True)
    plan = {
        "split": a.split,
        "alpha": a.alpha,
        "prefix": policy.action_steps,
        "checkpoint": str(a.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(a.checkpoint / "model.safetensors"),
        "source_seeds": [r["seed"] for r in episodes],
        "diagnostic": bool(a.max_steps is not None),
        "max_steps": a.max_steps,
    }
    (a.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    worker_cmd = [
        str(a.fluid_python),
        str(Path(__file__).with_name("sim_pour_fluid_worker.py")),
        "--assets",
        str(a.assets.resolve()),
        "--simulator-dir",
        str(a.simulator_dir.resolve()),
        "--output",
        str(a.output.resolve()),
    ]
    if a.strict_runtime:
        worker_cmd.append("--strict-runtime")
    env = dict(
        os.environ,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    worker = subprocess.Popen(worker_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    last_seed = None
    requests = 0
    try:
        while True:
            size = int.from_bytes(read_exact(worker.stdout, 8), "big")
            if size == 0:
                break
            if size > 2_000_000:
                raise ValueError(f"Oversized observation packet: {size} bytes")
            with np.load(io.BytesIO(read_exact(worker.stdout, size)), allow_pickle=False) as payload:
                seed = int(payload["episode_seed"])
                if seed != last_seed:
                    policy.reset(seed=seed)
                    last_seed = seed
                obs = {
                    "images": {k: payload[k] for k in ("external", "cup_close", "wrist")},
                    "qpos": payload["qpos"],
                    "jaw": float(payload["jaw"]),
                    "instruction": str(payload["instruction"]),
                }
                command, diagnostic = policy.act(obs, alpha=float(payload["alpha"]))
            worker.stdin.write((json.dumps({"command": command.tolist(), "diagnostic": diagnostic}) + "\n").encode())
            worker.stdin.flush()
            requests += 1
        if worker.wait() != 0:
            raise RuntimeError("Fluid evaluation worker exited with non-zero status")
    finally:
        if worker.poll() is None:
            worker.terminate()
            worker.wait()

    result = json.loads((a.output / "results.json").read_text())
    result["policy_requests"] = requests
    (a.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "evaluated": len(result["episodes"]),
                "accepted": sum(r["accepted"] for r in result["episodes"]),
                "mean_volume_mae_ml": float(np.mean([abs(r["received_ml"] - 60.0) for r in result["episodes"]])),
                "mean_spill_ml": float(np.mean([r["spill_ml"] for r in result["episodes"]])),
                "policy_requests": requests,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
