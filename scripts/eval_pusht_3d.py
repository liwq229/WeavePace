#!/usr/bin/env python3
"""Closed-loop ManiSkill3 3D Push-T evaluation (20 holdout scenes x 3 seeds x 2 alphas {1.0, 2.5}, 600 steps)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

import h5py
import numpy as np
import torch

from weavepace.data.tokenizer import TaskTokenizer
from weavepace.envs.pusht_3d_env import (
    PROTOCOL,
    FarStartPushTRunner,
    episode_metrics,
    make_pusht_3d_environment,
    measured_step,
    summarize_pusht_3d,
    to_numpy,
)
from weavepace.policies.pusht_3d_policy import PushT3DPolicy
from weavepace.training.checkpoint import load_inference_checkpoint
from weavepace.training.hashing import file_sha256, sha256_json


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def holdout_rows(manifest: dict) -> dict[int, dict]:
    return {r["seed"]: r for r in manifest["initial_states"] if r["split"] == "holdout"}


def render_panel(observations: list[dict], traces: list[dict], step: int, seed: int, sample: int) -> np.ndarray:
    from PIL import Image, ImageDraw

    panel = Image.new("RGB", (224 * len(traces), 496), "#151a23")
    draw = ImageDraw.Draw(panel)
    for i, (obs, trace) in enumerate(zip(observations, traces, strict=True)):
        draw.text((224 * i + 4, 2), f"alpha={trace['alpha']}  k={step}/600", fill="white")
        draw.text((224 * i + 4, 17), f"coverage={trace['coverage'][-1]:.3f}", fill="white")
        for j, cam in enumerate(("base_camera", "hand_camera")):
            panel.paste(Image.fromarray(to_numpy(obs["sensor_data"][cam]["rgb"])[0]), (224 * i, 48 + 224 * j))
        draw.text((224 * i + 4, 32), f"seed={seed} sample={sample}", fill="white")
    return np.asarray(panel)


def run_preflight(args, manifest: dict) -> None:
    env = make_pusht_3d_environment(max_episode_steps=600)
    runner = FarStartPushTRunner(env)
    rows = holdout_rows(manifest)
    results = []
    try:
        for seed in PROTOCOL["environment_seeds"]:
            obs = runner.reset_far(seed, expected_fingerprint=rows[seed]["fingerprint"])
            source = next(r for r in manifest["episodes"] if r["seed"] == seed and r["alpha"] == 1.0)
            with h5py.File(args.data / source["file"], "r") as f:
                group = f[source["group"]]
                errors = {}
                for cam in ("base_camera", "hand_camera"):
                    img = to_numpy(obs["sensor_data"][cam]["rgb"])[0]
                    ref = group[f"obs/sensor_data/{cam}/rgb"][0]
                    errors[cam] = float(np.abs(img.astype(float) - ref).mean())
                    if errors[cam] > 1.0:
                        raise ValueError(f"Initial RGB mismatch: seed={seed}, {cam} MAE={errors[cam]:.3f}")
                for step in range(10):
                    _, state, _ = measured_step(runner, group["actions"][step])
                    for key in ("qpos", "qvel"):
                        np.testing.assert_array_equal(state[key], group[f"obs/agent/{key}"][step + 1])
                    for key in ("tee_pose", "tcp_pose", "coverage"):
                        np.testing.assert_array_equal(state[key], group[key][step + 1])
            results.append({"seed": seed, "fingerprint": rows[seed]["fingerprint"], "initial_rgb_mae": errors})
        report = {"status": "pass", "rows": results, "data_sha256": file_sha256(args.data / "manifest.json")}
        write_json(args.output / "preflight.json", report)
        print(json.dumps(report), flush=True)
    finally:
        env.close()


def run_group(args, policy: PushT3DPolicy, manifest: dict, record: dict, *, seed: int, sampling_seed: int) -> None:
    alphas = tuple(PROTOCOL["alpha"])
    n_alphas = len(alphas)
    envs, runners, observations, traces, errors = [], [], [], [], [None] * n_alphas
    writer = None
    started = time.monotonic()
    stem = f"seed_{seed}_sampling{sampling_seed}"
    video_path = args.output / "videos" / f"{stem}.mp4"
    rows = holdout_rows(manifest)
    try:
        for alpha in alphas:
            env = make_pusht_3d_environment(max_episode_steps=args.max_steps)
            runner = FarStartPushTRunner(env)
            obs = runner.reset_far(seed, expected_fingerprint=rows[seed]["fingerprint"])
            envs.append(env)
            runners.append(runner)
            observations.append(obs)
            state = runner.snapshot()
            traces.append(
                {
                    "alpha": alpha,
                    **{k: [v] for k, v in state.items()},
                    "actions": [],
                    "raw_actions": [],
                    "nu": [],
                    "clipped": [],
                    "contacts": [],
                    "plans": [],
                    "noise_seeds": [],
                }
            )
        lows = [np.asarray(e.action_space.low).reshape(7) for e in envs]
        highs = [np.asarray(e.action_space.high).reshape(7) for e in envs]

        if args.record_videos and seed in PROTOCOL["environment_seeds"][:2] and sampling_seed == 0:
            import imageio.v2 as imageio

            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                str(video_path.with_suffix(".part.mp4")),
                fps=20,
                codec="libx264",
                output_params=["-threads", "1", "-movflags", "+faststart"],
            )
            writer.append_data(render_panel(observations, traces, 0, seed, sampling_seed))

        for start in range(0, args.max_steps, 5):
            try:
                raw, noise_seed = policy.plan_batch(
                    observations,
                    alphas=alphas,
                    seed=seed,
                    sampling_seed=sampling_seed,
                    replan=start // 5,
                )
            except Exception:
                for i in range(n_alphas):
                    if errors[i] is None:
                        errors[i] = "policy_error: " + traceback.format_exc()
                break

            for i in range(n_alphas):
                if errors[i] is None:
                    traces[i]["plans"].append(raw[i])
                    traces[i]["noise_seeds"].append(noise_seed)

            for offset in range(min(5, args.max_steps - start)):
                for i, (runner, trace) in enumerate(zip(runners, traces, strict=True)):
                    if errors[i] is not None:
                        continue
                    try:
                        target = raw[i, offset, :7]
                        if not np.isfinite(raw[i, offset]).all():
                            raise ValueError("Nonfinite policy output")
                        command = np.clip(target, lows[i], highs[i]).astype(np.float32)
                        observations[i], state, contacts = measured_step(runner, command)
                        for key, value in state.items():
                            trace[key].append(value)
                        trace["actions"].append(command)
                        trace["raw_actions"].append(target)
                        trace["nu"].append(float(raw[i, offset, 7]))
                        trace["clipped"].append(command != target)
                        trace["contacts"].append(contacts)
                    except Exception:
                        errors[i] = "rollout_error: " + traceback.format_exc()
                if writer:
                    writer.append_data(render_panel(observations, traces, start + offset + 1, seed, sampling_seed))
                if all(e is not None for e in errors):
                    break
            if all(e is not None for e in errors):
                break

        if writer:
            writer.close()
            writer = None
            video_path.with_suffix(".part.mp4").replace(video_path)

        for trace, error in zip(traces, errors, strict=True):
            name = f"{stem}_A{round(trace['alpha'] * 100)}"
            trace_path = args.output / "traces" / f"{name}.npz"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(trace_path, **{k: np.asarray(v) for k, v in trace.items()})
            result = {
                "seed": seed,
                "sampling_seed": sampling_seed,
                "alpha": trace["alpha"],
                "binding_sha256": sha256_json(record),
                "initial_fingerprint": rows[seed]["fingerprint"],
                **episode_metrics(trace, horizon=args.max_steps, error=error),
                "trace": str(trace_path.relative_to(args.output)),
                "trace_sha256": file_sha256(trace_path),
                "video": str(video_path.relative_to(args.output)) if video_path.exists() else None,
                "group_wall_seconds": time.monotonic() - started,
            }
            write_json(args.output / "episodes" / f"{name}.json", result)
            print(
                json.dumps(
                    {
                        "event": "episode",
                        **{k: result[k] for k in ("seed", "sampling_seed", "alpha", "steps", "success_600", "coverage_600", "error")},
                    }
                ),
                flush=True,
            )
    finally:
        if writer:
            writer.close()
        for env in envs:
            env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["preflight", "prepare", "evaluate", "summarize"], required=True)
    p.add_argument("--data", type=Path, required=True, help="Path to 3D Push-T dataset directory")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to 3D Push-T checkpoint directory")
    p.add_argument("--tokenizer", type=Path, default=None, help="Path to paligemma_tokenizer.model")
    p.add_argument("--output", type=Path, required=True, help="Output evaluation directory")
    p.add_argument("--seeds", type=int, nargs="+", default=PROTOCOL["environment_seeds"])
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=PROTOCOL["sampling_seeds"])
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--record-videos", action="store_true")
    p.add_argument("--skip-hash-check", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(1)
    manifest = json.loads((args.data / "manifest.json").read_text())

    if args.stage == "preflight":
        run_preflight(args, manifest)
        return

    if args.stage == "summarize":
        record = json.loads((args.output / "evaluation.json").read_text())
        rows = [json.loads(f.read_text()) for f in sorted((args.output / "episodes").glob("*.json"))]
        expected = len(record["environment_seeds"]) * len(record["sampling_seeds"]) * len(PROTOCOL["alpha"])
        summary = summarize_pusht_3d(rows, expected=expected)
        summary["binding_sha256"] = sha256_json(record)
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.checkpoint is None or args.tokenizer is None:
        p.error("--checkpoint and --tokenizer are required for prepare/evaluate")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    record = {
        "protocol": PROTOCOL,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint / "model.safetensors"),
        "data_sha256": file_sha256(args.data / "manifest.json"),
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "environment_seeds": args.seeds,
        "sampling_seeds": args.sampling_seeds,
        "max_steps": args.max_steps,
        "dtype": args.dtype,
    }
    if args.stage == "prepare":
        write_json(args.output / "evaluation.json", record)
        print(json.dumps({"prepared": True, "episodes": len(args.seeds) * len(args.sampling_seeds) * len(PROTOCOL["alpha"])}), flush=True)
        return

    eval_json = args.output / "evaluation.json"
    if not eval_json.exists():
        write_json(eval_json, record)
    else:
        record = json.loads(eval_json.read_text())

    jobs = [(s, r) for r in args.sampling_seeds for s in args.seeds][args.shard :: args.shards]
    remaining = [
        (seed, sample)
        for seed, sample in jobs
        if not all((args.output / "episodes" / f"seed_{seed}_sampling{sample}_A{round(a * 100)}.json").exists() for a in PROTOCOL["alpha"])
    ]
    if not remaining:
        return

    model, stats, _ = load_inference_checkpoint(
        args.checkpoint,
        task="pusht_3d",
        dtype=args.dtype,
        device=args.device,
        verify_hash=not args.skip_hash_check,
    )
    tokenizer = TaskTokenizer(max_len=model.config.max_token_len, path=args.tokenizer)
    policy = PushT3DPolicy(model, tokenizer, stats, device=args.device)
    for seed, sample in remaining:
        run_group(args, policy, manifest, record, seed=seed, sampling_seed=sample)


if __name__ == "__main__":
    main()
