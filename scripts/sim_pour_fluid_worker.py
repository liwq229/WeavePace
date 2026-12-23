#!/usr/bin/env python3
"""Isolated MuJoCo particle-fluid pouring worker speaking binary observation/JSON action pipes."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--simulator-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--strict-runtime", action="store_true")
    a = p.parse_args()

    protocol = sys.stdout.buffer
    sys.stdout = sys.stderr

    sys.path[:0] = [str(a.simulator_dir / "src"), str(a.simulator_dir / "scripts")]
    import mujoco
    from pour_fluid_run import restore_frame
    from pour_fluid_task import FluidPourEnvironment

    if a.strict_runtime and (mujoco.__version__ != "3.3.7" or np.__version__ != "2.2.6"):
        raise ValueError(f"Strict runtime requires mujoco==3.3.7 & numpy==2.2.6, got {mujoco.__version__} & {np.__version__}")

    plan = json.loads((a.output / "plan.json").read_text())
    record = json.loads((a.assets / "manifest.json").read_text())
    rows = {r["seed"]: r for r in record["episodes"]}
    results = []

    for seed in plan["source_seeds"]:
        row = rows[seed]
        folder = a.output / f"episode_{seed}"
        folder.mkdir()
        source = a.assets.parent / row["hdf5"]
        with h5py.File(source, "r") as f:
            env = FluidPourEnvironment(
                json.loads(f.attrs["config"]),
                seed,
                json.loads(f.attrs["params"]),
                f["model/xml"].asstr()[()],
            )
            restore_frame(env, f, 0)
            instruction = str(f.attrs["task_instruction"])

        trace = []
        writers = {
            k: imageio.get_writer(folder / f"{k}.partial.mp4", fps=20, codec="libx264", macro_block_size=1)
            for k in env.camera_names
        }
        try:
            while not env.done and (plan["max_steps"] is None or len(trace) < plan["max_steps"]):
                images = env.render_views()
                for name in images:
                    writers[name].append_data(images[name])
                stream = io.BytesIO()
                np.savez(
                    stream,
                    **images,
                    qpos=env.data.qpos[env.qids].copy(),
                    jaw=env.jaw,
                    instruction=instruction,
                    episode_seed=seed,
                    alpha=plan["alpha"],
                )
                packet = stream.getvalue()
                protocol.write(len(packet).to_bytes(8, "big"))
                protocol.write(packet)
                protocol.flush()

                response = sys.stdin.buffer.readline()
                if not response:
                    raise EOFError("Policy process disconnected")
                result = json.loads(response)
                command = np.asarray(result["command"])
                if command.shape != (8,) or not np.isfinite(command).all():
                    raise ValueError(f"Invalid 8D pouring command: {command}")
                info = env.step(command)
                trace.append(
                    {
                        "command": command.tolist(),
                        "actual": info["actual"].tolist(),
                        "qpos": env.data.qpos[env.qids].tolist(),
                        "received_ml": env.received,
                        "spill_ml": env.spill,
                        **result["diagnostic"],
                    }
                )

            images = env.render_views()
            for name in images:
                writers[name].append_data(images[name])
            metrics = env.metrics()
            metrics.update(
                accepted=bool(metrics["success"] and abs(env.received - 60.0) <= 2.0 and env.spill <= 3.0),
                parent_seed=seed,
                split=row["split"],
                truncated=not env.done,
                frames=len(trace) + 1,
            )
            (folder / "trace.json").write_text(json.dumps(trace))
            (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            results.append(metrics)
        finally:
            for writer in writers.values():
                writer.close()
            env.close()

        for name in writers:
            (folder / f"{name}.partial.mp4").replace(folder / f"{name}.mp4")

        (a.output / "results.json").write_text(
            json.dumps(
                {
                    "plan": plan,
                    "episodes": results,
                    "fluid_runtime": {"python": sys.version, "mujoco": mujoco.__version__, "numpy": np.__version__},
                },
                indent=2,
            )
            + "\n"
        )

    protocol.write((0).to_bytes(8, "big"))
    protocol.flush()


if __name__ == "__main__":
    main()
