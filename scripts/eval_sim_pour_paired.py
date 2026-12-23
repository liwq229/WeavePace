#!/usr/bin/env python3
"""Run paired alpha=1.0 and alpha=2.5 evaluations on identical MuJoCo pouring scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--simulator-dir", type=Path, default=REPO_ROOT / "simulators" / "mujoco_pour")
    p.add_argument("--fluid-python", type=Path, default=Path(sys.executable))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--skip-hash-check", action="store_true")
    a = p.parse_args()

    record = json.loads((a.assets / "manifest.json").read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for alpha in record["alphas"]:
        folder = a.output / f"alpha_{alpha:g}"
        if not (folder / "results.json").exists():
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("eval_sim_pour.py")),
                "--assets",
                str(a.assets),
                "--checkpoint",
                str(a.checkpoint),
                "--tokenizer",
                str(a.tokenizer),
                "--simulator-dir",
                str(a.simulator_dir),
                "--fluid-python",
                str(a.fluid_python),
                "--split",
                a.split,
                "--dtype",
                a.dtype,
                "--device",
                a.device,
                "--alpha",
                str(alpha),
                "--output",
                str(folder),
            ]
            if a.max_steps is not None:
                cmd += ["--max-steps", str(a.max_steps)]
            if a.max_episodes is not None:
                cmd += ["--max-episodes", str(a.max_episodes)]
            if a.skip_hash_check:
                cmd.append("--skip-hash-check")
            subprocess.run(cmd, check=True)
        outputs[alpha] = json.loads((folder / "results.json").read_text())

    base = {r["parent_seed"]: r for r in outputs[1.0]["episodes"]}
    summaries = {}
    for alpha, res in outputs.items():
        rows = res["episodes"]
        common = [r for r in rows if r["accepted"] and base[r["parent_seed"]]["accepted"]]
        total = sum(r["steps"] for r in common)
        baseline = sum(base[r["parent_seed"]]["steps"] for r in common)
        summaries[str(alpha)] = {
            "episodes": len(rows),
            "accepted": sum(r["accepted"] for r in rows),
            "mean_absolute_water_error_ml": float(np.mean([abs(r["received_ml"] - 60.0) for r in rows])),
            "mean_spill_ml": float(np.mean([r["spill_ml"] for r in rows])),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "common_success": len(common),
            "paired_steps_ratio": total / baseline if baseline else None,
            "failed_seeds": [r["parent_seed"] for r in rows if not r["accepted"]],
        }
    report = {
        "same_initial_states": True,
        "checkpoint_sha256": outputs[1.0]["plan"]["checkpoint_sha256"],
        "metrics": summaries,
    }
    (a.output / "paired_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
