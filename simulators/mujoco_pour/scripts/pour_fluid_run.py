"""State restoration and rollout collector for the MuJoCo particle-fluid pouring environment."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import h5py
import imageio.v2 as imageio
import mujoco
import numpy as np
import yaml

from pour_fluid_task import STATE_SPEC, FluidPourEnvironment, FluidPourExpert

ROOT = Path(__file__).resolve().parents[1]


def split_snapshot(env):
    state, meta = env.snapshot()
    fluid = {key: meta.pop("fluid_" + key) for key in ["p", "v", "density"]}
    return state, meta, fluid


def restore_frame(env, h5_file, index):
    meta = json.loads(h5_file["privileged/metadata_json"].asstr()[index])
    meta.update({f"fluid_{key}": h5_file[f"privileged/fluid_{key}"][index] for key in ["p", "v", "density"]})
    env.restore(h5_file["privileged/integration"][index], meta)


def collect(cfg, seed, out):
    env = FluidPourEnvironment(cfg, seed)
    expert = FluidPourExpert(env)
    traj_dir = out / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    frames, states, metas = [], [], []
    fluid = {k: [] for k in ["p", "v", "density"]}
    times, qpos, qvel, actions, actual, phases, metrics, contacts = [], [], [], [], [], [], [], []
    t0 = time.monotonic()
    try:
        while True:
            state, meta, particles = split_snapshot(env)
            frames.append(env.render())
            states.append(state)
            metas.append(meta)
            times.append(float(env.data.time))
            qpos.append(env.data.qpos.copy())
            qvel.append(env.data.qvel.copy())
            metrics.append(env.state_metrics())
            for k in fluid:
                fluid[k].append(particles[k])
            if env.done:
                break
            command = expert.act()
            phases.append(expert.phase)
            info = env.step(command)
            actions.append(command)
            actual.append(info["actual"])
            contacts.append(info["bilateral_contact_substeps"])
        result = env.metrics()
        result.update(corrections=expert.corrections, wall_seconds=time.monotonic() - t0)
        with h5py.File(traj_dir / f"episode_{seed}.h5", "w") as f:
            f.attrs.update(
                schema="weavepace_mujoco_pour_fluid_v2",
                task=env.task,
                seed=seed,
                config=json.dumps(cfg),
                params=json.dumps(env.params),
                metrics=json.dumps(result),
                state_spec=int(STATE_SPEC),
                mujoco_version=mujoco.__version__,
                action_units=json.dumps(["rad"] * 7 + ["m"]),
                action_names=json.dumps([f"joint{i}_target" for i in range(1, 8)] + ["total_jaw_gap"]),
                rgb_layout="HWC RGB uint8 top-left origin",
                fluid_method="CPU PBF with SPH density constraints, symmetric XSPH and two-way impulse coupling",
                particle_volume_m3=env.fluid.volume,
            )
            f.create_dataset("model/xml", data=env.xml)
            f.create_dataset("model/joint_bounds", data=np.vstack([env.bounds, [0, 0.08]]))
            f.create_dataset("model/robot_qpos_indices", data=env.qids)
            f.create_dataset("model/gripper_qpos_indices", data=env.finger_qids)
            for name, values in [
                ("time", times),
                ("observations/rgb", frames),
                ("observations/proprio_qpos", np.asarray(qpos)[:, env.qids]),
                ("observations/proprio_qvel", np.asarray(qvel)[:, env.dids]),
                ("observations/gripper_width", np.asarray(qpos)[:, env.finger_qids].sum(1)),
                ("actions/command", actions),
                ("actions/actual", actual),
                ("actions/duration", np.full(len(actions), env.dt)),
                ("privileged/integration", states),
                ("privileged/qpos_all", qpos),
                ("privileged/qvel_all", qvel),
                ("diagnostics/bilateral_contact_substeps", contacts),
            ]:
                f.create_dataset(name, data=np.asarray(values), compression="gzip", compression_opts=1)
            for k in fluid:
                f.create_dataset("privileged/fluid_" + k, data=np.asarray(fluid[k]), compression="gzip", compression_opts=1)
            for name, values in [
                ("diagnostics/phase", phases),
                ("privileged/metadata_json", [json.dumps(m) for m in metas]),
                ("privileged/process_json", [json.dumps(m) for m in metrics]),
            ]:
                f.create_dataset(name, data=np.array(values, dtype=h5py.string_dtype()))
        return result
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[100])
    p.add_argument("--config", type=Path, default=ROOT / "configs/pour_fluid.yaml")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    for seed in args.seeds:
        print(json.dumps(collect(cfg, seed, args.out)), flush=True)
