"""ManiSkill3 3D Push-T far-start environment wrapper, contact logging, and evaluation metrics."""

from __future__ import annotations

import math

import numpy as np

from weavepace.training.hashing import sha256_json

ENV_ID = "PushT-v1"
CAMERA_ORDER = ("base_camera", "hand_camera")
# Both views are fixed external cameras; hand_camera follows ManiSkill's sensor key naming.
FAR224_CAMERAS = (
    ([0.4, -0.5, 0.65], [-0.15, 0.10, 0.04], 224, 1.05),
    ([0.25, 0.10, 0.95], [-0.15, 0.10, 0.00], 224, 0.95),
)
FAR_TCP = np.array([-0.2, 0.45, 0.22], dtype=np.float64)
CANONICAL_Q = np.array([0.0, np.pi / 8, 0.0, -5 * np.pi / 8, 0.0, 3 * np.pi / 4, np.pi / 4], dtype=np.float64)

PROTOCOL = {
    "version": "pusht_geometric_terminal600_v1",
    "horizon": 600,
    "report_horizons": [100, 200, 600],
    "coverage_threshold": 0.90,
    "early_stop_on_success": False,
    "stable_tail_controls": 10,
    "action_horizon": 16,
    "execute_steps": 5,
    "nfe": 10,
    "alpha": [1.0, 2.5],
    "sampling_seeds": [0, 1, 2],
    "environment_seeds": list(range(2026103800, 2026103820)),
    "camera": "far224",
    "control_hz": 20,
    "simulation_hz": 100,
    "controller": "native7 absolute pd_joint_pos, stiffness=1000, damping=100, force=100, interpolate=False",
}


def to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def state_fingerprint(state: dict) -> str:
    """Canonical SHA-256 fingerprint of full simulator actor/articulation state."""

    def flatten(value, prefix: str = "") -> dict:
        if isinstance(value, dict):
            result = {}
            for key in sorted(value):
                result.update(flatten(value[key], prefix + "/" + key))
            return result
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite simulator state")
        return {prefix: np.rint(arr.reshape(-1) * 1e7).astype(np.int64).tolist()}

    return sha256_json(flatten(state))


def make_pusht_3d_environment(
    *,
    max_episode_steps: int = 600,
    obs_mode: str = "rgb",
    control_mode: str = "pd_joint_pos",
    sim_backend: str = "physx_cpu",
):
    """Create the ManiSkill3 ``PushT-v1`` environment with ``far224`` dual external cameras."""
    import gymnasium as gym
    from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils

    class FarStartPushTEnv(PushTEnv):
        @property
        def _default_sensor_configs(self):
            return [
                CameraConfig(name, sapien_utils.look_at(eye, target), size, size, fov, 0.01, 100)
                for name, (eye, target, size, fov) in zip(CAMERA_ORDER, FAR224_CAMERAS, strict=True)
            ]

    env = FarStartPushTEnv(
        robot_uids="panda_stick",
        sim_backend=sim_backend,
        num_envs=1,
        obs_mode=obs_mode,
        control_mode=control_mode,
        reconfiguration_freq=1,
    )
    if (env.control_freq, env.sim_freq) != (20, 100):
        env.close()
        raise ValueError("3D Push-T requires control_freq=20 and sim_freq=100")
    if env.agent.robot.get_qpos().shape != (1, 7):
        env.close()
        raise ValueError("3D Push-T requires 7-DoF PandaStick")
    if any(c.config.interpolate for c in env.agent.controller.controllers.values()):
        env.close()
        raise ValueError("Controller interpolation must remain disabled")
    return gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)


class FarStartPushTRunner:
    """Manages far-start reset, passive contact impulse logging, and state snapshots."""

    def __init__(self, env):
        self.env = env
        self.base = env.unwrapped
        self.robot = self.base.agent.robot
        self.pin = self.robot._objs[0].create_pinocchio_model()
        self.bounds = to_numpy(self.robot.get_qlimits())[0]
        self.robot_names: set[str] = set()
        self.tee_names: set[str] = set()
        arm = self.base.agent.controller.controllers["arm"]
        if (arm.config.stiffness, arm.config.damping, arm.config.force_limit) != (1000.0, 100.0, 100):
            raise ValueError("Unexpected PandaStick PD controller gains")

    def _ik(self, xyz: np.ndarray, q0: np.ndarray) -> np.ndarray:
        import sapien

        for angle in (0.0, 0.35, 0.55, 0.75):
            quat = [0.0, math.cos(angle / 2), 0.0, -math.sin(angle / 2)]
            target = self.robot._objs[0].pose.inv() * sapien.Pose(xyz, quat)
            q, success, _ = self.pin.compute_inverse_kinematics(
                10, target, initial_qpos=q0, active_qmask=np.ones(7, dtype=bool), max_iterations=100
            )
            q = q.astype(np.float32)
            if (
                success
                and np.isfinite(q).all()
                and np.all(q >= self.bounds[:, 0] - 1e-5)
                and np.all(q <= self.bounds[:, 1] + 1e-5)
            ):
                return q
        raise ValueError(f"No in-bounds IK solution at {xyz}")

    def reset_far(self, seed: int, *, expected_fingerprint: str | None = None):
        import torch

        self.env.reset(seed=seed)
        self.robot = self.base.agent.robot
        self.pin = self.robot._objs[0].create_pinocchio_model()
        self.bounds = to_numpy(self.robot.get_qlimits())[0]
        q = self._ik(FAR_TCP, CANONICAL_Q)
        self.robot.set_qpos(torch.tensor(q[None], device=self.base.device))
        self.robot.set_qvel(torch.zeros((1, 7), device=self.base.device))
        self.base.agent.controller.reset()
        self.robot_names = {link.entity.name for link in self.robot._objs[0].links}
        self.tee_names = {obj.name for obj in self.base.tee._objs}
        if expected_fingerprint is not None:
            actual = state_fingerprint(self.base.get_state_dict())
            if actual != expected_fingerprint:
                raise ValueError(f"Initial state fingerprint mismatch for seed {seed}: {actual} != {expected_fingerprint}")
        return self.base.get_obs()

    def snapshot(self) -> dict[str, np.ndarray]:
        return {
            "qpos": to_numpy(self.robot.get_qpos())[0].copy(),
            "qvel": to_numpy(self.robot.get_qvel())[0].copy(),
            "tee_pose": to_numpy(self.base.tee.pose.raw_pose)[0].copy(),
            "tcp_pose": to_numpy(self.base.agent.tcp.pose.raw_pose)[0].copy(),
            "coverage": np.float32(self.base.pseudo_render_intersection().item()),
        }

    def impulses(self) -> np.ndarray:
        out = np.zeros(3, dtype=np.float64)  # [robot-T, robot-other, robot-self]
        for contact in self.base.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            robot = [name in self.robot_names for name in names]
            tee = [name in self.tee_names for name in names]
            if not any(robot):
                continue
            idx = 0 if any(tee) else (2 if all(robot) else 1)
            for pt in contact.points:
                normal = np.asarray(pt.normal)
                out[idx] += abs(float(np.asarray(pt.impulse) @ normal)) / np.linalg.norm(normal)
        return out


def measured_step(runner: FarStartPushTRunner, command: np.ndarray):
    """Execute one 20 Hz joint command while passively recording 5 physics substeps (100 Hz)."""
    substeps = []
    original = runner.base._after_simulation_step

    def hook():
        original()
        substeps.append(runner.impulses())

    runner.base._after_simulation_step = hook
    try:
        obs = runner.env.step(command)[0]
    finally:
        runner.base._after_simulation_step = original
    if len(substeps) != 5:
        raise ValueError(f"Expected 5 physics substeps per control step, got {len(substeps)}")
    return obs, runner.snapshot(), np.asarray(substeps)


def episode_metrics(trace: dict, *, horizon: int = 600, error: str | None = None) -> dict:
    coverage = np.asarray(trace["coverage"], dtype=np.float64)
    steps = len(trace["actions"])
    first = np.flatnonzero(coverage[1:] >= 0.90)
    contacts = np.asarray(trace["contacts"]).reshape(steps, 5, 3) if steps else np.empty((0, 5, 3))
    contact = np.any(contacts[:, :, 0] > 1e-6, axis=1)
    first_contact = np.flatnonzero(contact)
    nu = np.asarray(trace["nu"])
    after = nu[first_contact[0] + 1 :] if len(first_contact) else np.array([])
    res = {
        "steps": steps,
        "error": error,
        "complete_horizon": steps == horizon and error is None,
        "coverage_last_observed": float(coverage[-1]),
        "coverage_max": float(coverage.max()),
        "ever_success": bool(len(first)),
        "first_success_step": int(first[0] + 1) if len(first) else None,
        "first_contact_step": int(first_contact[0] + 1) if len(first_contact) else None,
        "nu_post_contact_mean_abs_error": float(np.abs(after - 1.0).mean()) if len(after) else None,
        "nu_post_contact_deviation_rate": float((np.abs(after - 1.0) > 0.05).mean()) if len(after) else None,
        "nu_outside_budget_rate": float(((nu < 0.95) | (nu > trace["alpha"] + 0.05)).mean()) if len(nu) else None,
        "action_clip_rate": float(np.any(np.asarray(trace["clipped"]), axis=-1).mean()) if steps else None,
    }
    for h in (100, 200, 600):
        res[f"coverage_{h}"] = float(coverage[h]) if steps >= h else None
        res[f"success_{h}"] = bool(steps >= h and coverage[h] >= 0.90)
    res["stable_last10"] = bool(steps == horizon and error is None and np.all(coverage[-10:] >= 0.90))
    res["transient_success_only"] = bool(res["ever_success"] and not res["success_600"])
    return res


def summarize_pusht_3d(rows: list[dict], *, expected: int = 120) -> dict:
    """Aggregate 3D Push-T episode records across speed scaling factors with seed-clustered bootstrap."""
    keys = [(r["seed"], r["sampling_seed"], r["alpha"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate evaluation episode detected")
    result = {"episodes": len(rows), "expected": expected, "complete": len(rows) == expected, "alpha": {}}
    for alpha in PROTOCOL["alpha"]:
        subset = [r for r in rows if r["alpha"] == alpha]
        if not subset:
            continue

        def mean(k: str):
            vals = [r[k] for r in subset if r[k] is not None]
            return float(np.mean(vals)) if vals else None

        seeds = sorted({r["seed"] for r in subset})
        seed_rates = np.asarray([np.mean([r["success_600"] for r in subset if r["seed"] == s]) for s in seeds])
        rng = np.random.default_rng(20261029)
        boot = rng.choice(seed_rates, (10000, len(seeds)), replace=True).mean(1)
        result["alpha"][str(alpha)] = {
            "episodes": len(subset),
            "independent_initial_states": len(seeds),
            "success_counts": {str(h): sum(r[f"success_{h}"] for r in subset) for h in (100, 200, 600)},
            **{
                k: mean(k)
                for k in (
                    "success_100",
                    "success_200",
                    "success_600",
                    "coverage_100",
                    "coverage_200",
                    "coverage_600",
                    "ever_success",
                    "stable_last10",
                    "transient_success_only",
                    "first_success_step",
                    "first_contact_step",
                    "action_clip_rate",
                    "nu_post_contact_mean_abs_error",
                    "nu_post_contact_deviation_rate",
                    "nu_outside_budget_rate",
                )
            },
            "sr600_seed_cluster_bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "invalid_episodes": sum(r["error"] is not None for r in subset),
            "sampling_seed_sr600": {
                str(s): float(np.mean([r["success_600"] for r in subset if r["sampling_seed"] == s]))
                for s in sorted({r["sampling_seed"] for r in subset})
            },
        }
        anchor = {(r["seed"], r["sampling_seed"]): r for r in rows if r["alpha"] == 1.0}
        paired = [(anchor[(r["seed"], r["sampling_seed"])], r) for r in subset if (r["seed"], r["sampling_seed"]) in anchor]
        common_s = [(a, b) for a, b in paired if a["success_600"] and b["success_600"]]
        common_c = [(a, b) for a, b in paired if a["first_contact_step"] is not None and b["first_contact_step"] is not None]
        result["alpha"][str(alpha)]["paired_vs_alpha1"] = {
            "pairs": len(paired),
            "both_terminal_success": len(common_s),
            "first_success_steps_saved_on_common_success": float(
                np.mean([a["first_success_step"] - b["first_success_step"] for a, b in common_s])
            )
            if common_s
            else None,
            "both_contact": len(common_c),
            "first_contact_steps_saved_on_common_contact": float(
                np.mean([a["first_contact_step"] - b["first_contact_step"] for a, b in common_c])
            )
            if common_c
            else None,
        }
    return result
