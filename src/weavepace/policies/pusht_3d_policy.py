"""Closed-loop inference policy for ManiSkill3 3D Push-T (WeavePace)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import default_collate

from weavepace.data.pusht_3d import (
    PUSHT_3D_ALPHAS,
    PUSHT_3D_CAMERAS,
    PUSHT_3D_TASK_TEXT,
    denormalize_pusht_3d_action,
    make_pusht_3d_observation,
    normalize_pusht_3d_state,
)
from weavepace.envs.pusht_3d_env import to_numpy


class PushT3DPolicy:
    """Plan 3D Push-T action chunks with 10 Euler steps by default.

    The evaluation loop executes the first five actions before replanning.
    """

    def __init__(self, model, tokenizer, stats: dict, *, device: str | torch.device = "cuda", num_steps: int = 10):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.stats = stats
        self.num_steps = num_steps

    @torch.no_grad()
    def plan_batch(
        self,
        observations: list[dict],
        *,
        alphas: tuple[float, ...] = PUSHT_3D_ALPHAS,
        seed: int = 0,
        sampling_seed: int = 0,
        replan: int = 0,
    ) -> tuple[np.ndarray, int]:
        """Plan paired chunks across ``alphas`` sharing identical initial Gaussian noise."""
        samples = []
        for obs, alpha in zip(observations, alphas, strict=True):
            state = np.r_[to_numpy(obs["agent"]["qpos"])[0], to_numpy(obs["agent"]["qvel"])[0]]
            images = {cam: to_numpy(obs["sensor_data"][cam]["rgb"])[0] for cam in PUSHT_3D_CAMERAS}
            samples.append(
                {
                    **images,
                    "state": normalize_pusht_3d_state(state, self.stats),
                    "task_text": PUSHT_3D_TASK_TEXT,
                    "alpha_condition": np.float32(alpha),
                }
            )
        model_obs = make_pusht_3d_observation(default_collate(samples), self.tokenizer, self.device)
        noise_seed = (seed * 1_000_003 + sampling_seed * 1_000_000_007 + replan) % (2**63 - 1)
        generator = torch.Generator(device=self.device).manual_seed(noise_seed)
        noise = torch.randn((1, 16, 32), device=self.device, generator=generator).repeat(len(alphas), 1, 1)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            output = self.model.sample_actions(self.device, model_obs, noise=noise, num_steps=self.num_steps)
        raw = denormalize_pusht_3d_action(output.float().cpu().numpy(), self.stats)
        return raw, noise_seed
