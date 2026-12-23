"""Closed-loop inference policy for MuJoCo Simulated Fluid Pouring (WeavePace)."""

from __future__ import annotations

import numpy as np
import torch

from weavepace.data.sim_pour import (
    SIM_POUR_CAMERAS,
    denormalize_sim_pour_action,
    make_sim_pour_observation,
    normalize_sim_pour_state,
)


class SimPourPolicy:
    """Plan from a single observation and execute 4 or 8 actions at 20 Hz.

    The default is 10 denoising steps and 8 actions per replan.
    """

    def __init__(
        self,
        model,
        tokenizer,
        stats: dict,
        *,
        alphas: tuple[float, ...] = (1.0, 2.5),
        action_steps: int = 8,
        device: str | torch.device = "cuda",
        sampling_seed: int = 7,
        num_steps: int = 10,
    ):
        if action_steps not in (4, 8):
            raise ValueError("Simulated pouring supports execution prefixes 4 or 8")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.stats = stats
        self.alphas = tuple(alphas)
        self.action_steps = action_steps
        self.sampling_seed = sampling_seed
        self.num_steps = num_steps
        self.reset(seed=0)

    def reset(self, *, seed: int) -> None:
        self.seed = seed
        self.replan = 0
        self.pending: list[np.ndarray] = []
        self.pending_alpha: float | None = None

    @torch.no_grad()
    def act(self, observation: dict, *, alpha: float) -> tuple[np.ndarray, dict]:
        if alpha not in self.alphas:
            raise ValueError(f"Expected alpha in {self.alphas}, got {alpha}")
        if set(observation) != {"images", "qpos", "jaw", "instruction"} or set(observation["images"]) != set(SIM_POUR_CAMERAS):
            raise ValueError("Observation must contain only current external/cup_close/wrist RGB, qpos, jaw, and instruction")
        if self.pending and alpha != self.pending_alpha:
            raise ValueError("Speed scaling factor alpha may only change at a replanning boundary")
        state = np.r_[observation["qpos"], observation["jaw"]]
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Invalid 8D proprioceptive state (qpos7 + jaw)")

        if not self.pending:
            batch = {
                "images": {k: np.asarray(observation["images"][k])[None] for k in SIM_POUR_CAMERAS},
                "state": normalize_sim_pour_state(state, self.stats)[None],
                "task_text": [observation["instruction"]],
                "alpha_condition": np.array([alpha], dtype=np.float32),
                "actions": np.zeros((1, 16, 32), dtype=np.float32),
                "action_target_mask": np.ones((1, 16), dtype=bool),
            }
            model_obs = make_sim_pour_observation(batch, self.tokenizer, self.device)
            noise_seed = (self.seed * 1_000_003 + self.replan + self.sampling_seed * 1_000_000_007) % (2**63 - 1)
            generator = torch.Generator(device=self.device).manual_seed(noise_seed)
            noise = torch.randn((1, 16, 32), device=self.device, generator=generator)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                prediction = self.model.sample_actions(self.device, model_obs, noise=noise, num_steps=self.num_steps)
            raw = denormalize_sim_pour_action(prediction[0].float().cpu().numpy(), self.stats)
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite model action prediction")
            self.pending = list(raw[: self.action_steps])
            self.pending_alpha = alpha
            self.replan += 1

        node = self.pending.pop(0)
        return node[:8].copy(), {"nu": float(node[8]), "alpha": alpha, "control_dt": 0.05, "replan": self.replan}
