"""WeavePace PyTorch models: Multiscale Wavelet Flow atop pretrained pi0.5.

Implements:
- ``WeavePaceFlowPytorch``: Dual-order orthonormal wavelet flow (Order-2 Alpert actions +
  Order-1 Haar pace), asymmetric Pace-First noise schedule, and two-stage Causal Pace -> Action
  wavelet refinement (FiLM + pre-projection orthogonal band gates).
- ``PushT3DWeavePacePytorch``: ManiSkill3 3D Push-T task head (2 RGB views, 14D state, 7D joints + pace).
- ``SimPourWeavePacePytorch``: MuJoCo Simulated Fluid Pouring task head (3 RGB views, 8D state, 7D joints + jaw + pace).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import safetensors.torch
from safetensors.torch import _remove_duplicate_names
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from weavepace.data.image_tools import resize_with_pad_torch
from weavepace.models.config import WeavePaceConfig, pusht_3d_config, sim_pour_config
from weavepace.models.pi05_pytorch import PI05Pytorch, create_sinusoidal_pos_embedding, make_att_2d_masks
from weavepace.models.refinement import CausalPaceWaveletCross
from weavepace.models.wavelets import DualOrderTemporalBands, band_clock
from weavepace.training.hashing import file_sha256

UNUSED_BASE_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
PUSHT_3D_NEW_PREFIXES = ("action_in_proj.", "action_out_proj.", "pusht_state.", "pusht_budget.", "spectral_")
SIM_POUR_NEW_PREFIXES = ("action_in_proj.", "action_out_proj.", "pouring_state.", "pouring_budget.", "spectral_")


class WeavePaceFlowPytorch(PI05Pytorch):
    """Base WeavePace flow-matching VLA with dual-order wavelets and pace-first refinement."""

    def __init__(self, config: WeavePaceConfig):
        config.validate()
        super().__init__(config)
        width = self.action_in_proj.out_features
        adapter = config.adapter_width

        # Dual-clock conditioning MLP added to the Action Expert adaRMSNorm time pathway
        self.spectral_time_in = nn.Linear(2 * width, adapter)
        self.spectral_time_out = nn.Linear(adapter, width)
        nn.init.zeros_(self.spectral_time_out.weight)
        nn.init.zeros_(self.spectral_time_out.bias)

        # Dual-order orthonormal temporal wavelet subspaces (Alpert-2 motor + Haar pace)
        self.spectral_dual_bands = DualOrderTemporalBands(
            horizon=config.action_horizon,
            motor_indices=config.motor_indices,
            pace_indices=config.pace_indices,
            low_bins=config.low_bins,
            motor_transform=config.motor_transform,
            pace_transform=config.pace_transform,
        )

        # Two-stage causal Pace -> Action multiscale wavelet refinement branch
        self.spectral_cross_causal = CausalPaceWaveletCross(
            hidden_width=width,
            adapter_width=adapter,
            motor_dim=len(config.motor_indices),
            pace_dim=len(config.pace_indices),
            horizon=config.action_horizon,
            low_bins=config.low_bins,
        )

        initial_mix = float(config.sync_steps == 0 and config.ramp_steps == 0)
        self.register_buffer("spectral_path_mix", torch.tensor(initial_mix, dtype=torch.float32))

    def set_training_step(self, step: int) -> None:
        """Ramp pace-first schedule coefficient mu from 0 to 1 after sync_steps warmup."""
        cfg = self.config
        if step < cfg.sync_steps:
            mix = 0.0
        elif cfg.ramp_steps > 0:
            mix = min(1.0, (step - cfg.sync_steps) / cfg.ramp_steps)
        else:
            mix = 1.0
        self.spectral_path_mix.fill_(mix)

    def pace_clock(self, time: Tensor) -> tuple[Tensor, Tensor]:
        return band_clock(time, self.config.pace_power, self.spectral_path_mix)

    def embed_suffix(
        self,
        state: Tensor,
        noisy_actions: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        action_emb, pad_masks, att_masks, cond = super().embed_suffix(state, noisy_actions, timestep)
        pace_time, _ = self.pace_clock(timestep)
        width = self.action_in_proj.out_features
        time_features = torch.cat(
            [
                create_sinusoidal_pos_embedding(t, width, 4e-3, 4.0, t.device).to(self.spectral_time_in.weight.dtype)
                for t in (timestep, pace_time)
            ],
            dim=-1,
        )
        extra = self.spectral_time_out(F.silu(self.spectral_time_in(time_features)))
        return action_emb, pad_masks, att_masks, cond + extra.to(cond.dtype)

    def project_velocity(self, suffix_out: Tensor, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        base_velocity = super().project_velocity(suffix_out, noisy_actions, timestep)
        pace_time, _ = self.pace_clock(timestep)
        dv_motor, dv_pace = self.spectral_cross_causal(
            suffix_out,
            noisy_actions,
            base_velocity,
            timestep,
            pace_time,
            self.spectral_dual_bands,
        )
        residual = self.spectral_dual_bands.scatter_joint(dv_motor, dv_pace, noisy_actions)
        return base_velocity.float() + float(self.config.cross_band) * residual

    def integrate_velocity(self, actions: Tensor, velocity: Tensor, timestep: Tensor, dt: float | Tensor) -> Tensor:
        return self.spectral_dual_bands.integrate_pace_first(
            actions,
            velocity,
            timestep,
            dt,
            self.config.pace_power,
            self.spectral_path_mix,
        )

    def _encode_prefix_kv(
        self,
        images: list[Tensor],
        masks: list[Tensor],
        tokens: Tensor,
        token_masks: Tensor,
    ):
        embeddings, valid, attention = self.embed_prefix(images, masks, tokens, token_masks)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            embeddings = embeddings.to(dtype=torch.bfloat16)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, cache = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(make_att_2d_masks(valid, attention)),
            position_ids=torch.cumsum(valid, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        return valid, cache


def masked_flow_loss_pusht_3d(velocity: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-sample flow-matching MSE over valid steps and 8 active channels (7 joints + pace)."""
    if velocity.shape != target.shape or velocity.ndim != 3 or velocity.shape[1:] != (16, 32):
        raise ValueError(f"Expected Bx16x32 flow tensors, got {tuple(velocity.shape)}")
    if valid.dtype != torch.bool or valid.shape != velocity.shape[:2] or not valid.any(-1).all():
        raise ValueError("Each sample requires a nonempty boolean valid-step mask [B, 16]")
    residual = torch.where(valid[..., None], velocity[..., :8].float() - target[..., :8].detach().float(), 0.0)
    count = valid.sum(-1)
    joint = residual[..., :7].square().sum((1, 2)) / (7 * count)
    nu = residual[..., 7].square().sum(-1) / count
    loss = (7 * joint + nu) / 8
    return loss, {"joint_fm": joint.mean(), "nu_fm": nu.mean(), "total_fm": loss.mean()}


def masked_flow_loss_sim_pour(velocity: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-sample flow-matching MSE over valid steps and 9 active channels (7 joints + jaw + pace)."""
    if velocity.shape != target.shape or velocity.ndim != 3 or velocity.shape[1:] != (16, 32):
        raise ValueError(f"Expected Bx16x32 flow tensors, got {tuple(velocity.shape)}")
    if valid.dtype != torch.bool or valid.shape != velocity.shape[:2] or not valid.any(-1).all():
        raise ValueError("Each sample requires a nonempty boolean valid-step mask [B, 16]")
    residual = torch.where(valid[..., None], velocity[..., :9].float() - target[..., :9].detach().float(), 0.0)
    count = valid.sum(-1)
    robot = residual[..., :8].square().sum((1, 2)) / (8 * count)
    nu = residual[..., 8].square().sum(-1) / count
    loss = (8 * robot + nu) / 9
    return loss, {
        "robot_fm": robot.mean(),
        "nu_fm": nu.mean(),
        "total_fm": loss.mean(),
        "robot_fm_per_sample": robot.detach(),
        "nu_fm_per_sample": nu.detach(),
    }


class PushT3DWeavePacePytorch(WeavePaceFlowPytorch):
    """WeavePace model for ManiSkill3 3D Push-T (2 external RGB 224x224, 14D qpos+qvel, 7D joints + pace)."""

    new_parameter_prefixes = PUSHT_3D_NEW_PREFIXES

    def __init__(self, config: WeavePaceConfig | None = None):
        config = config or pusht_3d_config()
        if config.task != "pusht_3d" or config.state_dim != 14 or config.valid_channels != 8:
            raise ValueError(f"Incompatible config for PushT3DWeavePacePytorch: {config}")
        super().__init__(config)
        width = self.action_in_proj.out_features
        self.pusht_state = nn.Linear(14, width)
        self.pusht_budget = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, width))
        nn.init.zeros_(self.pusht_budget[-1].weight)
        nn.init.zeros_(self.pusht_budget[-1].bias)

    def _preprocess_observation(self, observation):
        if set(observation.images) != {"base_camera", "hand_camera"}:
            raise ValueError("3D Push-T requires exactly base_camera and hand_camera")
        images = []
        for key in ("base_camera", "hand_camera"):
            image = observation.images[key]
            if image.dtype != torch.uint8 or image.shape[1:] != (224, 224, 3):
                raise ValueError(f"Expected Bx224x224x3 uint8 for {key}, got {tuple(image.shape)} {image.dtype}")
            image = image.permute(0, 3, 1, 2).float() / 127.5 - 1.0
            images.append(resize_with_pad_torch(image, 224, 224))
        state = observation.state
        if state.ndim != 2 or state.shape[-1] != 14 or not torch.isfinite(state).all():
            raise ValueError("Continuous normalized qpos7+qvel7 must be finite Bx14")
        masks = [torch.ones(len(state), device=state.device, dtype=torch.bool) for _ in images]
        return images, masks, observation.tokenized_prompt, observation.tokenized_prompt_mask, state

    def embed_suffix(self, state: Tensor, noisy_actions: Tensor, timestep: Tensor):
        tokens, valid, attention, condition = super().embed_suffix(state, noisy_actions, timestep)
        state_token = self.pusht_state(state.to(self.pusht_state.weight.dtype))[:, None, :]
        tokens = torch.cat([state_token.to(tokens.dtype), tokens], dim=1)
        one = torch.ones((len(state), 1), device=state.device, dtype=torch.bool)
        return tokens, torch.cat([one, valid], dim=1), torch.cat([one, attention], dim=1), condition

    def project_velocity(self, suffix_out: Tensor, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        velocity = super().project_velocity(suffix_out, noisy_actions, timestep)
        return torch.cat([velocity[..., :8], torch.zeros_like(velocity[..., 8:])], dim=-1)

    def budget_condition(self, observation) -> Tensor:
        budget = observation.alpha_condition
        if budget is None or budget.shape != (len(observation.state),) or not torch.isfinite(budget).all():
            raise ValueError("Require one finite alpha_condition per sample")
        if ((budget < self.config.alpha_min) | (budget > self.config.alpha_max)).any():
            raise ValueError(f"alpha_condition must lie in [{self.config.alpha_min}, {self.config.alpha_max}]")
        return self.pusht_budget((budget.float() / 2.5)[:, None].to(self.pusht_budget[0].weight.dtype))

    def forward(self, observation, actions: Tensor, noise: Tensor | None = None, time: Tensor | None = None):
        images, masks, tokens, token_masks, state = self._preprocess_observation(observation)
        if not torch.isfinite(actions).all():
            raise ValueError("Nonfinite training action target")
        noise = self.sample_noise(actions.shape, actions.device) if noise is None else noise
        time = self.sample_time(len(actions), actions.device) if time is None else time
        if noise.shape != actions.shape or time.shape != (len(actions),):
            raise ValueError("Flow noise/time shape mismatch")
        if torch.any(actions[..., 8:] != 0):
            raise ValueError("Action padding channels 8..31 must be zero")

        noise = torch.cat([noise[..., :8], torch.zeros_like(noise[..., 8:])], dim=-1)
        pace_time, _ = self.pace_clock(time)
        x_s = self.spectral_dual_bands.path_sample_pace_first(actions, noise, time, pace_time)
        x_s = torch.cat([x_s[..., :8], torch.zeros_like(x_s[..., 8:])], dim=-1)

        prefix = self.embed_prefix(images, masks, tokens, token_masks)
        velocity = self.compute_velocity_from_prefix(
            prefix, state, x_s, time, extra_condition=self.budget_condition(observation)
        )
        losses, metrics = masked_flow_loss_pusht_3d(velocity, noise - actions, observation.action_target_mask)
        metrics["path_mix"] = self.spectral_path_mix.detach()
        if self.spectral_cross_causal.last_gate_L_mean is not None:
            metrics["gate_L_mean"] = self.spectral_cross_causal.last_gate_L_mean
            metrics["gate_H_mean"] = self.spectral_cross_causal.last_gate_H_mean
        return losses.mean(), metrics

    @torch.no_grad()
    def sample_actions(
        self,
        device: torch.device | str,
        observation,
        noise: Tensor | None = None,
        num_steps: int = 10,
    ) -> Tensor:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        images, masks, tokens, token_masks, state = self._preprocess_observation(observation)
        valid, cache = self._encode_prefix_kv(images, masks, tokens, token_masks)
        condition = self.budget_condition(observation)

        shape = (len(state), self.config.action_horizon, self.config.action_dim)
        x = self.sample_noise(shape, device) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f"Expected noise shape {shape}, got {tuple(x.shape)}")
        x[..., 8:] = 0
        dt = -1.0 / num_steps
        for step in range(num_steps):
            time = torch.full((len(state),), 1.0 - step / num_steps, device=device, dtype=torch.float32)
            v = self.denoise_step(state, valid, cache, x, time, extra_condition=condition)
            x = self.integrate_velocity(x, v, time, dt)
            x[..., 8:] = 0
        return x


class SimPourWeavePacePytorch(WeavePaceFlowPytorch):
    """WeavePace model for MuJoCo Simulated Fluid Pouring (3 RGB 384x384, 8D qpos+jaw, 8D robot + pace)."""

    new_parameter_prefixes = SIM_POUR_NEW_PREFIXES

    def __init__(self, config: WeavePaceConfig | None = None):
        config = config or sim_pour_config()
        if config.task != "sim_pour" or config.state_dim != 8 or config.valid_channels != 9:
            raise ValueError(f"Incompatible config for SimPourWeavePacePytorch: {config}")
        super().__init__(config)
        width = self.action_in_proj.out_features
        self.pouring_state = nn.Linear(8, width)
        self.pouring_budget = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, width))
        nn.init.normal_(self.pouring_budget[-1].weight, std=0.01)
        nn.init.normal_(self.pouring_budget[-1].bias, std=0.01)

    def _preprocess_observation(self, observation):
        allowed = {"images", "state", "tokenized_prompt", "tokenized_prompt_mask", "alpha_condition", "action_target_mask"}
        extra_fields = set(vars(observation)) - allowed
        if extra_fields:
            raise ValueError(f"Unexpected observation fields (privileged inputs prohibited): {sorted(extra_fields)}")
        keys = ("external", "cup_close", "wrist")
        if set(observation.images) != set(keys):
            raise ValueError("Sim Pour requires exactly external, cup_close, and wrist RGB views")
        images = []
        for key in keys:
            image = observation.images[key]
            if image.dtype != torch.uint8 or image.shape[1:] != (384, 384, 3):
                raise ValueError(f"Expected Bx384x384x3 uint8 for {key}, got {tuple(image.shape)} {image.dtype}")
            image = image.permute(0, 3, 1, 2).float() / 127.5 - 1.0
            images.append(resize_with_pad_torch(image, 224, 224))
        state = observation.state
        if state.ndim != 2 or state.shape[-1] != 8 or not torch.isfinite(state).all():
            raise ValueError("Continuous normalized 7 joint positions + jaw must be finite Bx8")
        masks = [torch.ones(len(state), device=state.device, dtype=torch.bool) for _ in images]
        return images, masks, observation.tokenized_prompt, observation.tokenized_prompt_mask, state

    def embed_suffix(self, state: Tensor, noisy_actions: Tensor, timestep: Tensor):
        tokens, valid, attention, condition = super().embed_suffix(state, noisy_actions, timestep)
        state_token = self.pouring_state(state.to(self.pouring_state.weight.dtype))[:, None, :]
        tokens = torch.cat([state_token.to(tokens.dtype), tokens], dim=1)
        one = torch.ones((len(state), 1), device=state.device, dtype=torch.bool)
        return tokens, torch.cat([one, valid], dim=1), torch.cat([one, attention], dim=1), condition

    def project_velocity(self, suffix_out: Tensor, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        velocity = super().project_velocity(suffix_out, noisy_actions, timestep)
        return torch.cat([velocity[..., :9], torch.zeros_like(velocity[..., 9:])], dim=-1)

    def budget_condition(self, observation) -> Tensor:
        budget = observation.alpha_condition
        if (
            budget is None
            or budget.shape != (len(observation.state),)
            or not torch.isfinite(budget).all()
            or ((budget < self.config.alpha_min) | (budget > self.config.alpha_max)).any()
        ):
            raise ValueError(f"Require finite alpha_condition in [{self.config.alpha_min}, {self.config.alpha_max}]")
        return self.pouring_budget(((budget.float() - 1.0) / 1.5)[:, None].to(self.pouring_budget[0].weight.dtype))

    def forward(self, observation, actions: Tensor, noise: Tensor | None = None, time: Tensor | None = None):
        images, masks, tokens, token_masks, state = self._preprocess_observation(observation)
        if not torch.isfinite(actions).all():
            raise ValueError("Nonfinite training action target")
        noise = self.sample_noise(actions.shape, actions.device) if noise is None else noise
        time = self.sample_time(len(actions), actions.device) if time is None else time
        if noise.shape != actions.shape or time.shape != (len(actions),):
            raise ValueError("Flow noise/time shape mismatch")
        if torch.any(actions[..., 9:] != 0):
            raise ValueError("Action padding channels 9..31 must be zero")

        noise = torch.cat([noise[..., :9], torch.zeros_like(noise[..., 9:])], dim=-1)
        pace_time, _ = self.pace_clock(time)
        x_s = self.spectral_dual_bands.path_sample_pace_first(actions, noise, time, pace_time)
        x_s = torch.cat([x_s[..., :9], torch.zeros_like(x_s[..., 9:])], dim=-1)

        prefix = self.embed_prefix(images, masks, tokens, token_masks)
        velocity = self.compute_velocity_from_prefix(
            prefix, state, x_s, time, extra_condition=self.budget_condition(observation)
        )
        losses, metrics = masked_flow_loss_sim_pour(velocity, noise - actions, observation.action_target_mask)
        metrics = dict(metrics)
        metrics["path_mix"] = self.spectral_path_mix.detach()
        if self.spectral_cross_causal.last_gate_L_mean is not None:
            metrics["gate_L_mean"] = self.spectral_cross_causal.last_gate_L_mean
            metrics["gate_H_mean"] = self.spectral_cross_causal.last_gate_H_mean
        return losses.mean(), metrics

    @torch.no_grad()
    def sample_actions(
        self,
        device: torch.device | str,
        observation,
        noise: Tensor | None = None,
        num_steps: int = 10,
    ) -> Tensor:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        images, masks, tokens, token_masks, state = self._preprocess_observation(observation)
        valid, cache = self._encode_prefix_kv(images, masks, tokens, token_masks)
        condition = self.budget_condition(observation)

        shape = (len(state), self.config.action_horizon, self.config.action_dim)
        x = self.sample_noise(shape, device) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f"Expected noise shape {shape}, got {tuple(x.shape)}")
        x[..., 9:] = 0
        dt = -1.0 / num_steps
        for step in range(num_steps):
            time = torch.full((len(state),), 1.0 - step / num_steps, device=device, dtype=torch.float32)
            v = self.denoise_step(state, valid, cache, x, time, extra_condition=condition)
            x = self.integrate_velocity(x, v, time, dt)
        x[..., 8] = x[..., 8].clamp(-1.0, 1.0)
        x[..., 9:] = 0
        return x


def initialize_from_pi05_base(model: WeavePaceFlowPytorch, weight_path: str | Path) -> dict[str, Any]:
    """Warm-start PaliGemma VLM + Gemma Action Expert + time MLP from pretrained pi0.5 weights.

    Task-specific action/state/speed projections and the wavelet refinement branch remain at
    their constructor initialization (zero-initialized wavelet residual heads keep step-0
    refinement strictly zero).
    """
    weight_path = Path(weight_path)
    if weight_path.is_dir():
        weight_path = weight_path / "model.safetensors"
    source = safetensors.torch.load_file(str(weight_path), device="cpu")
    own = model.state_dict()
    new_prefixes = getattr(model, "new_parameter_prefixes", ("action_in_proj.", "action_out_proj.", "spectral_"))

    aliases = {name for group in _remove_duplicate_names(own, preferred_names=list(source)).values() for name in group}
    initialized = {key for key in own if key.startswith(new_prefixes) or key == UNUSED_BASE_HEAD}
    allowed_drop = {key for key in source if key.startswith(("action_in_proj.", "action_out_proj."))}

    unexpected = set(source) - set(own)
    missing = set(own) - set(source) - initialized - aliases
    if unexpected or missing:
        raise ValueError(f"Base pi0.5 weight migration mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    copied = {key: value for key, value in source.items() if key not in initialized}
    for key, value in copied.items():
        if tuple(value.shape) != tuple(own[key].shape):
            raise ValueError(f"Shape mismatch for {key}: source={tuple(value.shape)}, model={tuple(own[key].shape)}")

    missing_keys, unexpected_keys = model.load_state_dict(copied, strict=False)
    if set(missing_keys) - initialized - aliases or unexpected_keys:
        raise ValueError(
            f"Migration exceeded whitelist: missing={sorted(set(missing_keys) - initialized - aliases)}, "
            f"unexpected={sorted(unexpected_keys)}"
        )
    return {
        "source_sha256": file_sha256(weight_path),
        "copied_count": len(copied),
        "initialized_count": len(initialized),
        "dropped_source_projections": sorted(allowed_drop),
        "aliases": sorted(aliases),
    }


def build_model(config: WeavePaceConfig) -> WeavePaceFlowPytorch:
    """Instantiate the task-specific WeavePace PyTorch model from config."""
    if config.task == "pusht_3d":
        return PushT3DWeavePacePytorch(config)
    if config.task == "sim_pour":
        return SimPourWeavePacePytorch(config)
    raise ValueError(f"Unsupported task: {config.task!r}")
