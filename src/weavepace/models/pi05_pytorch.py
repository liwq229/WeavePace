"""pi0.5 PyTorch backbone shared by WeavePace."""

from __future__ import annotations

import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from weavepace.models import gemma_config as _gemma
from weavepace.models.gemma_pytorch import PaliGemmaWithExpertModel


def get_safe_dtype(target_dtype: torch.dtype, device_type: str) -> torch.dtype:
    if device_type == "cpu" and target_dtype == torch.bfloat16:
        return torch.float32
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: Tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Compute sinusoidal embeddings for 1D flow-time scalars ``[B]`` -> ``[B, D]``."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError(f"Expected 1D time tensor (batch_size,), got shape {tuple(time.shape)}")

    device = torch.device(device)
    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = (2.0 * math.pi) / period
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha: float, beta: float, bsize: int, device: torch.device | str) -> Tensor:
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    return torch.distributions.Beta(alpha_t, beta_t).sample((bsize,))


def make_att_2d_masks(pad_masks: Tensor, att_masks: Tensor) -> Tensor:
    """Build block-causal 2D attention masks from ``pad_masks [B, N]`` and ``att_masks [B, N]``."""
    if att_masks.ndim != 2 or pad_masks.ndim != 2:
        raise ValueError(f"Expected 2D masks, got pad={pad_masks.ndim}D att={att_masks.ndim}D")
    cumsum = torch.cumsum(att_masks.to(dtype=torch.int32), dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


class PI05Pytorch(nn.Module):
    """Pretrained pi0.5 backbone (PaliGemma-2B VLM + Gemma-300M Action Expert with adaRMSNorm)."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        paligemma_cfg = _gemma.get_config(config.paligemma_variant)
        expert_cfg = _gemma.get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_cfg,
            expert_cfg,
            use_adarms=[False, True],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(config.action_dim, expert_cfg.width)
        self.action_out_proj = nn.Linear(expert_cfg.width, config.action_dim)
        self.time_mlp_in = nn.Linear(expert_cfg.width, expert_cfg.width)
        self.time_mlp_out = nn.Linear(expert_cfg.width, expert_cfg.width)

        torch.set_float32_matmul_precision("high")
        self.gradient_checkpointing_enabled = False

        msg = (
            "transformers_replace patches are not installed in your transformers==4.53.2 site-packages. "
            "Copy ./src/weavepace/models/transformers_replace/* into <site-packages>/transformers/."
        )
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        logging.info("Enabled gradient checkpointing")

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing")

    def _apply_checkpoint(self, func, *args, **kwargs):
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    @staticmethod
    def _prepare_attention_masks_4d(att_2d_masks: Tensor) -> Tensor:
        return torch.where(att_2d_masks[:, None, :, :], 0.0, -2.3819763e38)

    @staticmethod
    def sample_noise(shape: tuple[int, ...], device: torch.device | str) -> Tensor:
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    @staticmethod
    def sample_time(bsize: int, device: torch.device | str) -> Tensor:
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        return (time_beta * 0.999 + 0.001).to(dtype=torch.float32, device=device)

    def embed_prefix(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = self._apply_checkpoint(self.paligemma_with_expert.embed_image, img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        def lang_embed_func(tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
            return lang_emb * math.sqrt(lang_emb.shape[-1])

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks_t.device)
        att_masks_t = att_masks_t[None, :].expand(pad_masks_t.shape[0], len(att_masks))
        return embs_t, pad_masks_t, att_masks_t

    def embed_suffix(
        self,
        state: Tensor,
        noisy_actions: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=timestep.device,
        ).to(dtype=self.time_mlp_in.weight.dtype)

        action_emb = self._apply_checkpoint(
            self.action_in_proj,
            noisy_actions.to(dtype=self.action_in_proj.weight.dtype),
        )

        def time_mlp_func(t_emb):
            x = F.silu(self.time_mlp_in(t_emb))
            return F.silu(self.time_mlp_out(x))

        adarms_cond = self._apply_checkpoint(time_mlp_func, time_emb)

        bsize, horizon = action_emb.shape[:2]
        pad_masks = torch.ones(bsize, horizon, dtype=torch.bool, device=timestep.device)
        att_masks = torch.tensor([1] + [0] * (self.config.action_horizon - 1), dtype=action_emb.dtype, device=action_emb.device)
        att_masks = att_masks[None, :].expand(bsize, horizon)
        return action_emb, pad_masks, att_masks, adarms_cond

    def project_velocity(self, suffix_out: Tensor, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        return self._apply_checkpoint(
            self.action_out_proj,
            suffix_out.to(dtype=self.action_out_proj.weight.dtype),
        )

    def compute_velocity_from_prefix(
        self,
        prefix: tuple[Tensor, Tensor, Tensor],
        state: Tensor,
        x_t: Tensor,
        time: Tensor,
        *,
        extra_condition: Tensor | None = None,
    ) -> Tensor:
        prefix_embs, prefix_pad_masks, prefix_att_masks = prefix
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if extra_condition is not None:
            adarms_cond = adarms_cond + extra_condition.to(adarms_cond.dtype)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(p_embs, s_embs, mask_4d, pos_ids, cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=mask_4d,
                position_ids=pos_ids,
                past_key_values=None,
                inputs_embeds=[p_embs, s_embs],
                use_cache=False,
                adarms_cond=[None, cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(dtype=torch.float32)
        return self.project_velocity(suffix_out, x_t, time)

    def denoise_step(
        self,
        state: Tensor,
        prefix_pad_masks: Tensor,
        past_key_values,
        x_t: Tensor,
        timestep: Tensor,
        *,
        extra_condition: Tensor | None = None,
    ) -> Tensor:
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)
        if extra_condition is not None:
            adarms_cond = adarms_cond + extra_condition.to(adarms_cond.dtype)
        if (
            self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size, prefix_len = prefix_pad_masks.shape
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        full_att_4d = self._prepare_attention_masks_4d(full_att_2d)

        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        suffix_out = outputs_embeds[1][:, -self.config.action_horizon :].to(dtype=torch.float32)
        return self.project_velocity(suffix_out, x_t, timestep)
