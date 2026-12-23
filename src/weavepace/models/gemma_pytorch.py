"""Joint PaliGemma VLM + Gemma Action Expert wrapper in PyTorch."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma

from weavepace.models.gemma_config import PALIGEMMA_VOCAB_SIZE


class PaliGemmaWithExpertModel(nn.Module):
    """PaliGemma-2B prefix encoder coupled via joint attention to a Gemma-300M Action Expert."""

    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms: list[bool] | None = None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        if use_adarms is None:
            use_adarms = [False, True]
        super().__init__()

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = PALIGEMMA_VOCAB_SIZE  # noqa: SLF001
        vlm_config_hf.image_token_index = PALIGEMMA_VOCAB_SIZE
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = PALIGEMMA_VOCAB_SIZE
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = vlm_config.width
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16") -> None:
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision!r}")

        # Keep vision patch/pos embeddings and RMSNorm/adaRMS weights in fp32 for stability.
        params_to_keep_float32 = (
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        )
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: list[torch.Tensor | None] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor | None] | None = None,
    ):
        if adarms_cond is None:
            adarms_cond = [None, None]
        assert inputs_embeds is not None

        if inputs_embeds[1] is None:
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0],
            )
            return [prefix_output.last_hidden_state, None], prefix_output.past_key_values

        if inputs_embeds[0] is None:
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1],
            )
            return [None, suffix_output.last_hidden_state], None

        models = [self.paligemma.language_model, self.gemma_expert.model]
        num_layers = self.paligemma.config.text_config.num_hidden_layers
        use_gradient_checkpointing = bool(
            self.training
            and (
                getattr(self.gemma_expert.model, "gradient_checkpointing", False)
                or getattr(self, "gradient_checkpointing", False)
            )
        )

        def compute_layer(layer_idx, layer_inputs, attn_mask, pos_ids, cond):
            query_states = []
            key_states = []
            value_states = []
            gates = []
            for i, hidden_states in enumerate(layer_inputs):
                layer = models[i].layers[layer_idx]
                hidden_states, gate = layer.input_layernorm(hidden_states, cond=cond[i])
                gates.append(gate)

                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                query_states.append(layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                key_states.append(layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                value_states.append(layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2))

            query_all = torch.cat(query_states, dim=2)
            key_all = torch.cat(key_states, dim=2)
            value_all = torch.cat(value_states, dim=2)

            dummy = torch.zeros(
                query_all.shape[0],
                query_all.shape[2],
                query_all.shape[-1],
                device=query_all.device,
                dtype=query_all.dtype,
            )
            cos, sin = self.paligemma.model.language_model.rotary_emb(dummy, pos_ids)
            query_all, key_all = modeling_gemma.apply_rotary_pos_emb(query_all, key_all, cos, sin, unsqueeze_dim=1)

            batch_size = query_all.shape[0]
            attn_layer = self.paligemma.language_model.layers[layer_idx].self_attn
            att_output, _ = modeling_gemma.eager_attention_forward(
                attn_layer,
                query_all,
                key_all,
                value_all,
                attn_mask,
                attn_layer.scaling,
            )
            num_heads = attn_layer.config.num_attention_heads
            att_output = att_output.reshape(batch_size, -1, num_heads * attn_layer.head_dim)

            outputs = []
            start_pos = 0
            for i, hidden_states in enumerate(layer_inputs):
                layer = models[i].layers[layer_idx]
                end_pos = start_pos + hidden_states.shape[1]
                seg_att = att_output[:, start_pos:end_pos]
                if seg_att.dtype != layer.self_attn.o_proj.weight.dtype:
                    seg_att = seg_att.to(layer.self_attn.o_proj.weight.dtype)
                out_emb = layer.self_attn.o_proj(seg_att)
                out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                after_attn = out_emb.clone()

                out_emb, gate = layer.post_attention_layernorm(out_emb, cond=cond[i])
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    out_emb = out_emb.to(dtype=torch.bfloat16)
                out_emb = layer.mlp(out_emb)
                out_emb = modeling_gemma._gated_residual(after_attn, out_emb, gate)  # noqa: SLF001
                outputs.append(out_emb)
                start_pos = end_pos
            return outputs

        cur_embeds = inputs_embeds
        for layer_idx in range(num_layers):
            if use_gradient_checkpointing:
                cur_embeds = torch.utils.checkpoint.checkpoint(
                    compute_layer,
                    layer_idx,
                    cur_embeds,
                    attention_mask,
                    position_ids,
                    adarms_cond,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                cur_embeds = compute_layer(layer_idx, cur_embeds, attention_mask, position_ids, adarms_cond)

        def compute_final_norms(layer_inputs, cond):
            out = []
            for i, hidden_states in enumerate(layer_inputs):
                normed, _ = models[i].norm(hidden_states, cond=cond[i])
                out.append(normed)
            return out

        if use_gradient_checkpointing:
            outputs_embeds = torch.utils.checkpoint.checkpoint(
                compute_final_norms,
                cur_embeds,
                adarms_cond,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            outputs_embeds = compute_final_norms(cur_embeds, adarms_cond)

        return [outputs_embeds[0], outputs_embeds[1]], None
