# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Native implementation of NVIDIA's pruned Llama-Nemotron ("nemotron-nas") models.

These checkpoints (e.g. Llama-3_3-Nemotron-Super-49B-v1_5 and
Llama-3_1-Nemotron-51B-Instruct) were made from Llama by neural architecture
search, so each decoder layer has its own shape: attention can be removed or
replaced by a single linear layer, the number of key/value heads varies, and so
does the MLP width. The repositories ship remote code ("DeciLM") written for
Transformers 4.4x, which no longer runs on Transformers 5.

This module reimplements the architecture on top of Transformers' own Llama
classes and registers it for the "nemotron-nas" model type, so these models
load natively, without running the repositories' code. Parameter names match
the remote code, so checkpoints load unchanged.

Not supported (and rejected when loading): sliding-window and sink attention,
which none of the published checkpoints use.
"""

import copy
from typing import Any

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

MODEL_TYPE = "nemotron-nas"


def ffn_mult_to_intermediate_size(ffn_mult: float, hidden_size: int) -> int:
    """The MLP width the remote code derives from a block's `ffn_mult`."""
    intermediate_size = int(2 * ffn_mult * hidden_size / 3)
    # Rounded up to a multiple of 256.
    return -(-intermediate_size // 256) * 256


@strict
class DeciLMConfig(LlamaConfig):
    model_type = MODEL_TYPE

    # Set per layer from `block_configs` instead.
    intermediate_size: int | None = None

    # One {"attention": {...}, "ffn": {...}} dict per decoder layer.
    block_configs: list[dict[str, Any]] | None = None

    def validate_architecture(self):
        super().validate_architecture()

        if self.block_configs is None:
            raise ValueError(f"A {MODEL_TYPE} config requires block_configs.")
        if len(self.block_configs) != self.num_hidden_layers:
            raise ValueError(
                f"block_configs has {len(self.block_configs)} entries, "
                f"but the model has {self.num_hidden_layers} layers."
            )

        for index, block in enumerate(self.block_configs):
            attention = block["attention"]
            if attention.get("window_length") is not None:
                raise ValueError(
                    f"Layer {index} uses sliding-window or sink attention, "
                    f"which Heretic's {MODEL_TYPE} implementation doesn't support."
                )
            for name, subblock in block.items():
                if subblock.get("no_op") and subblock.get("replace_with_linear"):
                    raise ValueError(
                        f"The {name} block of layer {index} is both a no-op "
                        "and a linear replacement."
                    )


def _is_full(subblock: dict[str, Any]) -> bool:
    return not subblock.get("no_op") and not subblock.get("replace_with_linear")


class DeciLMLinearAttention(nn.Module):
    """An attention block replaced by a single linear layer."""

    def __init__(self, config: DeciLMConfig):
        super().__init__()
        self.linear_attn = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear_attn(hidden_states)


class DeciLMLinearMLP(nn.Module):
    """An MLP block replaced by a single linear layer."""

    def __init__(self, config: DeciLMConfig):
        super().__init__()
        self.linear_mlp = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear_mlp(hidden_states)


class DeciLMDecoderLayer(GradientCheckpointingLayer):
    def __init__(
        self,
        config: DeciLMConfig,
        layer_idx: int,
        cache_layer_idx: int | None,
    ):
        super().__init__()
        block = config.block_configs[layer_idx]  # ty: ignore[not-subscriptable]
        self.attention_config = block["attention"]
        self.ffn_config = block["ffn"]

        # A no-op block has no normalization either.
        if not self.attention_config.get("no_op"):
            self.input_layernorm = LlamaRMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            if self.attention_config.get("replace_with_linear"):
                self.self_attn = DeciLMLinearAttention(config)
            else:
                layer_config = copy.copy(config)
                layer_config.num_key_value_heads = (
                    config.num_attention_heads
                    // self.attention_config["n_heads_in_group"]
                )
                # Layers without attention have no cache entry, so attention
                # layers are numbered consecutively in the cache. Otherwise,
                # a model whose first layer has no attention would report an
                # empty cache, and generation would restart at position 0.
                assert cache_layer_idx is not None
                self.self_attn = LlamaAttention(layer_config, cache_layer_idx)

        if not self.ffn_config.get("no_op"):
            self.post_attention_layernorm = LlamaRMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            if self.ffn_config.get("replace_with_linear"):
                self.mlp = DeciLMLinearMLP(config)
            else:
                layer_config = copy.copy(config)
                layer_config.intermediate_size = ffn_mult_to_intermediate_size(
                    self.ffn_config["ffn_mult"],
                    config.hidden_size,
                )
                self.mlp = LlamaMLP(layer_config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if _is_full(self.attention_config):
            residual = hidden_states
            hidden_states, _ = self.self_attn(
                hidden_states=self.input_layernorm(hidden_states),
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = residual + hidden_states
        elif self.attention_config.get("replace_with_linear"):
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states)
            )

        if not self.ffn_config.get("no_op"):
            hidden_states = hidden_states + self.mlp(
                self.post_attention_layernorm(hidden_states)
            )

        return hidden_states


class DeciLMPreTrainedModel(LlamaPreTrainedModel):
    config_class = DeciLMConfig
    config: DeciLMConfig
    _no_split_modules = ["DeciLMDecoderLayer"]  # noqa: RUF012
    _can_record_outputs = {  # noqa: RUF012
        "hidden_states": DeciLMDecoderLayer,
        "attentions": LlamaAttention,
    }


class DeciLMModel(DeciLMPreTrainedModel, LlamaModel):
    def __init__(self, config: DeciLMConfig):
        # LlamaModel.__init__ would build uniform Llama layers,
        # so the parts are built here instead. The forward pass is LlamaModel's.
        DeciLMPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            self.padding_idx,
        )

        layers = []
        cache_layer_idx = 0
        for layer_idx, block in enumerate(config.block_configs):  # ty: ignore[invalid-argument-type]
            has_cache = _is_full(block["attention"])
            layers.append(
                DeciLMDecoderLayer(
                    config,
                    layer_idx,
                    cache_layer_idx if has_cache else None,
                )
            )
            cache_layer_idx += has_cache
        self.layers = nn.ModuleList(layers)

        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()


class DeciLMForCausalLM(DeciLMPreTrainedModel, LlamaForCausalLM):
    def __init__(self, config: DeciLMConfig):
        DeciLMPreTrainedModel.__init__(self, config)
        self.model = DeciLMModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


def register() -> None:
    """Makes the Auto classes load "nemotron-nas" checkpoints natively."""
    AutoConfig.register(MODEL_TYPE, DeciLMConfig, exist_ok=True)
    AutoModelForCausalLM.register(DeciLMConfig, DeciLMForCausalLM, exist_ok=True)


register()
