# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Regression tests for MoE architectures that PEFT remaps for Transformers v5,
# and that were reported as unsupported upstream:
# Qwen3-Next (p-e-w/heretic#181), whose layers alternate between Gated DeltaNet
# (linear_attn) and full attention, and AFMoE / Arcee Trinity (p-e-w/heretic#109),
# whose generate() did not return hidden states in older Transformers versions.

import contextlib
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import (
    AfmoeConfig,
    AfmoeForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3NextConfig,
    Qwen3NextForCausalLM,
)

from heretic.config import default_layer_module_targets
from heretic.model import Model
from heretic.utils import Prompt

VOCAB = {"<pad>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.padding_side = "left"
    return tokenizer


PROMPTS = [
    Prompt(system="", user="alpha beta gamma"),
    Prompt(system="", user="delta"),
]


def _qwen3_next() -> nn.Module:
    config = cast(Any, Qwen3NextConfig)(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        full_attention_interval=2,
        pad_token_id=0,
    )
    return Qwen3NextForCausalLM(config)


def _afmoe() -> nn.Module:
    config = cast(Any, AfmoeConfig)(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_dense_layers=1,
        num_shared_experts=1,
        pad_token_id=0,
    )
    return AfmoeForCausalLM(config)


def _model(real: nn.Module) -> Model:
    model = Model.__new__(Model)
    model.model = cast(Any, real.eval())
    model.tokenizer = _make_tokenizer()
    model.supports_system_role = True
    model.settings = cast(
        Any,
        SimpleNamespace(
            response_prefix="",
            offload_outputs_to_cpu=True,
            layer_module_targets=default_layer_module_targets(),
        ),
    )
    return model


class HybridMoEArchitectureTests(unittest.TestCase):
    def test_qwen3_next_selects_both_attention_kinds_and_shared_expert(self) -> None:
        torch.manual_seed(0)
        model = _model(_qwen3_next())
        layers = cast(Any, model.model).model.layers

        for index, layer in enumerate(layers):
            found = model.get_layer_modules(index)
            attention = (
                layer.self_attn.o_proj
                if hasattr(layer, "self_attn")
                else layer.linear_attn.out_proj
            )
            with self.subTest(layer=index):
                self.assertIs(found["attn.o_proj"][0], attention)
                self.assertIs(
                    found["mlp.down_proj"][0], layer.mlp.shared_expert.down_proj
                )

        # full_attention_interval=2 gives both layer kinds.
        self.assertTrue(any(hasattr(layer, "linear_attn") for layer in layers))
        self.assertTrue(any(hasattr(layer, "self_attn") for layer in layers))

    def test_afmoe_selects_dense_and_shared_expert_projections(self) -> None:
        torch.manual_seed(0)
        model = _model(_afmoe())
        layers = cast(Any, model.model).model.layers

        # The first layer is dense, the others are MoE with a shared expert.
        self.assertIs(
            model.get_layer_modules(0)["mlp.down_proj"][0], layers[0].mlp.down_proj
        )
        for index in range(1, len(layers)):
            with self.subTest(layer=index):
                found = model.get_layer_modules(index)
                self.assertIs(found["attn.o_proj"][0], layers[index].self_attn.o_proj)
                self.assertIs(
                    found["mlp.down_proj"][0],
                    layers[index].mlp.shared_experts.down_proj,
                )

    def test_pipeline_operations_run(self) -> None:
        for name, build in (("qwen3_next", _qwen3_next), ("afmoe", _afmoe)):
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = _model(build())
                layer_count = len(model.get_layers())

                with torch.no_grad():
                    residuals = model.get_residuals(PROMPTS)
                    module_io = model.get_module_io(PROMPTS)
                    model.apply_lora(2)
                    logits = model.get_logits(PROMPTS)

                # One residual per layer plus the final normalized output.
                self.assertEqual(residuals.shape, (2, layer_count + 1, 32))
                self.assertTrue(torch.isfinite(residuals).all())
                self.assertEqual(len(module_io), layer_count)
                for layer_io in module_io:
                    for io_map in layer_io.values():
                        for captured_input, captured_output in io_map.values():
                            self.assertEqual(captured_input.shape[0], 2)
                            self.assertEqual(captured_output.shape, (2, 32))
                self.assertEqual(logits.shape[0], 2)
                self.assertTrue(torch.isfinite(logits).all())

    def test_lora_wraps_dense_and_shared_expert_down_projections(self) -> None:
        # PEFT's v4 -> v5 MoE config conversion would move every ".down_proj"
        # target to the fused expert parameters and leave these unwrapped.
        for name, build in (("qwen3_next", _qwen3_next), ("afmoe", _afmoe)):
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = _model(build())
                selected = sum(
                    len(modules)
                    for index in range(len(model.get_layers()))
                    for modules in model.get_layer_modules(index).values()
                )

                model.apply_lora(2)

                wrapped = [
                    module
                    for index in range(len(model.get_layers()))
                    for modules in model.get_layer_modules(index).values()
                    for module in modules
                ]
                self.assertEqual(len(wrapped), selected)
                self.assertTrue(all(isinstance(m, BaseTunerLayer) for m in wrapped))
                self.assertFalse(model.peft_config.target_parameters)
                # Fused experts are not given adapters.
                self.assertFalse(
                    any(
                        isinstance(m, BaseTunerLayer) and "experts" in n.split(".")[-2:]
                        for n, m in cast(Any, model.model).named_modules()
                    )
                )

    def test_unwrapped_selected_module_is_reported(self) -> None:
        torch.manual_seed(0)
        model = _model(_afmoe())
        with (
            patch(
                "heretic.model._without_peft_moe_config_conversion",
                contextlib.nullcontext,
            ),
            self.assertRaisesRegex(RuntimeError, "did not attach LoRA adapters"),
        ):
            model.apply_lora(2)


if __name__ == "__main__":
    unittest.main()
