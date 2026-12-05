# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from transformers import (
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
    SiglipVisionConfig,
)

from heretic.config import default_layer_module_targets
from heretic.model import Model
from heretic.utils import Prompt


class RealResidualFallbackTests(unittest.TestCase):
    def test_native_and_omitted_states_match_for_real_text_and_multimodal_decoders(
        self,
    ):
        text = Gemma3TextConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            sliding_window=16,
            query_pre_attn_scalar=8,
        )
        vision = SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=28,
            patch_size=14,
        )
        configurations: list[tuple[type[Any], Any]] = [
            (
                Qwen2ForCausalLM,
                Qwen2Config(
                    vocab_size=97,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    bos_token_id=1,
                    eos_token_id=2,
                    pad_token_id=0,
                ),
            ),
            (
                Gemma3ForConditionalGeneration,
                Gemma3Config(
                    text_config=text,
                    vision_config=vision,
                    mm_tokens_per_image=4,
                    boi_token_index=94,
                    eoi_token_index=95,
                    image_token_index=96,
                ),
            ),
        ]
        for cls, config in configurations:
            with self.subTest(model=cls.__name__):
                torch.manual_seed(7)
                real = cls(config).eval()
                model = Model.__new__(Model)
                model.model = real
                model.settings = cast(
                    Any,
                    SimpleNamespace(
                        offload_outputs_to_cpu=True,
                        layer_module_targets=default_layer_module_targets(),
                    ),
                )
                encoded = {
                    "input_ids": torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]]),
                    "attention_mask": torch.ones(2, 4, dtype=torch.long),
                }
                omit = False

                def generate(*args, **kwargs):
                    result = real.generate(
                        **encoded, **kwargs, pad_token_id=0, do_sample=False
                    )
                    if omit and hasattr(result, "hidden_states"):
                        result.hidden_states = None
                    return encoded, result

                model.generate = cast(Any, generate)
                prompts = [
                    Prompt(system="", user="first"),
                    Prompt(system="", user="second"),
                ]
                with torch.no_grad():
                    expected = model.get_residuals(prompts)
                    model.apply_lora(2)
                    native_hooks = {
                        name: (
                            dict(module._forward_hooks),
                            dict(module._forward_pre_hooks),
                        )
                        for name, module in real.named_modules()
                    }
                    omit = True
                    actual = model.get_residuals(prompts)
                    cached = model.get_residuals(prompts)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(cached, expected, rtol=0, atol=0)
                for name, module in real.named_modules():
                    self.assertEqual(dict(module._forward_hooks), native_hooks[name][0])
                    self.assertEqual(
                        dict(module._forward_pre_hooks), native_hooks[name][1]
                    )
