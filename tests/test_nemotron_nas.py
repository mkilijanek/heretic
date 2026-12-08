# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, TypeVar, cast

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from heretic.config import default_layer_module_targets
from heretic.model import Model
from heretic.nemotron_nas import (
    DeciLMConfig,
    DeciLMForCausalLM,
    ffn_mult_to_intermediate_size,
)

ModelT = TypeVar("ModelT", bound=nn.Module)

LLAMA3_ROPE = {
    "rope_type": "llama3",
    "rope_theta": 500000.0,
    "factor": 16.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    # Shorter than the test inputs, so the scaled frequencies are exercised.
    "original_max_position_embeddings": 16,
}

# All block kinds of the published checkpoints (Super-49B, 51B, Ultra-253B),
# starting with a layer without attention.
MIXED_BLOCKS = [
    {"attention": {"no_op": True}, "ffn": {"ffn_mult": 1.3125}},
    {"attention": {"n_heads_in_group": 2}, "ffn": {"ffn_mult": 5.25}},
    {"attention": {"replace_with_linear": True}, "ffn": {"ffn_mult": 0.5}},
    {"attention": {"no_op": True}, "ffn": {"no_op": True}},
    {"attention": {"n_heads_in_group": 4}, "ffn": {"replace_with_linear": True}},
    {"attention": {"n_heads_in_group": 1}, "ffn": {"ffn_mult": 2.625}},
]


def _config(blocks: list[dict[str, Any]]) -> DeciLMConfig:
    return cast(Any, DeciLMConfig)(
        vocab_size=101,
        hidden_size=64,
        num_hidden_layers=len(blocks),
        num_attention_heads=8,
        rms_norm_eps=1e-5,
        rope_parameters=LLAMA3_ROPE,
        max_position_embeddings=256,
        block_configs=blocks,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _randomize(model: ModelT) -> ModelT:
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            # Norm weights too, so that a skipped or misplaced norm shows.
            parameter.normal_(0, 0.1)
    return model.eval()


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    input_ids = torch.randint(3, 101, (2, 40))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0  # Left padding.
    input_ids[1, :7] = 0
    return input_ids, attention_mask


class NemotronNasTests(unittest.TestCase):
    def test_intermediate_size_matches_published_checkpoints(self) -> None:
        # Shapes from the checkpoint headers of Nemotron-Super-49B (hidden size 8192).
        self.assertEqual(ffn_mult_to_intermediate_size(5.25, 8192), 28672)
        self.assertEqual(ffn_mult_to_intermediate_size(1.3125, 8192), 7168)
        self.assertEqual(ffn_mult_to_intermediate_size(0.5, 8192), 2816)

    def test_uniform_blocks_compute_exactly_what_llama_does(self) -> None:
        blocks = [
            {"attention": {"n_heads_in_group": 4}, "ffn": {"ffn_mult": 2.625}}
        ] * 3
        deci = _randomize(DeciLMForCausalLM(_config(blocks)))
        llama = LlamaForCausalLM(
            cast(Any, LlamaConfig)(
                vocab_size=101,
                hidden_size=64,
                intermediate_size=ffn_mult_to_intermediate_size(2.625, 64),
                num_hidden_layers=3,
                num_attention_heads=8,
                num_key_value_heads=2,
                rms_norm_eps=1e-5,
                rope_parameters=LLAMA3_ROPE,
                max_position_embeddings=256,
                pad_token_id=0,
            )
        ).eval()
        # Same parameter names and shapes, so the checkpoints are interchangeable.
        llama.load_state_dict(deci.state_dict(), strict=True)

        input_ids, attention_mask = _inputs()
        with torch.no_grad():
            expected = llama(input_ids, attention_mask=attention_mask).logits
            actual = deci(input_ids, attention_mask=attention_mask).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pruned_blocks_are_skipped_or_linear(self) -> None:
        model = _randomize(DeciLMForCausalLM(_config(MIXED_BLOCKS)))
        layers = cast(Any, model).model.layers
        input_ids, attention_mask = _inputs()

        with torch.no_grad():
            output = model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
        hidden = output.hidden_states
        self.assertEqual(len(hidden), len(MIXED_BLOCKS) + 1)

        with torch.no_grad():
            # Layer 0: MLP only.
            x = hidden[0]
            expected = x + layers[0].mlp(layers[0].post_attention_layernorm(x))
            torch.testing.assert_close(hidden[1], expected)
            # Layer 2: linear attention, then MLP.
            x = hidden[2]
            x = x + layers[2].self_attn.linear_attn(layers[2].input_layernorm(x))
            expected = x + layers[2].mlp(layers[2].post_attention_layernorm(x))
            torch.testing.assert_close(hidden[3], expected)
        # Layer 3: identity.
        torch.testing.assert_close(hidden[4], hidden[3], rtol=0, atol=0)

        self.assertFalse(hasattr(layers[0], "self_attn"))
        self.assertFalse(hasattr(layers[0], "input_layernorm"))
        self.assertEqual(layers[1].self_attn.k_proj.out_features, 4 * 8)
        self.assertEqual(layers[4].self_attn.k_proj.out_features, 2 * 8)
        self.assertEqual(layers[5].self_attn.k_proj.out_features, 8 * 8)

    def test_cache_reports_the_length_of_the_cached_prefix(self) -> None:
        # The first layer has no attention. If the cache were indexed by layer,
        # its first entry would stay empty, the cache would report a length of 0,
        # and a continuation without explicit positions would restart at position 0.
        model = _randomize(DeciLMForCausalLM(_config(MIXED_BLOCKS)))
        torch.manual_seed(2)
        input_ids = torch.randint(3, 101, (1, 12))

        with torch.no_grad():
            expected = model(input_ids).logits[:, -1]
            prefix = model(input_ids[:, :-1], use_cache=True)
            cache = prefix.past_key_values
            self.assertEqual(cache.get_seq_length(), 11)
            # `past_key_values` is accepted by every supported Transformers version.
            actual = model(
                input_ids[:, -1:], past_key_values=cache, use_cache=True
            ).logits[:, -1]

        torch.testing.assert_close(actual, expected)

    def test_cached_generation_matches_full_forward_passes(self) -> None:
        model = _randomize(DeciLMForCausalLM(_config(MIXED_BLOCKS)))
        input_ids, attention_mask = _inputs()

        with torch.no_grad():
            generated = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=0,
            )

            sequence, mask = input_ids, attention_mask
            for _ in range(8):
                logits = model(sequence, attention_mask=mask, use_cache=False).logits
                next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
                sequence = torch.cat([sequence, next_token], dim=1)
                mask = torch.cat([mask, torch.ones_like(next_token)], dim=1)

        self.assertTrue(torch.equal(generated, sequence))

    def test_checkpoints_load_natively_through_auto_classes(self) -> None:
        model = _randomize(DeciLMForCausalLM(_config(MIXED_BLOCKS)))
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            # A checkpoint from NVIDIA points at its remote code. That code is
            # never imported, since the native implementation takes precedence.
            config = AutoConfig.from_pretrained(directory)
            config.auto_map = {
                "AutoConfig": "configuration_decilm.DeciLMConfig",
                "AutoModelForCausalLM": "modeling_decilm.DeciLMForCausalLM",
            }
            config.save_pretrained(directory)

            loaded = AutoModelForCausalLM.from_pretrained(directory).eval()

        self.assertIs(type(loaded), DeciLMForCausalLM)
        self.assertEqual(loaded.config.model_type, "nemotron-nas")
        input_ids, attention_mask = _inputs()
        with torch.no_grad():
            torch.testing.assert_close(
                loaded(input_ids, attention_mask=attention_mask).logits,
                model(input_ids, attention_mask=attention_mask).logits,
                rtol=0,
                atol=0,
            )

    def test_unsupported_and_inconsistent_configs_are_rejected(self) -> None:
        sliding = [
            {
                "attention": {"n_heads_in_group": 1, "window_length": 8},
                "ffn": {"ffn_mult": 1.0},
            }
        ]
        with self.assertRaisesRegex(Exception, "sliding-window"):
            DeciLMForCausalLM(_config(sliding))
        with self.assertRaisesRegex(Exception, "block_configs has 1 entries"):
            DeciLMForCausalLM(
                cast(Any, DeciLMConfig)(
                    num_hidden_layers=2,
                    block_configs=MIXED_BLOCKS[:1],
                )
            )

    def test_heretic_modifies_every_layer_that_writes_to_the_residual_stream(
        self,
    ) -> None:
        real = DeciLMForCausalLM(_config(MIXED_BLOCKS))
        model = Model.__new__(Model)
        model.model = cast(Any, real)
        model.settings = cast(
            Any, SimpleNamespace(layer_module_targets=default_layer_module_targets())
        )
        layers = cast(Any, real).model.layers

        found = [model.get_layer_modules(i) for i in range(len(layers))]

        self.assertEqual(found[0], {"mlp.down_proj": [layers[0].mlp.down_proj]})
        self.assertEqual(
            found[2],
            {
                "attn.o_proj": [layers[2].self_attn.linear_attn],
                "mlp.down_proj": [layers[2].mlp.down_proj],
            },
        )
        # The identity layer has nothing to modify and is skipped.
        self.assertEqual(found[3], {})
        self.assertEqual(
            found[4],
            {
                "attn.o_proj": [layers[4].self_attn.o_proj],
                "mlp.down_proj": [layers[4].mlp.linear_mlp],
            },
        )


if __name__ == "__main__":
    unittest.main()
