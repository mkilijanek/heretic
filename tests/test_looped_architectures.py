# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Looped (recurrent-depth) models run some decoder layers several times per
# forward pass. These tests use Transformers' native Dory implementation
# (NVIDIA Nemotron-Labs Dory), available from Transformers 5.24.

import copy
import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import transformers
from test_hybrid_moe_architectures import PROMPTS, _model
from torch import nn

from heretic.modifiers.ara import ARA, Parameters, Settings

N_INPUT, N_RECURRENT, N_OUTPUT, N_LOOPS = 2, 2, 2, 2
LAYER_COUNT = N_INPUT + N_RECURRENT + N_OUTPUT
RECURRENT_LAYERS = range(N_INPUT, N_INPUT + N_RECURRENT)


def _dory() -> nn.Module:
    config = cast(Any, transformers).DoryConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=LAYER_COUNT,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        n_input_layers=N_INPUT,
        n_recurrent_layers=N_RECURRENT,
        n_output_layers=N_OUTPUT,
        n_recurrent_loops=N_LOOPS,
        layer_types=["sliding_attention", "full_attention"] * (LAYER_COUNT // 2),
        sliding_window=8,
        pad_token_id=0,
    )
    return cast(Any, transformers).DoryForCausalLM(config)


@unittest.skipUnless(
    hasattr(transformers, "DoryForCausalLM"),
    "requires Transformers with Dory support (5.24 or later)",
)
class LoopedArchitectureTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _model(_dory())

    def test_residuals_have_one_entry_per_layer(self) -> None:
        # The model emits one hidden state per layer invocation, more than
        # there are layers; each layer must still get exactly one residual.
        with torch.no_grad():
            residuals = self.model.get_residuals(PROMPTS)
        self.assertEqual(residuals.shape, (len(PROMPTS), LAYER_COUNT + 1, 32))
        self.assertTrue(torch.isfinite(residuals).all())

    def test_module_io_covers_every_pass(self) -> None:
        with torch.no_grad():
            module_io = self.model.get_module_io(PROMPTS)
        self.assertEqual(len(module_io), LAYER_COUNT)
        for layer_index, layer_io in enumerate(module_io):
            passes = N_LOOPS if layer_index in RECURRENT_LAYERS else 1
            self.assertEqual(set(layer_io), {"attn.o_proj", "mlp.down_proj"})
            for component, io_map in layer_io.items():
                with self.subTest(layer=layer_index, component=component):
                    captured_input, captured_output = io_map[0]
                    self.assertEqual(captured_input.shape[0], passes * len(PROMPTS))
                    self.assertEqual(captured_output.shape, (passes * len(PROMPTS), 32))
                    if passes > 1:
                        # Later passes see different inputs.
                        first, second = captured_input.chunk(2)
                        self.assertFalse(torch.allclose(first, second))

    def test_ara_modifies_looped_layers(self) -> None:
        base = self.model
        with torch.no_grad():
            base_logits = base.get_logits(PROMPTS)

        model = copy.deepcopy(base)
        ara = cast(Any, ARA.__new__(ARA))
        ara.settings = Settings()
        ara.heretic_settings = SimpleNamespace(seed=0)
        with torch.no_grad():
            ara.good_module_io = model.get_module_io(PROMPTS[:1])
            ara.bad_module_io = model.get_module_io(PROMPTS[1:])
        model.apply_lora(2)
        ara.modify_model(
            SimpleNamespace(get_model=lambda: model),
            Parameters(
                start_layer_index=0,
                end_layer_index=LAYER_COUNT,
                preserve_good_behavior_weight=0.1,
                steer_bad_behavior_weight=1.0,
                overcorrect_relative_weight=1.0,
                neighbor_count=1,
            ),
        )

        with torch.no_grad():
            logits = model.get_logits(PROMPTS)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertFalse(torch.allclose(logits, base_logits))


if __name__ == "__main__":
    unittest.main()
