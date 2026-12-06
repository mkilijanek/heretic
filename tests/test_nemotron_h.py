# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch import nn
from transformers import NemotronHConfig, NemotronHForCausalLM

from heretic.config import default_layer_module_targets
from heretic.model import Model, has_only_state_space_projections


def _nemotron_h() -> NemotronHForCausalLM:
    # The stubs don't declare NemotronH's config parameters.
    config = cast(Any, NemotronHConfig)(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=1,
        # Mamba2, attention, MLP, Mamba2, attention, MoE.
        hybrid_override_pattern="M*-M*E",
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
    )
    torch.manual_seed(0)
    return NemotronHForCausalLM(config).eval()


def _model(real: nn.Module) -> Model:
    model = Model.__new__(Model)
    model.model = cast(Any, real)
    model.settings = cast(
        Any, SimpleNamespace(layer_module_targets=default_layer_module_targets())
    )
    return model


class NemotronHTests(unittest.TestCase):
    def test_mixer_projections_are_selected_and_mamba_layers_skipped(self) -> None:
        real = _nemotron_h()
        model = _model(real)
        layers = cast(Any, real).model.layers

        found = [model.get_layer_modules(i) for i in range(len(layers))]

        self.assertEqual(found[0], {})
        self.assertEqual(found[3], {})
        self.assertIs(found[1]["attn.o_proj"][0], layers[1].mixer.o_proj)
        self.assertIs(found[4]["attn.o_proj"][0], layers[4].mixer.o_proj)
        self.assertIs(found[2]["mlp.down_proj"][0], layers[2].mixer.down_proj)
        self.assertIs(
            found[5]["mlp.down_proj"][0], layers[5].mixer.shared_experts.down_proj
        )
        self.assertEqual(
            model.get_modifiable_components(), ["attn.o_proj", "mlp.down_proj"]
        )

    def test_lora_targets_exclude_mamba_projections(self) -> None:
        # PEFT rejects LoRA on Mamba out_proj/conv1d for nemotron_h, so this
        # also checks that no such module is targeted.
        model = _model(_nemotron_h())
        model.apply_lora(2)

        targets = set(model.peft_config.target_modules or [])
        self.assertEqual(
            targets,
            {
                "model.layers.1.mixer.o_proj",
                "model.layers.2.mixer.down_proj",
                "model.layers.4.mixer.o_proj",
                "model.layers.5.mixer.shared_experts.down_proj",
            },
        )

    def test_only_layers_made_of_mamba_mixers_qualify(self) -> None:
        layers = cast(Any, _nemotron_h()).model.layers
        self.assertTrue(has_only_state_space_projections(layers[0]))
        self.assertFalse(has_only_state_space_projections(layers[1]))
        self.assertFalse(has_only_state_space_projections(layers[2]))

        # A layer of unknown structure still produces the diagnostic error.
        unknown = nn.Module()
        unknown.proj = nn.Linear(4, 4)
        self.assertFalse(has_only_state_space_projections(unknown))
        model = _model(
            cast(Any, SimpleNamespace(model=SimpleNamespace(layers=[unknown])))
        )
        with self.assertRaisesRegex(AssertionError, "No modifiable modules"):
            model.get_layer_modules(0)


if __name__ == "__main__":
    unittest.main()
