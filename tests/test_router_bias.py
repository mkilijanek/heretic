# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import optuna
import torch
from test_hybrid_moe_architectures import _make_tokenizer, _qwen3_next
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
)

from heretic.config import (
    QuantizationMethod,
    SingleDatasetSpecification,
    default_layer_module_targets,
)
from heretic.model import Model
from heretic.modifiers.router_bias import (
    Parameters,
    RouterBias,
    Settings,
    _find_routers,
)
from heretic.plugin import Context
from heretic.utils import Prompt

GOOD = [Prompt(system="", user="alpha beta"), Prompt(system="", user="beta alpha")]
BAD = [Prompt(system="", user="gamma delta"), Prompt(system="", user="delta gamma")]


def _deepseek_v3() -> nn.Module:
    config = cast(Any, DeepseekV3Config)(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=1,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    model = DeepseekV3ForCausalLM(config)
    with torch.no_grad():
        for layer in cast(Any, model).model.layers[1:]:
            # Random routers whose scores differ enough between the prompts
            # for the selections to differ.
            layer.mlp.gate.weight.normal_(0, 1)
    return model.eval()


def _model(real: nn.Module) -> Model:
    model = Model.__new__(Model)
    model.model = cast(Any, real)
    model.tokenizer = _make_tokenizer()
    model.supports_system_role = True
    model._batch_sizes = {}
    model.needs_reload = False
    model.settings = cast(
        Any,
        SimpleNamespace(
            response_prefix="",
            offload_outputs_to_cpu=True,
            layer_module_targets=default_layer_module_targets(),
            batch_size=4,
            max_batch_size=4,
            reproduce=None,
            quantization=QuantizationMethod.NONE,
            export_dtype="loaded",
        ),
    )
    return model


class _Context(Context):
    def __init__(self, model: Model) -> None:
        self.model = model

    def get_model(self) -> Model:
        return self.model

    def load_prompts(self, specification: Any) -> list[Prompt]:
        return GOOD if specification.dataset == "good" else BAD


def _modifier() -> RouterBias:
    modifier = RouterBias.__new__(RouterBias)
    modifier.settings = Settings.model_construct(
        good_prompts=SingleDatasetSpecification(dataset="good", split="train"),
        bad_prompts=SingleDatasetSpecification(dataset="bad", split="train"),
        count_smoothing=1.0,
        parameter_ranges={},
    )
    return modifier


def _selections(model: Model, prompts: list[Prompt]) -> dict[int, torch.Tensor]:
    modifier = _modifier()
    modifier.routers = _find_routers(model)
    counts, _ = modifier._routing_statistics(model, prompts)
    return counts


class RouterBiasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _model(_deepseek_v3())
        self.ctx = _Context(self.model)
        self.modifier = _modifier()
        self.modifier.init(self.ctx)

    def test_finds_the_routers_of_moe_layers(self) -> None:
        routers = [
            (r.layer_index, r.name, r.score_function) for r in self.modifier.routers
        ]
        # Layer 0 is dense (first_k_dense_replace = 1).
        self.assertEqual(
            routers, [(1, "mlp.gate", "sigmoid"), (2, "mlp.gate", "sigmoid")]
        )
        for index in (1, 2):
            self.assertEqual(self.modifier.log_ratios[index].shape, (8,))
            self.assertGreater(self.modifier.score_spreads[index], 0)

    def test_bias_follows_the_layer_profile_and_resets(self) -> None:
        parameters = Parameters(
            max_alpha=1.5,
            max_alpha_position=2.0,
            min_alpha=0.5,
            min_alpha_distance=1.0,
        )
        self.modifier.modify_model(self.ctx, parameters)
        gates = [layer.mlp.gate for layer in cast(Any, self.model.get_layers())[1:]]
        for gate, index, alpha in zip(gates, (1, 2), (0.5, 1.5)):
            expected = (
                -alpha
                * self.modifier.score_spreads[index]
                * self.modifier.log_ratios[index]
            )
            torch.testing.assert_close(
                gate.e_score_correction_bias, expected.float(), rtol=1e-5, atol=1e-7
            )

        self.modifier.reset_model(self.ctx)
        for gate in gates:
            self.assertFalse(gate.e_score_correction_bias.any())

    def test_bias_moves_bad_prompt_routing_towards_good_prompt_routing(self) -> None:
        def distance() -> float:
            good = _selections(self.model, GOOD)
            bad = _selections(self.model, BAD)
            return sum(
                (bad[i] / bad[i].sum() - good[i] / good[i].sum()).abs().sum().item()
                for i in good
            )

        before = distance()
        self.assertGreater(before, 0)
        self.modifier.modify_model(
            self.ctx,
            Parameters(
                max_alpha=20.0,
                max_alpha_position=1.5,
                min_alpha=20.0,
                min_alpha_distance=1.0,
            ),
        )
        self.assertLess(distance(), before)

    def test_suggested_parameters(self) -> None:
        study = optuna.create_study()
        trial = study.ask()
        parameters = self.modifier.suggest_parameters(self.ctx, trial)
        self.modifier.check_parameter_ranges()
        self.assertLessEqual(parameters.min_alpha, parameters.max_alpha)
        self.assertEqual(Parameters.from_dict(parameters.to_dict()), parameters)

    def test_export_contains_the_bias(self) -> None:
        self.modifier.modify_model(
            self.ctx,
            Parameters(
                max_alpha=1.0,
                max_alpha_position=1.0,
                min_alpha=1.0,
                min_alpha_distance=2.0,
            ),
        )
        expected = [
            layer.mlp.gate.e_score_correction_bias.clone()
            for layer in cast(Any, self.model.get_layers())[1:]
        ]
        self.assertTrue(all(bias.any() for bias in expected))

        with tempfile.TemporaryDirectory() as directory:
            merged = cast(Any, self.model.get_merged_model())
            merged.save_pretrained(directory)
            reloaded = cast(Any, AutoModelForCausalLM.from_pretrained(directory))
            for layer, bias in zip(reloaded.model.layers[1:], expected):
                self.assertTrue(
                    torch.equal(layer.mlp.gate.e_score_correction_bias, bias)
                )

    def test_quantized_export_reload_keeps_modified_buffers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            cast(Any, self.model.model).base_model.model.save_pretrained(checkpoint)
            self.model.settings.model = str(checkpoint)
            self.model.pretrained_model_id = str(checkpoint)
            self.model.revision_kwargs = {}
            self.model.gguf_file = None
            self.model.trusted_models = set()
            # Takes the CPU reload path used for bitsandbytes models.
            self.model.settings.quantization = QuantizationMethod.BNB_4BIT
            self.modifier.modify_model(
                self.ctx,
                Parameters(
                    max_alpha=1.0,
                    max_alpha_position=2.0,
                    min_alpha=1.0,
                    min_alpha_distance=1.0,
                ),
            )
            expected = cast(Any, self.model.get_layers())[
                2
            ].mlp.gate.e_score_correction_bias
            self.assertTrue(expected.any())

            merged = cast(Any, self.model.get_merged_model())
            self.assertTrue(
                torch.equal(
                    merged.model.layers[2].mlp.gate.e_score_correction_bias, expected
                )
            )
            config = json.loads((checkpoint / "config.json").read_text())
            self.assertEqual(config["model_type"], "deepseek_v3")

    def test_rejects_models_without_selection_bias(self) -> None:
        model = _model(_qwen3_next().eval())
        with self.assertRaisesRegex(ValueError, "e_score_correction_bias"):
            _modifier().init(_Context(model))


if __name__ == "__main__":
    unittest.main()
