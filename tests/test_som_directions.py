# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import optuna
import torch
from test_hybrid_moe_architectures import PROMPTS
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import SingleDatasetSpecification, default_layer_module_targets
from heretic.model import Model
from heretic.modifiers.abliteration import (
    Abliteration,
    Parameters,
    RowNormalization,
    Settings,
    WeightDistribution,
    sequential_ablation_coefficients,
    train_self_organizing_maps,
)

HIDDEN = 32
LAYERS = 4
SAMPLES = 24


class SelfOrganizingMapTests(unittest.TestCase):
    def test_neurons_cover_separated_clusters(self) -> None:
        torch.manual_seed(0)
        centers = torch.zeros(3, 8)
        centers[0, 0] = 20
        centers[1, 1] = 20
        centers[2, 2] = 20
        sizes = [30, 20, 10]
        data = torch.cat(
            [c + 0.1 * torch.randn(n, 8) for c, n in zip(centers, sizes)]
        ).unsqueeze(0)

        neurons, counts = train_self_organizing_maps(
            data, 2, torch.Generator().manual_seed(0)
        )

        self.assertEqual(tuple(neurons.shape), (1, 4, 8))
        self.assertEqual(counts.sum().item(), 60)
        # No neuron represents prompts from two clusters (so every cluster has
        # its own neurons), and the neurons sit on their clusters.
        winners = torch.cdist(data, neurons).argmin(dim=2)[0]
        labels = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
        for neuron in range(4):
            members = labels[winners == neuron].unique()
            self.assertLessEqual(len(members), 1)
            if len(members):
                distance = (neurons[0, neuron] - centers[members[0]]).norm()
                self.assertLess(distance.item(), 1.0)

    def test_is_deterministic_for_a_seed(self) -> None:
        data = torch.randn(3, 40, 6)
        first = train_self_organizing_maps(data, 3, torch.Generator().manual_seed(7))
        second = train_self_organizing_maps(data, 3, torch.Generator().manual_seed(7))
        torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
        torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)

    def test_coefficients_match_successive_ablations(self) -> None:
        torch.manual_seed(2)
        directions = torch.nn.functional.normalize(torch.randn(10, 4), dim=0)
        product = torch.eye(10)
        for direction in directions.T:
            product = (
                torch.eye(10) - 0.7 * torch.outer(direction, direction)
            ) @ product
        coefficients = sequential_ablation_coefficients(directions, 0.7)
        torch.testing.assert_close(
            torch.eye(10) + directions @ coefficients @ directions.T, product
        )


def _model() -> Model:
    config = Qwen2Config(
        vocab_size=16,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    model = Model.__new__(Model)
    model.model = cast(Any, Qwen2ForCausalLM(config)).eval()
    model.settings = cast(
        Any,
        SimpleNamespace(
            layer_module_targets=default_layer_module_targets(),
            quantization="none",
        ),
    )
    return model


def _abliteration(
    model: Model,
    max_direction_count: int,
    row_normalization: RowNormalization = RowNormalization.NONE,
) -> Abliteration:
    generator = torch.Generator().manual_seed(3)
    good = torch.randn(SAMPLES, LAYERS + 1, HIDDEN, generator=generator)
    bad = torch.randn(SAMPLES, LAYERS + 1, HIDDEN, generator=generator) + 2
    # Two groups of bad prompts that differ along their own axis.
    bad[: SAMPLES // 2, :, 0] += 6
    bad[SAMPLES // 2 :, :, 1] += 6

    real_apply_lora = model.apply_lora
    model_mock = MagicMock(wraps=model)
    model_mock.get_residuals_mean.side_effect = [good.mean(0), bad.mean(0)]
    model_mock.get_residuals_batched.return_value = bad
    model_mock.apply_lora.side_effect = real_apply_lora

    ctx = MagicMock()
    ctx.get_model.return_value = model
    ctx.load_prompts.return_value = PROMPTS

    modifier = Abliteration.__new__(Abliteration)
    spec = SingleDatasetSpecification(dataset="d", split="train")
    modifier.settings = Settings(
        good_prompts=spec,
        bad_prompts=spec,
        max_direction_count=max_direction_count,
        som_size=2,
        row_normalization=row_normalization,
    )
    modifier.heretic_settings = cast(Any, SimpleNamespace(seed=0))
    cast(Any, model).get_residuals_mean = model_mock.get_residuals_mean
    cast(Any, model).get_residuals_batched = model_mock.get_residuals_batched
    modifier.init(ctx)
    modifier.ctx = ctx  # ty: ignore[unresolved-attribute]
    return modifier


def _parameters(direction_count: int, direction_index: float | None) -> Parameters:
    distribution = WeightDistribution(
        max_weight=0.8,
        max_weight_position=2.0,
        min_weight=0.8,
        min_weight_distance=10.0,
    )
    return Parameters(
        direction_index=direction_index,
        weight_distributions={
            "attn.o_proj": distribution,
            "mlp.down_proj": distribution,
        },
        direction_count=direction_count,
    )


def _deltas(model: Model) -> dict[str, torch.Tensor]:
    deltas = {}
    for name, module in model.model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            delta = module.lora_B["default"].weight @ module.lora_A["default"].weight
            deltas[name] = delta * module.scaling["default"]
    return deltas


class MultiDirectionAblationTests(unittest.TestCase):
    def test_directions_include_the_mean_direction_first(self) -> None:
        modifier = _abliteration(_model(), 3)
        directions = modifier.residual_directions
        self.assertEqual(tuple(directions.shape), (LAYERS + 1, 3, HIDDEN))
        single = _abliteration(_model(), 1).residual_directions
        torch.testing.assert_close(directions[:, 0], single)
        torch.testing.assert_close(
            directions.norm(dim=2), torch.ones(LAYERS + 1, 3), rtol=1e-5, atol=1e-5
        )

    def test_one_direction_matches_classic_ablation(self) -> None:
        classic_model = _model()
        classic = _abliteration(classic_model, 1)
        classic.modify_model(classic.ctx, _parameters(1, None))  # ty: ignore[unresolved-attribute]

        multi_model = _model()
        multi = _abliteration(multi_model, 3)
        self.assertEqual(multi_model.peft_config.r, 3)
        multi.modify_model(multi.ctx, _parameters(1, None))  # ty: ignore[unresolved-attribute]

        expected = _deltas(classic_model)
        actual = _deltas(multi_model)
        self.assertEqual(expected.keys(), actual.keys())
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])

    def test_ablates_the_directions_one_after_the_other(self) -> None:
        for direction_index in (None, 1.3):
            model = _model()
            modifier = _abliteration(model, 3)
            modifier.modify_model(
                modifier.ctx,  # ty: ignore[unresolved-attribute]
                _parameters(3, direction_index),
            )
            layers = cast(Any, model.model).base_model.model.model.layers
            for layer_index, layer in enumerate(layers):
                if direction_index is None:
                    directions = modifier.residual_directions[layer_index + 1]
                else:
                    directions = modifier.residual_directions[2].clone()
                    directions[0] = torch.nn.functional.normalize(
                        modifier.residual_directions[2, 0].lerp(
                            modifier.residual_directions[3, 0], 0.3
                        ),
                        dim=0,
                    )
                for module in (layer.self_attn.o_proj, layer.mlp.down_proj):
                    W = module.base_layer.weight.float()
                    delta = (
                        module.lora_B["default"].weight
                        @ module.lora_A["default"].weight
                        * module.scaling["default"]
                    )
                    expected = W
                    for direction in directions:
                        expected = expected - 0.8 * torch.outer(
                            direction, direction @ expected
                        )
                    torch.testing.assert_close(
                        delta, expected - W, rtol=1e-4, atol=1e-5
                    )

    def test_full_row_normalization_uses_enough_rank(self) -> None:
        model = _model()
        modifier = _abliteration(model, 5, RowNormalization.FULL)
        self.assertEqual(model.peft_config.r, 5)
        modifier.modify_model(modifier.ctx, _parameters(4, None))  # ty: ignore[unresolved-attribute]
        for delta in _deltas(model).values():
            self.assertTrue(torch.isfinite(delta).all())
            self.assertGreater(delta.abs().max().item(), 0)

    def test_direction_count_is_only_sampled_when_enabled(self) -> None:
        for max_count, expected in ((1, False), (3, True)):
            modifier = _abliteration(_model(), max_count)
            study = optuna.create_study()
            trial = study.ask()
            parameters = modifier.suggest_parameters(modifier.ctx, trial)  # ty: ignore[unresolved-attribute]
            self.assertEqual("direction_count" in trial.params, expected)
            self.assertTrue(1 <= parameters.direction_count <= max_count)
            round_trip = Parameters.from_dict(parameters.to_dict())
            self.assertEqual(round_trip, parameters)

        legacy = _parameters(1, None).to_dict()
        del legacy["direction_count"]
        self.assertEqual(
            cast(Parameters, Parameters.from_dict(legacy)).direction_count, 1
        )

    def test_rejects_a_map_with_too_few_neurons(self) -> None:
        with self.assertRaisesRegex(ValueError, "too few"):
            _abliteration(_model(), 6)


if __name__ == "__main__":
    unittest.main()
