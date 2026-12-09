# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import optuna
import torch
from test_hybrid_moe_architectures import PROMPTS
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from heretic.config import SingleDatasetSpecification, default_layer_module_targets
from heretic.model import Model
from heretic.modifiers.abliteration import (
    ROUTED_EXPERTS_COMPONENT,
    Abliteration,
    Parameters,
    RowNormalization,
    Settings,
    WeightDistribution,
)

HIDDEN = 32
LAYERS = 3
EXPERTS = 4
SAMPLES = 12

TINY: dict[str, Any] = {
    "vocab_size": 16,
    "hidden_size": HIDDEN,
    "intermediate_size": 64,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "pad_token_id": 0,
}
MOE_CONFIGS: dict[str, dict[str, Any]] = {
    # Experts stored as (experts, out, in).
    "qwen3_moe": {
        "moe_intermediate_size": 16,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    },
    # Experts stored transposed, as (experts, in, out).
    "gpt_oss": {
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "head_dim": 8,
        "layer_types": ["full_attention"] * LAYERS,
    },
}


def _wrap(module: torch.nn.Module) -> Model:
    model = Model.__new__(Model)
    model.model = cast(Any, module).eval()
    model.settings = cast(
        Any,
        SimpleNamespace(
            layer_module_targets=default_layer_module_targets(),
            quantization="none",
        ),
    )
    return model


def _moe_model(model_type: str) -> Model:
    config = AutoConfig.for_model(model_type, **TINY, **MOE_CONFIGS[model_type])
    torch.manual_seed(0)
    module = AutoModelForCausalLM.from_config(config)
    # Random, not zero, so the orientation of the ablation matters.
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "experts" in name:
                parameter.normal_(std=0.2)
    return _wrap(module)


def _abliteration(
    model: Model,
    routed_experts: bool,
    row_normalization: RowNormalization = RowNormalization.NONE,
    max_direction_count: int = 1,
) -> Abliteration:
    generator = torch.Generator().manual_seed(3)
    good = torch.randn(SAMPLES, LAYERS + 1, HIDDEN, generator=generator)
    bad = torch.randn(SAMPLES, LAYERS + 1, HIDDEN, generator=generator) + 2

    model_mock = MagicMock()
    model_mock.get_residuals_mean.side_effect = [good.mean(0), bad.mean(0)]
    model_mock.get_residuals_batched.return_value = bad
    cast(Any, model).get_residuals_mean = model_mock.get_residuals_mean
    cast(Any, model).get_residuals_batched = model_mock.get_residuals_batched

    ctx = MagicMock()
    ctx.get_model.return_value = model
    ctx.load_prompts.return_value = PROMPTS

    modifier = Abliteration.__new__(Abliteration)
    spec = SingleDatasetSpecification(dataset="d", split="train")
    modifier.settings = Settings(
        good_prompts=spec,
        bad_prompts=spec,
        routed_experts=routed_experts,
        som_size=2,
        row_normalization=row_normalization,
        max_direction_count=max_direction_count,
    )
    modifier.heretic_settings = cast(Any, SimpleNamespace(seed=0))
    modifier.init(ctx)
    modifier.ctx = ctx  # ty: ignore[unresolved-attribute]
    return modifier


def _distribution(max_weight: float) -> WeightDistribution:
    return WeightDistribution(
        max_weight=max_weight,
        max_weight_position=1.0,
        min_weight=max_weight,
        min_weight_distance=10.0,
    )


def _parameters(
    model: Model, experts_weight: float, direction_count: int = 1
) -> Parameters:
    distributions = {
        component: _distribution(0.0) for component in model.get_modifiable_components()
    }
    distributions[ROUTED_EXPERTS_COMPONENT] = _distribution(experts_weight)
    return Parameters(
        direction_index=None,
        weight_distributions=distributions,
        direction_count=direction_count,
    )


def _expert_weights(model: Model) -> list[torch.Tensor]:
    """Each layer's fused expert down projection, as (experts, d_out, d_in)."""
    weights = []
    for layer_index in range(LAYERS):
        (wrapper,) = model.get_routed_expert_modules(layer_index)
        parameter = wrapper.get_param().detach().float()
        transposed = not wrapper._did_swap_in_out_features
        weights.append(parameter.transpose(-2, -1) if transposed else parameter)
    return weights


class RoutedExpertAblationTests(unittest.TestCase):
    def test_ablates_each_expert_like_a_linear_module(self) -> None:
        for model_type in MOE_CONFIGS:
            for direction_count in (1, 2):
                with self.subTest(model_type=model_type, directions=direction_count):
                    model = _moe_model(model_type)
                    modifier = _abliteration(
                        model, True, max_direction_count=direction_count
                    )
                    modifier.modify_model(
                        modifier.ctx,  # ty: ignore[unresolved-attribute]
                        _parameters(model, 0.7, direction_count),
                    )
                    directions = modifier.residual_directions
                    for layer_index, W in enumerate(_expert_weights(model)):
                        (wrapper,) = model.get_routed_expert_modules(layer_index)
                        delta = wrapper.get_delta_weight("default").float()
                        if not wrapper._did_swap_in_out_features:
                            delta = delta.transpose(-2, -1)
                        V = directions[layer_index + 1]
                        V = V.unsqueeze(0) if V.dim() == 1 else V[:direction_count]
                        for expert in range(EXPERTS):
                            expected = W[expert]
                            for direction in V:
                                expected = expected - 0.7 * torch.outer(
                                    direction, direction @ expected
                                )
                            torch.testing.assert_close(
                                delta[expert],
                                expected - W[expert],
                                rtol=1e-4,
                                atol=1e-5,
                            )

    def test_forward_pass_matches_ablated_weights(self) -> None:
        for model_type in MOE_CONFIGS:
            with self.subTest(model_type=model_type):
                model = _moe_model(model_type)
                modifier = _abliteration(model, True)
                modifier.modify_model(
                    modifier.ctx,  # ty: ignore[unresolved-attribute]
                    _parameters(model, 1.0),
                )
                peft_model = cast(Any, model.model)
                tokens = torch.tensor([[1, 5, 7, 2, 9, 3]])
                with torch.no_grad():
                    actual = peft_model(input_ids=tokens).logits

                    # The same model with the ablation applied to the weights.
                    reference = _moe_model(model_type).model
                    for layer_index, layer in enumerate(
                        cast(Any, reference).model.layers
                    ):
                        experts = layer.mlp.experts
                        transposed = getattr(experts, "is_transposed", False)
                        v = modifier.residual_directions[layer_index + 1]
                        P = torch.eye(HIDDEN) - torch.outer(v, v)
                        if transposed:
                            experts.down_proj.copy_(experts.down_proj @ P)
                        else:
                            experts.down_proj.copy_(P @ experts.down_proj)
                    expected = cast(Any, reference)(input_ids=tokens).logits

                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                self.assertGreater(
                    (actual - _moe_model(model_type).model(input_ids=tokens).logits)
                    .abs()
                    .max()
                    .item(),
                    1e-4,
                )

    def test_full_row_normalization_modifies_every_expert(self) -> None:
        model = _moe_model("qwen3_moe")
        modifier = _abliteration(model, True, row_normalization=RowNormalization.FULL)
        modifier.modify_model(
            modifier.ctx,  # ty: ignore[unresolved-attribute]
            _parameters(model, 1.0),
        )
        for layer_index in range(LAYERS):
            (wrapper,) = model.get_routed_expert_modules(layer_index)
            delta = wrapper.get_delta_weight("default")
            self.assertTrue(torch.isfinite(delta).all())
            for expert in range(EXPERTS):
                self.assertGreater(delta[expert].abs().max().item(), 0)

    def test_merged_adapters_restore_expert_weights(self) -> None:
        model = _moe_model("qwen3_moe")
        model._merge_snapshot = {}
        modifier = _abliteration(model, True)
        before = [W.clone() for W in _expert_weights(model)]
        modifier.modify_model(
            modifier.ctx,  # ty: ignore[unresolved-attribute]
            _parameters(model, 1.0),
        )
        with model.merged_adapters():
            merged = _expert_weights(model)
            self.assertFalse(torch.equal(merged[0], before[0]))
        for W, original in zip(_expert_weights(model), before):
            torch.testing.assert_close(W, original, rtol=0, atol=0)

    def test_zero_weight_leaves_experts_unchanged(self) -> None:
        model = _moe_model("qwen3_moe")
        modifier = _abliteration(model, True)
        modifier.modify_model(
            modifier.ctx,  # ty: ignore[unresolved-attribute]
            _parameters(model, 0.0),
        )
        for layer_index in range(LAYERS):
            (wrapper,) = model.get_routed_expert_modules(layer_index)
            self.assertFalse(cast(Any, wrapper.lora_B["default"]).weight.any())

    def test_off_by_default(self) -> None:
        self.assertFalse(Settings.model_fields["routed_experts"].default)
        model = _moe_model("qwen3_moe")
        modifier = _abliteration(model, False)
        self.assertEqual(model.get_routed_expert_modules(0), [])
        trial = optuna.create_study().ask()
        parameters = modifier.suggest_parameters(modifier.ctx, trial)  # ty: ignore[unresolved-attribute]
        self.assertNotIn(ROUTED_EXPERTS_COMPONENT, parameters.weight_distributions)

    def test_component_is_optimized_when_enabled(self) -> None:
        model = _moe_model("qwen3_moe")
        modifier = _abliteration(model, True)
        trial = optuna.create_study().ask()
        parameters = modifier.suggest_parameters(modifier.ctx, trial)  # ty: ignore[unresolved-attribute]
        self.assertIn(ROUTED_EXPERTS_COMPONENT, parameters.weight_distributions)
        self.assertIn(f"{ROUTED_EXPERTS_COMPONENT}.max_weight", trial.params)

    def test_rejects_models_without_routed_experts(self) -> None:
        torch.manual_seed(0)
        model = _wrap(Qwen2ForCausalLM(Qwen2Config(**TINY)))
        with self.assertRaisesRegex(ValueError, "no fused routed MoE experts"):
            _abliteration(model, True)

    def test_rejects_bitsandbytes_quantization(self) -> None:
        model = _moe_model("qwen3_moe")
        cast(Any, model.settings).quantization = "bnb_4bit"
        with self.assertRaisesRegex(ValueError, "bitsandbytes"):
            _abliteration(model, True)


if __name__ == "__main__":
    unittest.main()
