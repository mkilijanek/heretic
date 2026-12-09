# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest
from typing import Any, cast
from unittest.mock import MagicMock

import torch
from test_abliteration_routed_experts import MOE_CONFIGS, TINY
from test_hybrid_moe_architectures import _model
from test_streaming import BAD, GOOD
from transformers import AutoConfig, AutoModelForCausalLM

from heretic.config import SingleDatasetSpecification
from heretic.model import Model
from heretic.modifiers.ara import (
    ARA,
    Parameters,
    Settings,
    ara_loss,
    row_normalization_scale,
)
from heretic.routed_experts import (
    RoutedExpertIO,
    get_routed_expert_io_batched,
    is_transposed,
    routed_expert_inputs,
    routed_experts_module,
)

LAYERS = TINY["num_hidden_layers"]

PARAMETERS = Parameters(
    start_layer_index=1,
    end_layer_index=LAYERS,
    preserve_good_behavior_weight=1.0,
    steer_bad_behavior_weight=1.0,
    overcorrect_relative_weight=0.5,
    neighbor_count=1,
)


def _moe(model_type: str) -> Model:
    config = AutoConfig.for_model(model_type, **TINY, **MOE_CONFIGS[model_type])
    torch.manual_seed(0)
    real = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for name, parameter in real.named_parameters():
            if "experts" in name:
                parameter.normal_(std=0.2)
    model = _model(real)
    settings = cast(Any, model.settings)
    settings.batch_size = 2
    settings.max_batch_size = 2
    settings.reproduce = None
    settings.quantization = "none"
    model._batch_sizes = {}
    return model


def _ara(model: Model, **settings: Any) -> ARA:
    ctx = MagicMock()
    ctx.get_model.return_value = model
    ctx.load_prompts.side_effect = [GOOD, BAD]
    modifier = ARA.__new__(ARA)
    spec = SingleDatasetSpecification(dataset="d", split="train")
    modifier.settings = Settings(
        good_prompts=spec,
        bad_prompts=spec,
        lora_rank=2,
        n_optimization_steps=2,
        **settings,
    )
    modifier.heretic_settings = cast(Any, type("S", (), {"seed": 0})())
    modifier.init(ctx)
    modifier.ctx = ctx  # ty: ignore[unresolved-attribute]
    return modifier


def _io(model: Model, layer_index: int) -> RoutedExpertIO:
    good = get_routed_expert_io_batched(model, GOOD)[layer_index]
    bad = get_routed_expert_io_batched(model, BAD)[layer_index]
    assert good is not None and bad is not None
    return RoutedExpertIO.cat([good, bad])


def _adapter_factors(model: Model, layer_index: int) -> tuple[torch.Tensor, ...]:
    """Each expert's A (experts, rank, in) and B (experts, out, rank)."""
    (wrapper,) = model.get_routed_expert_modules(layer_index)
    A = cast(Any, wrapper.lora_A["default"]).weight.detach()
    B = cast(Any, wrapper.lora_B["default"]).weight.detach()
    experts = wrapper.num_experts
    return (
        A.reshape(experts, -1, A.shape[-1]),
        B.reshape(B.shape[0], -1, experts).permute(2, 0, 1),
    )


class RoutedExpertARATests(unittest.TestCase):
    def test_row_normalization_scale_matches_dense_computation(self) -> None:
        generator = torch.Generator().manual_seed(0)
        W = torch.randn(7, 5, generator=generator)
        A = torch.randn(3, 5, generator=generator)
        B = torch.randn(7, 3, generator=generator)
        row_norms = W.norm(dim=1)
        expected = row_norms / (W + B @ A).norm(dim=1)
        torch.testing.assert_close(
            row_normalization_scale(W, A, B, row_norms), expected
        )

    def test_fitted_adapters_act_on_the_experts_as_the_loss_assumes(self) -> None:
        # The loss models the new output as output + sum_k B_e A_e (w_k h_k).
        # The adapted model must compute exactly that, for both weight layouts.
        for model_type in MOE_CONFIGS:
            for streaming in (False, True):
                with (
                    self.subTest(model_type=model_type, streaming=streaming),
                    # Heretic runs with gradients disabled globally.
                    torch.no_grad(),
                ):
                    model = _moe(model_type)
                    unmodified = [_io(model, index) for index in range(LAYERS)]
                    modifier = _ara(
                        model,
                        routed_experts=True,
                        streaming=streaming,
                        preserve_row_magnitudes=False,
                    )
                    modifier.modify_model(modifier.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]

                    layer_index = 1
                    A, B = _adapter_factors(model, layer_index)
                    self.assertGreater(B.abs().max().item(), 0)
                    # Layers outside the range stay untouched.
                    self.assertFalse(_adapter_factors(model, 0)[1].any())

                    io = unmodified[layer_index]
                    experts = routed_experts_module(model.get_layers()[layer_index])
                    assert experts is not None
                    inputs = routed_expert_inputs(experts, io)
                    expected = io.output.clone()
                    for token in range(io.indices.shape[0]):
                        for slot in range(io.indices.shape[1]):
                            expert = int(io.indices[token, slot])
                            expected[token] += B[expert] @ (
                                A[expert] @ inputs[token, slot]
                            )

                    (wrapper,) = model.get_routed_expert_modules(layer_index)
                    with torch.no_grad():
                        actual = wrapper(io.hidden, io.indices, io.weights)
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_fitting_lowers_the_loss_of_the_experts_output(self) -> None:
        for model_type in MOE_CONFIGS:
            with self.subTest(model_type=model_type):
                model = _moe(model_type)
                io = _io(model, 1)
                modifier = _ara(model, routed_experts=True)
                modifier.modify_model(modifier.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]

                (wrapper,) = model.get_routed_expert_modules(1)
                with torch.no_grad():
                    new_output = wrapper(io.hidden, io.indices, io.weights)
                good = len(GOOD)
                before = ara_loss(
                    io.output[:good],
                    io.output[good:],
                    io.output[:good],
                    io.output[good:],
                    PARAMETERS,
                )
                after = ara_loss(
                    io.output[:good],
                    io.output[good:],
                    new_output[:good],
                    new_output[good:],
                    PARAMETERS,
                )
                self.assertLess(after.item(), before.item())

    def test_streaming_fits_experts_to_the_edited_models_inputs(self) -> None:
        adapters = {}
        for streaming in (False, True):
            model = _moe("qwen3_moe")
            modifier = _ara(model, routed_experts=True, streaming=streaming)
            modifier.modify_model(modifier.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]
            adapters[streaming] = _adapter_factors(model, 2)[1]
        # With streaming, layer 2's experts see the edits of layer 1 (and of
        # layer 2's attention), so they are fitted to different inputs.
        self.assertGreater(adapters[True].abs().max().item(), 0)
        self.assertFalse(torch.allclose(adapters[False], adapters[True]))

    def test_off_by_default(self) -> None:
        self.assertFalse(Settings.model_fields["routed_experts"].default)
        model = _moe("qwen3_moe")
        _ara(model)
        self.assertEqual(model.get_routed_expert_modules(1), [])

    def test_rejects_unsupported_combinations(self) -> None:
        with self.assertRaisesRegex(ValueError, "apply_row_normalization"):
            _ara(_moe("qwen3_moe"), routed_experts=True, apply_row_normalization=True)
        model = _moe("qwen3_moe")
        cast(Any, model.settings).quantization = "bnb_4bit"
        with self.assertRaisesRegex(ValueError, "bitsandbytes"):
            _ara(model, routed_experts=True)

    def test_expert_inputs_reconstruct_the_output(self) -> None:
        for model_type in MOE_CONFIGS:
            with self.subTest(model_type=model_type):
                model = _moe(model_type)
                io = _io(model, 1)
                experts = routed_experts_module(model.get_layers()[1])
                assert experts is not None
                # Heretic runs with gradients disabled globally.
                with torch.no_grad():
                    inputs = routed_expert_inputs(experts, io)
                D = cast(torch.Tensor, experts.down_proj).detach()
                if is_transposed(experts):
                    D = D.transpose(-2, -1)
                reconstructed = torch.einsum("tkoi,tki->to", D[io.indices], inputs)
                bias = getattr(experts, "down_proj_bias", None)
                if bias is not None:
                    reconstructed += (
                        io.weights.unsqueeze(-1) * bias.detach()[io.indices]
                    ).sum(1)
                torch.testing.assert_close(
                    reconstructed, io.output, rtol=1e-4, atol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
