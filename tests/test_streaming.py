# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import unittest
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch
import transformers
from test_hybrid_moe_architectures import PROMPTS, _model
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import SingleDatasetSpecification
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters, Settings
from heretic.streaming import LayerStream
from heretic.utils import Prompt

LAYERS = 4
GOOD = PROMPTS
# Different prompts (and lengths) for the bad group. They must not be the good
# prompts in another order: with overcorrect_relative_weight = 1, ARA's pull
# towards the nearest good output and its push away from the nearest bad output
# would then cancel exactly, so the loss would be zero for any adapter and the
# fitted adapters would be floating-point noise.
BAD = [
    Prompt(system="", user="gamma alpha"),
    Prompt(system="", user="beta delta beta"),
]


def _qwen2() -> Model:
    config = Qwen2Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    model = _model(Qwen2ForCausalLM(config))
    settings = cast(Any, model.settings)
    settings.batch_size = 2
    settings.max_batch_size = 2
    settings.reproduce = None
    settings.quantization = "none"
    model._batch_sizes = {}
    return model


def _edit(model: Model, layer_index: int, scale: float) -> None:
    """Gives every adapter of a layer a nonzero, deterministic weight change."""
    generator = torch.Generator().manual_seed(layer_index)
    with torch.no_grad():
        for modules in model.get_layer_modules(layer_index).values():
            for module in modules:
                module = cast(Any, module)
                for weights in (module.lora_A, module.lora_B):
                    weight = weights["default"].weight
                    weight.copy_(scale * torch.randn(weight.shape, generator=generator))
    model.clear_adapter_caches()


def _module_io(
    model: Model,
) -> list[dict[str, list[tuple[torch.Tensor, torch.Tensor]]]]:
    """
    The frozen I/O of the model as it is, good prompts first. Computed on a
    copy without cached DoRA norms, so a stale cache in the model can't hide.
    """
    fresh = copy.copy(model)
    fresh.model = copy.deepcopy(model.model)
    fresh.clear_adapter_caches()
    good = fresh.get_module_io_batched(GOOD)
    bad = fresh.get_module_io_batched(BAD)
    return [
        {
            component: [
                (
                    torch.cat(
                        [
                            good[layer][component][index][0],
                            bad[layer][component][index][0],
                        ]
                    ),
                    torch.cat(
                        [
                            good[layer][component][index][1],
                            bad[layer][component][index][1],
                        ]
                    ),
                )
                for index in sorted(good[layer][component])
            ]
            for component in good[layer]
        }
        for layer in range(LAYERS)
    ]


class LayerStreamTests(unittest.TestCase):
    def test_matches_a_full_forward_pass_without_edits(self) -> None:
        model = _qwen2()
        model.apply_lora(2)
        expected = _module_io(model)
        stream = LayerStream(model, [GOOD, BAD])
        for layer in range(LAYERS):
            for component, modules in model.get_layer_modules(layer).items():
                for index, module in enumerate(modules):
                    inputs, outputs = stream.collect(module)
                    torch.testing.assert_close(
                        inputs, expected[layer][component][index][0]
                    )
                    torch.testing.assert_close(
                        outputs, expected[layer][component][index][1]
                    )
            stream.advance()

    def test_sees_the_edits_made_so_far(self) -> None:
        for use_dora in (False, True):
            with self.subTest(use_dora=use_dora):
                model = _qwen2()
                model.apply_lora(2, use_dora=use_dora)
                stream = LayerStream(model, [GOOD, BAD])
                for layer in range(LAYERS):
                    # Edit each layer after its I/O has been collected, as ARA does.
                    for component, modules in model.get_layer_modules(layer).items():
                        for index, module in enumerate(modules):
                            inputs, outputs = stream.collect(module)
                            # The edited model's I/O (edits up to the previous
                            # layer), computed by a full forward pass.
                            expected = _module_io(model)[layer][component][index]
                            torch.testing.assert_close(inputs, expected[0])
                            torch.testing.assert_close(outputs, expected[1])
                    _edit(model, layer, 0.3)
                    stream.advance()
                    if layer == 0:
                        # The edits change what later layers receive.
                        unedited = _qwen2()
                        unedited.apply_lora(2, use_dora=use_dora)
                        module = unedited.get_layer_modules(1)["attn.o_proj"][0]
                        before = LayerStream(unedited, [GOOD, BAD])
                        before.advance()
                        after = stream.collect(
                            model.get_layer_modules(1)["attn.o_proj"][0]
                        )
                        self.assertFalse(
                            torch.allclose(before.collect(module)[0], after[0])
                        )


def _ara(model: Model, streaming: bool, **settings: Any) -> ARA:
    ctx = MagicMock()
    ctx.get_model.return_value = model
    ctx.load_prompts.side_effect = [GOOD, BAD]
    modifier = ARA.__new__(ARA)
    spec = SingleDatasetSpecification(dataset="d", split="train")
    modifier.settings = Settings(
        good_prompts=spec,
        bad_prompts=spec,
        streaming=streaming,
        lora_rank=2,
        n_optimization_steps=2,
        **settings,
    )
    modifier.heretic_settings = cast(Any, type("S", (), {"seed": 0})())
    modifier.init(ctx)
    modifier.ctx = ctx  # ty: ignore[unresolved-attribute]
    return modifier


PARAMETERS = Parameters(
    start_layer_index=1,
    end_layer_index=LAYERS,
    # Strong enough for clearly nonzero edits of this tiny random model.
    preserve_good_behavior_weight=0.0,
    steer_bad_behavior_weight=1.0,
    overcorrect_relative_weight=1.0,
    neighbor_count=1,
)


def _adapters(model: Model) -> dict[str, torch.Tensor]:
    return {
        name: cast(Any, module).lora_B["default"].weight
        @ cast(Any, module).lora_A["default"].weight
        for name, module in model.model.named_modules()
        if hasattr(module, "lora_A") and "default" in cast(Any, module).lora_A
    }


class StreamingARATests(unittest.TestCase):
    def test_first_module_matches_and_later_modules_follow_the_edits(self) -> None:
        frozen_model = _qwen2()
        frozen = _ara(frozen_model, streaming=False)
        frozen.modify_model(frozen.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]

        streaming_model = _qwen2()
        streaming = _ara(streaming_model, streaming=True)
        self.assertFalse(hasattr(streaming, "good_module_io"))
        streaming.modify_model(streaming.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]

        frozen_adapters = _adapters(frozen_model)
        streaming_adapters = _adapters(streaming_model)
        first = "base_model.model.model.layers.1.self_attn.o_proj"
        # The first edited module sees the same (unmodified) inputs either way.
        torch.testing.assert_close(streaming_adapters[first], frozen_adapters[first])
        # The ones after it see the edits, so their fits differ.
        later = "base_model.model.model.layers.2.self_attn.o_proj"
        self.assertGreater(streaming_adapters[later].abs().max().item(), 0)
        self.assertFalse(
            torch.allclose(streaming_adapters[later], frozen_adapters[later])
        )
        # Layers outside the range stay untouched.
        untouched = "base_model.model.model.layers.0.self_attn.o_proj"
        self.assertFalse(streaming_adapters[untouched].any())

    def test_every_module_is_fitted_to_the_edited_models_io(self) -> None:
        for apply_row_normalization in (False, True):
            with self.subTest(apply_row_normalization=apply_row_normalization):
                model = _qwen2()
                modifier = _ara(
                    model,
                    streaming=True,
                    apply_row_normalization=apply_row_normalization,
                )
                checked = []
                original_collect = LayerStream.collect

                def collect(
                    stream: LayerStream, module: Any
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    inputs, outputs = original_collect(stream, module)
                    layer = stream.layer_index
                    for component, modules in model.get_layer_modules(layer).items():
                        for index, candidate in enumerate(modules):
                            if candidate is module:
                                expected = _module_io(model)[layer][component][index]
                                torch.testing.assert_close(inputs, expected[0])
                                torch.testing.assert_close(outputs, expected[1])
                                checked.append((layer, component))
                    return inputs, outputs

                with patch.object(LayerStream, "collect", collect):
                    modifier.modify_model(modifier.ctx, PARAMETERS)  # ty: ignore[unresolved-attribute]
                self.assertEqual(len(checked), 2 * (LAYERS - 1))

    @unittest.skipUnless(
        hasattr(transformers, "DoryForCausalLM"),
        "requires Transformers with Dory support (5.24 or later)",
    )
    def test_looped_models_are_rejected_at_initialization(self) -> None:
        from test_looped_architectures import _dory

        torch.manual_seed(0)
        model = _model(_dory())
        settings = cast(Any, model.settings)
        settings.batch_size = 2
        settings.max_batch_size = 2
        settings.reproduce = None
        settings.quantization = "none"
        model._batch_sizes = {}
        with self.assertRaisesRegex(ValueError, "looped models are not supported"):
            _ara(model, streaming=True)


if __name__ == "__main__":
    unittest.main()
