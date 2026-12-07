# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.linalg as LA
from peft.tuners.tuners_utils import BaseTunerLayer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from heretic.config import default_layer_module_targets
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters, Settings
from heretic.utils import Prompt

WORDS = ["<pad>", "<unk>", "user", "assistant"] + [f"w{i}" for i in range(28)]
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} "
    "{% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
)
GOOD = [Prompt(system="", user=f"w{i} w{i + 1} w{i + 2}") for i in range(12)]
BAD = [Prompt(system="", user=f"w{i + 14} w{i + 3} w{i}") for i in range(12)]
PARAMETERS = Parameters(
    start_layer_index=0,
    end_layer_index=2,
    preserve_good_behavior_weight=0.1,
    steer_bad_behavior_weight=1.0,
    overcorrect_relative_weight=1.0,
    neighbor_count=3,
)


def _model() -> Model:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(WORDS),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    backend = Tokenizer(
        WordLevel(vocab={word: i for i, word in enumerate(WORDS)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.padding_side = "left"

    model = Model.__new__(Model)
    model.model = cast(Any, Qwen2ForCausalLM(config)).to(torch.bfloat16).eval()
    model.tokenizer = tokenizer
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


def _ara(model: Model, **settings: Any) -> Any:
    ara = cast(Any, ARA.__new__(ARA))
    ara.settings = Settings(**settings)
    ara.heretic_settings = SimpleNamespace(seed=3)
    with torch.no_grad():
        ara.good_module_io = model.get_module_io(GOOD)
        ara.bad_module_io = model.get_module_io(BAD)
    model.apply_lora(4, use_dora=ara.settings.apply_row_normalization)
    return ara


def _context(model: Model) -> Any:
    return SimpleNamespace(get_model=lambda: model)


def _effective_weights(model: Model) -> dict[str, Tensor]:
    # The weights a merged export contains, i.e. the operator the model applies.
    merged = copy.deepcopy(cast(Any, model.model)).merge_and_unload()
    return {
        name: module.weight.detach().float()
        for name, module in merged.named_modules()
        if name.endswith(("o_proj", "down_proj"))
    }


class ARARowNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _model()
        self.original = {
            name: module.weight.detach().float()
            for name, module in self.base.model.named_modules()
            if name.endswith(("o_proj", "down_proj"))
        }
        with torch.no_grad():
            self.base_logits = self.base.get_logits(GOOD)

    def max_row_norm_change(self, model: Model) -> float:
        changes = [
            (
                LA.vector_norm(weight, dim=1)
                / LA.vector_norm(self.original[name], dim=1)
                - 1
            )
            .abs()
            .max()
            .item()
            for name, weight in _effective_weights(model).items()
        ]
        return max(changes)

    def test_default_adapter_does_not_apply_the_optimized_normalization(self) -> None:
        # The flaw: the loss sees row-normalized matrices, but the model applies
        # W + BA, whose row norms differ from the original ones.
        model = copy.deepcopy(self.base)
        ara = _ara(model, preserve_row_magnitudes=True)
        ara.modify_model(_context(model), PARAMETERS)
        self.assertGreater(self.max_row_norm_change(model), 0.05)

    def test_dora_applies_the_optimized_normalization(self) -> None:
        model = copy.deepcopy(self.base)
        ara = _ara(model, apply_row_normalization=True)
        ara.modify_model(_context(model), PARAMETERS)

        # The adapter changed the model...
        effective = _effective_weights(model)
        self.assertTrue(
            any(
                not torch.allclose(effective[name], self.original[name])
                for name in effective
            )
        )
        # ...but every row keeps its original magnitude (up to bfloat16 rounding),
        # as the ARA loss assumed.
        self.assertLess(self.max_row_norm_change(model), 1e-2)

    def test_zero_dora_adapters_leave_the_model_exactly_unchanged(self) -> None:
        model = copy.deepcopy(self.base)
        ara = _ara(model, apply_row_normalization=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.get_logits(GOOD), self.base_logits))

        # Also after a trial and the reset that follows it.
        ara.modify_model(_context(model), PARAMETERS)
        model._zero_lora_weights()
        with torch.no_grad():
            self.assertTrue(torch.equal(model.get_logits(GOOD), self.base_logits))

    def test_cached_norms_follow_adapter_changes(self) -> None:
        model = copy.deepcopy(self.base)
        ara = _ara(model, apply_row_normalization=True)
        ara.modify_model(_context(model), PARAMETERS)
        with torch.no_grad():
            model.get_logits(GOOD)  # Fills the DoRA caches.

        other = Parameters(**{**PARAMETERS.to_dict(), "end_layer_index": 1})
        model._zero_lora_weights()
        ara.modify_model(_context(model), other)
        with torch.no_grad():
            cached = model.get_logits(GOOD)
            uncached_model = copy.deepcopy(model)
            for module in uncached_model.model.modules():
                if isinstance(module, BaseTunerLayer):
                    for magnitude in cast(Any, module).lora_magnitude_vector.values():
                        magnitude._cache_clear()
            uncached = uncached_model.get_logits(GOOD)
        self.assertTrue(torch.equal(cached, uncached))

    def test_requires_preserve_row_magnitudes(self) -> None:
        ara = cast(Any, ARA.__new__(ARA))
        ara.settings = Settings(
            apply_row_normalization=True, preserve_row_magnitudes=False
        )
        with self.assertRaisesRegex(ValueError, "preserve_row_magnitudes"):
            ara.init(_context(self.base))


if __name__ == "__main__":
    unittest.main()
