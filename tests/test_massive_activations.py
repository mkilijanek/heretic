# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import torch
import torch.nn.functional as F
from test_hybrid_moe_architectures import PROMPTS, _make_tokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import SingleDatasetSpecification
from heretic.model import Model
from heretic.modifiers.abliteration import Abliteration, Settings

MASSIVE_DIMENSION = 5


def _model() -> Model:
    config = Qwen2Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    real = cast(Any, Qwen2ForCausalLM(config)).eval()

    # Inject a massive activation at the first position, which persists through
    # the residual stream like real ones do.
    def add_massive_activation(module: Any, args: Any, output: Any) -> Any:
        hidden_states = output[0] if isinstance(output, tuple) else output
        hidden_states[:, 0, MASSIVE_DIMENSION] += 5000
        return output

    real.model.layers[0].register_forward_hook(add_massive_activation)

    model = Model.__new__(Model)
    model.model = real
    model.tokenizer = _make_tokenizer()
    model.supports_system_role = True
    model._batch_sizes = {}
    model.settings = cast(
        Any,
        SimpleNamespace(
            response_prefix="",
            batch_size=8,
            max_batch_size=8,
            reproduce=None,
        ),
    )
    return model


class MassiveActivationDetectionTests(unittest.TestCase):
    def test_flags_only_the_massive_dimension_after_it_appears(self) -> None:
        flags = _model().get_massive_activations(
            PROMPTS, minimum_magnitude=100, median_ratio=1000
        )

        # Embeddings plus one hidden state per layer. The last one is the output
        # of the final norm, which scales the massive activation down.
        self.assertEqual(tuple(flags.shape), (5, 32))
        self.assertFalse(flags[0].any())
        self.assertFalse(flags[4].any())
        for state in range(1, 4):
            self.assertEqual(
                flags[state].nonzero().flatten().tolist(), [MASSIVE_DIMENSION]
            )

    def test_thresholds_apply(self) -> None:
        flags = _model().get_massive_activations(
            PROMPTS, minimum_magnitude=10000, median_ratio=1000
        )
        self.assertFalse(flags.any())


class AbliterationExclusionTests(unittest.TestCase):
    def _directions(self, exclude: bool) -> torch.Tensor:
        torch.manual_seed(1)
        good = torch.randn(3, 8)
        bad = torch.randn(3, 8)
        # The massive dimension differs strongly between good and bad means.
        bad[:, 2] += 50

        model = MagicMock()
        model.get_residuals_mean.side_effect = [good.clone(), bad.clone()]
        flags = torch.zeros(3, 8, dtype=torch.bool)
        flags[:, 2] = True
        model.get_massive_activations.return_value = flags

        ctx = MagicMock()
        ctx.get_model.return_value = model
        ctx.load_prompts.return_value = PROMPTS

        modifier = Abliteration.__new__(Abliteration)
        spec = SingleDatasetSpecification(dataset="d", split="train")
        modifier.settings = Settings(
            good_prompts=spec,
            bad_prompts=spec,
            exclude_massive_activations=exclude,
        )
        modifier.init(ctx)
        self.assertEqual(model.get_massive_activations.called, exclude)
        return modifier.residual_directions

    def test_excluded_dimension_is_zero_and_directions_stay_normalized(self) -> None:
        directions = self._directions(exclude=True)
        self.assertFalse(directions[:, 2].any())
        torch.testing.assert_close(directions.norm(dim=1), torch.ones(3))

    def test_directions_unchanged_when_disabled(self) -> None:
        directions = self._directions(exclude=False)
        # Without exclusion, the massive dimension dominates the direction.
        self.assertTrue((directions[:, 2].abs() > 0.7).all())
        torch.testing.assert_close(
            F.normalize(directions, dim=1), directions, rtol=1e-6, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
