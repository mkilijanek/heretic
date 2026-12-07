# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import torch
from torch import nn

from heretic.model import Model


class ResidualFallbackTests(unittest.TestCase):
    def model(self, native):
        model = Model.__new__(Model)
        inner = cast(Any, nn.Module())
        inner.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        inner.norm = nn.LayerNorm(4)
        underlying = cast(Any, nn.Module())
        underlying.model = inner
        underlying.config = SimpleNamespace(hidden_size=4)
        model.model = underlying
        model.settings = cast(Any, SimpleNamespace(offload_outputs_to_cpu=True))
        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

        def generate(*args, **kwargs):
            value = inputs
            states = []
            for layer in inner.layers:
                states.append(value)
                value = (
                    layer(hidden_states=value)
                    if isinstance(layer, KeywordLayer)
                    else layer(value)
                )
            value = inner.norm(value)
            states.append(value)
            return None, SimpleNamespace(
                hidden_states=(tuple(states),) if native else None
            )

        model.generate = Mock(side_effect=generate)
        return model, underlying

    def test_native_path_remains_identical_without_hooks(self):
        model, underlying = self.model(True)
        expected = model.generate([])[1].hidden_states[0]
        model.generate.reset_mock()
        actual = model.get_residuals([])
        self.assertTrue(
            torch.allclose(actual, torch.stack([x[:, -1] for x in expected], dim=1))
        )
        model.generate.assert_called_once()
        self.assertFalse(underlying.model.layers[0]._forward_pre_hooks)

    def test_fallback_captures_final_normalization_and_reuses_mode(self):
        model, underlying = self.model(False)
        first = model.get_residuals([])
        self.assertTrue(
            torch.allclose(first[:, -1].mean(-1), torch.zeros(2), atol=1e-5)
        )
        model.generate.reset_mock()
        second = model.get_residuals([])
        self.assertTrue(torch.equal(first, second))
        model.generate.assert_called_once()
        for module in underlying.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_failure_removes_all_registered_hooks(self):
        model, underlying = self.model(False)
        model.generate.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            model._get_hidden_states_via_hooks([])
        for module in underlying.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_keyword_hidden_states_are_captured(self):
        model, underlying = self.model(False)
        underlying.model.layers[0] = KeywordLayer()
        self.assertEqual(model.get_residuals([]).shape, (2, 3, 4))

    def test_missing_normalized_output_fails_instead_of_using_raw_layer_output(self):
        model, underlying = self.model(False)

        def generate(*args, **kwargs):
            value = torch.zeros(1, 1, 4)
            for layer in underlying.model.layers:
                value = layer(value)
            return None, None

        model.generate = Mock(side_effect=generate)
        with self.assertRaisesRegex(ValueError, "complete normalized"):
            model._get_hidden_states_via_hooks([])
        for module in underlying.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_looped_layers_get_the_mean_of_their_passes(self):
        # Looped (recurrent-depth) models run some layers several times per
        # forward pass and emit one hidden state per invocation, so the native
        # states don't map to layers; the hooks assign them instead.
        model, underlying = self.model(True)
        inner = underlying.model
        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        layer_inputs = []

        def generate(*args, **kwargs):
            value = inputs
            for layer in [inner.layers[0], inner.layers[1], inner.layers[1]]:
                layer_inputs.append(value)
                value = layer(value)
            value = inner.norm(value)
            states = (*layer_inputs[-3:], value)
            return None, SimpleNamespace(hidden_states=(states,))

        model.generate = Mock(side_effect=generate)
        with torch.no_grad():
            residuals = model.get_residuals([])
            final = model.generate([])[1].hidden_states[0][-1]

        # Every call runs the three invocations; the last call is the one above.
        first, second, third = layer_inputs[-3:]
        self.assertEqual(residuals.shape, (2, 3, 4))
        self.assertTrue(torch.allclose(residuals[:, 0], first[:, -1]))
        self.assertTrue(
            torch.allclose(residuals[:, 1], (second[:, -1] + third[:, -1]) / 2)
        )
        self.assertTrue(torch.allclose(residuals[:, 2], final[:, -1]))
        for module in underlying.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)


class KeywordLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 4)

    def forward(self, *, hidden_states):
        return self.projection(hidden_states)
