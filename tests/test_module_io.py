# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor, nn
from transformers import PreTrainedTokenizerFast

from heretic.config import default_layer_module_targets
from heretic.model import Model, _select_final_token_activations
from heretic.utils import Prompt

VOCAB = {"<pad>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.padding_side = "left"
    return tokenizer


class _SharedExpertMLP(nn.Module):
    def __init__(self, projection: nn.Linear, flatten: bool) -> None:
        super().__init__()
        self.shared_expert = nn.Module()
        self.shared_expert.down_proj = projection
        self.flatten = flatten

    def forward(self, hidden_states: Tensor) -> Tensor:
        down_proj = cast(nn.Linear, self.shared_expert.down_proj)
        if self.flatten:
            batch_size, sequence_length, hidden_dim = hidden_states.shape
            out = down_proj(hidden_states.view(-1, hidden_dim))
            return out.reshape(batch_size, sequence_length, -1)
        return down_proj(hidden_states)


class _TinyModel(nn.Module):
    def __init__(
        self,
        embeddings: Tensor,
        weight: Tensor,
        flatten: bool,
    ) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.embeddings = embeddings
        projection = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            projection.weight.copy_(weight)
        layer = nn.Module()
        layer.mlp = _SharedExpertMLP(projection, flatten=flatten)
        inner = nn.Module()
        inner.layers = nn.ModuleList([layer])
        self.model = inner

    def generate(self, input_ids: Tensor, **kwargs: Any) -> Tensor:
        hidden_states = self.embeddings[input_ids]
        for layer in cast(nn.ModuleList, self.model.layers):
            hidden_states = cast(nn.Module, layer.mlp)(hidden_states)
        return input_ids


class ModuleIOTests(unittest.TestCase):
    def _build_model(self, flatten: bool) -> tuple[Model, Tensor, Tensor]:
        embeddings = torch.arange(len(VOCAB) * 4, dtype=torch.float32).reshape(
            len(VOCAB), 4
        )
        weight = torch.tensor(
            [
                [1.0, 0.0, 2.0, -1.0],
                [0.5, -1.0, 0.0, 3.0],
                [-2.0, 1.0, 0.5, 0.0],
            ],
            dtype=torch.float32,
        )
        model = Model.__new__(Model)
        model.model = cast(Any, _TinyModel(embeddings, weight, flatten=flatten))
        model.tokenizer = _make_tokenizer()
        model.supports_system_role = True
        model.settings = cast(
            Any,
            SimpleNamespace(
                response_prefix="",
                batch_size=2,
                layer_module_targets=default_layer_module_targets(),
            ),
        )
        return model, embeddings, weight

    def _prompts(self) -> list[Prompt]:
        # Different lengths so left-padding pads the shorter prompt while both
        # end at position -1 with distinct final tokens ("gamma" and "delta").
        return [
            Prompt(system="", user="alpha beta gamma"),
            Prompt(system="", user="delta"),
        ]

    def test_captures_flattened_two_dimensional_projection(self) -> None:
        model, embeddings, weight = self._build_model(flatten=True)

        module_io = model.get_module_io(self._prompts())

        captured_input, captured_output = module_io[0]["mlp.down_proj"][0]
        expected_input = embeddings[[VOCAB["gamma"], VOCAB["delta"]]]
        expected_output = expected_input @ weight.T

        self.assertEqual(captured_input.device.type, "cpu")
        self.assertEqual(captured_output.device.type, "cpu")
        self.assertTrue(torch.equal(captured_input, expected_input))
        self.assertTrue(torch.allclose(captured_output, expected_output))

    def test_captures_three_dimensional_projection(self) -> None:
        model, embeddings, weight = self._build_model(flatten=False)

        module_io = model.get_module_io(self._prompts())

        captured_input, captured_output = module_io[0]["mlp.down_proj"][0]
        expected_input = embeddings[[VOCAB["gamma"], VOCAB["delta"]]]
        expected_output = expected_input @ weight.T

        self.assertEqual(captured_input.device.type, "cpu")
        self.assertEqual(captured_output.device.type, "cpu")
        self.assertTrue(torch.equal(captured_input, expected_input))
        self.assertTrue(torch.allclose(captured_output, expected_output))

    def test_removes_capture_hooks_when_generation_fails(self) -> None:
        model, _, _ = self._build_model(flatten=True)
        projection = model.get_layer_modules(0)["mlp.down_proj"][0]
        with patch.object(
            model, "_generate_inputs", side_effect=RuntimeError("failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                model.get_module_io(self._prompts())
        self.assertFalse(projection._forward_hooks)

    def test_stacks_every_pass_of_a_module_reused_within_one_forward_pass(
        self,
    ) -> None:
        # Looped (recurrent-depth) models run the same decoder layer several
        # times per forward pass. The weight change applies to every pass, so
        # the I/O of every pass is captured, stacked as additional samples.
        model, _, _ = self._build_model(flatten=False)
        tiny = cast(_TinyModel, model.model)
        layer = cast(nn.ModuleList, tiny.model.layers)[0]
        mlp = cast(nn.Module, layer.mlp)
        passes: list[tuple[Tensor, Tensor]] = []

        def looped_generate(input_ids: Tensor, **kwargs: Any) -> Tensor:
            hidden_states = tiny.embeddings[input_ids]
            for _ in range(2):
                output = mlp(hidden_states)
                passes.append((hidden_states[:, -1, :], output[:, -1, :]))
                # Pad the 3-wide projection back to the 4-wide residual width.
                hidden_states = nn.functional.pad(output, (0, 1))
            return input_ids

        projection = model.get_layer_modules(0)["mlp.down_proj"][0]
        with patch.object(tiny, "generate", side_effect=looped_generate):
            with torch.no_grad():
                module_io = model.get_module_io(self._prompts())
        self.assertFalse(projection._forward_hooks)

        captured_input, captured_output = module_io[0]["mlp.down_proj"][0]
        prompt_count = len(self._prompts())
        self.assertEqual(captured_input.shape[0], 2 * prompt_count)
        self.assertTrue(
            torch.equal(captured_input, torch.cat([passes[0][0], passes[1][0]]))
        )
        self.assertTrue(
            torch.equal(captured_output, torch.cat([passes[0][1], passes[1][1]]))
        )
        # The passes differ, so both are informative samples.
        self.assertFalse(torch.equal(passes[0][0], passes[1][0]))

    def test_layers_without_invoked_modules_keep_later_indices(self) -> None:
        model, embeddings, weight = self._build_model(flatten=False)
        tiny = cast(_TinyModel, model.model)
        layers = cast(nn.ModuleList, tiny.model.layers)
        # Prepend a layer whose projection never runs (as when MoE routing
        # skips every expert of a layer for the captured tokens).
        skipped = nn.Module()
        skipped.mlp = _SharedExpertMLP(nn.Linear(4, 3, bias=False), flatten=False)
        tiny.model.layers = nn.ModuleList([skipped, layers[0]])

        def skip_first_generate(input_ids: Tensor, **kwargs: Any) -> Tensor:
            cast(nn.Module, layers[0].mlp)(tiny.embeddings[input_ids])
            return input_ids

        with patch.object(tiny, "generate", side_effect=skip_first_generate):
            module_io = model.get_module_io(self._prompts())

        self.assertEqual(module_io[0], {})
        captured_input, captured_output = module_io[1]["mlp.down_proj"][0]
        expected_input = embeddings[[VOCAB["gamma"], VOCAB["delta"]]]
        self.assertTrue(torch.equal(captured_input, expected_input))
        self.assertTrue(torch.allclose(captured_output, expected_input @ weight.T))

    def test_rejects_sparse_token_rows_instead_of_guessing_prompt_positions(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "expected leading dimension 6"):
            _select_final_token_activations(torch.zeros(5, 4), 2, 3)

    def test_rejects_unsupported_activation_rank(self) -> None:
        with self.assertRaisesRegex(ValueError, "got 4D"):
            _select_final_token_activations(torch.zeros(2, 3, 1, 4), 2, 3)


if __name__ == "__main__":
    unittest.main()
