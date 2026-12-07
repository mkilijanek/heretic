# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import Settings
from heretic.model import ExportVerificationError, Model


class VerifyExportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )
        torch.manual_seed(0)
        cast(Any, Qwen2ForCausalLM(config)).save_pretrained(self.directory)

        self.model = Model.__new__(Model)
        self.model.trusted_models = set()
        self.model.settings = cast(Settings, SimpleNamespace(model="original"))

    def edit_weights(self, edit: Any) -> None:
        path = self.directory / "model.safetensors"
        weights = load_file(path)
        edit(weights)
        save_file(weights, path, metadata={"format": "pt"})

    def test_complete_export_passes(self) -> None:
        self.model.verify_saved_model(self.directory)

    def test_missing_tensor_fails(self) -> None:
        self.edit_weights(lambda w: w.pop("model.layers.1.self_attn.o_proj.weight"))
        with self.assertRaisesRegex(
            ExportVerificationError, "model.layers.1.self_attn.o_proj.weight"
        ):
            self.model.verify_saved_model(self.directory)

    def test_unexpected_tensor_fails(self) -> None:
        def add(weights: dict[str, torch.Tensor]) -> None:
            weights["model.layers.1.mlp.extra.weight"] = torch.zeros(2, 2)

        self.edit_weights(add)
        with self.assertRaisesRegex(ExportVerificationError, "mlp.extra.weight"):
            self.model.verify_saved_model(self.directory)

    def test_shape_mismatch_fails(self) -> None:
        def shrink(weights: dict[str, torch.Tensor]) -> None:
            key = "model.layers.0.mlp.down_proj.weight"
            weights[key] = weights[key][:, :8].contiguous()

        self.edit_weights(shrink)
        with self.assertRaisesRegex(ExportVerificationError, "does not load back"):
            self.model.verify_saved_model(self.directory)


if __name__ == "__main__":
    unittest.main()
