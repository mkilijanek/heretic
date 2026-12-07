# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForCausalLM,
    FineGrainedFP8Config,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model

QUANTIZATION_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
    # Checkpoints such as Hy3-FP8 list their unquantized modules this way.
    "ignored_layers": ["lm_head"],
}


def _write_fp8_checkpoint(directory: Path) -> Qwen2ForCausalLM:
    """
    Writes a block-wise FP8 checkpoint (DeepSeek-V3 / Hy3 layout: float8_e4m3fn
    weights plus weight_scale_inv per 128x128 block) and returns the dense model
    it was quantized from.
    """
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    dense = cast(Any, Qwen2ForCausalLM(config)).to(torch.bfloat16)
    dense.save_pretrained(directory)

    state_dict = load_file(directory / "model.safetensors")
    quantized = {}
    for key, value in state_dict.items():
        if key.endswith("proj.weight"):
            weight = value.float()
            scale = weight.abs().max() / 448.0
            quantized[key] = (weight / scale).to(torch.float8_e4m3fn)
            quantized[key.replace(".weight", ".weight_scale_inv")] = scale.reshape(1, 1)
        else:
            quantized[key] = value
    save_file(quantized, directory / "model.safetensors", metadata={"format": "pt"})

    config_path = directory / "config.json"
    config_dict = json.loads(config_path.read_text())
    config_dict["quantization_config"] = QUANTIZATION_CONFIG
    config_path.write_text(json.dumps(config_dict))
    return dense


def _model(path: Path, quantization: QuantizationMethod) -> Model:
    model = Model.__new__(Model)
    model.pretrained_model_id = str(path)
    model.revision_kwargs = {}
    model.gguf_file = None
    model.settings = cast(Settings, SimpleNamespace(quantization=quantization))
    return model


class FP8DequantizationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "fp8"
        self.dense = _write_fp8_checkpoint(self.checkpoint)

    def test_requests_dequantization_and_keeps_checkpoint_settings(self) -> None:
        kwargs = _model(self.checkpoint, QuantizationMethod.NONE)._model_load_kwargs(
            "auto"
        )

        config = kwargs["quantization_config"]
        self.assertIsInstance(config, FineGrainedFP8Config)
        self.assertTrue(config.dequantize)
        self.assertEqual(list(config.weight_block_size), [128, 128])
        self.assertEqual(config.modules_to_not_convert, ["lm_head"])

    def test_dense_checkpoints_are_unaffected(self) -> None:
        dense_directory = self.root / "dense"
        cast(Any, self.dense).save_pretrained(dense_directory)
        kwargs = _model(dense_directory, QuantizationMethod.NONE)._model_load_kwargs(
            "auto"
        )
        self.assertNotIn("quantization_config", kwargs)

    def test_rejects_bitsandbytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "bitsandbytes"):
            _model(self.checkpoint, QuantizationMethod.BNB_4BIT)._model_load_kwargs(
                "auto"
            )

    def test_loads_dense_weights_that_export_without_quantization(self) -> None:
        kwargs = _model(self.checkpoint, QuantizationMethod.NONE)._model_load_kwargs(
            "auto"
        )
        loaded = cast(
            Any, AutoModelForCausalLM.from_pretrained(self.checkpoint, **kwargs)
        )

        projection = loaded.model.layers[0].self_attn.o_proj
        self.assertIs(type(projection), torch.nn.Linear)
        self.assertEqual(projection.weight.dtype, torch.bfloat16)
        # Dequantized weights equal the originals up to FP8 rounding.
        original = cast(Any, self.dense).model.layers[0].self_attn.o_proj.weight
        error = (projection.weight.float() - original.float()).abs().max()
        self.assertLess(error.item(), 0.01)

        # The saved model is a plain dense checkpoint that reloads identically.
        export = self.root / "export"
        loaded.save_pretrained(export)
        self.assertNotIn(
            "quantization_config", json.loads((export / "config.json").read_text())
        )
        reloaded = cast(Any, AutoModelForCausalLM.from_pretrained(export))
        self.assertTrue(
            torch.equal(
                reloaded.model.layers[0].self_attn.o_proj.weight, projection.weight
            )
        )


if __name__ == "__main__":
    unittest.main()
