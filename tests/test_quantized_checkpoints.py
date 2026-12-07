# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import torch
from test_hybrid_moe_architectures import _model
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.model import Model


class _PackedLinear(nn.Module):
    """Stands in for GPTQ/AWQ layers, which store packed weights as qweight."""

    def __init__(self) -> None:
        super().__init__()
        self.qweight = nn.Parameter(
            torch.zeros(4, 32, dtype=torch.int32), requires_grad=False
        )
        self.out_features = 32


def _qwen2() -> Model:
    config = Qwen2Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    return _model(Qwen2ForCausalLM(config))


class QuantizedCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model = _qwen2()
        self.model.pretrained_model_id = self.directory.name
        self.model.revision_kwargs = {}
        self.model.gguf_file = None
        self.o_proj = cast(Any, self.model.get_layers()[1]).self_attn.o_proj

    def write_config(self, quantization_config: dict[str, Any] | None) -> None:
        config: dict[str, Any] = {"model_type": "qwen2"}
        if quantization_config is not None:
            config["quantization_config"] = quantization_config
        Path(self.directory.name, "config.json").write_text(json.dumps(config))

    def test_hint_only_for_formats_heretic_does_not_handle(self) -> None:
        for quant_method in ("nvfp4", "gptq", "awq", "compressed-tensors"):
            with self.subTest(quant_method=quant_method):
                self.write_config({"quant_method": quant_method})
                hint = self.model._prequantized_checkpoint_hint()
                assert hint is not None
                self.assertIn(repr(quant_method), hint)
                self.assertIn("unquantized", hint)

        for quant_method in ("fp8", "bitsandbytes", "mxfp4"):
            with self.subTest(quant_method=quant_method):
                self.write_config({"quant_method": quant_method})
                self.assertIsNone(self.model._prequantized_checkpoint_hint())

        self.write_config(None)
        self.assertIsNone(self.model._prequantized_checkpoint_hint())

        # A GGUF checkpoint is always dequantized.
        self.write_config({"quant_method": "gptq"})
        self.model.gguf_file = "model.gguf"
        self.assertIsNone(self.model._prequantized_checkpoint_hint())

    def test_rejects_low_precision_weights(self) -> None:
        # Casting these to float32 would silently yield meaningless values
        # (e.g. bitsandbytes int8 or raw FP8 without its scales).
        self.write_config({"quant_method": "compressed-tensors"})
        for dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                self.o_proj.weight = nn.Parameter(
                    torch.zeros(32, 32, dtype=dtype), requires_grad=False
                )
                with self.assertRaisesRegex(
                    ValueError,
                    rf"o_proj.*layer 1 has quantized {dtype}.*'compressed-tensors'",
                ):
                    self.model.get_layer_modules(1)
                # Other layers are unaffected.
                self.model.get_layer_modules(0)

    def test_accepts_bitsandbytes_4bit_weights(self) -> None:
        # Packed uint8 data, which the modifiers dequantize using quant_state.
        weight = nn.Parameter(
            torch.zeros(32, 16, dtype=torch.uint8), requires_grad=False
        )
        cast(Any, weight).quant_state = object()
        self.o_proj.weight = weight
        self.assertEqual(len(self.model.get_layer_modules(1)["attn.o_proj"]), 1)

    def test_names_packed_modules_and_their_quantization(self) -> None:
        self.write_config({"quant_method": "gptq"})
        cast(Any, self.model.get_layers()[1]).self_attn.o_proj = _PackedLinear()
        with self.assertRaisesRegex(
            ValueError, r"\(_PackedLinear\).*2D weight matrix.*'gptq'.*unquantized"
        ):
            self.model.get_layer_modules(1)

    def test_dense_weights_are_unaffected(self) -> None:
        self.write_config({"quant_method": "nvfp4"})
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.o_proj.to(dtype)
                self.assertEqual(len(self.model.get_layer_modules(1)["attn.o_proj"]), 1)


if __name__ == "__main__":
    unittest.main()
