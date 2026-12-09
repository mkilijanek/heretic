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
    AutoConfig,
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


# tencent/Hy3-FP8's quantization config: per-tensor scales, static activations.
PER_TENSOR_QUANTIZATION_CONFIG = {
    "activation_scheme": "static",
    "ignored_layers": ["lm_head", "model.embed_tokens"],
    "quant_method": "fp8",
    "kv_cache_scheme": "static",
}


def _quantize_per_tensor(directory: Path) -> None:
    """
    Rewrites a dense checkpoint the way tencent/Hy3-FP8 stores its projections:
    float8_e4m3fn weights with a scalar bfloat16 `weight_scale` (not
    `weight_scale_inv`) and a float32 `input_scale`.
    """
    state_dict = load_file(directory / "model.safetensors")
    quantized = {}
    for key, value in state_dict.items():
        if key.endswith("proj.weight"):
            weight = value.float()
            scale = (weight.abs().max() / 448.0).to(torch.bfloat16)
            quantized[key] = (weight / scale.float()).to(torch.float8_e4m3fn)
            quantized[key.replace(".weight", ".weight_scale")] = scale.reshape(())
            quantized[key.replace(".weight", ".input_scale")] = torch.tensor(
                [0.01], dtype=torch.float32
            )
        else:
            quantized[key] = value
    save_file(quantized, directory / "model.safetensors", metadata={"format": "pt"})

    config_path = directory / "config.json"
    config_dict = json.loads(config_path.read_text())
    config_dict["quantization_config"] = PER_TENSOR_QUANTIZATION_CONFIG
    config_path.write_text(json.dumps(config_dict))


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


class PerTensorFP8DequantizationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _load(self, dense: Any) -> tuple[Any, Any]:
        """Quantizes `dense` like Hy3-FP8 and loads it the way Heretic does."""
        checkpoint = self.root / "fp8"
        dense.save_pretrained(checkpoint)
        _quantize_per_tensor(checkpoint)
        kwargs = _model(checkpoint, QuantizationMethod.NONE)._model_load_kwargs(
            "float32"
        )
        loaded, info = cast(
            tuple[Any, dict[str, Any]],
            AutoModelForCausalLM.from_pretrained(
                checkpoint, dtype=torch.float32, output_loading_info=True, **kwargs
            ),
        )
        # Only the activation scales are unused: the weights are dequantized, so
        # activations are not quantized.
        self.assertTrue(
            all(key.endswith(".input_scale") for key in info["unexpected_keys"]),
            info["unexpected_keys"],
        )
        return loaded, info

    def _assert_matches(self, dense: Any, loaded: Any) -> None:
        for name, parameter in loaded.named_parameters():
            self.assertNotEqual(parameter.dtype, torch.float8_e4m3fn, name)
        ids = torch.tensor([[1, 5, 9, 13, 17]])
        with torch.no_grad():
            expected = dense.float()(ids).logits
            actual = loaded(ids).logits
        # Equal up to FP8 rounding. Without the scales, the weights would be
        # off by a factor of about 1/scale (here over 1000).
        self.assertLess((actual - expected).abs().max().item(), 0.05)

    def test_dense_projections_are_scaled(self) -> None:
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
        loaded, _ = self._load(dense)
        self._assert_matches(dense, loaded)

    def test_moe_experts_are_dequantized(self) -> None:
        # A tiny model of Hy3's architecture, whose per-expert FP8 projections
        # Transformers fuses on load.
        config = AutoConfig.for_model(
            "hy_v3",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            expert_hidden_dim=32,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            num_nextn_predict_layers=0,
            initializer_range=0.05,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        torch.manual_seed(0)
        dense = cast(Any, AutoModelForCausalLM.from_config(config)).to(torch.bfloat16)
        loaded, _ = self._load(dense)
        self._assert_matches(dense, loaded)


if __name__ == "__main__":
    unittest.main()
