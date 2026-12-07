# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model


def _tiny_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )


class ExportDtypeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "checkpoint"
        torch.manual_seed(3)
        checkpoint = cast(Any, Qwen2ForCausalLM(_tiny_config()))
        checkpoint.to(torch.bfloat16).save_pretrained(self.checkpoint)

    def _model(self, export_dtype: str) -> Model:
        # Loaded in float32, as happens after a dtype fallback.
        base = Qwen2ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32)
        # Nonzero, reproducible adapters so merging changes the weights.
        torch.manual_seed(11)
        peft = get_peft_model(
            base, LoraConfig(r=1, target_modules=["o_proj"], init_lora_weights=False)
        )
        model = Model.__new__(Model)
        model.model = peft
        model.pretrained_model_id = str(self.checkpoint)
        model.revision_kwargs = {}
        model.gguf_file = None
        model.needs_reload = False
        model.settings = cast(
            Settings,
            SimpleNamespace(
                export_dtype=export_dtype,
                quantization=QuantizationMethod.NONE,
            ),
        )
        return model

    def _saved_dtypes(self, model: Model) -> set[str]:
        output = Path(self.directory.name) / "export"
        model.get_merged_model().save_pretrained(output)
        with safe_open(str(output / "model.safetensors"), framework="pt") as f:
            dtypes = {str(f.get_slice(key).get_dtype()) for key in f.keys()}  # noqa: SIM118
        config = json.loads((output / "config.json").read_text())
        dtypes.add(f"config:{config['dtype']}")
        return dtypes

    def test_loaded_keeps_the_loaded_dtype(self) -> None:
        model = self._model("loaded")
        self.assertEqual(model.get_export_dtype(), torch.float32)
        self.assertEqual(self._saved_dtypes(model), {"F32", "config:float32"})

    def test_checkpoint_restores_the_original_dtype(self) -> None:
        model = self._model("checkpoint")
        self.assertEqual(model.get_export_dtype(), torch.bfloat16)
        self.assertEqual(self._saved_dtypes(model), {"BF16", "config:bfloat16"})
        self.assertTrue(model.needs_reload)

    def test_explicit_dtype(self) -> None:
        model = self._model("float16")
        self.assertEqual(self._saved_dtypes(model), {"F16", "config:float16"})

    def test_conversion_happens_after_merging(self) -> None:
        model = self._model("bfloat16")
        peft = cast(Any, model.model)
        expected = peft.merge_and_unload().model.layers[0].self_attn.o_proj.weight
        expected = expected.detach().clone().to(torch.bfloat16)

        model = self._model("bfloat16")
        merged = cast(Any, model.get_merged_model())
        actual = merged.model.layers[0].self_attn.o_proj.weight
        self.assertTrue(torch.equal(actual, expected))

    def test_checkpoint_without_declared_dtype_falls_back(self) -> None:
        config_path = self.checkpoint / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("dtype", None)
        config.pop("torch_dtype", None)
        config_path.write_text(json.dumps(config))

        model = self._model("checkpoint")
        self.assertEqual(model.get_export_dtype(), torch.float32)


if __name__ == "__main__":
    unittest.main()
