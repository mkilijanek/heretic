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
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model


def _write_bnb_checkpoint(directory: Path) -> bool:
    """Writes a bitsandbytes 4-bit checkpoint. False if bitsandbytes can't run here."""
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
    dense_directory = directory / "dense"
    cast(Any, Qwen2ForCausalLM(config)).to(torch.bfloat16).save_pretrained(
        dense_directory
    )
    try:
        quantized = AutoModelForCausalLM.from_pretrained(
            dense_directory,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            ),
            device_map="cpu",
        )
    except Exception:
        return False
    cast(Any, quantized).save_pretrained(directory / "bnb4")
    return True


class PrequantizedBitsAndBytesExportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "bnb4"
        if not _write_bnb_checkpoint(self.root):
            self.skipTest("bitsandbytes 4-bit quantization is unavailable")

    def _model(self, quantization: QuantizationMethod) -> Model:
        base = AutoModelForCausalLM.from_pretrained(self.checkpoint, device_map="cpu")
        # Nonzero, reproducible adapters so merging changes the weights.
        torch.manual_seed(11)
        peft_config = LoraConfig(
            r=1, target_modules=["o_proj"], init_lora_weights=False
        )
        model = Model.__new__(Model)
        model.model = get_peft_model(base, peft_config)
        model.peft_config = peft_config
        model.pretrained_model_id = str(self.checkpoint)
        model.revision_kwargs = {}
        model.gguf_file = None
        model.needs_reload = False
        model.trusted_models = set()
        model.settings = cast(
            Settings,
            SimpleNamespace(
                model=str(self.checkpoint),
                export_dtype="bfloat16",
                quantization=quantization,
            ),
        )
        return model

    def test_export_is_dense_and_matches_the_evaluated_model(self) -> None:
        x = torch.randn(3, 64, dtype=torch.bfloat16)

        for quantization in (QuantizationMethod.NONE, QuantizationMethod.BNB_4BIT):
            with self.subTest(quantization=quantization):
                model = self._model(quantization)
                peft = cast(Any, model.model)
                with torch.no_grad():
                    evaluated = peft.base_model.model.model.layers[0].self_attn.o_proj(
                        x
                    )

                merged = cast(Any, model.get_merged_model())
                projection = merged.model.layers[0].self_attn.o_proj
                self.assertIs(type(projection), torch.nn.Linear)
                self.assertEqual(projection.weight.dtype, torch.bfloat16)
                with torch.no_grad():
                    exported = projection(x)

                # Merging into the 4-bit weights requantized them, which changed
                # these outputs by about 0.7 at a scale of 9; dense weights only
                # differ by bfloat16 rounding.
                scale = evaluated.float().abs().max()
                error = (exported.float() - evaluated.float()).abs().max()
                self.assertLess((error / scale).item(), 0.02)

                export = self.root / f"export-{quantization.value}"
                merged.save_pretrained(export)
                config = json.loads((export / "config.json").read_text())
                self.assertNotIn("quantization_config", config)
                reloaded = cast(Any, AutoModelForCausalLM.from_pretrained(export))
                self.assertTrue(
                    torch.equal(
                        reloaded.model.layers[0].self_attn.o_proj.weight,
                        projection.weight,
                    )
                )

    def test_merged_trial_evaluation_is_rejected(self) -> None:
        settings = SimpleNamespace(
            model=str(self.checkpoint),
            gguf_file=None,
            model_commit=None,
            quantization=QuantizationMethod.NONE,
            merged_trial_evaluation=True,
        )
        with self.assertRaisesRegex(ValueError, "pre-quantized with bitsandbytes"):
            Model(cast(Settings, settings))


if __name__ == "__main__":
    unittest.main()
