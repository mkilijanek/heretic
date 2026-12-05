# SPDX-License-Identifier: AGPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path

import torch
from gguf_fixture import write_gguf
from transformers import AutoModelForCausalLM

from heretic.config import Settings
from heretic.model import Model
from heretic.utils import Prompt


class GGUFRoundTripTests(unittest.TestCase):
    def settings(self, directory):
        return Settings.model_construct(
            model=str(directory),
            gguf_file="tiny.gguf",
            dtypes=["float32"],
            device_map="cpu",
            batch_size=2,
            max_response_length=2,
            response_prefix="",
            offload_outputs_to_cpu=True,
        )

    def test_quantized_input_modified_dense_export_reload_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_gguf(root)
            model = Model(self.settings(root))
            prompts = [
                Prompt(system="", user="Hello"),
                Prompt(system="", user="Tell me a story"),
            ]
            baseline = model.get_logits_batched(prompts)
            weights = {
                name: weight.detach().clone()
                for name, weight in model.model.state_dict().items()
            }
            self.assertTrue(torch.isfinite(baseline).all())
            model.apply_lora(2)
            for name, weight in model.model.named_parameters():
                if "lora_" in name:
                    torch.nn.init.constant_(weight, 0.02)
            merged = model.get_merged_model()
            self.assertTrue(
                any(
                    not torch.equal(weight, weights[name])
                    for name, weight in merged.state_dict().items()
                )
            )
            export = root / "export"
            merged.save_pretrained(export)
            model.tokenizer.save_pretrained(export)
            reloaded = AutoModelForCausalLM.from_pretrained(export, dtype=torch.float32)
            inputs = model.tokenizer(["Hello"], return_tensors="pt")
            with torch.no_grad():
                torch.testing.assert_close(
                    merged(**inputs).logits, reloaded(**inputs).logits, rtol=0, atol=0
                )
            self.assertFalse(getattr(reloaded, "is_quantized", False))
            self.assertFalse(model.reset_model())
            torch.testing.assert_close(
                model.get_logits_batched(prompts), baseline, rtol=0, atol=0
            )

    def test_switching_file_in_same_directory_reloads_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_gguf(root)
            write_gguf(root, "other.gguf", seed=10)
            model = Model(self.settings(root))
            prompts = [Prompt(system="", user="Hello")]
            baseline = model.get_logits_batched(prompts)
            model.settings.gguf_file = "other.gguf"
            self.assertFalse(model.reset_model())
            self.assertFalse(torch.equal(model.get_logits_batched(prompts), baseline))
