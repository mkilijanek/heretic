# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# A repository can ship remote code (auto_map) for an architecture that
# Transformers implements natively, like nvidia/Nemotron-H-4B-Instruct-128K.
# These tests use a local checkpoint whose "remote" code subclasses Qwen2.

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model, uses_remote_code

CONFIGURATION = """
from transformers import Qwen2Config


class CustomQwen2Config(Qwen2Config):
    model_type = "qwen2"
"""

MODELING = """
from transformers import Qwen2ForCausalLM

from .configuration_custom import CustomQwen2Config


class CustomQwen2ForCausalLM(Qwen2ForCausalLM):
    config_class = CustomQwen2Config
"""

AUTO_MAP = {
    "AutoConfig": "configuration_custom.CustomQwen2Config",
    "AutoModelForCausalLM": "modeling_custom.CustomQwen2ForCausalLM",
}


class RemoteCodeTrustTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "checkpoint"

        config = Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        torch.manual_seed(0)
        cast(Any, Qwen2ForCausalLM(config)).save_pretrained(self.checkpoint)
        (self.checkpoint / "configuration_custom.py").write_text(CONFIGURATION)
        (self.checkpoint / "modeling_custom.py").write_text(MODELING)
        config_path = self.checkpoint / "config.json"
        config_dict = json.loads(config_path.read_text())
        config_dict["auto_map"] = AUTO_MAP
        config_path.write_text(json.dumps(config_dict))

    def load(self, trust_remote_code: bool | None) -> Any:
        return AutoModelForCausalLM.from_pretrained(
            self.checkpoint, trust_remote_code=trust_remote_code
        )

    def test_detects_whether_remote_code_runs(self) -> None:
        # Unset, Transformers uses its native implementation without asking,
        # so the user never agreed to run the repository's code.
        self.assertFalse(uses_remote_code(self.load(None)))
        self.assertTrue(uses_remote_code(self.load(True)))

    def _merged(self, base: Any) -> Any:
        torch.manual_seed(1)
        model = Model.__new__(Model)
        model.model = get_peft_model(
            base, LoraConfig(r=1, target_modules=["o_proj"], init_lora_weights=False)
        )
        model.pretrained_model_id = str(self.checkpoint)
        model.revision_kwargs = {}
        model.gguf_file = None
        model.needs_reload = False
        model.settings = cast(
            Settings,
            SimpleNamespace(
                model=str(self.checkpoint),
                export_dtype="loaded",
                quantization=QuantizationMethod.NONE,
            ),
        )
        return model.get_merged_model()

    def test_native_export_drops_the_reference_to_unsaved_code(self) -> None:
        export = self.root / "native-export"
        self._merged(self.load(None)).save_pretrained(export)

        config = json.loads((export / "config.json").read_text())
        self.assertNotIn("auto_map", config)
        self.assertFalse((export / "modeling_custom.py").exists())
        # Loads with trust_remote_code=True, as many downstream tools pass.
        self.assertEqual(
            AutoConfig.from_pretrained(export, trust_remote_code=True).model_type,
            "qwen2",
        )

    def test_remote_code_export_keeps_its_code(self) -> None:
        export = self.root / "remote-export"
        self._merged(self.load(True)).save_pretrained(export)

        config = json.loads((export / "config.json").read_text())
        self.assertEqual(
            config["auto_map"]["AutoModelForCausalLM"], AUTO_MAP["AutoModelForCausalLM"]
        )
        self.assertTrue((export / "modeling_custom.py").exists())
        self.assertTrue(
            uses_remote_code(
                AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True)
            )
        )


if __name__ == "__main__":
    unittest.main()
