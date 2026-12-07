# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import unittest
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model

ADAPTED = ["model.layers.0.self_attn.o_proj", "model.layers.0.mlp.down_proj"]


def _peft_model() -> PeftModel:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = cast(Any, Qwen2ForCausalLM(config)).to(torch.bfloat16).eval()
    peft_model = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=8, target_modules=["o_proj", "down_proj"]),
    )
    # Like a trial that modifies only layer 0: B is nonzero there, and zero
    # (no change) in layer 1.
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if hasattr(module, "lora_B") and "layers.0." in name:
                B = module.lora_B["default"].weight
                B.copy_(0.05 * torch.randn(B.shape, generator=generator))
    return peft_model


class MergedTrialEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.peft_model = _peft_model()
        self.model = Model.__new__(Model)
        self.model.model = self.peft_model
        self.model._merge_snapshot = {}
        self.input_ids = torch.randint(0, 64, (3, 12), generator=torch.Generator())
        self.original_weights = self.base_weights()

    def base_weights(self) -> dict[str, Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in self.peft_model.named_parameters()
            if "lora_" not in name
        }

    def logits(self, model: Any) -> Tensor:
        with torch.no_grad():
            return model(self.input_ids).logits

    def assert_restored(self) -> None:
        for name, weight in self.base_weights().items():
            self.assertTrue(torch.equal(weight, self.original_weights[name]), name)
        for name, module in self.peft_model.named_modules():
            if hasattr(module, "merged_adapters"):
                self.assertFalse(module.merged_adapters, name)

    def test_scores_match_the_merged_export_exactly(self) -> None:
        exported = copy.deepcopy(self.peft_model).merge_and_unload()
        export_logits = self.logits(exported)
        live_logits = self.logits(self.peft_model)

        # The issue: in bfloat16, the live adapter doesn't compute what the
        # merged export computes.
        self.assertFalse(torch.equal(live_logits, export_logits))

        for _ in range(2):  # The second use merges again from the snapshot.
            with self.model.merged_adapters():
                self.assertTrue(
                    torch.equal(self.logits(self.peft_model), export_logits)
                )
            self.assert_restored()
            self.assertTrue(torch.equal(self.logits(self.peft_model), live_logits))

    def test_only_changed_modules_are_merged_and_snapshotted(self) -> None:
        with self.model.merged_adapters():
            pass
        self.assertEqual(
            sorted(
                name.removeprefix("base_model.model.")
                for name in self.model._merge_snapshot
            ),
            sorted(ADAPTED),
        )
        for weight in self.model._merge_snapshot.values():
            self.assertEqual(weight.device.type, "cpu")

    def test_weights_are_restored_when_scoring_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "scoring failed"):
            with self.model.merged_adapters():
                raise RuntimeError("scoring failed")
        self.assert_restored()

    def test_weights_are_restored_when_merging_fails_midway(self) -> None:
        modules = [
            module
            for name, module in self.peft_model.named_modules()
            if name.endswith(ADAPTED[1])
        ]
        with patch.object(
            modules[0], "merge", side_effect=RuntimeError("merge failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "merge failed"):
                with self.model.merged_adapters():
                    pass
        self.assert_restored()

    def test_rejected_with_bitsandbytes(self) -> None:
        settings = Settings.model_construct(
            model="unused",
            merged_trial_evaluation=True,
            quantization=QuantizationMethod.BNB_4BIT,
        )
        with self.assertRaisesRegex(ValueError, "merged_trial_evaluation"):
            Model(settings)


if __name__ == "__main__":
    unittest.main()
