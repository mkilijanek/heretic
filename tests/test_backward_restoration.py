# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.model import Model
from heretic.modifiers.backward_restoration import (
    BackwardRestoration,
    Parameters,
    Settings,
    restoration_loss,
)
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

VOCAB = ["<pad>", "<unk>", "<eos>", "alpha", "beta", "gamma", "delta", "kappa"]
GOOD = [
    Prompt(system="", user="alpha beta"),
    Prompt(system="", user="gamma alpha beta"),
    Prompt(system="", user="beta gamma"),
]
RETENTION = [
    Prompt(system="", user="delta kappa"),
    Prompt(system="", user="kappa delta delta"),
]
EDITED_LAYER = 1


def _save(directory: Path, vocab: list[str], edit: bool) -> None:
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=(
            "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        ),
    )
    tokenizer.save_pretrained(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                eos_token_id=2,
                pad_token_id=0,
                initializer_range=0.2,
            )
        )
        if edit:
            # A stand-in for an abliterated checkpoint: one layer's output
            # projections are changed.
            layer = cast(Any, model.model.layers[EDITED_LAYER])
            with torch.no_grad():
                for weight in (
                    layer.self_attn.o_proj.weight,
                    layer.mlp.down_proj.weight,
                ):
                    weight.add_(0.3 * torch.randn_like(weight))
    model.save_pretrained(directory)


def _load(path: Path) -> Model:
    with patch.object(sys, "argv", ["heretic"]):
        settings = HereticSettings(
            model=str(path),
            dtypes=["float32"],
            device_map="cpu",
            batch_size=8,
            response_prefix="",
        )
    return Model(settings)


def _kl(model: Model, prompts: list[Prompt], baseline: torch.Tensor) -> float:
    logprobs = F.log_softmax(model.get_logits_batched(prompts).float(), dim=-1)
    return F.kl_div(logprobs, baseline, reduction="batchmean", log_target=True).item()


class RestorationLossTests(unittest.TestCase):
    def test_populations_are_balanced_and_scaled(self) -> None:
        targets = torch.zeros(4, 2)
        prediction = torch.tensor([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]])
        # Mean error 1 on the good rows and 4 on the retention rows.
        loss = restoration_loss(prediction, targets, 2, torch.tensor(2.0), 0.5)
        self.assertAlmostEqual(loss.item(), (1 + 0.5 * 4) / 2)
        # Repeating retention rows doesn't change their weight.
        repeated = restoration_loss(
            torch.cat([prediction, prediction[2:]]),
            torch.zeros(6, 2),
            2,
            torch.tensor(2.0),
            0.5,
        )
        self.assertAlmostEqual(repeated.item(), loss.item())

    def test_rejects_missing_population(self) -> None:
        with self.assertRaises(ValueError):
            restoration_loss(
                torch.zeros(2, 2), torch.zeros(2, 2), 2, torch.tensor(1.0), 1.0
            )


class BackwardRestorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = TemporaryDirectory(prefix="heretic-restoration-")
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        cls.original = root / "original"
        cls.edited = root / "edited"
        cls.other_vocab = root / "other-vocab"
        _save(cls.original, VOCAB, edit=False)
        _save(cls.edited, VOCAB, edit=True)
        _save(cls.other_vocab, [*VOCAB, "extra"], edit=False)

        original = _load(cls.original)
        cls.original_logprobs = {
            name: F.log_softmax(original.get_logits_batched(prompts).float(), dim=-1)
            for name, prompts in (("good", GOOD), ("retention", RETENTION))
        }

    def _modifier(self, model: Model, streaming: bool = False) -> BackwardRestoration:
        ctx = MagicMock()
        ctx.get_model.return_value = model
        ctx.load_prompts.side_effect = [GOOD, RETENTION]
        modifier = BackwardRestoration.__new__(BackwardRestoration)
        spec = SingleDatasetSpecification(dataset="d", split="train")
        modifier.settings = Settings(
            original_model=str(self.original),
            good_prompts=spec,
            retention_prompts=spec,
            streaming=streaming,
            lora_rank=8,
            update_penalty=0.0,
        )
        modifier.heretic_settings = cast(Any, type("S", (), {"seed": 0})())
        modifier.init(ctx)
        modifier.ctx = ctx  # ty: ignore[unresolved-attribute]
        return modifier

    def test_reference_model_runs_the_reference_and_reloads_the_model(self) -> None:
        model = _load(self.edited)
        before = model.get_logits_batched(GOOD)
        with model.reference_model(str(self.original)) as reference:
            reference_logits = reference.get_logits_batched(GOOD)
            self.assertIsNone(model.model)
        torch.testing.assert_close(
            F.log_softmax(reference_logits.float(), dim=-1),
            self.original_logprobs["good"],
        )
        torch.testing.assert_close(model.get_logits_batched(GOOD), before)

    def test_reference_model_must_share_the_vocabulary(self) -> None:
        model = _load(self.edited)
        with self.assertRaisesRegex(ValueError, "same vocabulary"):
            with model.reference_model(str(self.other_vocab)):
                pass
        # The model is usable again afterwards.
        self.assertIsNotNone(model.model)

    def test_kl_divergence_can_be_measured_from_a_reference_model(self) -> None:
        model = _load(self.edited)
        ctx = MagicMock()
        ctx.get_model.return_value = model
        ctx.load_prompts.return_value = GOOD
        ctx.get_logits.side_effect = model.get_logits_batched
        spec = SingleDatasetSpecification(dataset="d", split="train")

        scorer = KLDivergence.__new__(KLDivergence)
        scorer.settings = KLSettings(reference_model=str(self.original), prompts=spec)
        scorer.init(ctx)
        expected = _kl(model, GOOD, self.original_logprobs["good"])
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(scorer.get_baseline_score(ctx).value, expected, places=5)
        # A local reference can't be recovered from reproduction information.
        self.assertFalse(scorer.reproducible)

        scorer = KLDivergence.__new__(KLDivergence)
        scorer.settings = KLSettings(prompts=spec)
        scorer.init(ctx)
        self.assertEqual(scorer.get_baseline_score(ctx).value, 0)
        self.assertTrue(scorer.reproducible)

    def test_restoration_moves_good_prompts_back_and_keeps_retention_prompts(
        self,
    ) -> None:
        # Without streaming, every projection is fitted to the edited model's
        # inputs, so correcting a layer that comes after the edited one would undo
        # the correction of the edited layer a second time. Streaming fits each
        # projection to the inputs it receives after the earlier corrections, so
        # it can cover the whole model.
        # On this tiny model, streaming restores the good prompts almost exactly,
        # while fitting to the edited inputs only helps partially, because even
        # within the edited layer, the MLP is fitted to inputs that the corrected
        # attention no longer produces.
        for streaming, start, end, factor in ((False, 1, 2, 0.8), (True, 0, 3, 0.1)):
            with self.subTest(streaming=streaming):
                model = _load(self.edited)
                edited_retention = F.log_softmax(
                    model.get_logits_batched(RETENTION).float(), dim=-1
                )
                good_before = _kl(model, GOOD, self.original_logprobs["good"])

                modifier = self._modifier(model, streaming=streaming)
                self.assertFalse(modifier.reproducible)
                modifier.modify_model(
                    modifier.ctx,  # ty: ignore[unresolved-attribute]
                    Parameters(
                        start_layer_index=start,
                        end_layer_index=end,
                        retention_weight=1.0,
                    ),
                )

                good_after = _kl(model, GOOD, self.original_logprobs["good"])
                self.assertLess(good_after, factor * good_before)
                # The retention prompts stay close to the edited model.
                retention_drift = _kl(model, RETENTION, edited_retention)
                retention_to_original = _kl(
                    model, RETENTION, self.original_logprobs["retention"]
                )
                self.assertLess(retention_drift, retention_to_original)

    def test_layers_outside_the_range_are_untouched(self) -> None:
        model = _load(self.edited)
        modifier = self._modifier(model)
        modifier.modify_model(
            modifier.ctx,  # ty: ignore[unresolved-attribute]
            Parameters(start_layer_index=1, end_layer_index=2, retention_weight=1.0),
        )
        for module in model.get_layer_modules(0)["attn.o_proj"]:
            self.assertFalse(cast(Any, module).lora_B["default"].weight.any())
        for module in model.get_layer_modules(1)["attn.o_proj"]:
            self.assertTrue(cast(Any, module).lora_B["default"].weight.any())

    def test_rejects_a_model_with_adapters(self) -> None:
        model = _load(self.edited)
        model.apply_lora(2)
        with self.assertRaises(TypeError):
            self._modifier(model)


if __name__ == "__main__":
    unittest.main()
