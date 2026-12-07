# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn.functional as F

from heretic.scorers.kl_divergence import KLDivergence, kl_divergence_batchmean

INF = math.inf


def _logprobs(rows: list[list[float]]) -> torch.Tensor:
    return F.log_softmax(torch.tensor(rows), dim=-1)


class KLMaskedLogitsTests(unittest.TestCase):
    def test_matches_torch_for_finite_logits(self) -> None:
        # Bit for bit, so existing studies reproduce exactly.
        torch.manual_seed(0)
        logprobs = F.log_softmax(torch.randn(5, 100), dim=-1)
        baseline = F.log_softmax(torch.randn(5, 100), dim=-1)
        expected = F.kl_div(
            logprobs, baseline, reduction="batchmean", log_target=True
        ).item()
        self.assertEqual(kl_divergence_batchmean(logprobs, baseline), expected)

    def test_tokens_masked_in_the_baseline_contribute_nothing(self) -> None:
        baseline = _logprobs([[2.0, 1.0, -INF], [0.0, 3.0, -INF]])
        self.assertEqual(kl_divergence_batchmean(baseline, baseline), 0.0)

        # Masked in both: equal to the KL over the remaining tokens.
        current = _logprobs([[1.0, 2.0, -INF], [1.0, 1.0, -INF]])
        expected = F.kl_div(
            current[:, :2], baseline[:, :2], reduction="batchmean", log_target=True
        ).item()
        self.assertAlmostEqual(
            kl_divergence_batchmean(current, baseline), expected, places=6
        )

        # Masked only in the baseline: the current distribution gives that token
        # some probability, which the baseline's KL doesn't count.
        current = _logprobs([[1.0, 2.0, 0.0], [1.0, 1.0, 0.0]])
        kl_divergence = kl_divergence_batchmean(current, baseline)
        self.assertTrue(math.isfinite(kl_divergence))
        self.assertGreater(kl_divergence, 0)

    def test_dropping_a_token_the_baseline_uses_is_infinitely_bad(self) -> None:
        baseline = _logprobs([[2.0, 1.0, 0.0]])
        current = _logprobs([[2.0, 1.0, -INF]])
        self.assertEqual(kl_divergence_batchmean(current, baseline), INF)

    def test_nan_logits_are_infinitely_bad(self) -> None:
        # Optuna discards NaN trials as failed; inf keeps them as dominated.
        baseline = _logprobs([[2.0, 1.0, 0.0]])
        current = F.log_softmax(torch.tensor([[math.nan, 1.0, 0.0]]), dim=-1)
        self.assertEqual(kl_divergence_batchmean(current, baseline), INF)

    def test_scorer_handles_masked_baseline(self) -> None:
        logits = torch.tensor([[2.0, 1.0, -INF], [0.0, 3.0, -INF]])
        scorer = cast(Any, KLDivergence.__new__(KLDivergence))
        scorer._baseline_logprobs = F.log_softmax(logits, dim=-1)
        ctx = SimpleNamespace(get_logits=lambda prompts: logits)
        scorer.prompts = []
        score = scorer.get_score(ctx)
        self.assertEqual(score.value, 0.0)


if __name__ == "__main__":
    unittest.main()
