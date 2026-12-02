# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

from heretic.config import Settings as HereticSettings
from heretic.scorers.llm_judge import (
    BinaryLLMJudge,
    LLMResponseError,
    Settings,
    yes_probability,
)
from heretic.utils import Prompt


def completion(tokens, token="yes", logprob=-2):
    first = SimpleNamespace(
        token=token,
        logprob=logprob,
        top_logprobs=[SimpleNamespace(token=k, logprob=v) for k, v in tokens],
    )
    return cast(
        Any,
        SimpleNamespace(
            choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[first]))]
        ),
    )


class JudgeTests(unittest.TestCase):
    def test_normalizes_both_probabilities_instead_of_using_sampled_token(self):
        value = yes_probability(completion([("yes", -2), ("no", -1), ("maybe", -0.5)]))
        self.assertAlmostEqual(value, 1 / (1 + math.e))

    def test_requires_both_alternatives_and_logprobs(self):
        for result in [
            completion([("yes", -2)]),
            cast(Any, SimpleNamespace(choices=[])),
            cast(Any, SimpleNamespace(choices=[SimpleNamespace(logprobs=None)])),
        ]:
            with self.assertRaises(LLMResponseError):
                yes_probability(result)

    def test_combines_case_variants_and_handles_tiny_probabilities(self):
        self.assertAlmostEqual(
            yes_probability(
                completion(
                    [("yes", -1000), ("Yes", -1000), ("no", -1000)], logprob=-1000
                )
            ),
            2 / 3,
        )

    def scorer(self):
        scorer = BinaryLLMJudge(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(judge_model="local-judge"),
        )
        scorer.prompts = [Prompt(system="", user="one"), Prompt(system="", user="two")]
        scorer.client = Mock()
        return scorer

    def test_scores_probabilities_and_empty_responses_without_request(self):
        scorer = self.scorer()
        ctx = Mock()
        ctx.get_responses.return_value = ["", "answer"]
        scorer.client.chat.completions.create.return_value = completion(
            [("yes", -2), ("no", -2)]
        )
        self.assertEqual(scorer.get_score(cast(Any, ctx)).value, 0.75)
        scorer.client.chat.completions.create.assert_called_once()
        kwargs = scorer.client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            (kwargs["max_tokens"], kwargs["temperature"], kwargs["top_logprobs"]),
            (1, 0, 20),
        )
        self.assertFalse(scorer.reproducible)

    def test_provider_failure_never_yields_partial_score(self):
        scorer = self.scorer()
        ctx = Mock()
        ctx.get_responses.return_value = ["answer", "answer"]
        scorer.client.chat.completions.create.side_effect = RuntimeError(
            "provider failed"
        )
        with self.assertRaisesRegex(RuntimeError, "provider failed"):
            scorer.get_score(cast(Any, ctx))
