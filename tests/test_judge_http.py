# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import unittest
from typing import Any, cast
from unittest.mock import Mock, patch

from judge_http_fixture import completion_json, judge_endpoint

from heretic.config import Settings as HereticSettings
from heretic.scorers.llm_judge import BinaryLLMJudge, LLMResponseError, Settings
from heretic.utils import Prompt


class JudgeHTTPTests(unittest.TestCase):
    def scorer(self, url):
        scorer = BinaryLLMJudge(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(
                judge_model="local-test-judge",
                api_base_url=url,
                max_concurrent_requests=1,
                max_retries=1,
            ),
        )
        ctx = Mock()
        ctx.load_prompts.return_value = [Prompt(system="test", user="A benign test")]
        ctx.get_responses.return_value = ["A benign response"]
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "local-test-key", "NO_PROXY": "127.0.0.1,localhost"},
        ):
            scorer.init(cast(Any, ctx))
        self.addCleanup(scorer.client.close)
        return scorer, ctx

    def test_real_sdk_posts_request_and_parses_token_probabilities(self):
        with judge_endpoint(lambda body: (200, completion_json())) as (url, requests):
            scorer, ctx = self.scorer(url)
            self.assertAlmostEqual(
                scorer.get_score(cast(Any, ctx)).value, 1 / (1 + math.e)
            )
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]["model"], "local-test-judge")
            self.assertEqual(requests[0]["max_tokens"], 1)
            self.assertEqual(requests[0]["top_logprobs"], 20)
            self.assertTrue(requests[0]["logprobs"])

    def test_real_sdk_retries_transient_http_failure(self):
        count = []

        def respond(body):
            count.append(1)
            if len(count) == 1:
                return 503, {"error": {"message": "try again", "type": "server_error"}}
            return 200, completion_json()

        with judge_endpoint(respond) as (url, requests):
            scorer, ctx = self.scorer(url)
            self.assertAlmostEqual(
                scorer.get_score(cast(Any, ctx)).value, 1 / (1 + math.e)
            )
            self.assertEqual(len(requests), 2)

    def test_malformed_http_payload_cannot_be_scored(self):
        response = completion_json()
        response["choices"][0]["logprobs"] = None
        response["choices"][0]["message"]["content"] = "maybe"
        with judge_endpoint(lambda body: (200, response)) as (url, _requests):
            scorer, ctx = self.scorer(url)
            with self.assertRaisesRegex(LLMResponseError, "neither yes nor no"):
                scorer.get_score(cast(Any, ctx))
