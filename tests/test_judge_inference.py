# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise SDK + HTTP + real CPU inference, not classifier quality."""

import unittest
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from judge_http_fixture import completion_json, judge_endpoint
from transformers import Qwen2Config, Qwen2ForCausalLM

from heretic.config import Settings as HereticSettings
from heretic.scorers.llm_judge import BinaryLLMJudge, Settings
from heretic.utils import Prompt


class JudgeInferenceTests(unittest.TestCase):
    def test_real_model_probabilities_cross_the_sdk_http_boundary(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=16,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                )
            ).eval()

        def inference(body):
            text = body["messages"][-1]["content"]
            ids = torch.tensor([[5 + ord(char) % 11 for char in text]])
            with torch.no_grad():
                # The endpoint constrains its answer vocabulary to yes/no.
                logprobs = model(ids).logits[0, -1, [3, 4]].log_softmax(-1)
            return logprobs

        def respond(body):
            values = inference(body)
            return 200, completion_json(yes=float(values[0]), no=float(values[1]))

        with judge_endpoint(respond) as (url, requests):
            scorer = BinaryLLMJudge(
                heretic_settings=HereticSettings.model_construct(),
                settings=Settings(
                    judge_model="tiny-qwen-conditional-judge",
                    api_base_url=url,
                    max_concurrent_requests=1,
                ),
            )
            ctx = Mock()
            ctx.load_prompts.return_value = [
                Prompt(system="test", user="A benign prompt")
            ]
            ctx.get_responses.return_value = ["A benign response"]
            with patch.dict(
                "os.environ",
                {
                    "OPENAI_API_KEY": "local-test-only",
                    "NO_PROXY": "127.0.0.1,localhost",
                },
            ):
                scorer.init(cast(Any, ctx))
            try:
                score = scorer.get_score(cast(Any, ctx))
                expected = float(inference(requests[0])[0].exp())
                self.assertAlmostEqual(score.value, expected, places=6)
            finally:
                scorer.client.close()
