# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import Any

import optuna
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import TPESampler
from optuna.trial import Trial

from heretic.llm_sampler import LLMSampler, coerce, parse_proposal

optuna.logging.set_verbosity(optuna.logging.WARNING)


class FakeClient:
    def __init__(self, replies: list[Any]):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def objective(trial: Trial) -> tuple[float, float]:
    # Like ARA's layer range: the second parameter's range depends on the first.
    start = trial.suggest_int("start_layer_index", 0, 10)
    end = trial.suggest_int("end_layer_index", start, 12)
    weight = trial.suggest_float("weight", 1e-3, 1.0, log=True)
    scope = trial.suggest_categorical("scope", ["global", "per layer"])
    return float(end - start) + weight, float(scope == "global")


def run(replies: list[Any], n_trials: int, n_startup_trials: int = 3):
    client = FakeClient(replies)
    sampler = LLMSampler(
        client,
        fallback=TPESampler(n_startup_trials=n_startup_trials, seed=0),
        n_startup_trials=n_startup_trials,
        objective_names=["Refusals", "KL divergence"],
        directions=["minimize", "minimize"],
        max_history=2,
    )
    study = optuna.create_study(
        sampler=sampler,
        directions=["minimize", "minimize"],
    )
    study.optimize(objective, n_trials=n_trials)
    return client, sampler, study


class LLMSamplerTests(unittest.TestCase):
    def test_startup_trials_do_not_ask_the_model(self) -> None:
        client, _, study = run([], n_trials=3)
        self.assertEqual(client.prompts, [])
        self.assertEqual(len(study.trials), 3)

    def test_proposals_decide_every_parameter(self) -> None:
        proposals = [
            '{"start_layer_index": 4, "end_layer_index": 9, "weight": 0.05, "scope": "per layer"}',
            # Prose and a code fence around the JSON object.
            'Next, a narrower range:\n```json\n{"start_layer_index": 6, "end_layer_index": 7, "weight": 0.5, "scope": "global"}\n```',
        ]
        client, sampler, study = run(proposals, n_trials=5)

        self.assertEqual(len(client.prompts), 2)
        self.assertEqual(
            study.trials[3].params,
            {
                "start_layer_index": 4,
                "end_layer_index": 9,
                "weight": 0.05,
                "scope": "per layer",
            },
        )
        self.assertEqual(study.trials[4].params["start_layer_index"], 6)
        self.assertEqual(study.trials[4].params["scope"], "global")
        self.assertEqual((sampler.accepted, sampler.rejected), (8, 0))

    def test_invalid_values_fall_back_to_the_fallback_sampler(self) -> None:
        # end_layer_index below start_layer_index, a weight out of range,
        # an unknown category, and no proposal for nothing else.
        proposal = '{"start_layer_index": 8, "end_layer_index": 3, "weight": 7, "scope": "all"}'
        _, sampler, study = run([proposal], n_trials=4)

        trial = study.trials[3]
        self.assertEqual(trial.params["start_layer_index"], 8)
        self.assertGreaterEqual(trial.params["end_layer_index"], 8)
        self.assertLessEqual(trial.params["weight"], 1.0)
        self.assertIn(trial.params["scope"], ["global", "per layer"])
        self.assertEqual((sampler.accepted, sampler.rejected), (1, 3))

    def test_failed_requests_and_unparsable_replies_do_not_stop_the_study(
        self,
    ) -> None:
        _, sampler, study = run(
            [TimeoutError("endpoint timed out"), "I suggest a smaller weight."],
            n_trials=5,
        )
        self.assertEqual(len(study.trials), 5)
        self.assertTrue(all(t.state.name == "COMPLETE" for t in study.trials))
        self.assertEqual((sampler.accepted, sampler.rejected), (0, 0))

    def test_prompt_describes_space_objectives_and_history(self) -> None:
        proposal = '{"start_layer_index": 1, "end_layer_index": 2, "weight": 0.1, "scope": "global"}'
        client, _, study = run([proposal] * 3, n_trials=6)

        prompt = client.prompts[-1]
        self.assertIn("- weight: number in [0.001, 1], log scale", prompt)
        self.assertIn('- scope: one of ["global", "per layer"]', prompt)
        self.assertIn("- start_layer_index: integer in [0, 10]", prompt)
        self.assertIn("- Refusals: minimize", prompt)
        self.assertIn("- KL divergence: minimize", prompt)
        # Five completed trials, two most recent shown, plus the best for each
        # objective if they are older.
        self.assertIn("Completed trials (5 in total", prompt)
        self.assertIn("- #4: ", prompt)
        self.assertIn("- #3: ", prompt)
        best_kl = min(study.trials[:5], key=lambda t: t.values[1])
        self.assertIn(f"- #{best_kl.number}: ", prompt)

    def test_parse_proposal_takes_the_last_json_object(self) -> None:
        self.assertEqual(
            parse_proposal('Not {"a": 1} but rather {"a": 2}.'),
            {"a": 2},
        )
        with self.assertRaises(ValueError):
            parse_proposal("no JSON here")

    def test_coerce_validates_against_the_distribution(self) -> None:
        integers = IntDistribution(2, 10, step=2)
        self.assertEqual(coerce(4.0, integers), 4)
        self.assertIsNone(coerce(5, integers))
        self.assertIsNone(coerce(4.5, integers))
        self.assertIsNone(coerce(True, integers))
        self.assertIsNone(coerce("4", integers))

        floats = FloatDistribution(0.0, 1.0, step=0.25)
        self.assertEqual(coerce(0.3, floats), 0.25)
        self.assertIsNone(coerce(float("nan"), FloatDistribution(0.0, 1.0)))
        self.assertIsNone(coerce(1.5, FloatDistribution(0.0, 1.0)))

        self.assertEqual(coerce("b", CategoricalDistribution(["a", "b"])), "b")
        self.assertIsNone(coerce("c", CategoricalDistribution(["a", "b"])))


if __name__ == "__main__":
    unittest.main()
