# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import optuna
from pydantic import ValidationError

from heretic.modifier import ParameterRange
from heretic.modifiers import abliteration, ara

optuna.logging.set_verbosity(optuna.logging.WARNING)

LAYERS = 12
COMPONENTS = ["attn.o_proj", "mlp.down_proj"]


def _context() -> Any:
    model = SimpleNamespace(
        get_layers=lambda: [None] * LAYERS,
        get_modifiable_components=lambda: COMPONENTS,
    )
    return SimpleNamespace(get_model=lambda: model)


def _ara(**ranges: dict[str, Any]) -> Any:
    modifier = cast(Any, ara.ARA.__new__(ara.ARA))
    modifier.settings = ara.Settings(parameter_ranges=ranges)
    modifier.good_prompt_count = 8
    modifier.bad_prompt_count = 10
    return modifier


def _abliteration(**ranges: dict[str, Any]) -> Any:
    modifier = cast(Any, abliteration.Abliteration.__new__(abliteration.Abliteration))
    modifier.settings = abliteration.Settings(parameter_ranges=ranges)
    return modifier


def _distributions(modifier: Any) -> dict[str, Any]:
    trial = optuna.create_study().ask()
    modifier.suggest_parameters(_context(), trial)
    modifier.check_parameter_ranges()
    return trial.distributions


class ParameterRangeTests(unittest.TestCase):
    def test_defaults_are_unchanged_without_overrides(self) -> None:
        distributions = _distributions(_ara())
        self.assertEqual(
            (distributions["neighbor_count"].low, distributions["neighbor_count"].high),
            (1, 8),
        )
        steer = distributions["steer_bad_behavior_weight"]
        self.assertEqual((steer.low, steer.high, steer.log), (0.0001, 1.0, True))

    def test_numeric_overrides_replace_the_given_bounds(self) -> None:
        distributions = _distributions(
            _ara(
                steer_bad_behavior_weight={"low": 0.01, "high": 0.5},
                preserve_good_behavior_weight={"high": 2.0},
                neighbor_count={"low": 5, "high": 5},
            )
        )
        steer = distributions["steer_bad_behavior_weight"]
        self.assertEqual((steer.low, steer.high, steer.log), (0.01, 0.5, True))
        preserve = distributions["preserve_good_behavior_weight"]
        self.assertEqual((preserve.low, preserve.high), (0.0, 2.0))
        neighbors = distributions["neighbor_count"]
        self.assertEqual((neighbors.low, neighbors.high), (5, 5))

    def test_overrides_cannot_leave_the_supported_values(self) -> None:
        cases = {
            # More neighbors than good prompts.
            "neighbor_count": {"high": 9},
            # Would let the start and end layer ranges overlap.
            "start_layer_index": {"high": LAYERS // 2 + 1},
            "end_layer_index": {"low": 0},
            "overcorrect_relative_weight": {"low": 1.0, "high": 0.5},
            # Log scale.
            "steer_bad_behavior_weight": {"low": 0.0},
        }
        for name, override in cases.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    _distributions(_ara(**{name: override}))

    def test_integer_parameters_need_whole_bounds(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole numbers"):
            _distributions(_ara(neighbor_count={"low": 1.5}))

    def test_unknown_parameter_names_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError, r"no parameters named \['neighbour_count'\]"
        ):
            _distributions(_ara(neighbour_count={"low": 2}))

    def test_categorical_and_component_parameters(self) -> None:
        distributions = _distributions(
            _abliteration(
                direction_scope={"choices": ["global"]},
                **{"mlp.down_proj.max_weight": {"low": 0, "high": 0}},
            )
        )
        self.assertEqual(distributions["direction_scope"].choices, ("global",))
        disabled = distributions["mlp.down_proj.max_weight"]
        self.assertEqual((disabled.low, disabled.high), (0.0, 0.0))
        # Other components keep their defaults.
        self.assertEqual(distributions["attn.o_proj.max_weight"].low, 0.8)

    def test_kind_mismatches_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "subset"):
            _distributions(_abliteration(direction_scope={"choices": ["everywhere"]}))
        with self.assertRaisesRegex(ValueError, "categorical"):
            _distributions(_abliteration(direction_scope={"low": 0}))
        with self.assertRaisesRegex(ValueError, "numeric"):
            _distributions(_abliteration(direction_index={"choices": ["global"]}))
        with self.assertRaisesRegex(ValueError, "min_weight_distance"):
            _distributions(
                _abliteration(**{"attn.o_proj.min_weight_distance": {"low": 0}})
            )

    def test_range_entries_need_exactly_one_kind(self) -> None:
        with self.assertRaises(ValidationError):
            ParameterRange()
        with self.assertRaises(ValidationError):
            ParameterRange(low=1, choices=["a"])
        with self.assertRaises(ValidationError):
            ParameterRange.model_validate({"lo": 1})


if __name__ == "__main__":
    unittest.main()
