# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import os
import unittest
from pathlib import Path
from typing import Annotated
from unittest.mock import patch

from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, Settings
from heretic.modifiers.abliteration import Abliteration
from heretic.modifiers.ara import ARA
from heretic.modifiers.backward_restoration import BackwardRestoration
from heretic.modifiers.router_bias import RouterBias
from heretic.plugin import PLUGIN_TABLE_NAMESPACES, unknown_setting_keys
from heretic.scorers.benchmark_score import BenchmarkScore
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.llm_judge import BinaryLLMJudge
from heretic.scorers.response_length import ResponseLength

REPOSITORY = Path(__file__).resolve().parent.parent

PLUGINS = {
    plugin.__name__: plugin
    for plugin in [
        Abliteration,
        ARA,
        BackwardRestoration,
        BenchmarkScore,
        BERTClassifier,
        BinaryLLMJudge,
        KeywordRate,
        KLDivergence,
        ResponseLength,
        RouterBias,
    ]
}


class Inner(BaseModel):
    value: int = 0


class Example(BaseModel):
    count: int = 0
    prompts: DatasetSpecification | None = None
    ranges: dict[str, Inner] = {}
    annotated: Annotated[Inner, Field(description="x")] = Inner()


class UnknownSettingKeysTests(unittest.TestCase):
    def test_known_keys_are_accepted(self) -> None:
        raw = {
            "count": 1,
            "prompts": {"dataset": "d", "split": "train", "column": "text"},
            "ranges": {"anything": {"value": 1}},
            "annotated": {"value": 2},
        }
        self.assertEqual(unknown_setting_keys(Example, raw), [])

    def test_unknown_keys_are_found_at_any_depth(self) -> None:
        raw = {
            "cuont": 1,
            "prompts": [
                {"dataset": "d", "split": "train", "column": "text"},
                {"dataset": "d", "split": "train", "colum": "text"},
            ],
            "ranges": {"name": {"valeu": 1}},
            "annotated": {"extra": 2},
        }
        self.assertEqual(
            unknown_setting_keys(Example, raw),
            ["cuont", "prompts[1].colum", "ranges.name.valeu", "annotated.extra"],
        )

    def test_single_dataset_table(self) -> None:
        raw = {"prompts": {"dataset": "d", "split": "train", "colunm": "text"}}
        self.assertEqual(unknown_setting_keys(Example, raw), ["prompts.colunm"])


class ShippedConfigurationTests(unittest.TestCase):
    def load(self, path: Path) -> Settings:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        environment["HERETIC_CONFIG_FILE"] = str(path)
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("sys.argv", ["heretic"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return Settings(model="dummy")

    def test_shipped_configurations_have_no_unknown_settings(self) -> None:
        paths = sorted(REPOSITORY.glob("config*.toml")) + sorted(
            REPOSITORY.glob("tests/*/config.toml")
        )
        self.assertIn(REPOSITORY / "config.default.toml", paths)

        for path in paths:
            with self.subTest(config=path.name):
                extra = self.load(path).model_extra or {}
                self.assertEqual(
                    [key for key in extra if key not in PLUGIN_TABLE_NAMESPACES], []
                )
                for namespace in PLUGIN_TABLE_NAMESPACES:
                    for name, table in extra.get(namespace, {}).items():
                        plugin = PLUGINS[name.split("_")[0]]
                        settings_model = plugin.get_settings_model()
                        assert settings_model is not None
                        self.assertEqual(
                            unknown_setting_keys(settings_model, table),
                            [],
                            f"[{namespace}.{name}]",
                        )


if __name__ == "__main__":
    unittest.main()
