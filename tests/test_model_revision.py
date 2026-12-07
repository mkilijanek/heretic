# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""Every source lookup must use the model revision that was selected for loading."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from heretic import model as model_module
from heretic import utils
from heretic.config import Settings

FULL_HASH = "b" * 40


class ArchitectureRevisionTests(unittest.TestCase):
    def test_selected_revision_controls_architecture(self) -> None:
        revision = "a" * 40

        def config_for_ref(model: str, **kwargs: Any) -> tuple[dict, dict]:
            if kwargs.get("revision") == revision:
                return {"vision_config": {}}, {}
            return {}, {}

        with patch.object(
            model_module.PretrainedConfig, "get_config_dict", side_effect=config_for_ref
        ) as lookup:
            selected = model_module.get_model_class("org/base", revision=revision)

        self.assertIs(selected, model_module.AutoModelForImageTextToText)
        lookup.assert_called_once_with("org/base", revision=revision)


class ReproductionRevisionTests(unittest.TestCase):
    def create_folder(self, directory: Path, revision: str | None) -> tuple[Any, ...]:
        settings = Settings.model_construct(model="org/base", model_commit=revision)
        trial = SimpleNamespace(user_attrs={"parameters": {}, "scores": []})
        checkpoint = directory / "study.jsonl"
        checkpoint.write_text("study evidence\n")
        version_info = SimpleNamespace(
            version="test", is_standard_pypi=True, metadata={}
        )

        with ExitStack() as patches:
            lookup = patches.enter_context(
                patch.object(
                    utils.huggingface_hub,
                    "model_info",
                    return_value=SimpleNamespace(sha=FULL_HASH),
                )
            )
            for name, value in [
                ("generate_requirements_txt", ""),
                ("generate_config_toml", ""),
                ("generate_reproduce_readme", ""),
                ("get_requirements_dict", {}),
                ("get_heretic_version_info", version_info),
            ]:
                patches.enter_context(patch.object(utils, name, return_value=value))

            utils.create_reproduce_folder(
                directory / "export",
                settings,
                [],
                checkpoint,
                cast(Any, trial),
                {},
                False,
            )

        manifest = json.loads(
            (directory / "export" / "reproduce" / "reproduce.json").read_text()
        )
        return settings, manifest, lookup

    def test_selected_revision_is_resolved_not_replaced_by_head(self) -> None:
        # A branch or tag must be recorded as the immutable commit it points to,
        # and that commit must be looked up at the selected revision, not HEAD.
        for revision in ["release-2026", "a" * 40]:
            with self.subTest(revision=revision):
                with tempfile.TemporaryDirectory() as directory:
                    settings, manifest, lookup = self.create_folder(
                        Path(directory), revision
                    )
                lookup.assert_called_once_with("org/base", revision=revision)
                self.assertEqual(settings.model_commit, FULL_HASH)
                self.assertEqual(manifest["settings"]["model_commit"], FULL_HASH)

    def test_unselected_revision_records_head(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings, manifest, lookup = self.create_folder(Path(directory), None)
        lookup.assert_called_once_with("org/base", revision=None)
        self.assertEqual(manifest["settings"]["model_commit"], FULL_HASH)


class ModelCardRevisionTests(unittest.TestCase):
    def create_card(self, revision: str | None) -> tuple[Any, ...]:
        settings = Settings.model_construct(
            model="org/base", model_commit=revision, upload_tags=["heretic"]
        )
        with tempfile.TemporaryDirectory() as directory:
            readme = Path(directory) / "README.md"
            readme.write_text("---\nlicense: mit\n---\nSelected revision\n")
            with (
                patch.object(
                    utils.huggingface_hub, "hf_hub_download", return_value=str(readme)
                ) as download,
                patch.object(
                    utils.huggingface_hub.ModelCard,
                    "load",
                    wraps=utils.huggingface_hub.ModelCard.load,
                ) as load,
                patch.object(utils, "get_readme_intro", return_value=""),
            ):
                if revision is None:
                    load.side_effect = lambda source: utils.huggingface_hub.ModelCard(
                        "HEAD card"
                    )
                card = utils.create_model_card(
                    settings, cast(Any, object()), cast(Any, object()), True
                )
        return card, download, load

    def test_card_comes_from_the_selected_revision(self) -> None:
        card, download, load = self.create_card("a" * 40)
        download.assert_called_once_with("org/base", "README.md", revision="a" * 40)
        assert card is not None
        self.assertIn("Selected revision", card.text)
        self.assertEqual(card.data.to_dict()["license"], "mit")

    def test_unselected_revision_loads_the_default_card(self) -> None:
        card, download, load = self.create_card(None)
        download.assert_not_called()
        load.assert_called_once_with("org/base")
        assert card is not None
        self.assertIn("HEAD card", card.text)


if __name__ == "__main__":
    unittest.main()
