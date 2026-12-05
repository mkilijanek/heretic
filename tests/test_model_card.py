# SPDX-License-Identifier: AGPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from huggingface_hub import ModelCard
from huggingface_hub.errors import EntryNotFoundError

from heretic.config import Settings
from heretic.utils import create_model_card


class ModelCardTests(unittest.TestCase):
    def test_preserves_metadata_configured_tags_and_adapter_identity(self):
        settings = Settings.model_construct(
            model="owner/base", upload_tags=["custom", "heretic"]
        )
        original = ModelCard(
            "---\nlicense: apache-2.0\ntags: [existing]\n---\nBase description"
        )
        with (
            patch(
                "heretic.utils.huggingface_hub.ModelCard.load", return_value=original
            ),
            patch("heretic.utils.get_readme_intro", return_value="Run metrics\n"),
        ):
            card = create_model_card(
                settings,
                cast(Any, object()),
                cast(Any, object()),
                True,
                is_adapter=True,
            )
        assert card is not None
        self.assertEqual(card.data.to_dict()["license"], "apache-2.0")
        self.assertEqual(card.data.to_dict()["base_model"], "owner/base")
        self.assertEqual(card.data.to_dict()["library_name"], "peft")
        self.assertEqual(
            card.data.to_dict()["tags"],
            ["existing", "heretic", "custom", "reproducible", "lora"],
        )
        self.assertIn("Base description", card.text)
        self.assertIn("Run metrics", card.text)

    def test_missing_local_card_skips_unless_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.model_construct(model=directory, upload_tags=[])
            self.assertIsNone(
                create_model_card(settings, cast(Any, object()), cast(Any, object()))
            )
            with patch("heretic.utils.get_readme_intro", return_value="Run metrics\n"):
                card = create_model_card(
                    settings,
                    cast(Any, object()),
                    cast(Any, object()),
                    allow_missing_source=True,
                )
            assert card is not None
            path = Path(directory) / "README.md"
            card.save(path)
            self.assertIn("Run metrics", path.read_text())
            self.assertNotIn(directory, path.read_text())

    def test_hub_card_without_readme_is_treated_as_missing(self):
        settings = Settings.model_construct(model="owner/base", upload_tags=[])
        error = EntryNotFoundError("no README")
        with patch("heretic.utils.huggingface_hub.ModelCard.load", side_effect=error):
            self.assertIsNone(
                create_model_card(settings, cast(Any, object()), cast(Any, object()))
            )

    def test_hub_errors_are_not_swallowed(self):
        settings = Settings.model_construct(model="owner/base", upload_tags=[])
        for error in (OSError("network down"), RuntimeError("401")):
            with patch(
                "heretic.utils.huggingface_hub.ModelCard.load", side_effect=error
            ):
                with self.assertRaises(type(error)):
                    create_model_card(
                        settings,
                        cast(Any, object()),
                        cast(Any, object()),
                        allow_missing_source=True,
                    )

    def test_existing_tags_are_not_duplicated(self):
        settings = Settings.model_construct(model="owner/base", upload_tags=["custom"])
        original = ModelCard("---\ntags: [heretic, custom]\n---\nBody")
        with (
            patch(
                "heretic.utils.huggingface_hub.ModelCard.load", return_value=original
            ),
            patch("heretic.utils.get_readme_intro", return_value="Intro\n") as intro,
        ):
            modifier, trial = cast(Any, object()), cast(Any, object())
            card = create_model_card(settings, modifier, trial, False)
        assert card is not None
        self.assertEqual(card.data.to_dict()["tags"], ["heretic", "custom"])
        intro.assert_called_once_with(settings, modifier, trial, False)

    def test_gguf_source_keeps_its_base_model_and_drops_gguf_identity(self):
        settings = Settings.model_construct(
            model="owner/base-GGUF", gguf_file="base.Q4_K_M.gguf", upload_tags=[]
        )
        original = ModelCard(
            "---\nbase_model: owner/original\nlibrary_name: gguf\n"
            "tags: [gguf, existing]\n---\nBody"
        )
        with (
            patch(
                "heretic.utils.huggingface_hub.ModelCard.load", return_value=original
            ),
            patch("heretic.utils.get_readme_intro", return_value="Run metrics\n"),
        ):
            card = create_model_card(settings, cast(Any, object()), cast(Any, object()))
        assert card is not None
        data = card.data.to_dict()
        self.assertEqual(data["base_model"], "owner/original")
        self.assertNotIn("library_name", data)
        self.assertNotIn("gguf", data["tags"])
        self.assertIn("heretic", data["tags"])
