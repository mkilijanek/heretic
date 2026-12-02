# SPDX-License-Identifier: AGPL-3.0-or-later
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from huggingface_hub import ModelCard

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
        self.assertEqual(card.data.to_dict()["license"], "apache-2.0")
        self.assertEqual(card.data.to_dict()["base_model"], "owner/base")
        self.assertEqual(card.data.to_dict()["library_name"], "peft")
        self.assertEqual(
            card.data.to_dict()["tags"],
            ["existing", "heretic", "custom", "reproducible", "lora"],
        )
        self.assertIn("Base description", card.text)
        self.assertIn("Run metrics", card.text)

    def test_missing_local_card_still_produces_readme(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.model_construct(model=directory, upload_tags=[])
            with patch("heretic.utils.get_readme_intro", return_value="Run metrics\n"):
                card = create_model_card(
                    settings, cast(Any, object()), cast(Any, object())
                )
            path = Path(directory) / "README.md"
            card.save(path)
            self.assertIn("Run metrics", path.read_text())
            self.assertNotIn(directory, path.read_text())
