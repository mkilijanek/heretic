# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from typing import Any, cast
from unittest.mock import Mock

from heretic.config import Settings
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings


class EmptyPromptTests(unittest.TestCase):
    def test_scorers_fail_before_generation_for_empty_dataset(self):
        for cls, settings in (
            (KeywordRate, KeywordSettings()),
            (KLDivergence, KLSettings()),
        ):
            with self.subTest(scorer=cls.__name__):
                scorer = cls(
                    heretic_settings=Settings.model_construct(), settings=settings
                )
                ctx = Mock()
                ctx.load_prompts.return_value = []
                with self.assertRaisesRegex(ValueError, "at least one prompt"):
                    scorer.init(cast(Any, ctx))
                ctx.get_logits.assert_not_called()
                ctx.get_responses.assert_not_called()
