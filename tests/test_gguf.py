# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from unittest.mock import patch

from transformers import GgufConfig

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model, get_model_class


class GGUFTests(unittest.TestCase):
    def test_architecture_read_uses_the_pinned_gguf_revision(self):
        with patch(
            "heretic.model.PretrainedConfig.get_config_dict", return_value=({}, {})
        ) as read:
            get_model_class("owner/base", gguf_file="old-name.gguf", revision="pinned")
        read.assert_called_once_with(
            "owner/base", gguf_file="old-name.gguf", revision="pinned"
        )

    def model(self, filename="explicit.gguf", quantization=QuantizationMethod.NONE):
        model = Model.__new__(Model)
        model.settings = Settings.model_construct(
            model="owner/base", gguf_file=filename, quantization=quantization
        )
        model.revision_kwargs = {"revision": "pinned"}
        model._bind_checkpoint()
        return model

    def test_explicit_file_and_revision_pass_to_both_loaders(self):
        model = self.model()
        self.assertEqual(model._gguf_file_kwargs(), {"gguf_file": "explicit.gguf"})
        kwargs = model._model_load_kwargs("auto")
        self.assertEqual(kwargs["gguf_file"], "explicit.gguf")
        self.assertEqual(kwargs["revision"], "pinned")
        self.assertIsInstance(kwargs["quantization_config"], GgufConfig)
        self.assertTrue(kwargs["quantization_config"].dequantize)

    def test_normal_checkpoint_does_not_gain_gguf_arguments(self):
        model = self.model(None)
        self.assertEqual(model._model_load_kwargs("float32"), {"revision": "pinned"})

    def test_rejects_conflicting_quantization(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self.model(quantization=QuantizationMethod.BNB_4BIT)

    def test_rebind_does_not_reuse_previous_gguf_file(self):
        model = self.model()
        model.settings.gguf_file = None
        model.settings.model = "other/model"
        model._bind_checkpoint()
        self.assertEqual(model.pretrained_model_id, "other/model")
        self.assertEqual(model._gguf_file_kwargs(), {})

    def test_rejects_sharded_file_with_clear_message(self):
        with self.assertRaisesRegex(ValueError, "shard of a multi-file GGUF"):
            self.model("model-00001-of-00003.gguf")

    def test_unchanged_settings_do_not_rebind_or_warn_again(self):
        model = self.model()
        with patch("heretic.model.print") as printed:
            model._bind_checkpoint()
            model._bind_checkpoint()
        printed.assert_not_called()

    def test_changed_settings_rebind_and_warn_once(self):
        model = self.model()
        model.settings.gguf_file = "other.gguf"
        with patch("heretic.model.print") as printed:
            model._bind_checkpoint()
            model._bind_checkpoint()
        self.assertEqual(model.gguf_file, "other.gguf")
        printed.assert_called_once()

    def test_default_upload_name_for_gguf_repositories(self):
        from heretic.main import default_upload_name

        settings = Settings.model_construct(
            model="owner/Foo-7B-GGUF", gguf_file="a.gguf"
        )
        self.assertEqual(default_upload_name(settings), "Foo-7B-heretic")
        settings = Settings.model_construct(model="/models/dir", gguf_file="a.gguf")
        self.assertEqual(default_upload_name(settings), "dir-heretic")
        settings = Settings.model_construct(model="owner/Foo", gguf_file=None)
        self.assertEqual(default_upload_name(settings), "Foo-heretic")
