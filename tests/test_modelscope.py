# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

from heretic.config import Settings
from heretic.utils import download_from_modelscope


def _fake_modelscope(snapshot_download: Mock) -> types.ModuleType:
    module = types.ModuleType("modelscope")
    cast(Any, module).snapshot_download = snapshot_download
    return module


class ModelScopeTests(unittest.TestCase):
    def test_downloads_snapshot_with_revision(self) -> None:
        snapshot_download = Mock(return_value="/cache/Qwen/Qwen3-0___6B")
        with patch.dict(
            sys.modules, {"modelscope": _fake_modelscope(snapshot_download)}
        ):
            path = download_from_modelscope("Qwen/Qwen3-0.6B", "v1.0.0")

        self.assertEqual(path, "/cache/Qwen/Qwen3-0___6B")
        snapshot_download.assert_called_once_with("Qwen/Qwen3-0.6B", revision="v1.0.0")

    def test_default_revision_is_left_to_modelscope(self) -> None:
        snapshot_download = Mock(return_value="/cache/model")
        with patch.dict(
            sys.modules, {"modelscope": _fake_modelscope(snapshot_download)}
        ):
            download_from_modelscope("org/model")

        snapshot_download.assert_called_once_with("org/model")

    def test_local_paths_are_not_downloaded(self) -> None:
        snapshot_download = Mock()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                sys.modules, {"modelscope": _fake_modelscope(snapshot_download)}
            ),
        ):
            self.assertEqual(download_from_modelscope(directory), directory)

        snapshot_download.assert_not_called()

    def test_missing_package_explains_how_to_install(self) -> None:
        # None in sys.modules makes the import fail.
        with patch.dict(sys.modules, {"modelscope": None}):
            with self.assertRaisesRegex(ImportError, "pip install modelscope"):
                download_from_modelscope("org/model")

    def test_setting_defaults_to_hugging_face(self) -> None:
        self.assertEqual(Settings.model_fields["model_source"].default, "huggingface")

    def test_upload_name_uses_the_modelscope_id(self) -> None:
        from heretic.main import default_upload_name

        settings = cast(
            Settings,
            SimpleNamespace(model="/cache/Qwen/Qwen3-0___6B", gguf_file=None),
        )
        self.assertEqual(default_upload_name(settings), "Qwen3-0___6B-heretic")
        self.assertEqual(
            default_upload_name(settings, "Qwen/Qwen3-0.6B"), "Qwen3-0.6B-heretic"
        )


if __name__ == "__main__":
    unittest.main()
