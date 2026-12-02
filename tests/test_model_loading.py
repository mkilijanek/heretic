# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
import weakref
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch

from heretic.config import QuantizationMethod
from heretic.model import Model


class ModelLoadingTests(unittest.TestCase):
    def test_failed_warmup_does_not_keep_previous_model_alive(self):
        model = self.model()
        references = []

        class Loaded:
            dtype = torch.float16

        def load(*args, **kwargs):
            if references:
                self.assertIsNone(references[0]())
            loaded = Loaded()
            references.append(weakref.ref(loaded))
            return loaded

        def generate(*args, **kwargs):
            loaded = model.model
            if len(references) == 1:
                self.assertIs(loaded, references[0]())
                raise RuntimeError("failed warmup")

        loader = Mock()
        loader.from_pretrained.side_effect = load
        model.generate = Mock(side_effect=generate)
        with (
            patch("heretic.model.get_model_class", return_value=loader),
            patch("heretic.model.empty_cache"),
        ):
            model._load_model_with_dtype_fallback()
        self.assertEqual(len(references), 2)

    def model(self):
        model = Model.__new__(Model)
        model.settings = cast(
            Any,
            SimpleNamespace(
                model="fake/model",
                dtypes=["auto", "float16"],
                device_map=None,
                system_prompt="",
                quantization=QuantizationMethod.NONE,
            ),
        )
        model.max_memory = None
        model.revision_kwargs = {}
        model.trusted_models = set()
        model.model = None
        model._get_quantization_config = Mock(return_value=None)
        model.generate = Mock()
        return model

    def test_precision_specific_unsupported_error_retries(self):
        model = self.model()
        loader = Mock()
        loaded = SimpleNamespace(dtype=torch.float16)
        loader.from_pretrained.side_effect = [
            RuntimeError("bfloat16 kernel not supported"),
            loaded,
        ]
        with (
            patch("heretic.model.get_model_class", return_value=loader),
            patch("heretic.model.empty_cache"),
        ):
            model._load_model_with_dtype_fallback()
        self.assertIs(model.model, loaded)
        self.assertEqual(loader.from_pretrained.call_count, 2)
        self.assertNotIn("use_cache", model.generate.call_args.kwargs)

    def test_import_error_stops_and_keeps_cause(self):
        model = self.model()
        error = ModuleNotFoundError("missing mamba_ssm")
        loader = Mock()
        loader.from_pretrained.side_effect = error
        with (
            patch("heretic.model.get_model_class", return_value=loader),
            patch("heretic.model.empty_cache") as clear,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "auto: missing mamba_ssm"
            ) as raised:
                model._load_model_with_dtype_fallback()
        self.assertIs(raised.exception.__cause__, error)
        loader.from_pretrained.assert_called_once()
        clear.assert_called_once()

    def test_exhaustion_lists_each_attempt(self):
        model = self.model()
        loader = Mock()
        loader.from_pretrained.side_effect = [
            ValueError("first failure"),
            RuntimeError("second failure"),
        ]
        with (
            patch("heretic.model.get_model_class", return_value=loader),
            patch("heretic.model.empty_cache"),
        ):
            with self.assertRaises(RuntimeError) as raised:
                model._load_model_with_dtype_fallback()
        self.assertIn("auto: first failure", str(raised.exception))
        self.assertIn("float16: second failure", str(raised.exception))
