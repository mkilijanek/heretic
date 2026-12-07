# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model, classify_dtype_load_error, dtype_load_error_hint


def make_settings(dtypes: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        dtypes=dtypes,
        model="test-model",
        model_commit=None,
        max_memory=None,
        device_map=None,
        system_prompt="",
        quantization=QuantizationMethod.NONE,
        gguf_file=None,
        merged_trial_evaluation=False,
    )


class DtypeFallbackTests(unittest.TestCase):
    def test_classifies_non_retryable_and_retryable_errors(self) -> None:
        self.assertEqual(
            classify_dtype_load_error(ModuleNotFoundError("mamba_ssm")),
            "non-retryable",
        )
        self.assertEqual(
            classify_dtype_load_error(
                ValueError("Unrecognized configuration class LlavaConfig")
            ),
            "non-retryable",
        )
        self.assertEqual(
            classify_dtype_load_error(
                AttributeError("module 'torch' has no attribute 'fp8'")
            ),
            "non-retryable",
        )
        self.assertEqual(
            classify_dtype_load_error(RuntimeError("CUDA out of memory")),
            "retryable",
        )

    def test_dtype_specific_errors_stay_retryable(self) -> None:
        # These failures depend on the dtype, so the next dtype may succeed.
        for message in (
            "bfloat16 is not supported on this GPU",
            "Unsupported dtype for this operation: BFloat16",
            "'Tensor' object has no attribute 'to_bfloat16'",
            "Flash Attention 2 is not supported with float32",
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    classify_dtype_load_error(RuntimeError(message)), "retryable"
                )

    def test_unrecognized_architecture_is_non_retryable(self) -> None:
        self.assertEqual(
            classify_dtype_load_error(
                ValueError(
                    "The checkpoint you are trying to load has model type `foo` "
                    "but Transformers does not recognize this architecture."
                )
            ),
            "non-retryable",
        )

    def test_quantized_cpu_dispatch_is_non_retryable_with_hint(self) -> None:
        # Message raised by Transformers' bitsandbytes quantizer (upstream #527).
        error = ValueError(
            "Some modules are dispatched on the CPU or the disk. Make sure you have "
            "enough GPU RAM to fit the quantized model."
        )
        self.assertEqual(classify_dtype_load_error(error), "non-retryable")
        hint = dtype_load_error_hint(error)
        assert hint is not None
        self.assertIn("offload", hint)

    def test_incompatible_remote_code_import_has_hint(self) -> None:
        # Remote code written for an older Transformers (upstream #529).
        error = ImportError(
            "cannot import name 'NEED_SETUP_CACHE_CLASSES_MAPPING' from "
            "'transformers.generation.utils'"
        )
        self.assertEqual(classify_dtype_load_error(error), "non-retryable")
        hint = dtype_load_error_hint(error)
        assert hint is not None
        self.assertIn("older Transformers", hint)

    def test_unrelated_errors_have_no_hint(self) -> None:
        self.assertIsNone(dtype_load_error_hint(RuntimeError("CUDA out of memory")))
        self.assertIsNone(
            dtype_load_error_hint(ModuleNotFoundError("No module named 'mamba_ssm'"))
        )

    def test_final_error_includes_hint(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        model_class.from_pretrained.side_effect = ValueError(
            "Some modules are dispatched on the CPU or the disk."
        )

        with (
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache"),
        ):
            with self.assertRaisesRegex(Exception, "offload .* is not supported"):
                Model(cast(Settings, make_settings(["auto", "float16"])))

        model_class.from_pretrained.assert_called_once()

    def test_stops_after_non_retryable_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        model_class.from_pretrained.side_effect = [
            ModuleNotFoundError("No module named 'mamba_ssm'"),
            SimpleNamespace(dtype=torch.float16),
        ]

        with (
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache") as empty_cache,
        ):
            with self.assertRaisesRegex(Exception, r"auto \[non-retryable\]"):
                Model(cast(Settings, make_settings(["auto", "float16"])))

        model_class.from_pretrained.assert_called_once()
        empty_cache.assert_called_once()

    def test_stops_and_explains_for_unsupported_prequantized_checkpoint(
        self,
    ) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        model_class.from_pretrained.side_effect = ValueError(
            "Loading pre-quantized NVFP4 checkpoints is not supported yet."
        )
        config = {"quantization_config": {"quant_method": "nvfp4"}}

        with (
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache"),
            patch(
                "heretic.model.PretrainedConfig.get_config_dict",
                return_value=(config, {}),
            ),
        ):
            with self.assertRaisesRegex(
                Exception,
                r"(?s)auto \[non-retryable\].*quant_method: 'nvfp4'.*unquantized",
            ):
                Model(cast(Settings, make_settings(["auto", "float16"])))

        # Another dtype can't change the checkpoint's format.
        model_class.from_pretrained.assert_called_once()

    def test_retries_after_retryable_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        loaded_model = SimpleNamespace(dtype=torch.float16, named_parameters=list)
        model_class.from_pretrained.side_effect = [
            RuntimeError("CUDA out of memory"),
            loaded_model,
        ]

        with (
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache") as empty_cache,
            patch.object(Model, "generate"),
            patch.object(Model, "apply_lora"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(cast(Settings, make_settings(["auto", "float16"])))

        self.assertIs(model.model, loaded_model)
        self.assertEqual(empty_cache.call_count, 1)
        self.assertEqual(
            [
                call.kwargs["dtype"]
                for call in model_class.from_pretrained.call_args_list
            ],
            ["auto", "float16"],
        )


if __name__ == "__main__":
    unittest.main()
