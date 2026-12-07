# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch

from heretic.model import Model, is_out_of_memory_error
from heretic.utils import Prompt


class AdaptiveBatchingTests(unittest.TestCase):
    def model(self):
        model = Model.__new__(Model)
        model.settings = cast(
            Any, SimpleNamespace(batch_size=4, max_batch_size=100, reproduce=None)
        )
        model._batch_sizes = {}
        return model

    def prompts(self):
        return [Prompt(system="", user=str(i)) for i in range(7)]

    def test_halves_and_retries_only_failed_batch_in_order(self):
        model = self.model()
        calls = []

        def fn(batch):
            calls.append([p.user for p in batch])
            if len(batch) > 2:
                raise torch.OutOfMemoryError()
            return [p.user for p in batch]

        with patch("heretic.model.empty_cache") as clear:
            actual = [
                x
                for batch in model._batched(self.prompts(), "responses", fn)
                for x in batch
            ]
        self.assertEqual(actual, list(map(str, range(7))))
        self.assertEqual(
            calls, [["0", "1", "2", "3"], ["0", "1"], ["2", "3"], ["4", "5"], ["6"]]
        )
        clear.assert_called_once()
        self.assertEqual(model._batch_sizes, {"responses": 2})
        self.assertTrue(model.has_adapted_batch_sizes)

    def test_reproduction_fails_instead_of_changing_numerical_grouping(self):
        model = self.model()
        model.settings.reproduce = "reproduce.json"
        calls = []

        def fn(batch):
            calls.append(len(batch))
            raise torch.OutOfMemoryError()

        with self.assertRaisesRegex(RuntimeError, "during reproduction"):
            list(model._batched(self.prompts(), "responses", fn))
        self.assertEqual(calls, [4])
        self.assertFalse(model.has_adapted_batch_sizes)

    def test_non_cuda_oom_and_independent_operation_limits(self):
        model = self.model()
        model._batch_sizes["responses"] = 1
        counts = []

        def fn(batch):
            counts.append(len(batch))
            if len(batch) > 2:
                raise RuntimeError("MPS backend out of memory")
            return batch

        with patch("heretic.model.empty_cache"):
            list(model._batched(self.prompts(), "logits", fn))
        self.assertEqual(counts[0], 4)
        self.assertEqual(model._batch_sizes, {"responses": 1, "logits": 2})

    def test_real_cpu_allocation_failure_reduces_the_batch(self):
        # The CPU allocator raises a plain RuntimeError ("can't allocate memory")
        # rather than torch.OutOfMemoryError when an allocation fails.
        model = self.model()
        counts = []

        def fn(batch):
            counts.append(len(batch))
            if len(batch) > 2:
                torch.empty(10**13)
            return batch

        with patch("heretic.model.empty_cache"):
            list(model._batched(self.prompts(), "residuals", fn))
        self.assertEqual(counts[:2], [4, 2])
        self.assertEqual(model._batch_sizes, {"residuals": 2})

    def test_out_of_memory_messages_of_other_backends(self):
        for message in [
            "CUDA out of memory. Tried to allocate 2.00 GiB",
            "MPS backend out of memory (MPS allocated: 9.00 GB)",
            "XPU out of memory.",
            (
                "[enforce fail at alloc_cpu.cpp:127] DefaultCPUAllocator: can't "
                "allocate memory: you tried to allocate 40000000000000 bytes"
            ),
            "Error code 12 (Cannot allocate memory)",
            "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)",
        ]:
            with self.subTest(message=message):
                self.assertTrue(is_out_of_memory_error(RuntimeError(message)))

        for message in ["invalid tensor shape", "CUDA error: device-side assert"]:
            with self.subTest(message=message):
                self.assertFalse(is_out_of_memory_error(RuntimeError(message)))

    def test_other_errors_and_single_prompt_oom_propagate(self):
        for error in [
            RuntimeError("invalid tensor shape"),
            MemoryError("out of memory"),
        ]:
            calls = []

            def fn(batch):
                calls.append(len(batch))
                raise error

            with patch("heretic.model.empty_cache"), self.assertRaises(type(error)):
                list(self.model()._batched(self.prompts()[:1], "responses", fn))
            self.assertEqual(calls, [1])

    def test_results_are_consumed_incrementally(self):
        calls = []

        def fn(batch):
            calls.append(len(batch))
            return batch

        iterator = self.model()._batched(self.prompts(), "residuals", fn)
        next(iterator)
        self.assertEqual(calls, [4])

    def test_empty_input_performs_no_calls(self):
        self.assertEqual(
            list(self.model()._batched([], "responses", lambda batch: self.fail())), []
        )

    def test_recovery_runs_outside_the_except_block(self):
        model = self.model()
        active_exceptions = []

        def fn(batch):
            active_exceptions.append(sys.exc_info()[0])
            if len(batch) > 2:
                raise torch.OutOfMemoryError()
            return batch

        def record_empty_cache():
            active_exceptions.append(sys.exc_info()[0])

        with patch("heretic.model.empty_cache", side_effect=record_empty_cache):
            list(model._batched(self.prompts(), "responses", fn))
        # Neither empty_cache() nor any retry may run while the failed
        # batch's traceback is still alive.
        self.assertEqual(set(active_exceptions), {None})

    def test_logits_residuals_mean_and_module_io_recover_from_oom(self):
        model = self.model()
        model.settings.reproduce = None
        seen = {"logits": [], "residuals": [], "module_io": []}

        def get_logits(batch):
            seen["logits"].append(len(batch))
            if len(batch) > 2:
                raise torch.OutOfMemoryError()
            return torch.ones(len(batch), 3)

        def get_residuals(batch, winsorization_quantile=None):
            seen["residuals"].append(len(batch))
            if len(batch) > 2:
                raise torch.OutOfMemoryError()
            return torch.ones(len(batch), 1, 3)

        def get_module_io(batch):
            seen["module_io"].append(len(batch))
            if len(batch) > 2:
                raise torch.OutOfMemoryError()
            return [{}]

        model.get_logits = get_logits
        model.get_residuals = get_residuals
        model.get_module_io = get_module_io
        model.get_layers = lambda: [object()]
        with patch("heretic.model.empty_cache"):
            logits = model.get_logits_batched(self.prompts())
            mean = model.get_residuals_mean(self.prompts())
            model.get_module_io_batched(self.prompts())
        self.assertEqual(logits.shape, (7, 3))
        self.assertTrue(torch.allclose(mean, torch.ones(1, 3, dtype=mean.dtype)))
        self.assertEqual(
            model._batch_sizes, {"logits": 2, "residuals": 2, "module_io": 2}
        )
        self.assertEqual(seen["logits"], [4, 2, 2, 2, 1])
