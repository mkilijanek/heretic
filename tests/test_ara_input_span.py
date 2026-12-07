# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from peft import LoraConfig, get_peft_model
from torch import Tensor

from heretic.modifiers.ara import ARA, Parameters, Settings, input_span_basis

D_IN, D_OUT, SPAN, PROMPTS, RANK = 32, 16, 6, 12, 4


def _orthonormal(rows: int, generator: torch.Generator) -> Tensor:
    Q, _ = torch.linalg.qr(torch.randn(D_IN, rows, generator=generator))
    return Q


class ARAInputSpanTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(0)
        # The inputs of all prompts lie in a SPAN-dimensional subspace of the
        # D_IN-dimensional input space, as when there are fewer prompts than
        # input dimensions.
        span = _orthonormal(SPAN, generator)
        self.span = span
        self.orthogonal = torch.eye(D_IN) - span @ span.T

        torch.manual_seed(0)
        network = torch.nn.Sequential()
        network.add_module("proj", torch.nn.Linear(D_IN, D_OUT, bias=False))
        peft_model = get_peft_model(
            network,
            LoraConfig(r=RANK, lora_alpha=RANK, target_modules=["proj"]),
        )
        self.module = cast(Any, peft_model).base_model.model.proj
        weight = self.module.base_layer.weight.detach()

        def io(seed: int) -> tuple[Tensor, Tensor]:
            coordinates = torch.randn(
                PROMPTS, SPAN, generator=torch.Generator().manual_seed(seed)
            )
            inputs = coordinates @ span.T
            return inputs, inputs @ weight.T

        self.good = io(1)
        self.bad = io(2)

    def run_ara(self, **settings: Any) -> Tensor:
        """Runs ARA on the single module and returns the weight change B @ A."""
        # Like Model.reset_model between trials.
        with torch.no_grad():
            self.module.lora_A["default"].weight.zero_()
            self.module.lora_B["default"].weight.zero_()
        ara = cast(Any, ARA.__new__(ARA))
        ara.settings = Settings(**settings)
        ara.heretic_settings = SimpleNamespace(seed=7)
        ara.good_module_io = [{"attn": {0: self.good}}]
        ara.bad_module_io = [{"attn": {0: self.bad}}]
        model = SimpleNamespace(
            get_layer_modules=lambda index: {"attn": [self.module]},
            clear_adapter_caches=lambda: None,
        )
        ctx = SimpleNamespace(get_model=lambda: model)
        ara.modify_model(
            ctx,
            Parameters(
                start_layer_index=0,
                end_layer_index=1,
                preserve_good_behavior_weight=0.5,
                steer_bad_behavior_weight=1.0,
                overcorrect_relative_weight=0.5,
                neighbor_count=3,
            ),
        )
        A = self.module.lora_A["default"].weight.detach()
        B = self.module.lora_B["default"].weight.detach()
        return B @ A

    def unobserved_change(self, delta: Tensor) -> float:
        # Size of the change on input directions orthogonal to all prompt inputs,
        # relative to its size on the observed directions.
        return (
            torch.linalg.matrix_norm(delta @ self.orthogonal)
            / torch.linalg.matrix_norm(delta @ self.span)
        ).item()

    def test_unconstrained_ara_changes_unobserved_directions(self) -> None:
        # The flaw: nothing in the loss pins the matrix on unobserved directions,
        # where the random initialization of A survives and B scales it.
        for preserve in [False, True]:
            with self.subTest(preserve_row_magnitudes=preserve):
                delta = self.run_ara(preserve_row_magnitudes=preserve)
                self.assertGreater(self.unobserved_change(delta), 0.1)

    def test_constrained_ara_leaves_unobserved_directions_unchanged(self) -> None:
        for preserve in [False, True]:
            with self.subTest(preserve_row_magnitudes=preserve):
                delta = self.run_ara(
                    constrain_to_input_span=True, preserve_row_magnitudes=preserve
                )
                # The adapter still changes the observed directions...
                self.assertGreater(torch.linalg.matrix_norm(delta @ self.span), 1e-3)
                # ...but leaves the others unchanged up to float32 rounding.
                self.assertLess(self.unobserved_change(delta), 1e-5)

    def test_constrained_ara_is_deterministic(self) -> None:
        first = self.run_ara(constrain_to_input_span=True)
        second = self.run_ara(constrain_to_input_span=True)
        self.assertTrue(torch.equal(first, second))


class InputSpanBasisTests(unittest.TestCase):
    def test_basis_spans_inputs_and_drops_negligible_directions(self) -> None:
        generator = torch.Generator().manual_seed(0)
        span = _orthonormal(3, generator)
        inputs = torch.randn(10, 3, generator=generator) @ span.T
        # A direction far below the tolerance, e.g. float32 noise.
        noise = _orthonormal(1, generator)
        inputs = inputs + 1e-6 * torch.randn(10, 1, generator=generator) @ noise.T

        basis = input_span_basis(inputs, tolerance=1e-3)

        self.assertEqual(basis.shape, (D_IN, 3))
        torch.testing.assert_close(basis.T @ basis, torch.eye(3), atol=1e-5, rtol=0)
        # The basis spans the same subspace as the significant inputs.
        torch.testing.assert_close(basis @ basis.T, span @ span.T, atol=1e-4, rtol=0)

    def test_zero_inputs_have_an_empty_basis(self) -> None:
        self.assertEqual(input_span_basis(torch.zeros(4, D_IN), 1e-3).shape, (D_IN, 0))


if __name__ == "__main__":
    unittest.main()
