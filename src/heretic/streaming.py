# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Adapted from https://github.com/p-e-w/heretic/pull/503 by strangecreator.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import Module

from .model import Model, _select_final_token_activations
from .routed_experts import RoutedExpertIO, routed_expert_io_hook
from .utils import Prompt


def _map_tensors(value: Any, transform: Callable[[Tensor], Tensor]) -> Any:
    if isinstance(value, Tensor):
        return transform(value)
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, transform) for item in value)
    if isinstance(value, list):
        return [_map_tensors(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: _map_tensors(item, transform) for key, item in value.items()}
    if value is None or isinstance(
        value, (bool, int, float, str, torch.dtype, torch.device)
    ):
        return value
    raise ValueError(
        f"Streaming cannot replay a decoder layer argument of type "
        f"{type(value).__name__}; the layers must run statelessly with use_cache=False"
    )


@dataclass
class LayerCall:
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    positional_hidden: bool


@dataclass
class BoundaryBatch:
    # Hidden states entering the current layer, (prompt, position, component), on CPU.
    hidden: Tensor
    calls: list[LayerCall]


class LayerStream:
    """
    Replays the decoder layers one at a time over the prompts, so that the
    inputs of each projection reflect the edits made to earlier ones.

    The arguments of every layer call (attention masks, position embeddings
    etc.) are captured from a native forward pass, which preserves each
    architecture's calling conventions, including hybrid models whose layers
    receive different masks. Only the hidden states at the boundary of the
    current layer are kept, for all positions, on the CPU.

    Use: collect() a projection's I/O, edit the projection, collect() the next
    one, and advance() once all edits to the current layer are done.
    """

    def __init__(self, model: Model, prompt_groups: list[list[Prompt]]):
        self.model = model
        self.layers = model.get_layers()
        if any(
            parameter.device.type == "meta"
            for layer in self.layers
            for parameter in layer.parameters()
        ):
            raise ValueError("Streaming does not support disk-offloaded decoder layers")
        self.layer_index = 0
        self.batches: list[BoundaryBatch] = []
        model.model.eval()

        # The groups (e.g. good and bad prompts) are batched separately, using
        # the same batching as Model.get_module_io_batched, so that the first
        # layer's I/O matches the frozen I/O exactly.
        for prompts in prompt_groups:
            self.batches.extend(model._batched(prompts, "module_io", self._capture))

    def _capture(self, batch: list[Prompt]) -> BoundaryBatch:
        model = self.model
        calls: list[LayerCall] = []
        first_hidden: list[Tensor] = []
        # Masks and position embeddings are often shared between layers.
        # Keep one CPU copy per tensor.
        copies: dict[int, tuple[Tensor, Tensor]] = {}

        def offload(tensor: Tensor) -> Tensor:
            if id(tensor) not in copies:
                copies[id(tensor)] = (tensor, tensor.detach().to("cpu", copy=True))
            return copies[id(tensor)][1]

        def capture(index: int):
            def hook(module: Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                if index != len(calls):
                    raise ValueError(
                        "Streaming requires decoder layers that are each called once, "
                        "in order (looped models are not supported)"
                    )
                positional_hidden = bool(args)
                hidden = args[0] if positional_hidden else kwargs.get("hidden_states")
                if not isinstance(hidden, Tensor) or hidden.dim() != 3:
                    raise ValueError(
                        "Streaming requires hidden states of shape (prompt, position, "
                        "component) between decoder layers (models with several "
                        "residual streams are not supported)"
                    )
                if index == 0:
                    first_hidden.append(hidden.detach().to("cpu", copy=True))
                kwargs = dict(kwargs)
                if not positional_hidden:
                    kwargs.pop("hidden_states")
                calls.append(
                    LayerCall(
                        args=_map_tensors(
                            args[1:] if positional_hidden else args, offload
                        ),
                        kwargs=_map_tensors(kwargs, offload),
                        positional_hidden=positional_hidden,
                    )
                )

            return hook

        handles = [
            layer.register_forward_pre_hook(capture(index), with_kwargs=True)
            for index, layer in enumerate(self.layers)
        ]
        try:
            with torch.no_grad():
                model.generate(batch, max_new_tokens=1, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
            copies.clear()

        if len(calls) != len(self.layers) or not first_hidden:
            raise ValueError("Streaming did not capture every decoder layer")
        return BoundaryBatch(first_hidden[0], calls)

    @torch.no_grad()
    def _run(self, batch: BoundaryBatch) -> Tensor:
        layer = self.layers[self.layer_index]
        # Accelerate hooks handle further dispatch within the layer, if needed.
        device = next(layer.parameters()).device
        call = batch.calls[self.layer_index]
        args = _map_tensors(call.args, lambda tensor: tensor.to(device))
        kwargs = _map_tensors(call.kwargs, lambda tensor: tensor.to(device))
        hidden = batch.hidden.to(device)
        if call.positional_hidden:
            args = (hidden, *args)
        else:
            kwargs["hidden_states"] = hidden
        output = layer(*args, **kwargs)
        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(output, Tensor) or output.shape != hidden.shape:
            raise ValueError(
                "Streaming requires decoder layers that return hidden states "
                "of the same shape as their input"
            )
        return output

    def collect(self, module: Module) -> tuple[Tensor, Tensor]:
        """
        The final-token (input, output) of a projection of the current layer
        for every prompt, computed with all edits made so far.
        """

        inputs_outputs: list[tuple[Tensor, Tensor]] = []
        shape: tuple[int, int] = (0, 0)

        def hook(module: Module, args: tuple[Tensor, ...], output: Tensor) -> None:
            if inputs_outputs:
                raise ValueError(
                    "Streaming requires each projection to run once per layer call"
                )
            inputs_outputs.append(
                (
                    _select_final_token_activations(args[0], *shape)
                    .detach()
                    .to("cpu", copy=True),
                    _select_final_token_activations(output, *shape)
                    .detach()
                    .to("cpu", copy=True),
                )
            )

        collected: list[tuple[Tensor, Tensor]] = []
        handle = module.register_forward_hook(hook)
        try:
            for batch in self.batches:
                inputs_outputs.clear()
                shape = (batch.hidden.shape[0], batch.hidden.shape[1])
                self._run(batch)
                if not inputs_outputs:
                    raise ValueError(
                        "Streaming requires projections that run for every prompt "
                        "(token-routed expert projections are not supported)"
                    )
                collected.append(inputs_outputs[0])
        finally:
            handle.remove()

        return (
            torch.cat([item[0] for item in collected]),
            torch.cat([item[1] for item in collected]),
        )

    def collect_routed_experts(self, experts: Module) -> RoutedExpertIO:
        """
        The final-token I/O of the current layer's routed experts module for
        every prompt, computed with all edits made so far.
        """

        collected: list[RoutedExpertIO] = []
        for batch in self.batches:
            sink: list[RoutedExpertIO] = []
            handle = experts.register_forward_hook(
                routed_expert_io_hook(
                    sink, batch.hidden.shape[0], batch.hidden.shape[1]
                ),
                with_kwargs=True,
            )
            try:
                self._run(batch)
            finally:
                handle.remove()
            if len(sink) != 1:
                raise ValueError(
                    "Streaming requires routed experts that run once per layer call"
                )
            collected.append(sink[0])
        return RoutedExpertIO.cat(collected)

    def advance(self) -> None:
        """
        Runs the current (edited) layer over every position of every prompt,
        and moves on to the next layer.
        """

        for batch in self.batches:
            batch.hidden = self._run(batch).detach().to("cpu", copy=True)
        self.layer_index += 1
