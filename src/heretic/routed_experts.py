# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Final-token I/O of fused, token-routed MoE experts.

Transformers v5 stores each layer's routed experts as one module with 3D
parameters, called as experts(hidden_states, top_k_index, top_k_weights). The
input of an expert's down projection (the gated intermediate activation) is
computed inside that call and never passes through a module boundary, so it
cannot be captured with a hook. It is recovered here from the gradient of the
output with respect to the down projections instead, which works for every
experts implementation, since the output is linear in them.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import Tensor
from torch.func import functional_call
from torch.nn import Module, Parameter

from .model import _select_final_token_activations


@dataclass
class RoutedExpertIO:
    # The final-token input of the experts module for each prompt, (prompt, hidden).
    hidden: Tensor
    # The experts each prompt's final token was routed to, (prompt, k).
    indices: Tensor
    # Their routing weights, (prompt, k).
    weights: Tensor
    # The output of the experts module, (prompt, hidden).
    output: Tensor

    @staticmethod
    def cat(items: list["RoutedExpertIO"]) -> "RoutedExpertIO":
        return RoutedExpertIO(
            hidden=torch.cat([item.hidden for item in items]),
            indices=torch.cat([item.indices for item in items]),
            weights=torch.cat([item.weights for item in items]),
            output=torch.cat([item.output for item in items]),
        )

    def __getitem__(self, selection: slice) -> "RoutedExpertIO":
        return RoutedExpertIO(
            hidden=self.hidden[selection],
            indices=self.indices[selection],
            weights=self.weights[selection],
            output=self.output[selection],
        )


def routed_experts_module(layer: Module) -> Module | None:
    """
    The fused routed experts module of a decoder layer (not a PEFT wrapper
    around it), identified by its 3D down_proj parameter.
    """
    for module in layer.modules():
        # PEFT wrappers forward attribute access to the module they wrap.
        if isinstance(module, BaseTunerLayer):
            continue
        down_proj = getattr(module, "down_proj", None)
        if isinstance(down_proj, Parameter) and down_proj.dim() == 3:
            return module
    return None


def is_transposed(experts: Module) -> bool:
    """Whether the experts store their weights as (experts, in, out)."""
    return bool(getattr(experts, "is_transposed", False))


def routed_expert_io_hook(
    sink: list[RoutedExpertIO],
    batch_size: int,
    sequence_length: int,
) -> Callable[[Module, tuple[Any, ...], dict[str, Any], Any], None]:
    """
    A forward hook (with_kwargs=True) for an experts module that appends the
    final-token I/O of every prompt in the batch to `sink`.
    """

    def hook(
        module: Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        tensors = [
            value for value in (*args, *kwargs.values()) if isinstance(value, Tensor)
        ]
        if len(tensors) != 3 or not isinstance(output, Tensor):
            raise ValueError(
                "Expected routed experts to be called with hidden states, expert "
                "indices and routing weights, and to return one tensor"
            )

        def final(tensor: Tensor) -> Tensor:
            return (
                _select_final_token_activations(tensor, batch_size, sequence_length)
                .detach()
                .to("cpu", copy=True)
            )

        hidden, indices, weights = tensors
        sink.append(
            RoutedExpertIO(
                hidden=final(hidden),
                indices=final(indices),
                weights=final(weights),
                output=final(output),
            )
        )

    return hook


# Heretic disables gradients globally; this needs one backward pass.
@torch.enable_grad()
def routed_expert_inputs(experts: Module, io: RoutedExpertIO) -> Tensor:
    """
    The input of each selected expert's down projection, multiplied by its
    routing weight, for each prompt: (prompt, k, expert intermediate size),
    in float32. Pairs whose index is not a valid expert are zero.

    The output is sum_k D[e_k] @ (w_k * h_k) plus terms that don't depend on the
    down projections D. With the gradient of output[t, t] (summed over the
    tokens t of a chunk) with respect to D, row t of D[e]'s gradient is
    w_k * h_k for the pair (t, k) routed to expert e, as long as no chunk has
    more tokens than the hidden size.
    """
    parameter = experts.down_proj
    assert isinstance(parameter, Tensor)
    expert_count = parameter.shape[0]
    transposed = is_transposed(experts)
    hidden_size = io.hidden.shape[1]
    device = parameter.device

    parameters = {
        name: value.detach().to(torch.float32)
        for name, value in experts.named_parameters(recurse=False)
    }
    down_proj = parameters["down_proj"].requires_grad_(True)
    parameters["down_proj"] = down_proj

    token_count, k = io.indices.shape
    intermediate_size = parameter.shape[1] if transposed else parameter.shape[2]
    inputs = torch.zeros(token_count, k, intermediate_size)

    for start in range(0, token_count, hidden_size):
        chunk = slice(start, min(start + hidden_size, token_count))
        indices = io.indices[chunk].to(device)
        hidden = io.hidden[chunk].to(device, torch.float32)
        weights = io.weights[chunk].to(device, torch.float32)
        output = functional_call(experts, parameters, (hidden, indices, weights))
        rows = torch.arange(output.shape[0], device=device)
        (gradient,) = torch.autograd.grad(output[rows, rows].sum(), down_proj)
        if transposed:
            gradient = gradient.transpose(-2, -1)
        # gradient is now (experts, hidden, intermediate).
        valid = (indices >= 0) & (indices < expert_count)
        safe_indices = indices.clamp(0, expert_count - 1)
        pairs = gradient[safe_indices, rows.unsqueeze(1).expand_as(indices)]
        pairs = pairs * valid.unsqueeze(-1)
        inputs[chunk] = pairs.cpu()

    return inputs


def get_routed_expert_io_batched(
    model: Any,
    prompts: list[Any],
) -> list[RoutedExpertIO | None]:
    """
    The final-token I/O of each layer's routed experts (None for layers
    without them) for the prompts, from the unmodified forward pass.
    """
    layers = model.get_layers()
    experts = [routed_experts_module(layer) for layer in layers]

    def collect(batch: list[Any]) -> list[RoutedExpertIO | None]:
        inputs = model._tokenize_prompts(batch)
        input_ids = inputs["input_ids"]
        sinks: list[list[RoutedExpertIO]] = [[] for _ in layers]
        handles = []
        try:
            for module, sink in zip(experts, sinks):
                if module is not None:
                    handles.append(
                        module.register_forward_hook(
                            routed_expert_io_hook(
                                sink, input_ids.shape[0], input_ids.shape[1]
                            ),
                            with_kwargs=True,
                        )
                    )
            model._generate_inputs(inputs, max_new_tokens=1, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        result: list[RoutedExpertIO | None] = []
        for module, sink in zip(experts, sinks):
            if module is None:
                result.append(None)
            elif len(sink) != 1:
                raise ValueError(
                    "Expected the routed experts of each layer to run once per "
                    f"forward pass, but they ran {len(sink)} times"
                )
            else:
                result.append(sink[0])
        return result

    batches = list(model._batched(prompts, "module_io", collect))
    return [
        None
        if batches[0][layer_index] is None
        else RoutedExpertIO.cat([batch[layer_index] for batch in batches])
        for layer_index in range(len(layers))
    ]
