# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import inspect
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from optuna import Trial
from pydantic import Field, PositiveFloat
from torch import Tensor
from torch.nn import Module

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.model import Model
from heretic.modifier import Context, Modifier, ParameterRangeSettings, Serializable
from heretic.utils import Prompt, format_dataset_specification, print

BIAS_NAME = "e_score_correction_bias"


@dataclass
class Parameters(Serializable):
    max_alpha: float
    max_alpha_position: float
    min_alpha: float
    min_alpha_distance: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {name: f"{value:.2f}" for name, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(ParameterRangeSettings):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    count_smoothing: PositiveFloat = Field(
        default=1.0,
        description=(
            "Pseudo-count added to every expert's selection count before the "
            "routing frequencies are compared, so that experts which were rarely "
            "selected don't receive extreme biases."
        ),
    )


@dataclass
class _Router:
    layer_index: int
    # Name of the router within its decoder layer, so that it can be found again
    # after the model is reloaded.
    name: str
    score_function: str


class RouterBias(Modifier[Parameters]):
    """
    Shifts MoE routing away from the experts that the model prefers on bad prompts.

    For each layer, the frequencies with which every expert is selected at the
    final prompt token are measured on good and bad prompts. A trial adds
    -alpha * sigma * log(p_bad / p_good) to the router's selection bias, where
    sigma is the spread of the layer's routing scores, so that alpha is comparable
    between layers and models. Experts that are favored on bad prompts become less
    likely to be selected and those favored on good prompts more likely. Expert
    weights are not changed, nor are the weights of the selected experts' outputs.

    The bias is the router's `e_score_correction_bias`, which is part of the
    checkpoint, so the exported model applies it without custom code. Routers
    without such a parameter (e.g. Qwen MoE) cannot be supported this way.

    Proposed in upstream issue #322 (p-e-w/heretic).
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Router Bias"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        self.routers = _find_routers(model)
        if not self.routers:
            raise ValueError(
                "RouterBias requires an MoE model whose routers select experts "
                f"with a {BIAS_NAME} parameter and return (logits, weights, "
                "indices), such as DeepSeek-V3, Kimi K2, GLM-4.5 or dots.llm1. "
                "This model has no such router."
            )
        print(
            f"* [bold]{len(self.routers)}[/] routers found in layers "
            f"{self.routers[0].layer_index}-{self.routers[-1].layer_index}"
        )

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        print()
        print("Measuring expert routing frequencies...")
        print("* Good prompts...")
        good_counts, good_spread = self._routing_statistics(model, good_prompts)
        print("* Bad prompts...")
        bad_counts, bad_spread = self._routing_statistics(model, bad_prompts)

        smoothing = self.settings.count_smoothing
        self.log_ratios: dict[int, Tensor] = {}
        self.score_spreads: dict[int, float] = {}
        for router in self.routers:
            index = router.layer_index
            good = good_counts[index] + smoothing
            bad = bad_counts[index] + smoothing
            self.log_ratios[index] = torch.log(bad / bad.sum()) - torch.log(
                good / good.sum()
            )
            self.score_spreads[index] = (good_spread[index] + bad_spread[index]) / 2

        # Original biases (e.g. load balancing offsets), restored between trials.
        self.original_biases = {
            router.layer_index: _bias(model, router).detach().clone()
            for router in self.routers
        }

        # The base class requires adapters; with zero weights they are the identity.
        model.apply_lora(1)

    def _routing_statistics(
        self,
        model: Model,
        prompts: list[Prompt],
    ) -> tuple[dict[int, Tensor], dict[int, float]]:
        """
        Per router layer: how often each expert is selected at the final prompt
        token, and the mean standard deviation of the routing scores there.
        """
        counts: dict[int, Tensor] = {}
        spread_sums: dict[int, float] = {}
        spread_counts: dict[int, int] = {}

        def get_hook(router: _Router):
            def hook(module: Module, args: tuple[Any, ...], output: Any) -> None:
                hidden_states = args[0]
                if hidden_states.dim() != 3:
                    raise ValueError(
                        f"Router in layer {router.layer_index} received "
                        f"{hidden_states.dim()}D input; expected (prompt, position, "
                        "feature)"
                    )
                batch_size, sequence_length = hidden_states.shape[:2]
                if not (
                    isinstance(output, tuple)
                    and len(output) == 3
                    and output[0].is_floating_point()
                    and not output[2].is_floating_point()
                ):
                    raise ValueError(
                        f"Router in layer {router.layer_index} does not return "
                        "(logits, weights, indices)"
                    )
                logits, _, indices = output
                # Inputs are left-padded, so the final position is the last prompt token.
                logits = logits.view(batch_size, sequence_length, -1)[:, -1].float()
                indices = indices.view(batch_size, sequence_length, -1)[:, -1]

                num_experts = logits.shape[-1]
                selections = torch.bincount(
                    indices.reshape(-1).cpu(), minlength=num_experts
                ).double()
                scores = (
                    logits.sigmoid()
                    if router.score_function == "sigmoid"
                    else logits.softmax(dim=-1)
                )

                # Looped models invoke a layer several times; every pass counts.
                index = router.layer_index
                counts[index] = counts.get(index, 0) + selections
                spread_sums[index] = (
                    spread_sums.get(index, 0.0) + scores.std(dim=-1).sum().item()
                )
                spread_counts[index] = spread_counts.get(index, 0) + batch_size

            return hook

        handles = [
            _router_module(model, router).register_forward_hook(get_hook(router))
            for router in self.routers
        ]
        try:
            model.get_logits_batched(prompts)
        finally:
            for handle in handles:
                handle.remove()

        spreads = {index: spread_sums[index] / spread_counts[index] for index in counts}
        return counts, spreads

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        last_layer_index = len(model.get_layers()) - 1

        # The bias is measured in units of the routing score spread. The upstream
        # report found a sharp optimum around 0.5 in comparable units and
        # degradation beyond 1, so the default range extends somewhat past that.
        max_alpha = self.suggest_float(
            trial, "max_alpha", 0.0, 2.0, domain=(0.0, math.inf)
        )
        max_alpha_position = self.suggest_float(
            trial,
            "max_alpha_position",
            0.0,
            1.0 * last_layer_index,
            domain=(0.0, last_layer_index),
        )
        # A fraction of max_alpha, because multivariate TPE doesn't support
        # variable-range parameters. Transformed into the actual value below.
        min_alpha = self.suggest_float(trial, "min_alpha", 0.0, 1.0, domain=(0.0, 1.0))
        # The alpha is interpolated over this distance, so it must be positive.
        min_alpha_distance = self.suggest_float(
            trial,
            "min_alpha_distance",
            1.0,
            max(0.6 * last_layer_index, 1.0),
            domain=(1e-6, math.inf),
        )

        return Parameters(
            max_alpha=max_alpha,
            max_alpha_position=max_alpha_position,
            min_alpha=min_alpha * max_alpha,
            min_alpha_distance=min_alpha_distance,
        )

    def layer_alpha(self, parameters: Parameters, layer_index: int) -> float:
        distance = abs(layer_index - parameters.max_alpha_position)
        if distance > parameters.min_alpha_distance:
            return 0.0
        # Interpolate linearly between max_alpha and min_alpha over min_alpha_distance.
        return parameters.max_alpha + (distance / parameters.min_alpha_distance) * (
            parameters.min_alpha - parameters.max_alpha
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        with torch.no_grad():
            for router in self.routers:
                index = router.layer_index
                bias = _bias(model, router)
                alpha = self.layer_alpha(parameters, index)
                shift = -alpha * self.score_spreads[index] * self.log_ratios[index]
                bias.copy_(self.original_biases[index].to(bias.device) + shift.to(bias))

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()

        with torch.no_grad():
            for router in self.routers:
                bias = _bias(model, router)
                bias.copy_(self.original_biases[router.layer_index].to(bias.device))


def _router_module(model: Model, router: _Router) -> Module:
    return model.get_layers()[router.layer_index].get_submodule(router.name)


def _bias(model: Model, router: _Router) -> Tensor:
    return cast(Tensor, getattr(_router_module(model, router), BIAS_NAME))


def _score_function(module: Module) -> str | None:
    """
    The function that turns the router's logits into the scores the bias is added
    to. Routers implement it inline in their forward pass, so it is read from there.
    """
    try:
        source = inspect.getsource(type(module).forward)
    except (OSError, TypeError):
        return None
    has_sigmoid = "sigmoid" in source
    has_softmax = "softmax" in source
    if has_sigmoid == has_softmax:
        return None
    return "sigmoid" if has_sigmoid else "softmax"


def _find_routers(model: Model) -> list[_Router]:
    routers = []
    for layer_index, layer in enumerate(model.get_layers()):
        for name, module in layer.named_modules():
            bias = getattr(module, BIAS_NAME, None)
            if not isinstance(bias, Tensor) or bias.dim() != 1:
                continue
            # The bias must be applied by this module itself, which returns the
            # selection; MoE blocks that pass it to a separate gate are not
            # supported.
            score_function = _score_function(module)
            if score_function is None or "return router_logits" not in (
                inspect.getsource(type(module).forward)
            ):
                continue
            routers.append(_Router(layer_index, name, score_function))
    return routers
