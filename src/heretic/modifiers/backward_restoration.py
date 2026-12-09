# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Backward restoration: a second pass over a checkpoint that was already edited
# (e.g. a merged ARA export). For every projection, it fits a LoRA correction so
# that the projection's outputs on harmless prompts move back to those of the
# original model, while its outputs on a second set of prompts (e.g. harmful
# ones) stay those of the edited model. The aim is to undo collateral damage of
# the edit without undoing the edit itself.
#
# Ported from https://github.com/p-e-w/heretic/pull/503.

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias, cast

import torch
import torch.nn.functional as F
from optuna import Trial
from peft import PeftModel
from peft.tuners.lora.layer import Linear
from peft.utils.integrations import dequantize_module_weight
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.model import Model, ModuleIO
from heretic.modifier import Context, Modifier, ParameterRangeSettings, Serializable
from heretic.streaming import LayerStream
from heretic.utils import Prompt, format_dataset_specification, is_hf_path, print

# (layer index, component, module index)
ProjectionKey: TypeAlias = tuple[int, str, int]


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    retention_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(ParameterRangeSettings):
    original_model: str = Field(
        min_length=1,
        description=(
            "Hugging Face model ID or local path of the original model that the "
            "edited model (the configured `model`) was made from."
        ),
    )

    original_model_commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the original model.",
    )

    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description=(
            "Prompts on which the original model's behavior should be restored."
        ),
    )

    retention_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Prompts on which the edited model's behavior should be kept.",
    )

    streaming: bool = Field(
        default=True,
        description=(
            "Whether to fit each projection to the inputs it receives after the "
            "corrections of the projections before it. Otherwise, every projection "
            "is fitted to the edited model's inputs, which the corrections of earlier "
            "projections change; on Qwen2.5-0.5B-Instruct, that made KL divergence "
            "worse in every trial. Disable only for models that streaming doesn't "
            "support (e.g. with token-routed experts). The targets are the same "
            "either way."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=64,
        description="The rank of the LoRA adapter that holds the corrections.",
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps per projection.",
    )

    learning_rate: PositiveFloat = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) L-BFGS iterations per (outer) step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="L-BFGS history size.",
    )

    update_penalty: NonNegativeFloat = Field(
        default=1e-4,
        description=(
            "Weight of a penalty on the squared norm of each correction, relative to "
            "the squared norm of the edited weight. Keeps corrections small where the "
            "targets don't determine them."
        ),
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss after each L-BFGS step.",
    )


def flatten_io(module_io: ModuleIO) -> dict[ProjectionKey, tuple[Tensor, Tensor]]:
    return {
        (layer_index, component, module_index): pair
        for layer_index, layer_io in enumerate(module_io)
        for component, modules in layer_io.items()
        for module_index, pair in modules.items()
    }


@torch.no_grad()
def collect_projection_io(
    model: Model, prompts: list[Prompt]
) -> dict[ProjectionKey, tuple[Tensor, Tensor]]:
    """
    Returns every projection's inputs and float32 outputs for the given prompts.

    The outputs are recomputed from the inputs in float32, so that the fit
    doesn't try to reproduce the rounding errors of a bfloat16 forward pass.
    """
    result = flatten_io(model.get_module_io_batched(prompts))
    for (layer_index, component, module_index), (inputs, _) in result.items():
        module = model.get_layer_modules(layer_index)[component][module_index]
        weight = dequantize_module_weight(module).detach().float()
        bias = cast(Tensor | None, getattr(module, "bias", None))
        if bias is not None:
            bias = bias.detach().float().to(weight.device)
        outputs = F.linear(inputs.float().to(weight.device), weight, bias)
        result[(layer_index, component, module_index)] = (inputs, outputs.cpu())
    return result


def restoration_loss(
    prediction: Tensor,
    targets: Tensor,
    good_count: int,
    scale: Tensor,
    retention_weight: float,
) -> Tensor:
    """
    Mean squared error on the good prompts plus `retention_weight` times the mean
    squared error on the retention prompts, each averaged over its own prompts so
    that the dataset sizes don't change the balance, divided by `scale`.
    """
    if prediction.shape != targets.shape or not 0 < good_count < len(targets):
        raise ValueError(
            "Restoration requires aligned, nonempty good and retention outputs"
        )
    errors = (prediction - targets).square().mean(dim=1)
    return (
        errors[:good_count].mean() + retention_weight * errors[good_count:].mean()
    ) / scale


def fit_projection(
    module: Linear,
    inputs: Tensor,
    targets: Tensor,
    good_count: int,
    scale: Tensor,
    retention_weight: float,
    settings: Settings,
    generator: torch.Generator,
    label: str,
) -> None:
    """Fits the module's LoRA adapter so that its outputs approach the targets."""
    A = cast(Tensor, module.lora_A["default"].weight)
    B = cast(Tensor, module.lora_B["default"].weight)
    W = dequantize_module_weight(module.base_layer).detach().float().to(A.device)
    inputs = inputs.float().to(A.device)
    targets = targets.float().to(A.device)
    scale = scale.to(A.device)

    # Initialize A the same way PEFT does, but deterministically, and start from
    # a zero correction.
    initial_A = torch.empty(A.shape)
    torch.nn.init.kaiming_uniform_(initial_A, a=math.sqrt(5), generator=generator)
    with torch.no_grad():
        A.copy_(initial_A)
        B.zero_()
        bias = cast(Tensor | None, module.base_layer.bias)
        if bias is not None:
            bias = bias.detach().float().to(A.device)
        base_output = F.linear(inputs, W, bias)
        weight_squared = W.square().sum().clamp_min(1.0)

    optimizer = LBFGS(
        [A, B],
        lr=settings.learning_rate,
        max_iter=settings.max_iter,
        history_size=settings.history_size,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        prediction = base_output + (inputs @ A.T) @ B.T
        loss = restoration_loss(
            prediction, targets, good_count, scale, retention_weight
        )
        # ||B @ A||^2, computed without materializing B @ A. It depends only on
        # the correction, not on how it is split between the factors.
        update_squared = ((A @ A.T) * (B.T @ B)).sum().clamp_min(0)
        loss = loss + settings.update_penalty * update_squared / weight_squared
        loss.backward()
        return loss

    try:
        for step in range(settings.n_optimization_steps):
            loss = optimizer.step(closure)
            if settings.print_loss:
                print(f"\\[{label}] Step: {step + 1}, Loss: {loss.item():.6f}")
    finally:
        # Free the gradient buffers, which would otherwise persist on the model.
        optimizer.zero_grad(set_to_none=True)

    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        # Leave the projection unchanged rather than breaking the model.
        with torch.no_grad():
            A.zero_()
            B.zero_()
        print(f"[yellow]\\[{label}] Optimization diverged; correction discarded.[/]")


class BackwardRestoration(Modifier[Parameters]):
    """
    Fits corrections to an edited model that restore the original model's
    projection outputs on harmless prompts while keeping the edited model's
    outputs on a second set of prompts.

    Settings live in the [modifier.BackwardRestoration] config section.
    """

    settings: Settings

    @property
    def modifier_name(self) -> str:
        return "Backward restoration"

    @property
    def reproducible(self) -> bool:
        # The original model must be recoverable from the reproduction settings.
        return bool(
            is_hf_path(self.settings.original_model)
            and re.fullmatch(r"[0-9a-f]{40}", self.settings.original_model_commit or "")
        )

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        if isinstance(model.model, PeftModel):
            raise TypeError(
                "Backward restoration requires a merged edited model, not an adapter"
            )

        print()
        print(
            "Loading good prompts from "
            f"[bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        self.good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(self.good_prompts)}[/] prompts loaded")

        print()
        print(
            "Loading retention prompts from "
            f"[bold]{format_dataset_specification(self.settings.retention_prompts)}[/]..."
        )
        self.retention_prompts = ctx.load_prompts(self.settings.retention_prompts)
        print(f"* [bold]{len(self.retention_prompts)}[/] prompts loaded")

        if not self.good_prompts or not self.retention_prompts:
            raise ValueError(
                "Backward restoration requires nonempty good and retention prompts"
            )
        self.good_count = len(self.good_prompts)
        prompts = self.good_prompts + self.retention_prompts

        print()
        print("Obtaining module I/O of the edited model...")
        edited_io = collect_projection_io(model, prompts)
        expected_keys = {
            (layer_index, component, module_index)
            for layer_index in range(len(model.get_layers()))
            for component, modules in model.get_layer_modules(layer_index).items()
            for module_index in range(len(modules))
        }
        if set(edited_io) != expected_keys or any(
            len(inputs) != len(prompts) for inputs, _ in edited_io.values()
        ):
            raise ValueError(
                "Backward restoration requires one input per prompt for every "
                "projection, which this model's module I/O does not provide"
            )

        print()
        print(
            "Obtaining module I/O of the original model "
            f"[bold]{self.settings.original_model}[/]..."
        )
        with model.reference_model(
            self.settings.original_model,
            self.settings.original_model_commit,
        ) as original:
            original_outputs = {
                key: outputs
                for key, (_, outputs) in collect_projection_io(
                    original, self.good_prompts
                ).items()
            }
        if set(original_outputs) != expected_keys:
            raise ValueError(
                "The original and edited models must have the same projections"
            )

        self.targets: dict[ProjectionKey, Tensor] = {}
        self.scales: dict[ProjectionKey, Tensor] = {}
        self.inputs: dict[ProjectionKey, Tensor] = {}
        for key, (inputs, outputs) in edited_io.items():
            original = original_outputs[key]
            edited_good = outputs[: self.good_count]
            if original.shape != edited_good.shape:
                raise ValueError(
                    "The original and edited models must have projections of the "
                    "same shapes"
                )
            # Good prompts move to the original outputs; retention prompts keep
            # the edited outputs.
            self.targets[key] = torch.cat((original, outputs[self.good_count :]))
            # Normalize each projection's loss by how far the edit moved it, so that
            # all projections are fitted to comparable precision. The variance floor
            # keeps the scale meaningful for projections that the edit barely moved.
            discrepancy = (edited_good - original).square().mean(dim=1).median()
            variance = (original - original.mean(dim=0)).square().mean()
            self.scales[key] = torch.maximum(discrepancy, 0.01 * variance).clamp_min(
                1e-12
            )
            if not self.settings.streaming:
                self.inputs[key] = inputs

        self.prompts = prompts
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        # As in ARA, the domains keep the layer range nonempty even when overridden.
        start_layer_index = self.suggest_int(
            trial,
            "start_layer_index",
            0,
            layer_count // 2,
            domain=(0, layer_count // 2),
        )
        end_layer_index = self.suggest_int(
            trial,
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
            domain=(layer_count // 2 + 1, layer_count),
        )
        retention_weight = self.suggest_float(
            trial,
            "retention_weight",
            0.1,
            100.0,
            log=True,
            domain=(0.0, math.inf),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            retention_weight=retention_weight,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        stream = None
        if self.settings.streaming:
            stream = LayerStream(model, [self.prompts])
            # The layers before the corrected range are unchanged.
            for _ in range(parameters.start_layer_index):
                stream.advance()

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    key = (layer_index, component, module_index)
                    if stream is None:
                        inputs = self.inputs[key]
                    else:
                        # The module's own adapter is still zero here.
                        inputs = stream.collect(module)[0]

                    fit_projection(
                        cast(Linear, module),
                        inputs,
                        self.targets[key],
                        self.good_count,
                        self.scales[key],
                        parameters.retention_weight,
                        self.settings,
                        generator,
                        f"{layer_index}/{component}/{module_index}",
                    )

                    if stream is not None:
                        # The next collect() runs this module with its correction.
                        model.clear_adapter_caches()

            if stream is not None:
                stream.advance()

        model.clear_adapter_caches()

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(self.settings.lora_rank)
