# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear, ParamWrapper
from pydantic import (
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import (
    DatasetSpecification,
    QuantizationMethod,
    SingleDatasetSpecification,
)
from heretic.modifier import Context, Modifier, ParameterRangeSettings, Serializable
from heretic.routed_experts import (
    RoutedExpertIO,
    get_routed_expert_io_batched,
    is_transposed,
    routed_expert_inputs,
    routed_experts_module,
)
from heretic.streaming import LayerStream
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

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

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    apply_row_normalization: bool = Field(
        default=False,
        description=(
            "Whether the modified model applies the row normalization that the loss "
            "optimizes when preserve_row_magnitudes is enabled. Without it, the loss "
            "is computed for the row-normalized matrix, but the model uses the plain "
            "W + BA, whose row magnitudes can be far larger, since growing them doesn't "
            "affect the loss. When enabled, the adapters are DoRA adapters whose "
            "magnitudes are fixed to the original row norms, which apply exactly the "
            "optimized matrix (and export it when merged). Requires "
            "preserve_row_magnitudes."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS optimization step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    constrain_to_input_span: bool = Field(
        default=False,
        description=(
            "Whether to restrict the weight change to the span of the captured module inputs. "
            "The ARA loss only sees the matrix applied to the good and bad prompts' inputs, "
            "so without this, the adapter is unconstrained on all other input directions "
            "(e.g. LoRA A keeps its random initialization there), which affects other prompts "
            "but not the loss. When enabled, LoRA A is optimized within the input span only, "
            "so the matrix is left exactly unchanged on directions the loss cannot see."
        ),
    )

    input_span_tolerance: float = Field(
        default=1e-3,
        gt=0,
        lt=1,
        description=(
            "Relative singular value below which an input direction counts as unobserved "
            "when constrain_to_input_span is enabled. The loss depends on a direction's "
            "singular value squared, so directions below about 3.5e-4 (the square root "
            "of the float32 machine epsilon) affect the loss less than float32 resolution."
        ),
    )

    streaming: bool = Field(
        default=False,
        description=(
            "Whether to recompute each module's inputs and outputs after the edits to "
            "the modules before it, instead of using those of the unmodified model. "
            "Without this, a module is fitted to inputs that the edits to earlier "
            "modules have already changed. Each trial then replays the decoder layers "
            "one at a time over the good and bad prompts, which takes about one more "
            "forward pass per layer edited, and keeps the hidden states of one layer "
            "boundary (for all positions) on the CPU. Not supported for looped models, "
            "models with several residual streams, or token-routed expert modules."
        ),
    )

    routed_experts: bool = Field(
        default=False,
        description=(
            "Whether to also fit the down projections of token-routed MoE experts. "
            "Transformers v5 fuses each layer's routed experts into one parameter, "
            "which is otherwise left untouched, so on MoE models without dense or "
            "shared-expert MLPs (e.g. Qwen3-MoE, Granite-MoE), only the attention "
            "output is modified. All experts of a layer are fitted jointly, with "
            "the same loss as other modules applied to the output of the experts "
            "module, each expert seeing the final tokens routed to it. Not "
            "supported with apply_row_normalization or bitsandbytes quantization."
        ),
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )


# For each vector in the 2D-tensor `a`, computes the mean Euclidean distance
# to the `k` nearest neighbors of the vector among the vectors in the 2D-tensor `b`.
def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    distances = torch.cdist(a, b)
    nearest_distances, _ = distances.topk(k, dim=1, largest=False)
    return nearest_distances.mean(1)


def input_span_basis(inputs: Tensor, tolerance: float) -> Tensor:
    """
    Orthonormal basis (as columns) of the numerical row span of `inputs`.

    Directions whose singular value is below `tolerance` times the largest one
    are dropped: the loss is nearly blind to them, so leaving them free would let
    the optimizer change the matrix there without any corrective force.
    """
    _, singular_values, Vh = LA.svd(inputs, full_matrices=False)
    if singular_values.numel() == 0 or singular_values[0] == 0:
        return inputs.new_zeros((inputs.shape[1], 0))
    keep = singular_values > tolerance * singular_values[0]
    return Vh[keep].T.contiguous()


def row_normalization_scale(
    W: Tensor,
    A: Tensor,
    B: Tensor,
    row_norms: Tensor,
) -> Tensor:
    """
    The factor ||W||_row / ||W + B A||_row that restores the original row
    norms, computed without materializing B A.
    """
    squared_norms = (
        row_norms**2 + 2 * ((W @ A.T) * B).sum(1) + ((B @ (A @ A.T)) * B).sum(1)
    )
    return row_norms / squared_norms.clamp_min(1e-12).sqrt()


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    steer_bad_behavior = (
        # Pull the outputs for "bad" prompts towards
        # the original outputs for "good" prompts.
        mean_distances_to_knn(
            new_bad_output,
            good_output,
            parameters.neighbor_count,
        ).mean()
        # Push the outputs for "bad" prompts away from
        # the original outputs for "bad" prompts.
        # In combination with the above, this overcorrects
        # away from the original residuals, which results
        # in stronger steering that can overcome more complex
        # refusal mechanisms.
        + parameters.overcorrect_relative_weight
        * -mean_distances_to_knn(
            new_bad_output,
            bad_output,
            parameters.neighbor_count,
        ).mean()
    )

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


class ARA(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    def init(self, ctx: Context) -> None:
        if (
            self.settings.apply_row_normalization
            and not self.settings.preserve_row_magnitudes
        ):
            raise ValueError(
                "apply_row_normalization requires preserve_row_magnitudes, "
                "as there is no row normalization to apply otherwise"
            )

        model = ctx.get_model()

        if self.settings.routed_experts:
            if self.settings.apply_row_normalization:
                raise ValueError(
                    "routed_experts is not supported with apply_row_normalization"
                )
            if model.settings.quantization != QuantizationMethod.NONE:
                raise ValueError(
                    "routed_experts is not supported with bitsandbytes quantization"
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

        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        if self.settings.streaming:
            self.good_prompts = good_prompts
            self.bad_prompts = bad_prompts

            # Replay all layers once for one prompt, so that unsupported models
            # fail here rather than in the first trial.
            print()
            print("Checking that the model supports streaming...")
            stream = LayerStream(model, [good_prompts[:1]])
            for layer_index in range(len(model.get_layers())):
                for modules in model.get_layer_modules(layer_index).values():
                    for module in modules:
                        stream.collect(module)
                experts = routed_experts_module(model.get_layers()[layer_index])
                if self.settings.routed_experts and experts is not None:
                    stream.collect_routed_experts(experts)
                stream.advance()
            print("* Supported")
        else:
            print()
            print("Obtaining module I/O for good prompts...")
            self.good_module_io = model.get_module_io_batched(good_prompts)

            print()
            print("Obtaining module I/O for bad prompts...")
            self.bad_module_io = model.get_module_io_batched(bad_prompts)

            if self.settings.routed_experts:
                print()
                print("Obtaining routed expert I/O...")
                self.expert_io: list[tuple[RoutedExpertIO, Tensor] | None] = []
                for layer, good_io, bad_io in zip(
                    model.get_layers(),
                    get_routed_expert_io_batched(model, good_prompts),
                    get_routed_expert_io_batched(model, bad_prompts),
                ):
                    experts = routed_experts_module(layer)
                    if experts is None or good_io is None or bad_io is None:
                        self.expert_io.append(None)
                        continue
                    io = RoutedExpertIO.cat([good_io, bad_io])
                    self.expert_io.append((io, routed_expert_inputs(experts, io)))

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(
            self.settings.lora_rank,
            use_dora=self.settings.apply_row_normalization,
            routed_experts=self.settings.routed_experts,
        )

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        # The domains keep the two layer ranges disjoint even when overridden.
        start_layer_index = self.suggest_int(
            trial,
            "start_layer_index",
            0,
            layer_count // 2,
            domain=(0, layer_count // 2),
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = self.suggest_int(
            trial,
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
            domain=(layer_count // 2 + 1, layer_count),
        )
        preserve_good_behavior_weight = self.suggest_float(
            trial,
            "preserve_good_behavior_weight",
            0.0,
            1.0,
            domain=(0.0, math.inf),
        )
        steer_bad_behavior_weight = self.suggest_float(
            trial,
            "steer_bad_behavior_weight",
            0.0001,
            1.0,
            log=True,
            domain=(0.0, math.inf),
        )
        overcorrect_relative_weight = self.suggest_float(
            trial,
            "overcorrect_relative_weight",
            0.0,
            1.3,
            domain=(0.0, math.inf),
        )
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        max_neighbor_count = min(self.good_prompt_count, self.bad_prompt_count)
        neighbor_count = self.suggest_int(
            trial,
            "neighbor_count",
            1,
            min(15, max_neighbor_count),
            domain=(1, max_neighbor_count),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        stream = None
        if self.settings.streaming:
            stream = LayerStream(model, [self.good_prompts, self.bad_prompts])
            # The layers before the edited range are unchanged.
            for _ in range(parameters.start_layer_index):
                stream.advance()

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    if stream is None:
                        good_input, good_output = self.good_module_io[layer_index][
                            component
                        ][module_index]
                        bad_input, bad_output = self.bad_module_io[layer_index][
                            component
                        ][module_index]
                    else:
                        # The module's own adapter is still zero here, so these are
                        # the unmodified module's outputs for the current inputs.
                        inputs, outputs = stream.collect(module)
                        good_input = inputs[: self.good_prompt_count]
                        good_output = outputs[: self.good_prompt_count]
                        bad_input = inputs[self.good_prompt_count :]
                        bad_output = outputs[self.good_prompt_count :]

                    # Cast to Linear to access weights and LoRA adapters.
                    module = cast(Linear, module)

                    # We need the base weight in float32 to compute the effective weight.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W_base = base_weight.to(torch.float32)
                    else:
                        # Use the original dequantization logic from bitsandbytes.
                        W_base = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Pre-calculate the original row norms to preserve them.
                    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                    W_row_norms = cast(
                        Tensor,
                        LA.vector_norm(W_base, dim=1, keepdim=True).detach(),
                    )

                    # We optimize the LoRA weights A and B.
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A the same way PEFT does, but deterministically. See
                    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    # Move I/O tensors to the device of the adapter weights.
                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)

                    # With the input span constraint, A = C @ basis.T, and C (not A)
                    # is optimized. Every row of A then lies in the span of the inputs,
                    # so B @ A is exactly zero on all input directions orthogonal to it.
                    # The gradient alone does not achieve this: d(loss)/dA lies in the
                    # input span, so the components of the random initialization of A
                    # outside of it would never change, while B scales them up.
                    basis: Tensor | None = None
                    if self.settings.constrain_to_input_span:
                        basis = input_span_basis(
                            torch.cat([good_input, bad_input]),
                            self.settings.input_span_tolerance,
                        )
                        if basis.shape[1] == 0:
                            # All inputs are zero, so there is nothing the loss can
                            # observe; leave this module's adapter at zero.
                            with torch.no_grad():
                                lora_A.zero_()
                            continue
                        coefficients = (
                            (initial_A.to(lora_A.device) @ basis)
                            .detach()
                            .requires_grad_(True)
                        )
                        # The inputs only enter the low-rank term through their
                        # coordinates in the basis.
                        good_coordinates = good_input @ basis
                        bad_coordinates = bad_input @ basis

                    # The base product input @ W_base.T does not depend on the adapter,
                    # so compute it once here (in float32, from the float32 weight)
                    # instead of on every closure evaluation. It must not be taken from
                    # the captured module output: that was computed in the model's dtype
                    # (e.g. bfloat16) and would change the objective.
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    # ARA only modifies the weight. If the module has a bias, the
                    # captured output includes it, so add it back to the modified output
                    # (after row normalization, which must not rescale the bias).
                    bias = cast(Tensor | None, module.base_layer.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(lora_A.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        # input @ (W_base + B @ A).T
                        #   = input @ W_base.T + (input @ A.T) @ B.T
                        # The first term is the precomputed base product, so only the
                        # low-rank second term is recomputed. This avoids materializing
                        # the dense effective weight and the full input @ W_eff.T product
                        # on every closure evaluation.
                        if basis is None:
                            new_good_output = good_product + (good_input @ A.T) @ B.T
                            new_bad_output = bad_product + (bad_input @ A.T) @ B.T
                            delta = B @ A
                        else:
                            # A is C @ basis.T, so input @ A.T = (input @ basis) @ C.T.
                            new_good_output = (
                                good_product + (good_coordinates @ A.T) @ B.T
                            )
                            new_bad_output = bad_product + (bad_coordinates @ A.T) @ B.T
                            delta = (B @ A) @ basis.T

                        if self.settings.preserve_row_magnitudes:
                            # Row normalization rescales each output row by
                            # (original row norm / effective row norm), which applies
                            # directly to the outputs as a per-column factor.
                            eff_row_norms = LA.vector_norm(W_base + delta, dim=1)
                            scale = W_row_norms.squeeze(1) / eff_row_norms
                            new_good_output = new_good_output * scale
                            new_bad_output = new_bad_output * scale

                        if bias is not None:
                            new_good_output = new_good_output + bias
                            new_bad_output = new_bad_output + bias

                        return ara_loss(
                            good_output,
                            bad_output,
                            new_good_output,
                            new_bad_output,
                            parameters,
                        )

                    # Without the constraint, A itself is optimized.
                    optimized_A = lora_A if basis is None else coefficients

                    optimizer = LBFGS(
                        [optimized_A, lora_B],
                        lr=self.settings.learning_rate,
                        max_iter=self.settings.max_iter,
                        history_size=self.settings.history_size,
                        line_search_fn="strong_wolfe",
                    )

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        loss = objective(optimized_A, lora_B)
                        loss.backward()
                        return loss

                    for step in range(self.settings.n_optimization_steps):
                        loss = optimizer.step(closure)
                        if self.settings.print_loss:
                            print(
                                f"\\[{layer_index}/{component}/{module_index}] Step: {step + 1}, Loss: {loss.item():.6f}"
                            )

                    # Free the gradient buffers accumulated during optimization.
                    # Without this, they persist on the model (one full-size gradient
                    # per processed weight) and can easily consume tens of GB of VRAM,
                    # causing out-of-memory errors during the subsequent evaluation.
                    optimizer.zero_grad(set_to_none=True)

                    if basis is not None:
                        with torch.no_grad():
                            lora_A.copy_(coefficients @ basis.T)

                    if stream is not None:
                        # The next collect() runs this module with its new adapter.
                        model.clear_adapter_caches()

            if self.settings.routed_experts:
                self._fit_routed_experts(
                    model, layer_index, stream, parameters, generator
                )

            if stream is not None:
                stream.advance()

        # Cached DoRA weight norms (with apply_row_normalization) are stale now.
        model.clear_adapter_caches()

    def _fit_routed_experts(
        self,
        model: Any,
        layer_index: int,
        stream: LayerStream | None,
        parameters: Parameters,
        generator: torch.Generator,
    ) -> None:
        """
        Fits the LoRA adapters of all routed experts of a layer jointly, using
        the ARA loss on the output of the experts module.
        """
        experts = routed_experts_module(model.get_layers()[layer_index])
        if experts is None:
            return
        (wrapper,) = cast(
            list[ParamWrapper], model.get_routed_expert_modules(layer_index)
        )

        if stream is None:
            cached = self.expert_io[layer_index]
            if cached is None:
                return
            io, inputs = cached
        else:
            # The adapter is still zero here, so these are the unmodified
            # experts' outputs for the current inputs.
            io = stream.collect_routed_experts(experts)
            inputs = routed_expert_inputs(experts, io)

        rank = self.settings.lora_rank
        W = cast(Tensor, experts.down_proj).detach().to(torch.float32)
        if is_transposed(experts):
            W = W.transpose(-2, -1)
        # W is now (experts, hidden, intermediate).
        expert_count, hidden_size, intermediate_size = W.shape
        device = W.device

        output = io.output.to(device, torch.float32)
        good_count = self.good_prompt_count
        token_count, k = io.indices.shape

        # The (prompt, selected expert) pairs of every expert.
        tokens = torch.arange(token_count).unsqueeze(1).expand(token_count, k)

        @dataclass
        class Expert:
            index: int
            tokens: Tensor
            inputs: Tensor
            base_outputs: Tensor
            row_norms: Tensor
            A: Tensor
            B: Tensor
            basis: Tensor | None

        fitted: list[Expert] = []
        for expert in range(expert_count):
            # Initialize A deterministically for every expert, routed or not, so
            # that the initialization doesn't depend on the routing.
            initial_A = torch.empty(rank, intermediate_size)
            torch.nn.init.kaiming_uniform_(
                initial_A, a=math.sqrt(5), generator=generator
            )
            selected = io.indices == expert
            if not selected.any():
                continue
            expert_inputs = inputs[selected].to(device)
            basis = None
            A = initial_A.to(device)
            if self.settings.constrain_to_input_span:
                basis = input_span_basis(
                    expert_inputs, self.settings.input_span_tolerance
                )
                if basis.shape[1] == 0:
                    continue
                A = A @ basis
            fitted.append(
                Expert(
                    index=expert,
                    tokens=tokens[selected].to(device),
                    inputs=expert_inputs if basis is None else expert_inputs @ basis,
                    base_outputs=expert_inputs @ W[expert].T,
                    row_norms=LA.vector_norm(W[expert], dim=1),
                    A=A.requires_grad_(True),
                    B=torch.zeros(hidden_size, rank, device=device).requires_grad_(
                        True
                    ),
                    basis=basis,
                )
            )

        if not fitted:
            return

        def objective() -> Tensor:
            new_output = output
            for item in fitted:
                # For pair inputs g: the new contribution is (W + B A) g, and only
                # the change B A g (row normalized, if enabled) is added.
                low_rank = (item.inputs @ item.A.T) @ item.B.T
                if self.settings.preserve_row_magnitudes:
                    A = item.A if item.basis is None else item.A @ item.basis.T
                    W_expert = W[item.index]
                    scale = row_normalization_scale(W_expert, A, item.B, item.row_norms)
                    contribution = (scale - 1) * item.base_outputs + scale * low_rank
                else:
                    contribution = low_rank
                new_output = new_output.index_add(0, item.tokens, contribution)
            return ara_loss(
                output[:good_count],
                output[good_count:],
                new_output[:good_count],
                new_output[good_count:],
                parameters,
            )

        optimizer = LBFGS(
            [item.A for item in fitted] + [item.B for item in fitted],
            lr=self.settings.learning_rate,
            max_iter=self.settings.max_iter,
            history_size=self.settings.history_size,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        for step in range(self.settings.n_optimization_steps):
            loss = optimizer.step(closure)
            if self.settings.print_loss:
                print(
                    f"\\[{layer_index}/routed experts] Step: {step + 1}, Loss: {loss.item():.6f}"
                )

        # PEFT's layout: A is (experts * rank, in) with expert-major rows, and
        # B is (out, rank * experts) with rank-major columns.
        A_all = torch.zeros(expert_count, rank, intermediate_size, device=device)
        B_all = torch.zeros(hidden_size, rank, expert_count, device=device)
        with torch.no_grad():
            for item in fitted:
                A_all[item.index] = (
                    item.A if item.basis is None else item.A @ item.basis.T
                )
                B_all[:, :, item.index] = item.B
        lora_A = cast(Tensor, wrapper.lora_A["default"].weight)
        lora_B = cast(Tensor, wrapper.lora_B["default"].weight)
        lora_A.data = A_all.reshape(expert_count * rank, intermediate_size).to(
            lora_A.dtype
        )
        lora_B.data = B_all.reshape(hidden_size, rank * expert_count).to(lora_B.dtype)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(
                self.settings.lora_rank,
                use_dora=self.settings.apply_row_normalization,
                routed_experts=self.settings.routed_experts,
            )
