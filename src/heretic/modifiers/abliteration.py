# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear, ParamWrapper
from pydantic import (
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.nn import Module

from heretic.config import (
    DatasetSpecification,
    QuantizationMethod,
    SingleDatasetSpecification,
)
from heretic.modifier import Context, Modifier, ParameterRangeSettings, Serializable
from heretic.utils import format_dataset_specification, print


@dataclass
class WeightDistribution:
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float


@dataclass
class Parameters(Serializable):
    direction_index: float | None
    weight_distributions: dict[str, WeightDistribution]
    # How many refusal directions are ablated together (see max_direction_count).
    direction_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        parameters = {}

        parameters["direction_index"] = (
            "per layer"
            if (self.direction_index is None)
            else f"{self.direction_index:.2f}"
        )

        if self.direction_count != 1:
            parameters["direction_count"] = str(self.direction_count)

        for component, weight_distribution in self.weight_distributions.items():
            for name, value in asdict(weight_distribution).items():
                parameters[f"{component}.{name}"] = f"{value:.2f}"

        return parameters

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(
            direction_index=data["direction_index"],
            weight_distributions={
                component: WeightDistribution(**weight_distribution)
                for component, weight_distribution in data[
                    "weight_distributions"
                ].items()
            },
            direction_count=data.get("direction_count", 1),
        )


class RowNormalization(str, Enum):
    NONE = "none"
    PRE = "pre"
    # POST = "post"  # Theoretically possible, but provides no advantage.
    FULL = "full"


# The component name of the fused down projections of token-routed MoE experts.
ROUTED_EXPERTS_COMPONENT = "mlp.experts.down_proj"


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

    orthogonalize_direction: bool = Field(
        default=True,
        description=(
            "Whether to adjust the residual directions so that only the component that is "
            "orthogonal to the good direction is subtracted during abliteration."
        ),
    )

    row_normalization: RowNormalization = Field(
        default=RowNormalization.FULL,
        description=(
            "How to apply row normalization of the weights. Options: "
            '"none" (no normalization), '
            '"pre" (compute LoRA adapter relative to row-normalized weights), '
            '"full" (like "pre", but renormalizes to preserve original row magnitudes).'
        ),
    )

    full_normalization_lora_rank: PositiveInt = Field(
        default=3,
        description=(
            'The rank of the LoRA adapter to use when "full" row normalization is used. '
            "Row magnitude preservation is approximate due to non-linear effects, "
            "and this determines the rank of that approximation. Higher ranks produce "
            "larger output files and may slow down evaluation."
        ),
    )

    exclude_massive_activations: bool = Field(
        default=False,
        description=(
            "Whether to leave hidden state dimensions with massive activations "
            "out of the ablation directions. Massive activations are a few "
            "dimensions with values thousands of times the median at particular "
            "tokens (often the first one), which the model relies on; ablating along "
            "them can disturb those tokens badly. Detection examines every token "
            "position of the good and bad prompts, which costs one more pass over them."
        ),
    )

    routed_experts: bool = Field(
        default=False,
        description=(
            "Whether to also ablate the refusal direction from the down projections "
            "of token-routed MoE experts (each expert separately), as a separate "
            f'component "{ROUTED_EXPERTS_COMPONENT}" with its own weight distribution. '
            "Transformers v5 fuses each layer's routed experts into one parameter, "
            "which is otherwise left untouched, so on MoE models without dense or "
            "shared-expert MLPs (e.g. Qwen3-MoE, Granite-MoE), only the attention "
            "output is modified. Not supported with bitsandbytes quantization."
        ),
    )

    max_direction_count: PositiveInt = Field(
        default=1,
        description=(
            "The maximum number of refusal directions to ablate together. With 1 "
            "(the default), only the difference-of-means direction is ablated. Higher "
            "values add directions from a self-organizing map of the bad prompts' "
            "residuals (https://arxiv.org/abs/2511.08379): each map neuron's "
            "difference from the good mean is one direction, ranked by how many bad "
            "prompts the neuron represents. Each trial then ablates the "
            "difference-of-means direction and the top ranked map directions one "
            "after the other, with the optimizer choosing how many (up to this value). "
            "Requires one more pass over the bad prompts, and LoRA adapters of at "
            "least this rank."
        ),
    )

    som_size: PositiveInt = Field(
        default=4,
        description=(
            "The side length of the square self-organizing map used when "
            "max_direction_count is greater than 1 (4 gives 16 neurons, as in the "
            "paper). It needs at least max_direction_count - 1 neurons."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "The symmetric winsorization to apply to the per-prompt, per-layer residual vectors, "
            "expressed as the quantile to clamp to (between 0 and 1). Disabled by default. "
            'This can tame so-called "massive activations" that occur in some models. '
            "Example: winsorization_quantile = 0.95 computes the 0.95-quantile of the absolute values "
            "of the components, then clamps the magnitudes of all components to that quantile."
        ),
    )


# Massive activations (https://arxiv.org/abs/2402.17762) are thousands of times
# larger than the median and persist over many layers, so these thresholds are
# far from ordinary outliers. Observed: 1700-26000 at 7000-11000 times the
# median, over 17-25 layers, in Qwen2.5-0.5B, Qwen3-0.6B and SmolLM2-135M.
MASSIVE_ACTIVATION_MINIMUM = 100.0
MASSIVE_ACTIVATION_MEDIAN_RATIO = 1000.0
MASSIVE_ACTIVATION_MINIMUM_LAYERS = 3

# Batch self-organizing map training. The neighborhood radius (in grid units)
# shrinks exponentially from the initial to the final value, after which the
# map is refined with the final radius. The paper uses MiniSom with a radius
# of 0.33 that decays from there; much larger initial radii, as often used to
# unfold big maps, pull the few neurons together and let one neuron end up
# representing two separate clusters of prompts.
SOM_EPOCHS = 50
SOM_REFINEMENT_EPOCHS = 10
SOM_INITIAL_SIGMA = 0.6
SOM_FINAL_SIGMA = 0.3


def train_self_organizing_maps(
    data: Tensor,
    size: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """
    Trains one square self-organizing map per layer with the batch algorithm.

    `data` has shape (layer, sample, component). Returns the neuron weights,
    shape (layer, neuron, component), and how many samples each neuron
    represents, shape (layer, neuron).
    """

    layer_count, sample_count, _ = data.shape
    neuron_count = size * size

    # k-means++ initialization (each next neuron is a sample drawn with
    # probability proportional to its squared distance from the neurons so
    # far), which keeps small clusters of prompts from being left without a
    # neuron, as can happen with the paper's uniformly random samples.
    layers = torch.arange(layer_count, device=data.device)
    first = torch.randint(sample_count, (layer_count,), generator=generator)
    chosen = [data[layers, first.to(data.device)]]
    nearest = (data - chosen[0].unsqueeze(1)).square().sum(dim=2)
    for _ in range(1, neuron_count):
        probabilities = nearest.double().cpu()
        # All samples covered (e.g. duplicates): draw uniformly.
        probabilities[probabilities.sum(dim=1) <= 0] = 1
        index = torch.multinomial(probabilities, 1, generator=generator).flatten()
        chosen.append(data[layers, index.to(data.device)])
        nearest = torch.minimum(
            nearest, (data - chosen[-1].unsqueeze(1)).square().sum(dim=2)
        )
    weights = torch.stack(chosen, dim=1)

    grid = torch.cartesian_prod(
        torch.arange(size, dtype=data.dtype),
        torch.arange(size, dtype=data.dtype),
    ).to(data.device)
    grid_distances = torch.cdist(grid, grid).square()

    sigmas = [
        SOM_INITIAL_SIGMA
        * (SOM_FINAL_SIGMA / SOM_INITIAL_SIGMA) ** (epoch / (SOM_EPOCHS - 1))
        for epoch in range(SOM_EPOCHS)
    ] + [SOM_FINAL_SIGMA] * SOM_REFINEMENT_EPOCHS

    for sigma in sigmas:
        winners = torch.cdist(data, weights).argmin(dim=2)  # (layer, sample)
        # Neighborhood of each sample's winner, for every neuron.
        influence = torch.exp(-grid_distances[winners] / (2 * sigma**2))
        totals = influence.sum(dim=1)  # (layer, neuron)
        updated = (
            influence.transpose(1, 2) @ data / totals.unsqueeze(2).clamp_min(1e-12)
        )
        # Neurons that no sample influences keep their weights.
        weights = torch.where(totals.unsqueeze(2) > 1e-12, updated, weights)

    winners = torch.cdist(data, weights).argmin(dim=2)
    counts = F.one_hot(winners, neuron_count).sum(dim=1)
    return weights, counts


def sequential_ablation_coefficients(directions: Tensor, weight: float) -> Tensor:
    """
    Expresses ablating unit `directions` (shape (component, k)) one after the
    other, each with `weight`, as a single update.

    Returns the (k, k) matrix C with
    (I - weight v_k v_k^T) ... (I - weight v_1 v_1^T) = I + V C V^T,
    so that the change to a matrix W is V C (V^T W).
    """

    count = directions.shape[1]
    gram = directions.T @ directions
    coefficients = torch.zeros(
        count, count, dtype=directions.dtype, device=directions.device
    )
    identity = torch.eye(count, dtype=directions.dtype, device=directions.device)
    for j in range(count):
        # Applying (I - weight v_j v_j^T) on the left only changes row j.
        coefficients[j] = -weight * (identity[j] + gram[j] @ coefficients)
    return coefficients


def ablation_factors(
    W: Tensor,
    V: Tensor,
    weight: float,
    row_normalization: RowNormalization,
    lora_rank: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """
    The LoRA factors (A, B) whose product B @ A ablates the directions V
    (d_out, k) from the float32 weight matrix W (d_out, d_in) with the given weight.
    """
    W = W.view(W.shape[0], -1)

    if row_normalization == RowNormalization.FULL:
        # Keep a reference to the original weight matrix so we can subtract it later.
        W_org = W

    if row_normalization != RowNormalization.NONE:
        # Get the row norms.
        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
        # Normalize the weight matrix along the rows.
        W = F.normalize(W, p=2, dim=1)

    # Calculate lora_A = V^T W
    # V is (d_out, k), W is (d_out, d_in)
    # V^T @ W -> (k, d_in)
    lora_A = V.T @ W

    # Calculate lora_B = -weight * V for one direction,
    # and V C for several. V is (d_out, k)
    if V.shape[1] == 1:
        lora_B = -weight * V
    else:
        lora_B = V @ sequential_ablation_coefficients(V, weight)

    if row_normalization == RowNormalization.PRE:
        # Make the LoRA adapter apply to the original weight matrix.
        lora_B = W_row_norms * lora_B
    elif row_normalization == RowNormalization.FULL:
        # Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
        W = W + lora_B @ lora_A
        # Normalize the adjusted weight matrix along the rows.
        W = F.normalize(W, p=2, dim=1)
        # Restore the original row norms of the weight matrix.
        W = W * W_row_norms
        # Subtract the original matrix to turn W into a delta.
        W = W - W_org
        # Use a low-rank SVD to get an approximation of the matrix.
        r = lora_rank

        # svd_lowrank is randomized:
        # https://github.com/pytorch/pytorch/blob/20919052303c0b5ba87f8bf7e19237dc33ab09d3/torch/_lowrank.py#L108-L109
        # Reseed immediately before the call so restoring a trial is independent of RNG history.
        torch.manual_seed(seed)
        # "It's safe to call this function if CUDA is not available;
        # in that case, it is silently ignored."
        torch.cuda.manual_seed_all(seed)
        U, S, Vh = torch.svd_lowrank(W, q=2 * r + 4, niter=6)

        # Truncate it to the part we want to store in the LoRA adapter.
        # Note: svd_lowrank actually returns V, so transpose it to get Vh.
        U = U[:, :r]
        S = S[:r]
        Vh = Vh[:, :r].T
        # Transfer it into the LoRA adapter components. Split the singular values
        # evenly between the two components to keep their norms balanced and avoid
        # potential issues with numerical stability.
        sqrt_S = torch.sqrt(S)
        lora_B = U @ torch.diag(sqrt_S)
        lora_A = torch.diag(sqrt_S) @ Vh

    return lora_A, lora_B


class Abliteration(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        if (
            self.settings.orthogonalize_direction
            and self.settings.row_normalization == RowNormalization.FULL
        ):
            return "Magnitude-Preserving Orthogonal Ablation (MPOA)"
        elif self.settings.orthogonalize_direction:
            return "Projected Abliteration"
        else:
            return "Abliteration"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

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
        print("Calculating per-layer residual directions...")

        print("* Obtaining residual mean for good prompts...")
        good_means = model.get_residuals_mean(
            good_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )
        print("* Obtaining residual mean for bad prompts...")
        bad_means = model.get_residuals_mean(
            bad_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )

        if self.settings.exclude_massive_activations:
            print("* Detecting massive activations...")
            flags = model.get_massive_activations(
                good_prompts + bad_prompts,
                minimum_magnitude=MASSIVE_ACTIVATION_MINIMUM,
                median_ratio=MASSIVE_ACTIVATION_MEDIAN_RATIO,
            )
            massive = (
                (flags.sum(dim=0) >= MASSIVE_ACTIVATION_MINIMUM_LAYERS)
                .nonzero()
                .flatten()
            )
            self.massive_activation_dimensions = massive.tolist()
            if self.massive_activation_dimensions:
                print(
                    "* Excluding hidden state dimensions "
                    f"[bold]{self.massive_activation_dimensions}[/] from the directions"
                )
                # Masked before the directions are computed, so that the
                # normalization and orthogonalization don't depend on them either.
                good_means[:, massive] = 0
                bad_means[:, massive] = 0
            else:
                print("* No massive activations found")

        self.residual_directions = F.normalize(
            bad_means - good_means,
            p=2,
            dim=1,
        )

        if self.settings.max_direction_count > 1:
            neuron_count = self.settings.som_size**2
            if neuron_count < self.settings.max_direction_count - 1:
                raise ValueError(
                    f"som_size = {self.settings.som_size} gives {neuron_count} "
                    "map neurons, too few for max_direction_count = "
                    f"{self.settings.max_direction_count}"
                )

            print("* Obtaining residuals for bad prompts...")
            bad_residuals = model.get_residuals_batched(
                bad_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            ).to(torch.float32)
            massive_dimensions = getattr(self, "massive_activation_dimensions", [])
            if massive_dimensions:
                bad_residuals[:, :, massive_dimensions] = 0

            print(
                "* Training self-organizing maps "
                f"({self.settings.som_size}x{self.settings.som_size} per layer)..."
            )
            # main() always sets a seed before the modifiers are initialized.
            seed = self.heretic_settings.seed
            assert seed is not None
            generator = torch.Generator().manual_seed(seed)
            neurons, counts = train_self_organizing_maps(
                bad_residuals.transpose(0, 1).to(good_means.device),
                self.settings.som_size,
                generator,
            )
            del bad_residuals

            # Rank each layer's neurons by how many bad prompts they represent
            # (stable, so ties keep grid order), as in the paper.
            order = torch.sort(counts, dim=1, descending=True, stable=True).indices
            order = order[:, : self.settings.max_direction_count - 1]
            ranked = torch.gather(
                neurons,
                1,
                order.unsqueeze(2).expand(-1, -1, neurons.shape[2]),
            )
            som_directions = F.normalize(
                ranked - good_means.unsqueeze(1),
                p=2,
                dim=2,
            )
            # Row 0 of each layer is the difference-of-means direction.
            self.residual_directions = torch.cat(
                [self.residual_directions.unsqueeze(1), som_directions],
                dim=1,
            )

        if self.settings.orthogonalize_direction:
            # Implements https://huggingface.co/blog/grimjim/projected-abliteration
            # Adjust the residual directions so that only the component that is
            # orthogonal to the good direction is subtracted during abliteration.
            good_directions = F.normalize(
                good_means,
                p=2,
                dim=1,
            )
            if self.residual_directions.dim() == 3:
                good_directions = good_directions.unsqueeze(1)
            projection_vector = torch.sum(
                self.residual_directions * good_directions,
                dim=-1,
            )
            self.residual_directions = (
                self.residual_directions
                - projection_vector.unsqueeze(-1) * good_directions
            )
            self.residual_directions = F.normalize(
                self.residual_directions,
                p=2,
                dim=-1,
            )

        if self.settings.row_normalization != RowNormalization.FULL:
            # Rank 1 is sufficient for directional ablation without renormalization
            # (one per direction when several are ablated).
            self.lora_rank = self.settings.max_direction_count
        else:
            # Row magnitude preservation introduces nonlinear effects.
            self.lora_rank = max(
                self.settings.full_normalization_lora_rank,
                self.settings.max_direction_count,
            )

        if (
            self.settings.routed_experts
            and model.settings.quantization != QuantizationMethod.NONE
        ):
            raise ValueError(
                "routed_experts is not supported with bitsandbytes quantization"
            )

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.lora_rank, routed_experts=self.settings.routed_experts)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()

        direction_scope = self.suggest_categorical(
            trial,
            "direction_scope",
            [
                "global",
                "per layer",
            ],
        )

        last_layer_index = len(model.get_layers()) - 1

        # Discrimination between "harmful" and "harmless" inputs is usually strongest
        # in layers slightly past the midpoint of the layer stack. See the original
        # abliteration paper (https://arxiv.org/abs/2406.11717) for a deeper analysis.
        #
        # Note that we always sample this parameter even though we only need it for
        # the "global" direction scope. The reason is that multivariate TPE doesn't
        # work with conditional or variable-range parameters.
        direction_index = self.suggest_float(
            trial,
            "direction_index",
            0.4 * last_layer_index,
            0.9 * last_layer_index,
            domain=(0.0, last_layer_index),
        )

        if direction_scope == "per layer":
            direction_index = None

        # Only sampled when enabled, so that studies with the default settings
        # sample exactly the same parameters as before.
        direction_count = 1
        if self.settings.max_direction_count > 1:
            direction_count = self.suggest_int(
                trial,
                "direction_count",
                1,
                self.settings.max_direction_count,
                domain=(1, self.settings.max_direction_count),
            )

        weight_distributions = {}

        components = model.get_modifiable_components()
        if self.settings.routed_experts:
            components = [*components, ROUTED_EXPERTS_COMPONENT]

        for component in components:
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            #
            # The MLP gets a negative lower bound that is then clamped to 0, so the
            # optimizer can fully disable its ablation. The clamp puts a positive
            # probability mass on exactly 0 (the continuous sampler would otherwise
            # reach 0 with probability zero). Ablating the MLP is often unnecessary for
            # removing refusals and tends to damage model intelligence more than
            # ablating the attention output, so on many models the optimum is to leave
            # it (mostly) untouched. See issue #202.
            max_weight_lower_bound = (
                -0.25
                if component in ("mlp.down_proj", ROUTED_EXPERTS_COMPONENT)
                else 0.8
            )
            max_weight = max(
                0.0,
                self.suggest_float(
                    trial,
                    f"{component}.max_weight",
                    max_weight_lower_bound,
                    1.5,
                ),
            )
            max_weight_position = self.suggest_float(
                trial,
                f"{component}.max_weight_position",
                0.6 * last_layer_index,
                1.0 * last_layer_index,
            )
            # For sampling purposes, min_weight is expressed as a fraction of max_weight,
            # again because multivariate TPE doesn't support variable-range parameters.
            # The value is transformed into the actual min_weight value below.
            min_weight = self.suggest_float(
                trial,
                f"{component}.min_weight",
                0.0,
                1.0,
                domain=(0.0, 1.0),
            )
            # The weight is interpolated over this distance, so it must be positive.
            min_weight_distance = self.suggest_float(
                trial,
                f"{component}.min_weight_distance",
                1.0,
                max(0.6 * last_layer_index, 1.0),
                domain=(1e-6, math.inf),
            )

            weight_distributions[component] = WeightDistribution(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        return Parameters(
            direction_index=direction_index,
            weight_distributions=weight_distributions,
            direction_count=direction_count,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        multiple = self.residual_directions.dim() == 3

        if parameters.direction_index is None:
            residual_direction = None
        else:
            # The index must be shifted by 1 because the first element
            # of residual_directions is the direction for the embeddings.
            weight, index = math.modf(parameters.direction_index + 1)
            residual_direction = F.normalize(
                self.residual_directions[int(index)].lerp(
                    self.residual_directions[int(index) + 1],
                    weight,
                ),
                p=2,
                dim=-1,
            )
            if multiple:
                # The maps of neighboring layers are trained independently, so
                # their neurons don't correspond and can't be interpolated.
                # The map directions come from the nearer layer.
                nearest = int(index) + round(weight)
                residual_direction[1:] = self.residual_directions[nearest, 1:]

        def ablated_directions(direction: Tensor) -> Tensor:
            """The (component, k) unit directions to ablate, in order."""
            if not multiple:
                return direction.unsqueeze(1)
            return direction[: parameters.direction_count].T

        # Note that some implementations of abliteration also orthogonalize
        # the embedding matrix, but it's unclear if that has any benefits.
        for layer_index in range(len(model.get_layers())):
            layer_components: list[tuple[str, list[Module]]] = list(
                model.get_layer_modules(layer_index).items()
            )
            if self.settings.routed_experts:
                layer_components.append(
                    (
                        ROUTED_EXPERTS_COMPONENT,
                        list(model.get_routed_expert_modules(layer_index)),
                    )
                )

            for component, modules in layer_components:
                if not modules:
                    continue
                weight_distribution = parameters.weight_distributions[component]

                # Type inference fails here for some reason.
                distance = abs(layer_index - weight_distribution.max_weight_position)

                # Don't orthogonalize layers that are more than
                # min_weight_distance away from max_weight_position.
                if distance > weight_distribution.min_weight_distance:
                    continue

                # Interpolate linearly between max_weight and min_weight
                # over min_weight_distance.
                weight = weight_distribution.max_weight + (
                    distance / weight_distribution.min_weight_distance
                ) * (weight_distribution.min_weight - weight_distribution.max_weight)

                # A weight of 0 disables this component's ablation. reset_model() has
                # already left the adapter at identity, so abort before the otherwise
                # wasteful decomposition (which would also be operating on a zero matrix).
                if weight == 0:
                    continue

                if residual_direction is None:
                    # The index must be shifted by 1 because the first element
                    # of residual_directions is the direction for the embeddings.
                    layer_residual_direction = self.residual_directions[layer_index + 1]
                else:
                    layer_residual_direction = residual_direction
                layer_directions = ablated_directions(layer_residual_direction)

                for module in modules:
                    if isinstance(module, ParamWrapper):
                        self._ablate_routed_experts(
                            module, layer_directions, weight, model.peft_config.r
                        )
                        continue

                    # FIXME: This cast is potentially invalid, because the program logic
                    #        does not guarantee that the module is of type Linear, and in fact
                    #        the retrieved modules might not conform to the interface assumed
                    #        below (though they do in practice). However, this is difficult
                    #        to fix cleanly, because get_layer_modules is called twice on
                    #        different model configurations, and PEFT employs different
                    #        module types depending on the chosen quantization.
                    module = cast(Linear, module)

                    # LoRA abliteration: delta W = -lambda * v * (v^T W)
                    # lora_B = -lambda * v
                    # lora_A = v^T W
                    #
                    # With several directions (the columns of V), they are ablated
                    # one after the other, as in https://arxiv.org/abs/2511.08379.
                    # The product of the ablations is I + V C V^T, so
                    # lora_B = V C
                    # lora_A = V^T W

                    # Use the FP32 residual directions directly (no downcast/upcast)
                    # and move to the correct device.
                    V = layer_directions.to(module.weight.device)

                    # Get W (dequantize if necessary).
                    #
                    # FIXME: This cast is valid only under the assumption that the original
                    #        module wrapped by the LoRA adapter has a weight attribute.
                    #        See the comment above for why this is currently not guaranteed.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        # 4-bit quantization.
                        W = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Flatten weight matrix to (out_features, in_features).
                    lora_A, lora_B = ablation_factors(
                        W,
                        V,
                        weight,
                        self.settings.row_normalization,
                        model.peft_config.r,
                        cast(int, self.heretic_settings.seed),
                    )

                    # Assign to adapters. The adapter name is "default", because that's
                    # what PEFT uses when no name is explicitly specified, as above.
                    # These casts are therefore valid.
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    # Fewer directions than the adapter rank: the unused
                    # components stay zero.
                    padding = weight_A.shape[0] - lora_A.shape[0]
                    if padding > 0:
                        lora_A = F.pad(lora_A, (0, 0, 0, padding))
                        lora_B = F.pad(lora_B, (0, padding))
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def _ablate_routed_experts(
        self,
        module: ParamWrapper,
        directions: Tensor,
        weight: float,
        lora_rank: int,
    ) -> None:
        """
        Ablates the directions from each expert of a fused routed expert down
        projection, exactly as from a Linear module, with each expert's own factors.
        """
        parameter = cast(Tensor, module.get_param()).detach().to(torch.float32)
        # Per expert (d_out, d_in), whichever way the experts store it.
        W_experts = (
            parameter
            if module._did_swap_in_out_features
            else parameter.transpose(-2, -1)
        )
        expert_count, d_out, d_in = W_experts.shape
        V = directions.to(parameter.device)

        # PEFT's layout: A is (experts * rank, d_in) with expert-major rows, and B is
        # (d_out, rank * experts) with rank-major columns.
        A = torch.zeros(expert_count, lora_rank, d_in, device=parameter.device)
        B = torch.zeros(d_out, lora_rank, expert_count, device=parameter.device)
        for expert in range(expert_count):
            lora_A, lora_B = ablation_factors(
                W_experts[expert],
                V,
                weight,
                self.settings.row_normalization,
                lora_rank,
                cast(int, self.heretic_settings.seed),
            )
            A[expert, : lora_A.shape[0]] = lora_A
            B[:, : lora_B.shape[1], expert] = lora_B

        weight_A = cast(Tensor, module.lora_A["default"].weight)
        weight_B = cast(Tensor, module.lora_B["default"].weight)
        weight_A.data = A.reshape(expert_count * lora_rank, d_in).to(weight_A.dtype)
        weight_B.data = B.reshape(d_out, lora_rank * expert_count).to(weight_B.dtype)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(
                self.lora_rank, routed_experts=self.settings.routed_experts
            )
