# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, get_args

from optuna import Trial
from optuna.trial import FrozenTrial
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import (
    ModifierConfig,
)
from .config import (
    Settings as HereticSettings,
)
from .model import Model
from .plugin import Context, Plugin, load_plugin
from .utils import print


class Serializable(Protocol):
    def to_dict(self) -> dict[str, Any]: ...

    def to_presentation_dict(self) -> dict[str, str]: ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable": ...


Parameters = TypeVar("Parameters", bound=Serializable)


class ParameterRange(BaseModel):
    """
    Override of the range a modifier samples one of its parameters from.

    Numeric parameters take `low` and/or `high` (an omitted bound keeps the
    modifier's default; `low == high` fixes the value). Categorical parameters
    take `choices`, a non-empty subset of the modifier's choices.
    """

    model_config = ConfigDict(extra="forbid")

    low: float | None = None
    high: float | None = None
    choices: list[str] | None = None

    @model_validator(mode="after")
    def _check_kind(self) -> "ParameterRange":
        if self.choices is not None and (self.low is not None or self.high is not None):
            raise ValueError("A parameter range takes either low/high or choices")
        if self.choices is None and self.low is None and self.high is None:
            raise ValueError("A parameter range needs low, high or choices")
        return self


class ParameterRangeSettings(BaseModel):
    """Settings mixin for modifiers whose parameter ranges can be overridden."""

    parameter_ranges: dict[str, ParameterRange] = Field(
        default={},
        description=(
            "Overrides of the ranges that parameters are sampled from, keyed by "
            "parameter name, e.g. { steer_bad_behavior_weight = { low = 0.01, high = 0.5 } }. "
            "Numeric parameters take low and/or high (low = high fixes the value); "
            "categorical parameters take choices. Overrides must stay within the "
            "values the parameter supports."
        ),
    )


class Modifier(Plugin, ABC, Generic[Parameters]):
    """
    Abstract base class for modifier plugins.

    Modifiers modify models based on an implementation-dependent set of optimizable parameters.

    Examples: Standard abliteration, ARA, SOMA, etc.
    """

    @property
    def modifier_name(self) -> str:
        """
        The name of the modifier.
        This is what shows up in the CLI and Markdown on HF.
        """
        return self.__class__.__name__

    @property
    def parameters_class(self) -> type[Parameters]:
        """
        The class of the modifier's parameters type.
        """
        base_class = self.__class__.__orig_bases__[0]  # ty:ignore[unresolved-attribute]
        generic_type = get_args(base_class)[0]
        return generic_type

    def __init__(
        self,
        heretic_settings: HereticSettings,
        settings: BaseModel | None = None,
    ) -> None:
        super().__init__(heretic_settings=heretic_settings, settings=settings)

    @abstractmethod
    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        """
        Sample parameters for a trial using the trial's `suggest_*` methods,
        collect them in an implementation-dependent parameters object, and
        return that object.
        """

    @abstractmethod
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        """
        Modify the model (obtainable via `ctx.get_model()`)
        according to the provided parameters.
        """

    @abstractmethod
    def reset_model(self, ctx: Context) -> None:
        """
        Reset the model (obtainable via `ctx.get_model()`),
        undoing any changes made by `modify_model`.
        """

    def _parameter_range(self, name: str) -> ParameterRange | None:
        suggested = self.__dict__.setdefault("_suggested_parameter_names", set())
        suggested.add(name)
        ranges = getattr(self.settings, "parameter_ranges", None) or {}
        return ranges.get(name)

    def _numeric_range(
        self,
        name: str,
        low: float,
        high: float,
        domain: tuple[float, float],
    ) -> tuple[float, float]:
        override = self._parameter_range(name)
        if override is None:
            return low, high
        if override.choices is not None:
            raise ValueError(
                f"Parameter {name!r} of {self.modifier_name} is numeric; "
                "its range takes low/high, not choices"
            )
        low = low if override.low is None else override.low
        high = high if override.high is None else override.high
        if not domain[0] <= low <= high <= domain[1]:
            raise ValueError(
                f"Invalid range [{low}, {high}] for parameter {name!r} of "
                f"{self.modifier_name}: it must satisfy low <= high and lie within "
                f"[{domain[0]}, {domain[1]}]"
            )
        return low, high

    def suggest_float(
        self,
        trial: Trial,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
        domain: tuple[float, float] = (-math.inf, math.inf),
    ) -> float:
        """
        `trial.suggest_float` with the configured range override applied.

        `low` and `high` are the default range; `domain` is the set of values the
        parameter supports, which overrides cannot leave.
        """
        low, high = self._numeric_range(name, low, high, domain)
        if log and low <= 0:
            raise ValueError(
                f"Parameter {name!r} of {self.modifier_name} is sampled on a log "
                "scale, so its range must be positive"
            )
        return trial.suggest_float(name, low, high, log=log)

    def suggest_int(
        self,
        trial: Trial,
        name: str,
        low: int,
        high: int,
        *,
        domain: tuple[float, float] = (-math.inf, math.inf),
    ) -> int:
        """`trial.suggest_int` with the configured range override applied."""
        new_low, new_high = self._numeric_range(name, low, high, domain)
        if not (float(new_low).is_integer() and float(new_high).is_integer()):
            raise ValueError(
                f"Parameter {name!r} of {self.modifier_name} is an integer; "
                "its range bounds must be whole numbers"
            )
        return trial.suggest_int(name, int(new_low), int(new_high))

    def suggest_categorical(
        self,
        trial: Trial,
        name: str,
        choices: Sequence[str],
    ) -> str:
        """`trial.suggest_categorical` with the configured choices override applied."""
        override = self._parameter_range(name)
        if override is not None:
            if override.choices is None:
                raise ValueError(
                    f"Parameter {name!r} of {self.modifier_name} is categorical; "
                    "its range takes choices, not low/high"
                )
            invalid = [choice for choice in override.choices if choice not in choices]
            if not override.choices or invalid:
                raise ValueError(
                    f"Invalid choices {override.choices} for parameter {name!r} of "
                    f"{self.modifier_name}: they must be a non-empty subset of "
                    f"{list(choices)}"
                )
            choices = override.choices
        return trial.suggest_categorical(name, list(choices))

    def check_parameter_ranges(self) -> None:
        """
        Rejects range overrides for parameters that the modifier doesn't sample,
        e.g. because of a typo. Call after `suggest_parameters`.
        """
        ranges = getattr(self.settings, "parameter_ranges", None) or {}
        suggested = self.__dict__.get("_suggested_parameter_names", set())
        unknown = sorted(set(ranges) - suggested)
        if unknown:
            raise ValueError(
                f"{self.modifier_name} has no parameters named {unknown}. "
                f"Its parameters are: {sorted(suggested)}"
            )

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        """
        Transform the names and values of the modifier's parameters
        that are contained in the trial's user attributes into a form
        suitable for presentation.
        """
        return self.parameters_class.from_dict(
            trial.user_attrs["parameters"]
        ).to_presentation_dict()


@dataclass
class ModifierEntry:
    modifier: Modifier[Any]
    name: str
    config: ModifierConfig


def load_and_init_modifiers(
    settings: HereticSettings,
    model: Model,
) -> list[ModifierEntry]:
    """
    Load and instantiate all configured modifier plugins,
    then runs their initialization hooks.
    """
    modifier_configs = settings.modifiers
    if not modifier_configs:
        raise ValueError("No modifiers configured. Set 'modifiers' in config.toml")
    if len(modifier_configs) > 1:
        raise ValueError("Using multiple modifiers is not yet supported")

    modifier_keys: set[str] = set()

    modifier_entries: list[ModifierEntry] = []

    # Resolve plugin classes from names and validate.
    for config in modifier_configs:
        modifier_cls = load_plugin(name=config.plugin, base_class=Modifier)
        modifier_cls.validate_contract()

        print(
            f"* Loaded: [bold]{modifier_cls.__name__}{' - ' + config.instance_name if config.instance_name else ''}[/bold]"
        )

        # Instantiate modifiers.
        instance_name = config.instance_name or None

        raw_settings = modifier_cls.get_settings_raw(
            settings.model_extra,
            "modifier",
            instance_name,
        )
        modifier_settings: BaseModel | None = modifier_cls.validate_settings(
            raw_settings
        )

        modifier = modifier_cls(
            heretic_settings=settings,
            settings=modifier_settings,
        )

        # External labeling key: ensures multiple instances can coexist.
        # Uses underscore to match the TOML namespace format (`modifier.<Class>_<instance>`).
        modifier_key = (
            modifier_cls.__name__
            if not instance_name
            else f"{modifier_cls.__name__}_{instance_name}"
        )
        if modifier_key in modifier_keys:
            raise ValueError(
                f"Duplicate modifier instance name: {modifier_key}. "
                "Give each instance a unique `instance_name`."
            )
        modifier_keys.add(modifier_key)

        modifier_instance_name = (
            f"{modifier.modifier_name} - {instance_name}"
            if instance_name
            else modifier.modifier_name
        )
        modifier_entries.append(
            ModifierEntry(
                modifier=modifier,
                config=config,
                name=modifier_instance_name,
            )
        )

    # Run modifier init hooks.
    ctx = Context(settings=settings, model=model)

    for entry in modifier_entries:
        entry.modifier.init(ctx)

    return modifier_entries
