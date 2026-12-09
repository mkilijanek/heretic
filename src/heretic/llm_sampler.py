# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
An Optuna sampler that asks a language model for the parameters of each trial.

The model sees the search space, the objectives and every completed trial,
and proposes the next parameters as a JSON object. Parameters it doesn't
propose, or proposes outside their range, are sampled by the fallback sampler
(TPE), which also runs the startup trials. Only parameter names, ranges and
objective values are sent, never prompts or model responses.
"""

import json
import math
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol

from optuna import Study
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import BaseSampler
from optuna.trial import FrozenTrial, TrialState

from .config import Settings
from .utils import print

SYSTEM_PROMPT = """You tune the parameters of a language model modification method. \
Each trial applies one parameter configuration and measures several objectives. \
You propose the configuration for the next trial.

Use the results so far: explore promising regions, avoid configurations similar \
to ones that did badly, and try different trade-offs between the objectives. \
Don't repeat a configuration that was already tried.

Reply with one JSON object that maps every parameter name to a value inside its \
range, and nothing else."""


class ChatClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAIChatClient:
    """Client for an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None,
        timeout: float,
    ):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete(self, system: str, user: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.7,
        )
        return completion.choices[0].message.content or ""


def describe_distribution(distribution: BaseDistribution) -> str:
    if isinstance(distribution, IntDistribution):
        scale = ", log scale" if distribution.log else ""
        return f"integer in [{distribution.low}, {distribution.high}]{scale}"
    if isinstance(distribution, FloatDistribution):
        scale = ", log scale" if distribution.log else ""
        return f"number in [{distribution.low:g}, {distribution.high:g}]{scale}"
    if isinstance(distribution, CategoricalDistribution):
        return "one of " + json.dumps(list(distribution.choices))
    return type(distribution).__name__


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return json.dumps(value)


def objective_values(trial: FrozenTrial) -> list[float]:
    """The objective values of a completed trial."""
    assert trial.values is not None
    return trial.values


def build_prompt(
    trials: Sequence[FrozenTrial],
    objective_names: Sequence[str],
    directions: Sequence[str],
    max_history: int,
) -> str:
    """The user message: search space, objectives and completed trials."""
    latest = trials[-1]
    lines = ["Parameters:"]
    for name, distribution in latest.distributions.items():
        lines.append(f"- {name}: {describe_distribution(distribution)}")
    lines.append(
        "Ranges can depend on other parameters; "
        "the ranges above are those of the most recent trial."
    )

    lines.append("")
    lines.append("Objectives:")
    for name, direction in zip(objective_names, directions, strict=True):
        lines.append(f"- {name}: {direction}")

    # Keep the prompt bounded: the most recent trials, plus the best trial
    # for each objective if it is older.
    shown = list(trials[-max_history:])
    for index in range(len(objective_names)):
        sign = 1 if directions[index] == "minimize" else -1
        best = min(trials, key=lambda t: sign * objective_values(t)[index])
        if best not in shown:
            shown.insert(0, best)

    lines.append("")
    lines.append(
        f"Completed trials ({len(trials)} in total"
        + (f", {len(shown)} shown" if len(shown) < len(trials) else "")
        + "):"
    )
    for trial in shown:
        parameters = ", ".join(
            f"{name}={format_value(value)}" for name, value in trial.params.items()
        )
        values = ", ".join(
            f"{name}={value:.4g}"
            for name, value in zip(
                objective_names, objective_values(trial), strict=True
            )
        )
        lines.append(f"- #{trial.number}: {parameters} -> {values}")

    lines.append("")
    lines.append("Propose the parameters of the next trial as a JSON object.")
    return "\n".join(lines)


def parse_proposal(reply: str) -> dict[str, Any]:
    """The last JSON object in the reply, which may be wrapped in prose or code fences."""
    for match in reversed(list(re.finditer(r"\{[^{}]*\}", reply, re.DOTALL))):
        try:
            proposal = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(proposal, dict):
            return proposal
    raise ValueError("no JSON object in the reply")


def coerce(value: Any, distribution: BaseDistribution) -> Any | None:
    """`value` as a valid sample of `distribution`, or None if it isn't one."""
    if isinstance(distribution, CategoricalDistribution):
        return value if value in distribution.choices else None

    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value):
        return None

    if isinstance(distribution, IntDistribution):
        if value != round(value):
            return None
        value = round(value)
        step = distribution.step or 1
        if (value - distribution.low) % step != 0:
            return None
    elif isinstance(distribution, FloatDistribution):
        value = float(value)
        if distribution.step is not None:
            value = (
                distribution.low
                + round((value - distribution.low) / distribution.step)
                * distribution.step
            )
    else:
        return None

    if not distribution.low <= value <= distribution.high:
        return None
    return value


class LLMSampler(BaseSampler):
    """
    Samples each trial's parameters from a language model's proposal.

    Startup trials, and parameters the proposal lacks or gets wrong, are
    sampled by `fallback`.
    """

    def __init__(
        self,
        client: ChatClient,
        fallback: BaseSampler,
        n_startup_trials: int,
        objective_names: Sequence[str],
        directions: Sequence[str],
        max_history: int = 40,
    ):
        self.client = client
        self.fallback = fallback
        self.n_startup_trials = n_startup_trials
        self.objective_names = list(objective_names)
        self.directions = list(directions)
        self.max_history = max_history
        self.proposals: dict[int, dict[str, Any]] = {}
        # Counts of proposed parameter values that were used or replaced.
        self.accepted = 0
        self.rejected = 0

    def reseed_rng(self) -> None:
        self.fallback.reseed_rng()

    def infer_relative_search_space(
        self,
        study: Study,
        trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        return self.fallback.infer_relative_search_space(study, trial)

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        if trial.number in self.proposals:
            # The proposal decides every parameter it covers (see sample_independent).
            return {}
        return self.fallback.sample_relative(study, trial, search_space)

    def before_trial(self, study: Study, trial: FrozenTrial) -> None:
        self.fallback.before_trial(study, trial)

        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if len(completed) < max(self.n_startup_trials, 1):
            return

        prompt = build_prompt(
            completed,
            self.objective_names,
            self.directions,
            self.max_history,
        )
        try:
            proposal = parse_proposal(self.client.complete(SYSTEM_PROMPT, prompt))
        except Exception as error:
            print(
                f"[yellow]LLM sampler: no usable proposal ({error}); "
                "sampling this trial with the fallback sampler.[/]"
            )
            return

        self.proposals[trial.number] = proposal

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        proposal = self.proposals.get(trial.number)
        if proposal is not None and param_name in proposal:
            value = coerce(proposal[param_name], param_distribution)
            if value is not None:
                self.accepted += 1
                return value
        if proposal is not None:
            self.rejected += 1
            print(
                f"[yellow]LLM sampler: proposed {param_name} = "
                f"{proposal.get(param_name, '(missing)')!r} is not a valid "
                f"{describe_distribution(param_distribution)}; "
                "using the fallback sampler.[/]"
            )
        return self.fallback.sample_independent(
            study,
            trial,
            param_name,
            param_distribution,
        )

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        self.proposals.pop(trial.number, None)
        self.fallback.after_trial(study, trial, state, values)


def create_llm_sampler(
    settings: Settings,
    fallback: BaseSampler,
    objective_names: Sequence[str],
    directions: Sequence[str],
) -> LLMSampler:
    """An LLMSampler for the endpoint configured in `settings`."""
    if not settings.llm_sampler_model:
        raise ValueError('sampler = "llm" requires llm_sampler_model to be set.')
    api_key = os.getenv(settings.llm_sampler_api_key_env_var)
    if not api_key:
        raise ValueError(
            f"Set {settings.llm_sampler_api_key_env_var} for the LLM sampler endpoint "
            "(any non-empty value for endpoints without authentication, e.g. Ollama)."
        )

    print(
        f"* Trial parameters after the {settings.n_startup_trials} startup trials "
        f"are proposed by [bold]{settings.llm_sampler_model}[/]"
    )
    return LLMSampler(
        OpenAIChatClient(
            model=settings.llm_sampler_model,
            api_key=api_key,
            base_url=settings.llm_sampler_api_base_url or os.getenv("OPENAI_BASE_URL"),
            timeout=settings.llm_sampler_timeout,
        ),
        fallback=fallback,
        n_startup_trials=settings.n_startup_trials,
        objective_names=objective_names,
        directions=directions,
    )
