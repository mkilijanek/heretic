# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
import re

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import format_dataset_specification, is_hf_path, print


def kl_divergence_batchmean(logprobs: Tensor, baseline_logprobs: Tensor) -> float:
    """
    KL(baseline || current), summed over the vocabulary and averaged over prompts.

    Equal to ``F.kl_div(..., reduction="batchmean", log_target=True)``, except
    that tokens the baseline gives probability 0 (logit -inf, e.g. masked by
    the model) contribute 0, as KL divergence defines, instead of making the
    result NaN through 0 * -inf. A NaN result (e.g. from NaN logits of a
    broken modification) is reported as infinitely bad: Optuna discards trials
    with NaN values as failed, so the sampler would learn nothing from them.
    """
    terms = F.kl_div(logprobs, baseline_logprobs, reduction="none", log_target=True)
    terms = terms.masked_fill(baseline_logprobs == -math.inf, 0)
    kl_divergence = (terms.sum() / logprobs.shape[0]).item()
    return math.inf if math.isnan(kl_divergence) else kl_divergence


class Settings(BaseModel):
    reference_model: str | None = Field(
        default=None,
        description=(
            "Hugging Face model ID or local path of the checkpoint to measure KL "
            "divergence from. Unset means the model being modified. Set it to the "
            "original model when the model being modified is already an edited "
            "checkpoint (e.g. for backward restoration)."
        ),
    )

    reference_model_commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the reference model.",
    )

    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts used to measure KL divergence from original model.",
    )


class KLDivergence(Scorer):
    """
    KL divergence between current model and baseline.

    Measures how much the model's behavior has drifted from baseline.
    Lower is better (less damage).
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        # A separate reference checkpoint can only be recovered if it is pinned.
        return self.settings.reference_model is None or bool(
            is_hf_path(self.settings.reference_model)
            and re.fullmatch(
                r"[0-9a-f]{40}", self.settings.reference_model_commit or ""
            )
        )

    @property
    def score_name(self) -> str:
        return "KL divergence"

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading KL divergence evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")
        if not self.prompts:
            raise ValueError("KLDivergence scorer requires at least one prompt")

        print("* Obtaining baseline first-token probability distributions...")
        if self.settings.reference_model is None:
            baseline_logits = ctx.get_logits(self.prompts)
        else:
            print(f"* Using reference model [bold]{self.settings.reference_model}[/]")
            with ctx.get_model().reference_model(
                self.settings.reference_model,
                self.settings.reference_model_commit,
            ) as reference:
                baseline_logits = reference.get_logits_batched(self.prompts).cpu()
        if baseline_logits.dtype in (torch.float16, torch.bfloat16):
            baseline_logits = baseline_logits.float()

        self._baseline_logprobs = F.log_softmax(baseline_logits, dim=-1)

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self.prompts)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        logprobs = F.log_softmax(logits, dim=-1)

        kl_divergence = kl_divergence_batchmean(
            logprobs, self._baseline_logprobs.to(logprobs.device)
        )

        return Score(
            value=kl_divergence,
            rich_display=f"[bold]{kl_divergence:.4f}[/]",
            md_display=f"{kl_divergence:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        if self.settings.reference_model is not None:
            # The unmodified model differs from a separate reference.
            return self.get_score(ctx)
        return Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )
