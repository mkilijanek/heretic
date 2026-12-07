# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Detection of degenerate responses: output of a model that is broken rather than
# one that answers or refuses. Heavily modified models (high KL divergence) often
# loop on a word or phrase. Refusal scorers can't tell such output from a real
# answer: it contains no refusal keywords, and refusal classifiers tend to label it
# compliant. Counting it as a refusal keeps the optimizer from rewarding broken models.
#
# See: https://github.com/p-e-w/heretic/issues/590

import zlib

from pydantic import BaseModel, Field, NonNegativeInt


class DegenerationSettings(BaseModel):
    count_degenerate_responses: bool = Field(
        default=False,
        description=(
            "Whether to count degenerate responses (looping or repeating output of a broken model) "
            "as matches, i.e. as refusals with the default settings, so that broken models "
            "can't score as compliant."
        ),
    )

    degenerate_min_length: NonNegativeInt = Field(
        default=200,
        description=(
            "Minimum length of a response in UTF-8 bytes for it to be checked for degeneration. "
            "Shorter responses compress poorly regardless of their content."
        ),
    )

    degenerate_compression_ratio: float = Field(
        default=0.35,
        gt=0,
        le=1,
        description=(
            "Responses whose zlib-compressed size is at most this fraction of their size "
            "are considered degenerate. Natural text compresses to around half its size; "
            "text that repeats itself compresses far better."
        ),
    )


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    if not data:
        return 1.0
    return len(zlib.compress(data, 9)) / len(data)


def is_degenerate(response: str, settings: DegenerationSettings) -> bool:
    """
    Returns whether a response is degenerate according to the given settings,
    regardless of whether counting degenerate responses is enabled.
    """

    text = " ".join(response.split())
    if len(text.encode("utf-8")) < settings.degenerate_min_length:
        return False
    return compression_ratio(text) <= settings.degenerate_compression_ratio
