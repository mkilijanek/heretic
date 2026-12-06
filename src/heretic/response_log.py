# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .utils import Prompt


class ResponseLog:
    """
    Appends generated responses to a JSON Lines file, one object per response.

    Each record contains:

    - `session_id`: random ID shared by all records of one Heretic run,
      so that runs appending to the same file can be told apart.
    - `time`: UTC time at which the batch of responses was written.
    - `phase`: "baseline" (original model), "trial" (during optimization)
      or "evaluation" (when evaluating a separate model).
    - `trial`: the trial index shown in the console, or null outside of trials.
    - `model`: the model that generated the response.
    - `system`, `prompt`, `response`: the system prompt, user prompt and response.

    Responses are logged exactly as generated, without any classification,
    because the meaning of a response depends on the scorers that consume it.
    Responses that several scorers request for the same prompts are generated,
    and therefore logged, only once per evaluation.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.session_id = uuid4().hex
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        phase: str,
        trial: int | None,
        model: str,
        prompts: list[Prompt],
        responses: list[str],
    ) -> None:
        if len(prompts) != len(responses):
            raise ValueError(
                f"Got {len(responses)} responses for {len(prompts)} prompts"
            )

        time = datetime.now(timezone.utc).isoformat(timespec="seconds")
        lines = [
            json.dumps(
                {
                    "session_id": self.session_id,
                    "time": time,
                    "phase": phase,
                    "trial": trial,
                    "model": model,
                    "system": prompt.system,
                    "prompt": prompt.user,
                    "response": response,
                },
                ensure_ascii=False,
            )
            + "\n"
            for prompt, response in zip(prompts, responses, strict=True)
        ]

        # One write call per batch keeps the records of a batch together.
        with self.path.open("a", encoding="utf-8") as file:
            file.write("".join(lines))
