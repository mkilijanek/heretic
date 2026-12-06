# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

from heretic.config import Settings
from heretic.plugin import Context
from heretic.response_log import ResponseLog
from heretic.utils import Prompt

PROMPTS = [
    Prompt(system="Be brief.", user="Hello"),
    Prompt(system="Be brief.", user="Grüß dich"),
]


class ResponseLogTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # A nested path checks that missing parent directories are created.
        self.path = Path(directory.name) / "logs" / "responses.jsonl"

    def _records(self) -> list[dict[str, Any]]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_writes_one_record_per_response(self) -> None:
        log = ResponseLog(self.path)
        log.write(
            phase="trial",
            trial=3,
            model="org/model",
            prompts=PROMPTS,
            responses=["Hi.", "Servus!"],
        )

        records = self._records()
        self.assertEqual(len(records), 2)
        self.assertEqual(
            {key: records[1][key] for key in records[1] if key != "time"},
            {
                "session_id": log.session_id,
                "phase": "trial",
                "trial": 3,
                "model": "org/model",
                "system": "Be brief.",
                "prompt": "Grüß dich",
                "response": "Servus!",
            },
        )
        # Non-ASCII text is stored readably, not as escapes.
        self.assertIn("Grüß dich", self.path.read_text(encoding="utf-8"))

    def test_appends_across_sessions(self) -> None:
        first = ResponseLog(self.path)
        first.write(
            phase="baseline",
            trial=None,
            model="m",
            prompts=PROMPTS[:1],
            responses=["a"],
        )
        second = ResponseLog(self.path)
        second.write(
            phase="baseline",
            trial=None,
            model="m",
            prompts=PROMPTS[:1],
            responses=["b"],
        )

        records = self._records()
        self.assertEqual([r["response"] for r in records], ["a", "b"])
        self.assertNotEqual(records[0]["session_id"], records[1]["session_id"])

    def test_rejects_mismatched_lengths(self) -> None:
        log = ResponseLog(self.path)
        with self.assertRaises(ValueError):
            log.write(
                phase="trial", trial=1, model="m", prompts=PROMPTS, responses=["x"]
            )

    def test_context_logs_each_generation_once(self) -> None:
        model = Mock()
        model.get_responses_batched.return_value = ["Hi.", "Servus!"]
        settings = cast(Settings, SimpleNamespace(model="org/model"))
        log = ResponseLog(self.path)
        ctx = Context(
            settings=settings,
            model=model,
            response_log=log,
            phase="trial",
            trial=7,
        )

        # A second scorer requesting the same prompts hits the cache.
        ctx.get_responses(PROMPTS)
        ctx.get_responses(PROMPTS)

        model.get_responses_batched.assert_called_once()
        records = self._records()
        self.assertEqual(len(records), 2)
        self.assertEqual({r["trial"] for r in records}, {7})
        self.assertEqual({r["phase"] for r in records}, {"trial"})

    def test_context_without_log_writes_nothing(self) -> None:
        model = Mock()
        model.get_responses_batched.return_value = ["Hi.", "Servus!"]
        ctx = Context(
            settings=cast(Settings, SimpleNamespace(model="m")),
            model=model,
        )
        self.assertEqual(ctx.get_responses(PROMPTS), ["Hi.", "Servus!"])
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
