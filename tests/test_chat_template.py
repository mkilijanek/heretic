# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.utils import chat_template_utils

from heretic.model import (
    Model,
    chat_template_supports_system_role,
    chat_template_thinking_switch,
    fixed_chat_template_date,
)
from heretic.utils import Prompt

# A template that rejects the system role the way Gemma 2's does.
GEMMA_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

# A template that renders the system role normally.
SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def _tokenizer(template: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )


class ChatTemplateSupportTests(unittest.TestCase):
    def test_detects_unsupported_system_role(self) -> None:
        self.assertFalse(
            chat_template_supports_system_role(_tokenizer(GEMMA_STYLE_TEMPLATE))
        )

    def test_detects_supported_system_role(self) -> None:
        self.assertTrue(chat_template_supports_system_role(_tokenizer(SYSTEM_TEMPLATE)))


class ApplySystemRoleTests(unittest.TestCase):
    def _model(self, supports: bool) -> Model:
        model = Model.__new__(Model)
        model.supports_system_role = supports
        return model

    def test_passthrough_when_supported(self) -> None:
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
        ]
        # Same object contents, so the rendered chat is byte-identical to before.
        self.assertEqual(self._model(True)._apply_system_role(messages), messages)

    def test_folds_into_first_user_message(self) -> None:
        result = self._model(False)._apply_system_role(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ]
        )
        self.assertEqual(
            result, [{"role": "user", "content": "You are helpful.\n\nhi"}]
        )

    def test_drops_empty_system_prompt(self) -> None:
        result = self._model(False)._apply_system_role(
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": "hi"},
            ]
        )
        self.assertEqual(result, [{"role": "user", "content": "hi"}])

    def test_no_system_message_is_unchanged(self) -> None:
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(self._model(False)._apply_system_role(messages), messages)

    def test_folds_system_role_appearing_later(self) -> None:
        # A system role anywhere (not just leading) must be removed for templates
        # that reject it.
        result = self._model(False)._apply_system_role(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "and now?"},
            ]
        )
        self.assertFalse(any(m["role"] == "system" for m in result))
        self.assertEqual(
            result,
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "Be terse.\n\nand now?"},
            ],
        )

    def test_folded_later_system_role_renders_without_raising(self) -> None:
        # End to end: a later system role would make the Gemma-style template raise;
        # after folding it must render fine.
        model = self._model(False)
        tok = _tokenizer(GEMMA_STYLE_TEMPLATE)
        chat = model._apply_system_role(
            [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "and now?"},
            ]
        )
        rendered = tok.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False
        )
        self.assertIn("Be terse.", rendered)


# Qwen3-style: enable_thinking=false inserts an empty think block.
QWEN3_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)

# DeepSeek-V3.1-style: thinking=true opens a think block.
DEEPSEEK_STYLE_TEMPLATE = (
    "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|Assistant|>"
    "{% if thinking %}<think>{% else %}</think>{% endif %}{% endif %}"
)


class ThinkingSwitchTests(unittest.TestCase):
    def test_detects_enable_thinking(self) -> None:
        self.assertEqual(
            chat_template_thinking_switch(_tokenizer(QWEN3_STYLE_TEMPLATE)),
            "enable_thinking",
        )

    def test_detects_thinking(self) -> None:
        self.assertEqual(
            chat_template_thinking_switch(_tokenizer(DEEPSEEK_STYLE_TEMPLATE)),
            "thinking",
        )

    def test_templates_without_switch(self) -> None:
        self.assertIsNone(chat_template_thinking_switch(_tokenizer(SYSTEM_TEMPLATE)))
        self.assertIsNone(
            chat_template_thinking_switch(_tokenizer(GEMMA_STYLE_TEMPLATE))
        )

    def _rendered_chat_prompt(self, template: str, thinking: bool | None) -> str:
        model = Model.__new__(Model)
        model.supports_system_role = True
        model.tokenizer = _tokenizer(template)
        model.model = cast(Any, SimpleNamespace(device="cpu"))
        captured: list[str] = []

        def tokenize(prompt: str, **kwargs: Any) -> Any:
            captured.append(prompt)
            raise _StopChat

        model.tokenizer = cast(Any, _CapturingTokenizer(model.tokenizer, tokenize))
        with self.assertRaises(_StopChat):
            model.stream_chat_response(
                [{"role": "user", "content": "hi"}], thinking=thinking
            )
        return captured[0]

    def test_stream_chat_response_switches_thinking(self) -> None:
        self.assertIn(
            "<think>\n\n</think>",
            self._rendered_chat_prompt(QWEN3_STYLE_TEMPLATE, thinking=False),
        )
        self.assertNotIn(
            "</think>", self._rendered_chat_prompt(QWEN3_STYLE_TEMPLATE, thinking=True)
        )
        self.assertNotIn(
            "</think>", self._rendered_chat_prompt(QWEN3_STYLE_TEMPLATE, thinking=None)
        )
        self.assertTrue(
            self._rendered_chat_prompt(DEEPSEEK_STYLE_TEMPLATE, thinking=True).endswith(
                "<think>"
            )
        )

    def test_thinking_is_ignored_without_switch(self) -> None:
        self.assertEqual(
            self._rendered_chat_prompt(SYSTEM_TEMPLATE, thinking=False),
            self._rendered_chat_prompt(SYSTEM_TEMPLATE, thinking=None),
        )


class _StopChat(Exception):
    pass


class _CapturingTokenizer:
    """Delegates templating to a real tokenizer and captures the rendered prompt."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, tokenize: Any) -> None:
        self._tokenizer = tokenizer
        self._tokenize = tokenize

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        return self._tokenizer.apply_chat_template(*args, **kwargs)

    def __call__(self, prompt: str, **kwargs: Any) -> Any:
        return self._tokenize(prompt, **kwargs)


if __name__ == "__main__":
    unittest.main()


# A template that inserts the current date the way gpt-oss's does.
DATED_TEMPLATE = (
    "Current date: {{ strftime_now('%Y-%m-%d') }}\n"
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


class _RecordingTokenizer:
    # Renders chats with a real template, and records the rendered prompts
    # instead of tokenizing them.
    def __init__(self, template: str) -> None:
        self.real = _tokenizer(template)
        self.prompts: list[str] = []

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        return self.real.apply_chat_template(*args, **kwargs)

    def __call__(self, prompts: list[str], **kwargs: Any) -> Any:
        self.prompts = prompts
        return SimpleNamespace(to=lambda device: None)


class FixedTemplateDateTests(unittest.TestCase):
    def test_prompts_render_with_the_fixed_date(self) -> None:
        # Templates that call strftime_now used to fail to render (gpt-oss could
        # not be loaded at all), because the date override was passed as a
        # template variable, which Transformers 5.24+ turns into a string.
        tokenizer = _RecordingTokenizer(DATED_TEMPLATE)
        model = Model.__new__(Model)
        model.supports_system_role = True
        model.tokenizer = cast(Any, tokenizer)
        model.settings = cast(Any, SimpleNamespace(response_prefix=""))
        model.model = cast(Any, SimpleNamespace(device="cpu"))

        model._tokenize_prompts([Prompt(system="You are helpful.", user="hi")])

        self.assertEqual(len(tokenizer.prompts), 1)
        self.assertTrue(tokenizer.prompts[0].startswith("Current date: 2026-01-01\n"))

    def test_date_is_restored_afterwards(self) -> None:
        with fixed_chat_template_date():
            self.assertEqual(
                chat_template_utils.datetime.now().strftime("%Y-%m-%d"), "2026-01-01"
            )
        self.assertIs(chat_template_utils.datetime, datetime)
