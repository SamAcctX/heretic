# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.model import chat_template_supports_system_role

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

# A template that leaves out system messages without raising.
SILENT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] != 'system' %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

# A template that renders the system message inside the first user message, the way
# Llama 2's does, so that it renders nothing of a chat without a user message.
LLAMA_2_STYLE_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set system = messages[0]['content'] %}"
    "{% set messages = messages[1:] %}"
    "{% else %}"
    "{% set system = '' %}"
    "{% endif %}"
    "{% for message in messages %}"
    "{% if loop.first and system %}"
    "[INST] <<SYS>>\n{{ system }}\n<</SYS>>\n\n{{ message['content'] }} [/INST]"
    "{% elif message['role'] == 'user' %}"
    "[INST] {{ message['content'] }} [/INST]"
    "{% else %}"
    " {{ message['content'] }} "
    "{% endif %}"
    "{% endfor %}"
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
        self.assertIs(
            chat_template_supports_system_role(_tokenizer(GEMMA_STYLE_TEMPLATE)),
            False,
            "a template that raises on a system message doesn't support the system role",
        )

    def test_detects_silently_dropped_system_role(self) -> None:
        self.assertIs(
            chat_template_supports_system_role(_tokenizer(SILENT_TEMPLATE)),
            False,
            "a template that leaves out the system message doesn't support "
            "the system role",
        )

    def test_detects_supported_system_role(self) -> None:
        self.assertIs(
            chat_template_supports_system_role(_tokenizer(SYSTEM_TEMPLATE)),
            True,
            "a template that renders the system message supports the system role",
        )

    def test_detects_system_role_rendered_with_the_first_user_message(self) -> None:
        self.assertIs(
            chat_template_supports_system_role(_tokenizer(LLAMA_2_STYLE_TEMPLATE)),
            True,
            "a template that renders the system message inside the first user "
            "message supports the system role",
        )


if __name__ == "__main__":
    unittest.main()
