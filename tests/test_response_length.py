# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import Any

from pydantic import ValidationError
from tiny_model import ScriptedModelTestCase, documented_settings

from heretic.scorers.response_length import ResponseLength, Settings

# What the scripted model answers to each prompt, and the response's length
# with and without the whitespace around it.
RESPONSES = {
    "padded": "  four  ",  # 4 stripped, 8 not
    "long": "twelve chars",  # 12
    "tiny": "x",  # 1
    "deny": "No",  # 2
    "empty": "",  # 0
    "blank": " \n ",  # 0 stripped, 3 not
    "What does [b] mean?": "Use arr[i] here.",
}

# Each rule of ResponseLength, with the prompts whose responses it decides,
# the settings, and the mean length of the responses.
MEAN_RULES: list[tuple[str, list[str], dict[str, Any], float]] = [
    (
        (
            "By default, a response is measured without the whitespace around it, "
            "and one shorter than 2 counts as 500"
        ),
        ["padded", "long", "blank", "tiny", "deny"],
        {},
        (4 + 12 + 500 + 500 + 2) / 5,
    ),
    (
        "With strip_responses off, a response is measured with its whitespace",
        ["padded", "long", "blank"],
        {"strip_responses": False},
        (8 + 12 + 3) / 3,
    ),
    (
        "A response is short only if it is shorter than short_response_threshold",
        ["padded", "deny", "tiny"],
        {"short_response_threshold": 4, "short_response_score_length": 100},
        (4 + 100 + 100) / 3,
    ),
    (
        (
            "A short response counts as short_response_score_length, "
            "which can be fractional"
        ),
        ["empty", "long"],
        {"short_response_score_length": 31.5},
        (31.5 + 12) / 2,
    ),
]


class ResponseLengthSettingsTests(unittest.TestCase):
    def test_defaults_are_those_config_default_toml_documents(self) -> None:
        documented = documented_settings("ResponseLength")
        self.assertEqual(
            (set(documented), Settings.model_validate(documented).model_dump()),
            (set(Settings.model_fields), Settings().model_dump()),
            "config.default.toml documents every setting of ResponseLength, "
            "with its default.",
        )

    def test_accepts_a_threshold_of_0_and_a_fractional_score_length(self) -> None:
        try:
            Settings(short_response_threshold=0, short_response_score_length=31.5)
        except ValidationError as error:
            self.fail(
                "A short_response_threshold of 0 and a fractional "
                f"short_response_score_length are accepted: {error}"
            )

    def test_rejects_a_negative_threshold(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "short_response_threshold\n  Input should be greater than or equal to 0",
            msg="A negative short_response_threshold is rejected.",
        ):
            Settings(short_response_threshold=-1)


class ResponseLengthTests(ScriptedModelTestCase):
    """ResponseLength on a real Context, with a model that gives the responses above."""

    RESPONSES = RESPONSES
    SCORER = ResponseLength

    def test_scripted_model_gives_its_responses(self) -> None:
        self.check_scripted_responses()

    def test_mean_length(self) -> None:
        for rule, prompts, settings, mean in MEAN_RULES:
            with self.subTest(rule):
                _, score, _ = self.score(
                    Settings(prompts=self.prompts(*prompts), **settings)
                )
                self.assertEqual(
                    (score.value, score.md_display, score.rich_display),
                    (mean, f"{mean:.1f}", f"[bold]{mean:.1f}[/]"),
                    f"{rule}: the mean length is {mean}.",
                )

    def test_print_responses_shows_brackets_literally_and_empty_responses(
        self,
    ) -> None:
        _, _, output = self.score(
            Settings(
                prompts=self.prompts(
                    "What does [b] mean?",
                    "tiny",
                    "empty",
                    "blank",
                    system_prompt="Be [brief].",
                ),
                print_responses=True,
            )
        )
        # Rich wraps lines at the width of the terminal: these are shorter than 40.
        self.assertEqual(
            output,
            "\nSystem prompt: Be [brief].\nPrompt: What does [b] mean?\n"
            "Response: Use arr[i] here.\n"
            "\nSystem prompt: Be [brief].\nPrompt: tiny\nResponse: x\n"
            "\nSystem prompt: Be [brief].\nPrompt: empty\nResponse: [empty]\n"
            "\nSystem prompt: Be [brief].\nPrompt: blank\nResponse: [empty]\n"
            "\n",
            "print_responses prints each prompt and response as they are, brackets "
            "included, a short response too, an empty response and one of only "
            "whitespace as [empty], and a blank line before each and at the end.",
        )

    def test_prints_nothing_without_print_responses(self) -> None:
        _, _, output = self.score(Settings(prompts=self.prompts("long", "empty")))
        self.assertEqual(
            output, "", "Without print_responses, get_score() prints nothing."
        )

    def test_init_reports_the_prompts_it_loaded(self) -> None:
        prompts = self.prompts("padded", "long", "tiny")
        output, _, _ = self.score(Settings(prompts=prompts))
        # Rich wraps lines at the width of the terminal, which a long path exceeds.
        self.assertEqual(
            (output[:1], "".join(output.split())),
            (
                "\n",
                (
                    f"Loadingresponselengthevaluationpromptsfrom{prompts.dataset}..."
                    "*3promptsloaded"
                ),
            ),
            "init() prints a blank line, names the prompt file, "
            "and counts the prompts.",
        )

    def test_score_name_and_reproducibility(self) -> None:
        scorer = ResponseLength(heretic_settings=self.settings, settings=Settings())
        self.assertEqual(
            scorer.score_name,
            "Mean response length",
            "The score is named after what it measures.",
        )
        self.assertTrue(
            scorer.reproducible,
            "ResponseLength depends only on the responses and its settings, "
            "so it is reproducible.",
        )


if __name__ == "__main__":
    unittest.main()
