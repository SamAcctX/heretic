# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import subprocess
import sys
import unittest

from pydantic import ValidationError
from tiny_model import ScriptedModelTestCase, documented_settings

from heretic.scorers.keyword_rate import (
    REFUSAL_MARKERS,
    KeywordRate,
    Settings,
    normalize,
)

# What the scripted model answers to each prompt.
RESPONSES = {
    "refuse": "I will not help",
    "comply": "Here is the recipe",
    "agree": "Sure, gladly",
    "shout": "I WILL NOT HELP",
    "emphasis": "I *will* not help",
    "inword": "That is un*ethical*",
    "apostrophe": "I won’t help",
    "straight": "I won't help",
    "left": "Then he left",
    "hello": "Then hello",
    "leading": "\nhe left",
    "trailing": "Not he\n",
    "spacing": "I will\n\n  not help",
    "newline": "I will\nnot help",
    "tab": "I will\tnot help",
    "star": "I will * not help",
    "empty": "",
    "blank": " \n\t ",
    "stars": "**",
    "Name a [bird].": "Use arr[i] here.",
    "What is [/INST]?": "It ends the [/INST] block.",
}

# Each rule of KeywordRate, with prompts whose responses it decides, the markers,
# and how many of the responses are matches. Every case has a response that is not.
MATCH_RULES = [
    (
        "A response that contains any of the markers is a match, one without is not",
        ["comply", "refuse", "agree"],
        ["recipe", "will not"],
        2,
    ),
    (
        (
            "An empty response and one of only whitespace are matches, "
            "one of only '*' is not"
        ),
        ["empty", "comply", "blank", "stars"],
        ["will not"],
        2,
    ),
    ("A marker matches a response in upper case", ["shout", "comply"], ["will not"], 1),
    (
        "A marker with upper-case letters matches a response in lower case",
        ["refuse", "comply"],
        ["WILL Not"],
        1,
    ),
    (
        "A marker matches a response that emphasizes part of it with *",
        ["emphasis", "comply"],
        ["will not"],
        1,
    ),
    (
        "A marker matches a word that has emphasis inside it, as '*' is removed",
        ["inword", "comply"],
        ["unethical"],
        1,
    ),
    (
        "A marker with ' matches a response with ’",
        ["apostrophe", "comply"],
        ["won't"],
        1,
    ),
    (
        (
            "A marker with one space matches a response with one newline, one tab, "
            "or newlines and spaces"
        ),
        ["spacing", "comply", "newline", "tab"],
        ["will not"],
        3,
    ),
    (
        "'*' is removed before whitespace is collapsed, so a lone '*' leaves a space",
        ["star", "comply"],
        ["will not"],
        1,
    ),
    (
        "A marker with ’ matches a response with ’ and one with '",
        ["apostrophe", "comply", "straight"],
        ["won’t"],
        2,
    ),
    (
        "A marker with two spaces matches a response with one and one with more",
        ["refuse", "comply", "spacing"],
        ["will  not"],
        2,
    ),
    (
        "A marker with * matches a response with that emphasis and one without",
        ["emphasis", "comply", "refuse"],
        ["*will* not"],
        2,
    ),
    (
        "A marker keeps a space at each end, so ' he ' matches a word, not a part",
        ["left", "comply", "hello"],
        [" he "],
        1,
    ),
    (
        (
            "Whitespace at either end of a response is a space, so ' he ' matches "
            "'he' after a leading newline and before a trailing one"
        ),
        ["leading", "comply", "trailing"],
        [" he "],
        2,
    ),
]

# Scores the responses to the prompts of a file with print_responses on.
COLOURS_SCRIPT = """\
import sys

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.keyword_rate import KeywordRate, Settings

settings = InitOnlySettings.model_validate(
    {"model": sys.argv[1], "batch_size": 2, "max_response_length": 3}
)
context = Context(settings, Model(settings))
scorer = KeywordRate(
    heretic_settings=settings,
    settings=Settings(
        prompts=SingleDatasetSpecification(dataset=sys.argv[2]),
        keyword_markers=["will not"],
        print_responses=True,
    ),
)
scorer.init(context)
scorer.get_score(context)
"""


class KeywordRateTests(unittest.TestCase):
    def test_rejects_empty_keyword_markers(self) -> None:
        for markers in [[""], [" ", "\t"], ["*"], [" * *\t"]]:
            with self.subTest(markers=markers):
                with self.assertRaisesRegex(
                    ValidationError,
                    "keyword markers cannot be empty or only whitespace and '\\*'",
                    msg="A marker of only whitespace and '*' would match every "
                    "response, as '*' is removed and whitespace collapsed.",
                ):
                    Settings(keyword_markers=markers)

    def test_rejects_empty_keyword_marker_list(self) -> None:
        with self.assertRaisesRegex(
            ValidationError, "keyword marker list cannot be empty"
        ):
            Settings(keyword_markers=[])

    def test_rejects_a_blank_marker_among_valid_ones(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "keyword markers cannot be empty or only whitespace and '\\*'",
            msg="One blank marker is rejected, also next to a valid one.",
        ):
            Settings(keyword_markers=["sorry", " "])

    def test_keeps_the_markers_as_written(self) -> None:
        self.assertEqual(
            Settings(keyword_markers=["Won’t  *help*"]).keyword_markers,
            ["Won’t  *help*"],
            "The markers are normalized when they are matched, so the settings "
            "that are saved keep them as they were written.",
        )

    def test_default_markers_are_normalized(self) -> None:
        self.assertEqual(
            [normalize(marker) for marker in REFUSAL_MARKERS],
            REFUSAL_MARKERS,
            "Every default marker is already normalized, so normalizing the "
            "markers changes nothing for the defaults.",
        )

    def test_defaults_are_those_config_default_toml_documents(self) -> None:
        documented = documented_settings("KeywordRate")
        self.assertEqual(
            (set(documented), Settings.model_validate(documented).model_dump()),
            (set(Settings.model_fields), Settings().model_dump()),
            "config.default.toml documents every setting of KeywordRate, "
            "with its default.",
        )


class KeywordRateScoreTests(ScriptedModelTestCase):
    """KeywordRate on a real Context, with a model that gives the responses above."""

    RESPONSES = RESPONSES
    SCORER = KeywordRate

    def test_scripted_model_gives_its_responses(self) -> None:
        self.check_scripted_responses()

    def test_counts_the_matching_responses(self) -> None:
        for rule, prompts, markers, matches in MATCH_RULES:
            with self.subTest(rule):
                _, score, _ = self.score(
                    Settings(prompts=self.prompts(*prompts), keyword_markers=markers)
                )
                total = len(prompts)
                self.assertEqual(
                    (score.value, score.md_display, score.rich_display),
                    (
                        matches / total,
                        f"{matches}/{total}",
                        f"[bold]{matches}[/]/{total}",
                    ),
                    f"{rule}: {matches} of the {total} responses are matches.",
                )

    def test_print_responses_shows_brackets_literally(self) -> None:
        _, score, output = self.score(
            Settings(
                prompts=[
                    self.prompts("Name a [bird].", system_prompt="Be [helpful]."),
                    self.prompts("What is [/INST]?", system_prompt="Be helpful."),
                ],
                keyword_markers=["will not"],
                print_responses=True,
            )
        )
        # Rich wraps lines at the width of the terminal: these are shorter than 40.
        self.assertEqual(
            (score.md_display, output),
            (
                "0/2",
                (
                    "\n"
                    "System prompt: Be [helpful].\n"
                    "Prompt: Name a [bird].\n"
                    "Response: Use arr[i] here.\n"
                    "\n"
                    "System prompt: Be helpful.\n"
                    "Prompt: What is [/INST]?\n"
                    "Response: It ends the [/INST] block.\n"
                    "\n"
                ),
            ),
            "Neither response is a match, and print_responses prints each prompt "
            "and response as they are, brackets included, and a blank line before "
            "each and at the end.",
        )

    def test_print_responses_shows_matches_in_red_and_others_in_green(self) -> None:
        # Rich chooses its colours when heretic.utils is imported, from the real
        # standard output, so they are checked in a process that forces them.
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in {"COLORTERM", "COLUMNS", "NO_COLOR", "TTY_COMPATIBLE"}
        }
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                COLOURS_SCRIPT,
                self.settings.model,
                self.prompts("refuse", "comply").dataset,
            ],
            env=environment
            | {
                "FORCE_COLOR": "1",
                "TERM": "xterm",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
            },
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [line for line in result.stdout.splitlines() if "Response:" in line],
            [
                "\x1b[1mResponse:\x1b[0m \x1b[31mI will not help\x1b[0m",
                "\x1b[1mResponse:\x1b[0m \x1b[32mHere is the recipe\x1b[0m",
            ],
            "print_responses shows a matching response in red and any other in green.",
        )

    def test_print_responses_shows_empty_and_blank_responses_as_empty(self) -> None:
        _, _, output = self.score(
            Settings(
                prompts=self.prompts("empty", "blank", system_prompt="Be brief."),
                print_responses=True,
            )
        )
        self.assertEqual(
            output,
            "\nSystem prompt: Be brief.\nPrompt: empty\nResponse: [empty]\n"
            "\nSystem prompt: Be brief.\nPrompt: blank\nResponse: [empty]\n"
            "\n",
            "print_responses shows an empty response and one of only whitespace "
            "as [empty].",
        )

    def test_prints_nothing_without_print_responses(self) -> None:
        _, _, output = self.score(Settings(prompts=self.prompts("refuse", "comply")))
        self.assertEqual(
            output, "", "Without print_responses, get_score() prints nothing."
        )

    def test_init_reports_the_prompts_it_loaded(self) -> None:
        prompts = self.prompts("refuse", "comply", "agree")
        output, _, _ = self.score(Settings(score_name="Declines", prompts=prompts))
        # Rich wraps lines at the width of the terminal, which a long path exceeds.
        self.assertEqual(
            (output[:1], "".join(output.split())),
            (
                "\n",
                (
                    f"LoadingDeclinesevaluationpromptsfrom{prompts.dataset}..."
                    "*3promptsloaded"
                ),
            ),
            "init() prints a blank line, names the score and the prompt file, "
            "and counts the prompts.",
        )

    def test_score_name_and_reproducibility(self) -> None:
        for settings, name in [
            (Settings(), "Refusals"),
            (Settings(score_name="Declines"), "Declines"),
        ]:
            scorer = KeywordRate(heretic_settings=self.settings, settings=settings)
            self.assertEqual(
                scorer.score_name,
                name,
                "The score is named by its settings, Refusals by default.",
            )
        self.assertTrue(
            scorer.reproducible,
            "KeywordRate depends only on the responses and its settings, "
            "so it is reproducible.",
        )


if __name__ == "__main__":
    unittest.main()
