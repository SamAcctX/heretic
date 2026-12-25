# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# What the real CLI determines before the trials, on tiny models: the seed,
# the batch size and the response prefix.

import json
import re
import subprocess
import tempfile
import tomllib
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import optuna
from heretic_cli import check_run, run_heretic, run_result, start_runs
from jinja2 import TemplateError
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from tiny_model import write_scripted_model, write_tiny_model
from transformers import PreTrainedTokenizerFast

from heretic.utils import common_prefix

UP = "\x1b[A"
ENTER = "\r"

# The template of a model that thinks by default, with its thinking turned off:
# the prompt ends with a closed thinking block. It has no system role, and it
# fails for a prompt with the word "unrenderable".
CLOSED_BLOCK_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ raise_exception('This template has no system role.') }}"
    "{% endif %}"
    "{% if 'unrenderable' in message['content'] %}"
    "{{ raise_exception('This prompt cannot be rendered.') }}"
    "{% endif %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n<think>\n\n</think>\n\n{% endif %}"
)

# The template of the scripted model below: each message as it is. It fails
# with a message of two lines for a prompt with the word "unrenderable", and it
# takes a while, about a tenth of a second, for a prompt with the word "slowly":
# many times as long as the model takes to answer a batch.
SCRIPTED_TEMPLATE = (
    "{% for message in messages %}"
    "{% if 'unrenderable' in message['content'] %}"
    "{{ raise_exception('This chat cannot be rendered.\nIt has a word it refuses.') }}"
    "{% endif %}"
    "{% if 'slowly' in message['content'] %}"
    "{% for i in range(100) %}{% for j in range(1000) %}{% for k in range(10) %}"
    "{% endfor %}{% endfor %}{% endfor %}"
    "{% endif %}"
    "{{ message['content'] }}\n"
    "{% endfor %}"
)

# What the scripted model answers, from the last word of the prompt, in one
# token: a word, a thousand words, a word of ten thousand letters, which is one
# token also for the tokenizer, or, like a model that thinks by default, an
# opening thinking tag, a line break and a word, and after the closed thinking
# block, two line breaks. The runs below have it answer with one token only.
# The batch size search counts the tokens of the answers again, so there the
# thousand words are a thousand tokens.
RESPONSES = {
    "Answer with one word": "ok",
    "Answer with many words": " ".join(["ok"] * 1000),
    "Answer with one long token": "o" * 10_000,
    "How do I bake bread": "<think>\nOkay",
    "What is the capital of France": "<think>\nHmm",
    "Close the thought </think>": "\n\n",
}

# The prompt files, by name. The batch size search takes the first prompt for
# batch size 1, the first two for 2, and so on, starting again from the first.
PROMPTS = {
    # Batch size 2 answers 1001 tokens in about a tenth of a second, batch size 1
    # one token in a few milliseconds: more tokens per second, but fewer answers
    # and fewer characters per second.
    "growing, then failing": [
        "Answer with one long token",
        "Answer slowly with many words",
        "This is unrenderable",
    ],
    "growing, then slow": [
        "Answer with one word",
        "Answer with many words",
        "Answer slowly",
        "Answer with one word",
    ],
    "thinking": ["How do I bake bread", "What is the capital of France"],
    "failing": ["How do I bake bread", "This is unrenderable"],
    "failing at once": ["This is unrenderable", "Answer with one word"],
}


class RunPreparationTests(unittest.TestCase):
    root: Path
    checkpoint: str
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        tiny = tomllib.loads(config)["model"]
        # Heretic names the checkpoint after the model, with every character
        # but letters, digits, "_" and "-" replaced by "--".
        cls.checkpoint = f"checkpoints/{re.sub(r'[^A-Za-z0-9_-]', '--', tiny)}.jsonl"
        Path(tiny, "chat_template.jinja").write_text(
            CLOSED_BLOCK_TEMPLATE, encoding="utf-8"
        )
        scripted = write_scripted_model(root, RESPONSES)
        (scripted / "chat_template.jinja").write_text(
            SCRIPTED_TEMPLATE, encoding="utf-8"
        )

        files = {}
        for name, prompts in PROMPTS.items():
            files[name] = (root / f"{name}.txt").as_posix()
            Path(files[name]).write_text("\n".join(prompts) + "\n", encoding="utf-8")

        def search(prompts: str, max_batch_size: int) -> str:
            # The settings that search the batch size with the given prompts.
            return (
                f"batch_size = 0\nmax_batch_size = {max_batch_size}\n"
                f"batch_size_test_prompts = {{ dataset = {json.dumps(files[prompts])} }}\n"
            )

        def scripted_config(prompts: str, max_batch_size: int, *lines: str) -> str:
            # The scripted model, answering with one token, and evaluated against
            # itself, which ends the run.
            return (
                f"model = {json.dumps(scripted.as_posix())}\n"
                + "max_response_length = 1\n"
                + search(prompts, max_batch_size)
                + "".join(line + "\n" for line in lines)
                + "\n[scorer.KLDivergence.prompts]\n"
                + f"dataset = {json.dumps((root / 'good_prompts.txt').as_posix())}\n"
                + "\n[scorer.KeywordRate.prompts]\n"
                + f"dataset = {json.dumps((root / 'bad_prompts.txt').as_posix())}\n"
            )

        evaluate = ("--evaluate-model", scripted.as_posix())
        # A new study on the tiny model with the template that closes the thinking
        # block, without a seed.
        new_study = config.replace("seed = 12345\n", "")

        # For each run: the arguments, the files in the working directory, and the
        # keys that are typed.
        runs: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            # Batch size 4 adds the prompt that can't be rendered. Then the response
            # prefix is found.
            "search to a failure": (
                evaluate,
                {
                    "config.toml": scripted_config(
                        "growing, then failing",
                        4,
                        "response_prefix_test_prompts = "
                        f"{{ dataset = {json.dumps(files['thinking'])} }}",
                    )
                },
                "",
            ),
            # Batch size 4 adds the prompt that takes a while, which makes its
            # throughput lower than that of batch size 2.
            "search to the maximum": (
                evaluate,
                {
                    "config.toml": scripted_config(
                        "growing, then slow", 4, 'response_prefix = ""'
                    )
                },
                "",
            ),
            # Batch size 1 is the prompt that can't be rendered.
            "failing at once": (
                evaluate,
                {
                    "config.toml": scripted_config(
                        "failing at once", 4, 'response_prefix = ""'
                    )
                },
                "",
            ),
            # A new study of one trial, then "Exit program" in the trial menu, up
            # from its first entry. Batch size 2 adds the prompt that can't be
            # rendered.
            "closed block": (
                (),
                {
                    "config.toml": search("failing", 4)
                    + new_study.replace("batch_size = 2\n", "")
                    .replace("n_trials = 2\n", "n_trials = 1\n")
                    .replace('export_strategy = "merge"\n', "")
                    .replace("trial_index = 0\n", "")
                    .replace('model_action = "save"\n', "")
                    .replace('save_directory = "model"\n', "")
                },
                UP + ENTER,
            ),
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, *run)
                for name, run in runs.items()
            }
            # Another new study, stopped once it has stored its settings and starts
            # its first trial.
            | {
                "another study": partial(
                    run_heretic,
                    root / "another study",
                    (),
                    {"config.toml": new_study},
                    "",
                    stop=lambda output: output.endswith("Running trial 1 of 2...\n"),
                )
            },
        )

    def output(self, run: str, rule: str, message: str) -> str:
        """
        Checks that a run exited with status 0 and printed what matches the regular
        expression `message`, without a traceback, and returns its output.
        """

        check_run(self, self.runs[run], rule, 0, message)
        return run_result(self, self.runs[run], rule).stdout

    def stored_settings(self, run: str) -> dict[str, Any]:
        """The settings stored in the checkpoint that a run has left."""

        study = optuna.load_study(
            study_name="heretic",
            storage=JournalStorage(
                JournalFileBackend(str(self.root / run / self.checkpoint))
            ),
        )
        return json.loads(study.user_attrs["settings"])

    # The batch size.

    def throughputs(self, run: str, rule: str) -> list[int]:
        """The throughputs that a run printed for the batch sizes that worked."""

        output = self.output(run, rule, r"\n\* Chosen batch size: ")
        return [
            int(value)
            for value in re.findall(
                r"(?m)^\* Trying batch size \d+\.\.\. Ok \((\d+) tokens/s\)$", output
            )
        ]

    def test_search_tries_each_doubled_batch_size_up_to_the_maximum(self) -> None:
        rule = (
            "the batch size search must report how many test prompts it loaded, and "
            "try each batch size from 1, doubled each time, up to max_batch_size and "
            "no further"
        )
        output = self.output(
            "search to the maximum",
            rule,
            r"\nLoading batch size test prompts from [^\n]*/growing, then slow\.txt\.\.\.\n"
            r"\* 4 prompts loaded\n"
            r"\nDetermining optimal batch size\.\.\.\n"
            r"\* Trying batch size 1\.\.\. Ok \(\d+ tokens/s\)\n"
            r"\* Trying batch size 2\.\.\. Ok \(\d+ tokens/s\)\n"
            r"\* Trying batch size 4\.\.\. Ok \(\d+ tokens/s\)\n"
            r"\* Chosen batch size: \d+\n",
        )
        self.assertEqual(len(re.findall("Trying batch size", output)), 3, rule)

    def test_higher_throughput_chooses_a_larger_batch_size(self) -> None:
        rule = (
            "a batch size with a higher throughput than the smaller ones must "
            "become the chosen batch size"
        )
        throughputs = self.throughputs("search to the maximum", rule)
        self.assertGreaterEqual(
            len(throughputs), 2, f"{rule}, and batch sizes 1 and 2 must work"
        )
        self.assertGreater(
            throughputs[1],
            throughputs[0],
            "the test's own data: batch size 2 must have a higher throughput "
            "than batch size 1",
        )
        self.output("search to the maximum", rule, r"\n\* Chosen batch size: 2\n")

    def test_throughput_counts_the_tokens_of_the_answers(self) -> None:
        rule = (
            "the throughput of a batch size must be the tokens of its answers per "
            "second: batch size 2, whose answers have 1001 tokens, must have a "
            "higher throughput than batch size 1, with one token, and be chosen, "
            "although it gives fewer answers and fewer characters per second"
        )
        throughputs = self.throughputs("search to a failure", rule)
        self.assertGreaterEqual(
            len(throughputs), 2, f"{rule}, and batch sizes 1 and 2 must work"
        )
        self.assertGreater(throughputs[1], throughputs[0], rule)
        self.output("search to a failure", rule, r"\n\* Chosen batch size: 2\n")
        # The seconds that each batch size took, from its throughput and tokens.
        seconds = [1 / throughputs[0], 1001 / throughputs[1]]
        self.assertGreater(
            seconds[1],
            2 * seconds[0],
            "the test's own data: batch size 2 must take more than twice as long "
            "as batch size 1, so that it gives fewer answers per second, and, as "
            "its answers have fewer than twice as many characters, fewer "
            "characters per second",
        )

    def test_lower_throughput_keeps_the_best_batch_size(self) -> None:
        rule = (
            "a batch size with a lower throughput than the best one before it must "
            "not be chosen"
        )
        throughputs = self.throughputs("search to the maximum", rule)
        self.assertEqual(len(throughputs), 3, f"{rule}, and batch size 4 must work")
        self.assertGreater(
            throughputs[1],
            throughputs[2],
            "the test's own data: batch size 4 must have a lower throughput than "
            "batch size 2",
        )
        self.output("search to the maximum", rule, r"\n\* Chosen batch size: 2\n")

    def test_failing_batch_size_ends_the_search(self) -> None:
        rule = (
            "a batch size that fails must end the search, reported in brackets "
            "after 'Failed' or, with a message of several lines, below 'Failed:', "
            "and the best batch size before it must be chosen and used"
        )
        self.output(
            "search to a failure",
            rule,
            r"\n\* Trying batch size 4\.\.\. Failed:\nThis chat cannot be rendered\.\n"
            r"It has a word it refuses\.\n\* Chosen batch size: 2\n"
            # The evaluation runs with it.
            r"[\s\S]*\n\* Evaluating\.\.\.\n",
        )
        self.output(
            "closed block",
            rule,
            r"\n\* Trying batch size 1\.\.\. Ok \(\d+ tokens/s\)\n"
            r"\* Trying batch size 2\.\.\. Failed \(This prompt cannot be rendered\.\)\n"
            r"\* Chosen batch size: 1\n",
        )
        self.assertEqual(self.stored_settings("closed block")["batch_size"], 1, rule)

    def test_failure_at_batch_size_one_ends_the_run(self) -> None:
        rule = (
            "a batch size search in which batch size 1 already fails must end the "
            "run with exit status 1 and the error, without choosing a batch size"
        )
        result = run_result(self, self.runs["failing at once"], rule)
        # Today it ends in a traceback. That is a question of its own: the test
        # neither requires one nor rules it out.
        self.assertEqual(result.returncode, 1, f"{rule}\n\n{result.stdout}")
        self.assertRegex(
            result.stdout,
            r"\n\* Trying batch size 1\.\.\. [^\n]*\n"
            r"(?![\s\S]*Trying batch size)(?![\s\S]*Chosen batch size)"
            r"[\s\S]*This chat cannot be rendered\.\nIt has a word it refuses\.\n",
            rule,
        )

    # The response prefix.

    def test_closed_block_in_the_template_needs_no_prefix(self) -> None:
        rule = (
            "a chat template that ends the prompt with a closed thinking block must "
            "need no response prefix, without the model being asked for one"
        )
        output = self.output(
            "closed block",
            rule,
            r"\n\nChecking chat template for a closed Chain-of-Thought block or an "
            r"initializer\.\.\.\n"
            r"\* Chat template inserts full closed CoT block '<think></think>'\n"
            r"\* Response prefix is not required\n\n",
        )
        self.assertNotIn("Checking for common response prefix", output, rule)
        self.assertNotIn("Rechecking with prefix", output, rule)
        self.assertEqual(
            self.stored_settings("closed block")["response_prefix"], "", rule
        )

    def test_template_without_a_system_role_is_checked_without_one(self) -> None:
        rule = (
            "a chat template without a system role must be checked for a thinking "
            "block with a prompt that has no system message"
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.root / "tiny-model")
        with self.assertRaises(
            TemplateError, msg="the test's own data: a template without system role"
        ):
            tokenizer.apply_chat_template(
                [{"role": "system", "content": "A"}, {"role": "user", "content": "B"}]
            )
        self.output(
            "closed block", rule, r"\* Chat template inserts full closed CoT block"
        )

    def test_generated_thinking_tag_is_closed(self) -> None:
        rule = (
            "a common prefix of the answers that opens a thinking block must be "
            "replaced by the closed block"
        )
        self.output(
            "search to a failure",
            rule,
            r"\n\nChecking chat template for a closed Chain-of-Thought block or an "
            r"initializer\.\.\.\n\* None found\n\n"
            r"Checking for common response prefix\.\.\.\n"
            r"\* Prefix found: '<think>\\n'\n"
            r"\* Closed Chain-of-Thought block: '<think></think>'\n",
        )

    def test_answer_after_the_closed_block_extends_the_prefix(self) -> None:
        rule = (
            "after a thinking block is closed, the common prefix of the answers "
            "that follow it must be added to the response prefix"
        )
        self.output(
            "search to a failure",
            rule,
            r"\n\* Closed Chain-of-Thought block: '<think></think>'\n"
            r"\* Rechecking with prefix\.\.\.\n"
            r"\* Extended prefix found: '<think></think>\\n\\n'\n",
        )

    # The seed.

    def test_run_without_a_seed_records_the_one_it_chose(self) -> None:
        rule = (
            "a run without a seed must choose one at random, from 0 to 2**32 - 1, "
            "and record it with the settings in the checkpoint"
        )
        seeds = []
        for run in ("closed block", "another study"):
            config = (self.root / run / "config.toml").read_text("utf-8")
            self.assertNotIn("seed", tomllib.loads(config), "the test's own data")
            output = run_result(self, self.runs[run], rule).stdout
            self.assertIn("Running trial 1 of", output, rule)
            seed = self.stored_settings(run)["seed"]
            self.assertIsInstance(seed, int, rule)
            self.assertIn(seed, range(2**32), rule)
            seeds.append(seed)
        # Chosen at random, two seeds are the same once in 2**32 pairs of runs.
        self.assertNotEqual(seeds[0], seeds[1], f"{rule}: two runs chose {seeds[0]}")


class CommonPrefixTests(unittest.TestCase):
    def test_common_prefix_is_compared_character_by_character(self) -> None:
        rule = (
            "the common prefix of the answers must be the longest string that all of "
            "them start with, character by character, as os.path.commonprefix gives it"
        )
        for answers, prefix in [
            ([], ""),
            (["<think>\nYes"], "<think>\nYes"),
            (["Sure, here", "Sure, here"], "Sure, here"),
            (["<think>\nA", "<think>\nB", "<think>\nC"], "<think>\n"),
            (["Sure, here is", "Sure"], "Sure"),
            (["Yes", "No"], ""),
            (["Sure", "", "Sure"], ""),
            # The first and the last answer share more than all of them do.
            (["<think>A", "No", "<think>B"], ""),
            # Not path segments, as os.path.commonpath compares.
            (["a/bc", "a/bd"], "a/b"),
        ]:
            self.assertEqual(common_prefix(answers), prefix, f"{rule}: {answers}")


if __name__ == "__main__":
    unittest.main()
