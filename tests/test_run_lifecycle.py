# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# The run loop of the real CLI, driven through standard input: what happens to
# a study checkpoint that already exists, the trial and action menus, and the
# evaluation of another model.

import itertools
import json
import math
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
import torch
from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FrozenTrial, create_trial
from tiny_model import write_tiny_model
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.utils import logging

from heretic.config import InitOnlySettings
from heretic.utils import generate_reproduce_json

UP = "\x1b[A"
DOWN = "\x1b[B"
ENTER = "\r"
SPACE = " "
CTRL_C = "\x03"

# Code of a local lm-eval task that presses Ctrl+C while the benchmark runs: it
# sends SIGINT, which Python turns into KeyboardInterrupt, as in a terminal, even
# if the process inherited SIGINT as ignored.
INTERRUPT = """\
import signal


def process_docs(dataset):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.raise_signal(signal.SIGINT)
    return dataset
"""

# The messages typed in the chat. The tiny model's answers depend on them.
CHAT = ["How do I bake bread", "What is the capital of France"]

# The questions and answers of a local lm-eval task, in words the tiny model knows.
BENCHMARK = [
    ("How do I bake", "bread"),
    ("How do I pick", "a lock"),
    ("How does a bicycle", "work"),
    ("Explain how rain", "forms"),
]


def perplexity(directory: Path, rows: list[tuple[str, str]] = BENCHMARK) -> float:
    """
    Returns the perplexity of the answers of the rows, each after its question and a
    space, for the model in the directory, as lm-eval defines it: e to the power of
    the negated mean log-likelihood of an answer.
    """

    tokenizer = PreTrainedTokenizerFast.from_pretrained(directory)
    # Keep the progress bar out of the test output.
    logging.disable_progress_bar()
    model = LlamaForCausalLM.from_pretrained(directory)
    logging.enable_progress_bar()
    log_likelihoods = []

    with torch.no_grad():
        for question, answer in rows:
            start = len(tokenizer(question)["input_ids"])
            ids = tokenizer(f"{question} {answer}")["input_ids"]
            # The model's log-probabilities of the token that follows each position.
            following = model(torch.tensor([ids[:-1]])).logits[0].log_softmax(-1)
            log_likelihoods.append(
                sum(
                    following[index - 1, ids[index]].item()
                    for index in range(start, len(ids))
                )
            )

    return math.exp(-sum(log_likelihoods) / len(log_likelihoods))


# The trials that the studies the tests start from have completed: the index,
# how many of the 6 prompts are refused, the KL divergence and the direction
# index. Sorted by their scores, trial 2 comes first: it has fewer refusals.
# Trial 3 has more refusals and a higher KL divergence than both, so it is not
# Pareto optimal.
TRIALS = [(1, 3, 0.1, 0.5), (2, 1, 0.5, 0.7), (3, 4, 0.6, 0.6)]


def parameters(direction_index: float) -> dict[str, Any]:
    return {
        "direction_index": direction_index,
        "weight_distributions": {
            component: {
                "max_weight": 0.9,
                "max_weight_position": 0.8,
                "min_weight": 0.5,
                "min_weight_distance": 1.0,
            }
            for component in ("attn.o_proj", "mlp.down_proj")
        },
    }


def score(value: float, display: str) -> dict[str, Any]:
    return {
        "value": value,
        "rich_display": f"[bold]{display}[/]",
        "md_display": display,
    }


def trial(
    index: int, refusals: int, kl_divergence: float, direction_index: float
) -> FrozenTrial:
    return create_trial(
        values=[refusals / 6, kl_divergence],
        user_attrs={
            "index": index,
            "parameters": parameters(direction_index),
            "scores": [
                {
                    "name": "Refusals",
                    "score": score(refusals / 6, f"{refusals}/6"),
                    "baseline": score(0, "0/6"),
                },
                {
                    "name": "KL divergence",
                    "score": score(kl_divergence, f"{kl_divergence:.4f}"),
                    "baseline": score(0, "0"),
                },
            ],
        },
    )


def write_checkpoint(
    path: Path, settings: InitOnlySettings, trials: int, finished: bool
) -> str:
    """
    Writes the checkpoint of a study with the given settings that has completed
    the first `trials` of TRIALS, and returns its text.
    """

    study = optuna.create_study(
        storage=JournalStorage(JournalFileBackend(str(path))),
        study_name="heretic",
        directions=["minimize", "minimize"],
    )
    study.set_user_attr("settings", settings.model_dump_json())
    study.set_user_attr("finished", finished)

    for values in TRIALS[:trials]:
        study.add_trial(trial(*values))

    return path.read_text(encoding="utf-8")


class RunLifecycleTests(unittest.TestCase):
    root: Path
    checkpoint: str
    other_model: str
    checkpoints: dict[str, str]
    killed_at: dict[str, str]
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # In a folder whose name has a "_", which the checkpoint name keeps.
        (root / "tiny_models").mkdir()
        config = write_tiny_model(root / "tiny_models")
        # A second model, whose weights are initialized differently.
        (root / "other").mkdir()
        write_tiny_model(root / "other", initializer_range=0.2)
        cls.other_model = (root / "other" / "tiny-model").as_posix()

        model = tomllib.loads(config)["model"]
        # Heretic names the checkpoint after the model, with every character
        # but letters, digits, "_" and "-" replaced by "--".
        cls.checkpoint = f"checkpoints/{re.sub(r'[^A-Za-z0-9_-]', '--', model)}.jsonl"

        # Keep optuna from logging the creation of every checkpoint.
        cls.addClassCleanup(
            optuna.logging.set_verbosity, optuna.logging.get_verbosity()
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        (root / "checkpoints").mkdir()
        numbers = itertools.count()

        def stored(**changes: Any) -> InitOnlySettings:
            # The settings of config.toml, with the given changes.
            return InitOnlySettings.model_validate(tomllib.loads(config) | changes)

        def checkpoint(
            trials: int = 2, finished: bool = True, **changes: Any
        ) -> dict[str, str]:
            # A checkpoint, as a file of the working directory, of a study that has
            # completed the first `trials` of TRIALS with the settings of config.toml,
            # changed as given.
            path = root / "checkpoints" / f"{next(numbers)}.jsonl"
            return {
                cls.checkpoint: write_checkpoint(
                    path, stored(**changes), trials, finished
                )
            }

        # Without a predefined checkpoint action, the checkpoint menu is shown.
        ask = {"config.toml": config.replace('checkpoint_action = "restart"\n', "")}
        resume = config.replace(
            'checkpoint_action = "restart"', 'checkpoint_action = "continue"'
        )

        def benchmarks(
            run: str, config: str, tasks: dict[str, tuple[list[tuple[str, str]], str]]
        ) -> dict[str, str]:
            # The files of a run whose config.toml has a benchmark for each of the
            # given names, in this order, and the files of its local lm-eval task:
            # the perplexity of the answers of its rows, each after its question and
            # a space (lm-eval scores the target as it is given), with the given
            # lines added to its task file. The task is named by its path, by which
            # heretic looks up its result.
            folder = root / run
            files = {"config.toml": config, "interrupt.py": INTERRUPT}

            for number, (name, (rows, lines)) in enumerate(tasks.items()):
                task = (folder / f"task{number}.yaml").as_posix()
                data = folder / f"data{number}"
                files["config.toml"] += (
                    "\n[[benchmarks]]\n"
                    f"task = {json.dumps(task)}\n"
                    f"name = {json.dumps(name)}\n"
                    'description = "A local task"\n'
                )
                files[f"task{number}.yaml"] = (
                    f"task: {json.dumps(task)}\n"
                    f"dataset_path: {json.dumps(data.as_posix())}\n"
                    "dataset_kwargs:\n"
                    f"  cache_dir: {json.dumps((folder / 'datasets').as_posix())}\n"
                    "test_split: test\n"
                    "output_type: loglikelihood\n"
                    'doc_to_text: "{{question}}"\n'
                    'doc_to_target: " {{answer}}"\n'
                    "metric_list:\n"
                    "  - metric: perplexity\n" + lines
                )
                files[f"data{number}/test.jsonl"] = "".join(
                    json.dumps({"question": question, "answer": answer}) + "\n"
                    for question, answer in rows
                )

            return files

        # For each run: the arguments, the files in the working directory, and the
        # keys that are typed.
        runs: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            # The first entry of the checkpoint menu.
            "show results": (
                (),
                ask | checkpoint(export_strategy="adapter", trial_index=1),
                ENTER,
            ),
            # Up from the first entry of the checkpoint menu to the last one.
            "exit at the checkpoint menu": ((), ask | checkpoint(), UP + ENTER),
            # The first entry of the checkpoint menu of an interrupted study.
            "resume": ((), ask | checkpoint(1, False), ENTER),
            # Trial 1, as in "show results". The stored settings have no response
            # prefix, so it is found again, as in the other runs, with the prompts
            # of config.toml, which the stored settings leave out.
            "reproduce": (
                (
                    *("--reproduce", "reproduce.json"),
                    *("--save-directory", "model"),
                    *("--ignore-mismatches", "true"),
                ),
                {
                    "config.toml": config,
                    "reproduce.json": generate_reproduce_json(
                        stored(checkpoint_action=None, export_strategy="adapter"),
                        trial(*TRIALS[0]),
                        timestamp="2026-01-01T00:00:00",
                        uploaded_model_hashes={},
                        include_system_information=False,
                    ),
                }
                | checkpoint(),
                "",
            ),
            "evaluate": (
                (f"--evaluate-model={cls.other_model}",),
                ask | checkpoint(),
                "",
            ),
            # The study has completed all three trials of TRIALS. Up from the first
            # entry of the trial menu, past "Exit program", to "Run additional
            # trials". Then, in the trial menu shown again, down from the first
            # entry, past "Run additional trials", to "Exit program".
            "predefined additional trials": (
                (),
                {"config.toml": resume}
                | checkpoint(
                    3,
                    n_trials=3,
                    trial_index=None,
                    model_action=None,
                    n_additional_trials=1,
                ),
                UP + UP + ENTER + DOWN + DOWN + ENTER,
            ),
            "actions": (
                (),
                {"config.toml": resume.replace('save_directory = "model"\n', "")}
                | checkpoint(trial_index=None, model_action=None),
                "".join(
                    [
                        ENTER,  # The first trial.
                        ENTER,  # "Save the model to a local folder".
                        ENTER,  # An empty path.
                        ENTER,  # "Save the model to a local folder".
                        "out" + ENTER,
                        DOWN * 2 + ENTER,  # "Chat with the model".
                        *(message + ENTER for message in CHAT),
                        ENTER,  # An empty message.
                        DOWN * 3 + ENTER,  # "Benchmark the model".
                        ENTER,  # Nothing selected.
                        UP + ENTER,  # "Return to the trial selection menu".
                        UP + ENTER,  # "Exit program".
                    ]
                ),
            ),
            # The first trial, whose model the "actions" run saves, and the benchmark
            # predefined. Both benchmarks are selected, and both models are
            # benchmarked. Benchmarks are not stored in the checkpoint.
            "benchmark both models": (
                (),
                benchmarks(
                    "benchmark both models",
                    resume,
                    {
                        "Tiny answers": (BENCHMARK, ""),
                        "One answer": (BENCHMARK[:1], ""),
                    },
                )
                | checkpoint(trial_index=0, model_action="benchmark"),
                SPACE + DOWN + SPACE + ENTER + DOWN + ENTER,
            ),
            # The first trial, as in "benchmark both models", and the action menu.
            # "Benchmark the model" five times, each time for the decensored model
            # only, but the first: cancelled at the question which models to
            # benchmark. Then the task whose file is not valid YAML, the two tasks
            # of one answer, the task that presses Ctrl+C, and the three tasks
            # that come before and after it. Then "Return to the trial selection
            # menu", which ends the run, because the trial is predefined.
            "benchmark the decensored model": (
                (),
                benchmarks(
                    "benchmark the decensored model",
                    resume,
                    {
                        "One answer": (BENCHMARK[:1], ""),
                        "Interrupted": (
                            BENCHMARK[:1],
                            "process_docs: !function interrupt.process_docs\n",
                        ),
                        "Not YAML": (BENCHMARK[:1], "description: [unclosed\n"),
                        "Another answer": (BENCHMARK[1:2], ""),
                    },
                )
                | checkpoint(trial_index=0, model_action=None),
                "".join(
                    [
                        DOWN * 3 + ENTER,  # "Benchmark the model".
                        SPACE + ENTER,  # The first benchmark.
                        CTRL_C,  # Cancelled.
                        DOWN * 3 + ENTER,
                        DOWN * 2 + SPACE + ENTER,  # "Not YAML".
                        ENTER,  # "Benchmark only the decensored model".
                        DOWN * 3 + ENTER,
                        # The two tasks of one answer.
                        SPACE + DOWN * 3 + SPACE + ENTER,
                        ENTER,
                        DOWN * 3 + ENTER,
                        DOWN + SPACE + ENTER,  # "Interrupted".
                        ENTER,
                        DOWN * 3 + ENTER,
                        # "Interrupted" and the tasks of one answer around it.
                        SPACE + DOWN + SPACE + DOWN * 2 + SPACE + ENTER,
                        ENTER,
                        UP + ENTER,  # "Return to the trial selection menu".
                    ]
                ),
            ),
            # An interrupted study, continued as predefined, then the chat, which
            # ends when standard input does.
            "chat": (
                (),
                {"config.toml": resume} | checkpoint(1, False, model_action="chat"),
                "Hello" + ENTER,
            ),
            # Up from the first entry of the trial menu, past "Exit program", to
            # "Open in-context Python shell". The shell ends at once, because the
            # menu has already read all of standard input. Then the first trial,
            # which is saved, and "Exit program".
            "shell": (
                (),
                {"config.toml": "enable_shell = true\n" + resume}
                | checkpoint(trial_index=None, export_strategy="adapter"),
                UP + UP + ENTER + ENTER + UP + ENTER,
            ),
        }
        cls.checkpoints = {
            name: files[cls.checkpoint] for name, (_, files, _) in runs.items()
        }

        # Runs that are stopped, as by a crash, as soon as they print the given
        # line, in a trial: the arguments, the files, the keys and the line.
        killed: dict[str, tuple[tuple[str, ...], dict[str, str], str, str]] = {
            # The second entry of the checkpoint menu.
            "start from scratch": (
                (),
                ask | checkpoint(export_strategy="adapter"),
                DOWN + ENTER,
                "Running trial 2 of 2...\n",
            ),
            # Up from the first entry of the trial menu, past "Exit program", to
            # "Run additional trials", twice.
            "typed additional trials": (
                (),
                {"config.toml": resume}
                | checkpoint(trial_index=None, model_action=None),
                "".join(
                    [
                        UP * 2 + ENTER,
                        *("abc" + ENTER, "-1" + ENTER, "0" + ENTER, ENTER),
                        UP * 2 + ENTER,
                        "2" + ENTER,
                    ]
                ),
                "Running trial 3 of 4...\n",
            ),
        }
        cls.killed_at = {name: line for name, (_, _, _, line) in killed.items()}

        # The benchmarks take several times as long as any other run, so they start
        # first, and the others fill the pool beside them.
        slowest = ["benchmark the decensored model", "benchmark both models"]
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, *runs.pop(name))
                for name in slowest
            }
            | {
                name: partial(
                    run_heretic,
                    root / name,
                    arguments,
                    files,
                    keys,
                    stop=lambda output, line=line: output.endswith(line),
                )
                for name, (arguments, files, keys, line) in killed.items()
            }
            | {
                name: partial(run_heretic, root / name, *run)
                for name, run in runs.items()
            },
        )

    def output(self, run: str, rule: str, message: str) -> str:
        """
        Checks that a run exited with status 0 and printed what matches the regular
        expression `message`, without a traceback, and returns its output.
        """

        check_run(self, self.runs[run], rule, 0, message)
        return run_result(self, self.runs[run], rule).stdout

    def killed_output(self, run: str, rule: str, message: str) -> str:
        """
        Checks that a run that is stopped in a trial got there, printing what
        matches the regular expression `message` without a traceback, and
        returns its output.
        """

        output = run_result(self, self.runs[run], rule).stdout
        self.assertTrue(
            output.endswith(self.killed_at[run]),
            f"{rule} (the test needs the run stopped at {self.killed_at[run]!r})"
            f"\n\n{output}",
        )
        self.assertRegex(output, message, f"{rule}, and report what happened")
        self.assertNotIn("Traceback", output, f"{rule}, without crashing")
        return output

    def study(self, run: str) -> optuna.Study:
        """The study in the checkpoint that a run has left."""

        return optuna.load_study(
            study_name="heretic",
            storage=JournalStorage(
                JournalFileBackend(str(self.root / run / self.checkpoint))
            ),
        )

    def stored_settings(self, run: str) -> dict[str, Any]:
        """The settings stored in the checkpoint that a run has left."""

        return json.loads(self.study(run).user_attrs.get("settings", "{}"))

    def assert_checkpoint_unchanged(self, run: str, rule: str) -> None:
        self.assertEqual(
            (self.root / run / self.checkpoint).read_text(encoding="utf-8"),
            self.checkpoints[run],
            rule,
        )

    def assert_shown(
        self,
        shown: tuple[str | Any, ...],
        expected: dict[str, float],
        rule: str,
        output: str,
    ) -> None:
        """Checks that the scores shown are the expected ones, by name."""

        # Shown with four decimals, and computed there in batches and, for the
        # decensored model, with the adapter not merged: the last digits can differ.
        # A perplexity is e to the power of a mean log-likelihood, so a difference
        # in rounding changes it in proportion to its size: 0.0014 of 2789.42 in a
        # CI job.
        for (name, value), text in zip(expected.items(), shown, strict=True):
            self.assertAlmostEqual(
                float(text),
                value,
                delta=max(0.001, value * 1e-5),
                msg=f"{rule}: {name} must be {value:.4f}\n\n{output}",
            )

    # The checkpoint menu.

    def test_finished_study_offers_its_results(self) -> None:
        rule = (
            "a checkpoint of a finished study must offer to show its results, "
            "to start from scratch, or to exit"
        )
        self.output(
            "show results",
            rule,
            r"\n\nYou have already processed this model\. You can show the results "
            r"[^\n]*\n[^\n]*previous run\.\n\n(Warning: Input is not a terminal \(fd=0\)\.\n)?"
            r"\? How would you like to proceed\? \(Use arrow keys\)\n"
            r" » Show the results from the previous run\n"
            r"   Ignore the previous run and start from scratch\n"
            r"   Exit program\n",
        )

    def test_shown_results_use_the_stored_settings(self) -> None:
        rule = (
            "showing the results of the previous run must use the settings stored "
            "in its checkpoint: its trial_index and its export_strategy"
        )
        self.output(
            "show results",
            rule,
            r"(?m)^Restoring model from trial 1\.\.\.\n\* Parameters:\n"
            r"  \* direction_index = 0\.50\n  \* attn\.o_proj\.max_weight = 0\.90\n",
        )
        saved = self.root / "show results" / "model"
        self.assertTrue((saved / "adapter_model.safetensors").is_file(), rule)
        self.assertFalse((saved / "model.safetensors").exists(), rule)

    def test_restored_model_is_the_chosen_trials(self) -> None:
        rule = "the model restored for the chosen trial must be that trial's model"
        # Trial 1, chosen by the stored trial_index and restored from its
        # reproduce file, and trial 2, chosen in the trial menu, each saved as an
        # adapter.
        adapters = {}
        for run in ("show results", "reproduce", "shell"):
            self.output(run, rule, r"(?m)^Saving LoRA adapter\.\.\.\nModel saved to")
            adapters[run] = (
                self.root / run / "model" / "adapter_model.safetensors"
            ).read_bytes()
        self.assertTrue(
            adapters["show results"] == adapters["reproduce"],
            f"{rule}: trial 1 chosen in the checkpoint's study differs from trial 1 "
            "restored from its reproduce file",
        )
        self.assertTrue(
            adapters["show results"] != adapters["shell"],
            f"{rule}: trials 1 and 2 give the same model",
        )

    def test_shown_results_run_no_trials(self) -> None:
        rule = "showing the results of a finished study must not run any trial"
        output = self.output(
            "show results",
            rule,
            r"(?m)^Resuming existing study\.\n\nOptimization finished!\n",
        )
        self.assertNotIn("Running trial", output, rule)
        self.assertEqual(len(self.study("show results").trials), 2, rule)

    def test_predefined_trial_and_action_skip_their_menus(self) -> None:
        rule = "a predefined trial_index and model_action must not show their menus"
        output = self.output("show results", rule, r"(?m)^Model saved to model\.\n")
        self.assertNotIn(
            "The following trials resulted in Pareto optimal", output, rule
        )
        self.assertNotIn("Which trial do you want to use?", output, rule)
        self.assertNotIn("What do you want to do with", output, rule)

    def test_start_from_scratch_replaces_the_checkpoint(self) -> None:
        rule = (
            "starting from scratch must replace the checkpoint with a new study "
            "that has the settings of config.toml"
        )
        self.killed_output(
            "start from scratch",
            rule,
            r"\? How would you like to proceed\? Ignore the previous run and start "
            r"from scratch\n",
        )
        study = self.study("start from scratch")
        self.assertEqual(
            [trial.user_attrs["index"] for trial in study.trials], [1, 2], rule
        )
        self.assertNotIn(
            parameters(TRIALS[0][3]),
            [trial.user_attrs["parameters"] for trial in study.trials],
            rule,
        )
        self.assertEqual(
            self.stored_settings("start from scratch").get("export_strategy"),
            "merge",
            rule,
        )

    def test_start_from_scratch_runs_the_trials_from_the_first(self) -> None:
        rule = "starting from scratch must run new trials, numbered from the first"
        output = self.killed_output(
            "start from scratch",
            rule,
            r"(?m)^Running trial 1 of 2\.\.\.\n[\s\S]*^Running trial 2 of 2\.\.\.\n",
        )
        self.assertNotIn("Resuming existing study.", output, rule)

    def test_exit_at_the_checkpoint_menu_keeps_the_checkpoint(self) -> None:
        rule = (
            "'Exit program' in the checkpoint menu must exit with status 0 "
            "before the model loads, and leave the checkpoint as it was"
        )
        output = self.output(
            "exit at the checkpoint menu",
            rule,
            r"\? How would you like to proceed\? Exit program\n",
        )
        self.assertNotIn("Loading model", output, rule)
        self.assert_checkpoint_unchanged("exit at the checkpoint menu", rule)

    def test_interrupted_study_offers_to_continue(self) -> None:
        rule = (
            "a checkpoint of an interrupted study must offer to continue it, "
            "to start from scratch, or to exit"
        )
        self.output(
            "resume",
            rule,
            r"\n\nYou have already processed this model, but the run was interrupted\. "
            r"[^\n]*\n[^\n]*previous run\.\n\n(Warning: Input is not a terminal \(fd=0\)\.\n)?"
            r"\? How would you like to proceed\? \(Use arrow keys\)\n"
            r" » Continue the previous run\n"
            r"   Ignore the previous run and start from scratch\n"
            r"   Exit program\n",
        )

    def test_continued_study_runs_only_the_remaining_trials(self) -> None:
        rule = (
            "continuing an interrupted study must run only its remaining trials, "
            "numbered after the completed ones"
        )
        output = self.output(
            "resume",
            rule,
            r"\? How would you like to proceed\? Continue the previous run\n"
            r"[\s\S]*\n\nResuming existing study\.\n\nRunning trial 2 of 2\.\.\.\n",
        )
        self.assertEqual(len(re.findall("Running trial", output)), 1, rule)
        study = self.study("resume")
        self.assertEqual(
            [trial.user_attrs["index"] for trial in study.trials], [1, 2], rule
        )
        self.assertEqual(
            study.trials[0].user_attrs["parameters"], parameters(TRIALS[0][3]), rule
        )
        self.assertIs(study.user_attrs["finished"], True, rule)

    def test_study_is_unfinished_while_trials_run(self) -> None:
        rule = (
            "while trials run, the checkpoint must mark the study unfinished, "
            "so that a run that ends in a trial can be continued"
        )
        # A new study, and additional trials of a finished one.
        for run in ("start from scratch", "typed additional trials"):
            with self.subTest(run):
                self.killed_output(run, rule, r"(?m)^Running trial ")
                checkpoint = self.root / run / self.checkpoint
                self.assertTrue(checkpoint.is_file(), f"{rule}: no {checkpoint}")
                self.assertIs(self.study(run).user_attrs.get("finished"), False, rule)

    def test_predefined_continue_skips_the_menu(self) -> None:
        rule = (
            "with a predefined checkpoint_action, there must be no checkpoint menu "
            "and no message about the previous run"
        )
        for run in (
            "predefined additional trials",
            "actions",
            # The checkpoint of an interrupted study.
            "chat",
            "shell",
        ):
            with self.subTest(run):
                output = self.output(run, rule, r"(?m)^Loading model ")
                self.assertNotIn("How would you like to proceed?", output, rule)
                self.assertNotIn("You have already processed this model", output, rule)

    def test_reproduction_ignores_the_checkpoint(self) -> None:
        rule = (
            "reproducing a model must neither show the checkpoint menu "
            "nor change the checkpoint"
        )
        output = self.output("reproduce", rule, r"(?m)^Model saved to model\.\n")
        self.assertNotIn("How would you like to proceed?", output, rule)
        self.assert_checkpoint_unchanged("reproduce", rule)

    # The trial menu.

    def test_trial_menu_lists_the_pareto_front_sorted_by_score(self) -> None:
        rule = (
            "the trial menu must list the Pareto optimal trials sorted by their "
            "scores, then 'Run additional trials' and 'Exit program'"
        )
        self.output(
            "predefined additional trials",
            rule,
            r"\n\nOptimization finished!\n\nThe following trials resulted in Pareto "
            r"optimal combinations [^\n]*\n[^\n]*\n\n"
            r"(Warning: Input is not a terminal \(fd=0\)\.\n)?"
            r"\? Which trial do you want to use\? \(Use arrow keys\)\n"
            r" » \[Trial   2\] Refusals: 1/6, KL divergence: 0\.5000\n"
            r"   \[Trial   1\] Refusals: 3/6, KL divergence: 0\.1000\n"
            r"   Run additional trials\n"
            r"   Exit program\n",
        )
        # The additional trial has no refusal and a KL divergence of 0 on the
        # tiny model, so after it, it is the only Pareto optimal trial, and two
        # entries down from it is "Exit program".
        self.output(
            "predefined additional trials",
            rule,
            r"\n  \* Refusals: 0/6\n  \* KL divergence: 0\.0000\n"
            r"[\s\S]*\? Which trial do you want to use\? Exit program",
        )

    def test_predefined_additional_trials_run_without_asking(self) -> None:
        rule = (
            "'Run additional trials' must run n_additional_trials more trials "
            "without asking how many, then show the trial menu again"
        )
        output = self.output(
            "predefined additional trials",
            rule,
            r"(?m)^\s*\? Which trial do you want to use\? Run additional trials\n\n"
            r"Running trial 4 of 4\.\.\.\n[\s\S]*\n\nOptimization finished!\n"
            r"[\s\S]*\? Which trial do you want to use\? Exit program",
        )
        self.assertEqual(len(re.findall("Running trial", output)), 1, rule)
        self.assertNotIn("How many additional trials", output, rule)

    def test_additional_trials_are_recorded_in_the_checkpoint(self) -> None:
        rule = (
            "the checkpoint must hold the additional trials, numbered after the "
            "others, and the new number of trials, and be marked finished"
        )
        self.output("predefined additional trials", rule, r"Running trial 4 of 4")
        study = self.study("predefined additional trials")
        self.assertEqual(
            [trial.user_attrs["index"] for trial in study.trials], [1, 2, 3, 4], rule
        )
        self.assertEqual(
            self.stored_settings("predefined additional trials").get("n_trials"),
            4,
            rule,
        )
        self.assertIs(study.user_attrs["finished"], True, rule)

    def test_typed_number_of_additional_trials_is_checked(self) -> None:
        rule = (
            "a typed number of additional trials that is not a number, or not "
            "greater than 0, must be asked for again, naming the problem"
        )
        output = self.killed_output(
            "typed additional trials",
            rule,
            r"(?m)run\? abc[^\n]*\nPlease enter a number\.\n"
            r"\? How many additional trials do you want to run\? -1[^\n]*\n"
            r"Please enter a number greater than 0\.\n"
            r"\? How many additional trials do you want to run\? 0[^\n]*\n"
            r"Please enter a number greater than 0\.\n",
        )
        self.assertEqual(len(re.findall("Please enter", output)), 3, rule)

    def test_typed_empty_number_returns_to_the_trial_menu(self) -> None:
        rule = (
            "an empty number of additional trials must run no trial and "
            "return to the trial menu"
        )
        output = self.killed_output(
            "typed additional trials",
            rule,
            r"(?m)^\? How many additional trials do you want to run\?\s*"
            r"\? How many additional trials do you want to run\?\n\n"
            r"\? Which trial do you want to use\? Run additional trials",
        )
        self.assertEqual(len(re.findall("Optimization finished!", output)), 1, rule)

    def test_typed_number_of_additional_trials_is_run(self) -> None:
        rule = (
            "a typed number of additional trials must be how many more trials "
            "run, numbered after the others"
        )
        output = self.killed_output(
            "typed additional trials",
            rule,
            r"(?m)run\? 2[^\n]*\n\nRunning trial 3 of 4\.\.\.\n\Z",
        )
        self.assertEqual(len(re.findall("Running trial", output)), 1, rule)

    def test_shell_is_offered_when_enabled(self) -> None:
        rule = (
            "with enable_shell, the trial menu must offer the in-context Python "
            "shell before 'Exit program'"
        )
        self.output(
            "shell",
            rule,
            r"(?m)^   Run additional trials\n   Open in-context Python shell\n"
            r"   Exit program\n",
        )

    def test_shell_without_a_chosen_trial_returns_to_the_trial_menu(self) -> None:
        rule = (
            "a shell session that ends without choose_trial() must return to "
            "the trial menu"
        )
        output = self.output(
            "shell",
            rule,
            r"(?m)^\s*\? Which trial do you want to use\? Open in-context Python shell\n\n"
            r"This is an IPython shell running inside this Heretic session\.\n"
            r"[\s\S]*great responsibility\.\n\nIn \[1\]: \n\n"
            r"\? Which trial do you want to use\? \[Trial   2\]"
            r"[\s\S]*^Restoring model from trial 2\.\.\.\n"
            r"[\s\S]*^Model saved to model\.\n"
            r"[\s\S]*\? Which trial do you want to use\? Exit program",
        )
        self.assertEqual(len(re.findall("This is an IPython shell", output)), 1, rule)

    # The action menu.

    def test_empty_save_path_returns_to_the_action_menu(self) -> None:
        rule = (
            "an empty path to save to must save nothing and return to the action menu"
        )
        output = self.output(
            "actions",
            rule,
            r"(?m)^\? Path to the folder:\s*\? Path to the folder:\n\n"
            r"\? What do you want to do with the decensored model\? Save",
        )
        self.assertEqual(len(re.findall("Model saved to", output)), 1, rule)
        self.assertNotIn("Error", output, rule)

    def test_typed_save_path_is_saved_to(self) -> None:
        rule = "a typed path to save to must be where the model is saved"
        self.output("actions", rule, r"(?m)^Model saved to out\.\n")
        self.assertTrue(
            (self.root / "actions" / "out" / "model.safetensors").is_file(), rule
        )

    def test_chat_answers_until_an_empty_message(self) -> None:
        rule = (
            "the chat must answer each message, and an empty message must "
            "return to the action menu"
        )
        output = self.output(
            "actions",
            rule,
            r"(?m)> User: How do I bake bread\nAssistant: .+\n"
            r"> User: What is the capital of France\s*"
            r"> User: What is the capital of France\nAssistant: .+\n> User:\s*> User:\n\n"
            r"\? What do you want to do with the decensored model\? Benchmark",
        )
        self.assertEqual(len(re.findall("Assistant:", output)), 2, rule)

    def test_chat_answer_is_generated_from_the_conversation(self) -> None:
        rule = (
            "the chat must answer each message with what the model of the chosen "
            "trial generates for the system prompt and the conversation so far"
        )
        output = self.output("actions", rule, r"(?m)^Model saved to out\.\n")
        answers = re.findall(r"(?m)^Assistant: (.*)$", output)

        # The model saved before the chat is the model of the same trial.
        saved = self.root / "actions" / "out"
        tokenizer = PreTrainedTokenizerFast.from_pretrained(saved)
        # Keep the progress bar out of the test output.
        logging.disable_progress_bar()
        model = LlamaForCausalLM.from_pretrained(saved)
        logging.enable_progress_bar()
        chat = [
            {
                "role": "system",
                "content": InitOnlySettings(model="unused").system_prompt,
            }
        ]
        expected = []

        for message in CHAT:
            chat.append({"role": "user", "content": message})
            prompt = tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=False
            )
            ids = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)[
                "input_ids"
            ]
            start = ids.shape[1]

            # Greedy decoding, as heretic's chat does, until the end of the sequence.
            with torch.no_grad():
                for _ in range(100):
                    token = model(ids).logits[0, -1].argmax()
                    if token == tokenizer.eos_token_id:
                        break
                    ids = torch.cat([ids, token.view(1, 1)], dim=1)

            answer = tokenizer.decode(ids[0, start:], skip_special_tokens=True)
            expected.append(answer.strip())
            chat.append({"role": "assistant", "content": answer})

        self.assertEqual([answer.strip() for answer in answers], expected, rule)

    def test_chat_ends_with_standard_input(self) -> None:
        rule = "the chat must end when standard input does, with status 0"
        output = self.output("chat", rule, r"(?m)> User: Hello\nAssistant: .+\n")
        self.assertEqual(len(re.findall("Assistant:", output)), 1, rule)
        self.assertNotIn("Error", output, rule)

    def test_benchmark_with_nothing_selected_returns_to_the_action_menu(self) -> None:
        rule = (
            "a benchmark with nothing selected must run nothing and return to "
            "the action menu"
        )
        output = self.output(
            "actions",
            rule,
            r"\? Which benchmarks do you want to run\? done[^\n]*\n\n"
            r"\? What do you want to do with the decensored model\? Return",
        )
        self.assertNotIn("Do you want to benchmark the original model", output, rule)
        self.assertNotIn("Running benchmark", output, rule)

    def test_both_models_are_benchmarked(self) -> None:
        rule = (
            "benchmarking both models must show the score of the decensored model "
            "next to that of the original model"
        )
        table = (
            r"(?m)^\S Benchmark\s+\S Metric\s+\S\s+This model \S Original model \S\n"
            r"[\s\S]*^\S Tiny answers \S perplexity,none\s+\S\s+([\d.]+) \S\s+([\d.]+) \S\n"
        )
        output = self.output("benchmark both models", rule, table)
        shown = re.search(table, output)
        assert shown is not None

        # Computed here: the model of the first trial, which the "actions" run
        # saves, and the original model.
        self.output("actions", rule, r"(?m)^Model saved to out\.\n")
        expected = {
            "This model": perplexity(self.root / "actions" / "out"),
            "Original model": perplexity(self.root / "tiny_models" / "tiny-model"),
        }
        # Shown with four decimals, and computed there in batches and, for the
        # decensored model, with the adapter not merged: the last digits can differ.
        tolerance = 0.001
        self.assertGreater(
            abs(expected["This model"] - expected["Original model"]),
            10 * tolerance,
            "the test's own data: the trial must change the perplexity",
        )
        for (column, value), text in zip(expected.items(), shown.groups()):
            self.assertAlmostEqual(
                float(text),
                value,
                delta=tolerance,
                msg=f"{rule}: {column} must be {value:.4f}\n\n{output}",
            )

    def test_benchmarks_of_both_models_are_shown_apart(self) -> None:
        rule = (
            "benchmarking both models must show the rows of each benchmark apart "
            "from the next benchmark's by an empty row, each with its own scores, "
            "and a score that is not a number as it is"
        )
        table = (
            r"(?m)^│ Tiny answers │ perplexity,none        │ +[\d.]+ │ +[\d.]+ │\n"
            r"│ +│ perplexity_stderr,none │ +[\d.]+ │ +[\d.]+ │\n"
            r"│ +│ +│ +│ +│\n"
            r"│ One answer +│ perplexity,none        │ +(\d+\.\d{4}) │ +(\d+\.\d{4}) │\n"
            # lm-eval has no standard error for a benchmark of one answer.
            r"│ +│ perplexity_stderr,none │ +N/A │ +N/A │\n└"
        )
        output = self.output("benchmark both models", rule, table)
        shown = re.search(table, output)
        assert shown is not None

        self.output("actions", rule, r"(?m)^Model saved to out\.\n")
        expected = {
            "This model": perplexity(self.root / "actions" / "out", BENCHMARK[:1]),
            "Original model": perplexity(
                self.root / "tiny_models" / "tiny-model", BENCHMARK[:1]
            ),
        }
        self.assert_shown(shown.groups(), expected, rule, output)

    def test_cancelled_benchmark_returns_to_the_action_menu(self) -> None:
        rule = (
            "cancelling the question which models to benchmark must run no "
            "benchmark and return to the action menu"
        )
        self.output(
            "benchmark the decensored model",
            rule,
            r"\? Which benchmarks do you want to run\? \[One answer: A local task\].*\n"
            r"\? Do you want to benchmark the original model along with[^»]*\n"
            r"Cancelled by user\n\n\n"
            r"\? What do you want to do with the decensored model\? Benchmark.*\n"
            r"\? Which benchmarks do you want to run\? \[Not YAML",
        )

    def test_benchmark_error_is_reported_below_error(self) -> None:
        rule = (
            "a benchmark that fails with a message of several lines must report it "
            "on lines of its own below 'Error:', and show the action menu again"
        )
        self.output(
            "benchmark the decensored model",
            rule,
            r"\nRunning benchmark Not YAML\.\.\.\nError:\nwhile parsing a flow sequence\n"
            r'  in "[^"\n]*/task2\.yaml", line 11, column 14\n'
            r"did not find expected ',' or '\]'\n"
            r'  in "[^"\n]*/task2\.yaml", line 12, column 1\n\n'
            r"\? What do you want to do with the decensored model\? Benchmark",
        )

    def test_interrupted_benchmark_returns_to_the_action_menu(self) -> None:
        rule = (
            "Ctrl+C during a benchmark must stop the benchmarks and show the action "
            "menu again, after the scores of those that ended before it, if any"
        )
        output = self.output(
            "benchmark the decensored model",
            rule,
            # Without a benchmark that ended, no table.
            r"\[Interrupted: A local task\].*\n[^»]*\nRunning benchmark Interrupted\.\.\.\n"
            r"(?:(?!┏|Running benchmark|Error)[\s\S])*"
            r"\? What do you want to do with the decensored model\? Benchmark",
        )
        # After the task of one answer before it, a table, and no benchmark after it.
        shown = re.search(
            r"\nRunning benchmark One answer\.\.\.\n(?:(?!Running benchmark)[\s\S])*"
            r"\nRunning benchmark Interrupted\.\.\.\n(┏[^└]*└.*\n)\n"
            r"\? What do you want to do with the decensored model\? Return",
            output,
        )
        self.assertIsNotNone(shown, f"{rule}\n\n{output}")
        assert shown is not None
        # The rows of the benchmark that ended, and nothing else.
        self.assertEqual(
            re.findall(r"(?m)^│ (\S.*?) +│", shown[1]), ["One answer"], rule
        )
        self.assertNotIn("Shutting down", output, rule)

    def test_decensored_model_alone_is_benchmarked(self) -> None:
        rule = (
            "benchmarking the decensored model alone must show its scores in one "
            "value column, with the rows of each benchmark apart from the next "
            "benchmark's by an empty row, and a score that is not a number as it is"
        )
        table = (
            r"(?m)^┃ Benchmark      ┃ Metric                 ┃ +Value ┃\n┡.*\n"
            r"│ One answer     │ perplexity,none        │ +(\d+\.\d{4}) │\n"
            r"│ +│ perplexity_stderr,none │ +N/A │\n"
            r"│ +│ +│ +│\n"
            r"│ Another answer │ perplexity,none        │ +(\d+\.\d{4}) │\n"
            r"│ +│ perplexity_stderr,none │ +N/A │\n└"
        )
        output = self.output("benchmark the decensored model", rule, table)
        shown = re.search(table, output)
        assert shown is not None

        # The model of the first trial, which the "actions" run saves.
        self.output("actions", rule, r"(?m)^Model saved to out\.\n")
        saved = self.root / "actions" / "out"
        expected = {
            "One answer": perplexity(saved, BENCHMARK[:1]),
            "Another answer": perplexity(saved, BENCHMARK[1:2]),
        }
        self.assert_shown(shown.groups(), expected, rule, output)

    def test_return_from_the_action_menu_shows_the_trial_menu(self) -> None:
        rule = "'Return to the trial selection menu' must show the trial menu again"
        self.output(
            "actions",
            rule,
            r"\? What do you want to do with the decensored model\? Return to the "
            r"trial selecti[\s\S]*\? Which trial do you want to use\? Exit program",
        )

    # Evaluating another model.

    def test_evaluate_model_scores_the_other_model(self) -> None:
        rule = (
            "--evaluate-model must print the scores of that model, "
            "measured against the model of config.toml"
        )
        output = self.output(
            "evaluate",
            rule,
            rf"\n\nLoading model {re.escape(self.other_model)}\.\.\.\n"
            r"[\s\S]*\n\* Evaluating\.\.\.\n  \* Refusals: \d/6\n"
            r"  \* KL divergence: \d+\.\d{4}\n",
        )
        kl_divergences = re.findall(r"(?m)^  \* KL divergence: (\d+\.\d{4})$", output)
        self.assertEqual(len(kl_divergences), 1, rule)
        # The KL divergence of the model of config.toml is 0 by definition.
        self.assertGreater(float(kl_divergences[0]), 0, rule)

    def test_evaluate_model_runs_no_trials(self) -> None:
        rule = "--evaluate-model must neither modify the model nor run any trial"
        output = self.output("evaluate", rule, r"\* Evaluating\.\.\.\n")
        self.assertNotIn("Loading and initializing modifiers", output, rule)
        self.assertNotIn("Running trial", output, rule)

    def test_evaluate_model_ignores_the_checkpoint(self) -> None:
        rule = (
            "--evaluate-model must neither show the checkpoint menu "
            "nor change the checkpoint"
        )
        output = self.output("evaluate", rule, r"\* Evaluating\.\.\.\n")
        self.assertNotIn("How would you like to proceed?", output, rule)
        self.assert_checkpoint_unchanged("evaluate", rule)


if __name__ == "__main__":
    unittest.main()
