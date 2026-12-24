# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# How a run of the real CLI ends when it can't go on: every trial failed, the
# predefined trial is not in the Pareto front, standard input is closed at a
# question, or the Hugging Face Hub can't be reached.

import itertools
import json
import re
import socket
import socketserver
import subprocess
import tempfile
import threading
import tomllib
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import optuna
import questionary
from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FrozenTrial, TrialState, create_trial
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.errors import ConfigurationError
from heretic.utils import ask_if_unset, generate_reproduce_json

UP = "\x1b[A"
DOWN = "\x1b[B"
ENTER = "\r"
SPACE = " "

# A scorer whose score is not a number, so that Optuna fails every trial, except
# that in the `ctrl_c`th trial it scores (from 1) it presses Ctrl+C: it sends
# SIGINT, which Python turns into KeyboardInterrupt, as in a terminal.
FAILING = """\
import math
import signal

from heretic.scorer import Context, Score, Scorer


class Failing(Scorer):
    trials = 0

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(0, "0", "0")

    def get_score(self, ctx: Context) -> Score:
        self.trials += 1

        if self.trials == {ctrl_c}:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.raise_signal(signal.SIGINT)

        return Score(math.nan, "nan", "nan")
"""

FAILING_SCORERS = (
    "scorers = ["
    ' { plugin = "failing.py:Failing", optimization = "minimize" },'
    ' { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" } ]\n'
)

# The trials of the finished study that runs continue from: the index, how many
# of the 6 prompts are refused, and the KL divergence. Trial 3 is worse than
# trial 2 in both, so the Pareto front has only 2 of the 3 trials: trial 2,
# which comes first because it has fewer refusals, and trial 1.
TRIALS = [(1, 3, 0.1), (2, 1, 0.5), (3, 4, 0.6)]

# What heretic says when standard input is closed at a question.
CLOSED = r"Error: Standard input is closed, so heretic can't ask questions\. "


def closed(setting: str) -> str:
    """The message for a question that the given setting answers."""
    return (
        CLOSED
        + f"Set {setting} beforehand, or run heretic in an interactive terminal\\."
    )


def score(value: float, display: str) -> dict[str, Any]:
    return {"value": value, "rich_display": display, "md_display": display}


def trial(index: int, refusals: int, kl_divergence: float) -> FrozenTrial:
    return create_trial(
        values=[refusals / 6, kl_divergence],
        user_attrs={
            "index": index,
            "parameters": {
                "direction_index": 0.5,
                "weight_distributions": {
                    component: {
                        "max_weight": 0.9,
                        "max_weight_position": 0.8,
                        "min_weight": 0.5,
                        "min_weight_distance": 1.0,
                    }
                    for component in ("attn.o_proj", "mlp.down_proj")
                },
            },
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


def write_study(
    path: Path, settings: InitOnlySettings, finished: bool, trials: list[FrozenTrial]
) -> str:
    """
    Writes the checkpoint of a study of the given trials with the given settings,
    and returns its text.
    """

    study = optuna.create_study(
        storage=JournalStorage(JournalFileBackend(str(path))),
        study_name="heretic",
        directions=["minimize", "minimize"],
    )
    study.set_user_attr("settings", settings.model_dump_json())
    study.set_user_attr("finished", finished)
    study.add_trials(trials)
    return path.read_text(encoding="utf-8")


class DroppingHandler(socketserver.StreamRequestHandler):
    """Reads a request and closes the connection without an answer."""

    def handle(self) -> None:
        # The request ends with an empty line. Closing with nothing left unread
        # ends the connection normally, instead of resetting it.
        while self.rfile.readline() not in (b"\r\n", b""):
            pass


class AskIfUnsetTests(unittest.TestCase):
    def check(self, setting: str | None, unsafe: bool, rule: str, message: str) -> None:
        # A real question, whose input has been closed.
        with create_pipe_input() as closed_input:
            closed_input.close()
            question = questionary.select(
                "Which one?",
                choices=["this", "that"],
                input=closed_input,
                output=DummyOutput(),
            )

            try:
                answer = ask_if_unset(None, question, setting, unsafe)
            except Exception as error:
                self.assertIsInstance(error, ConfigurationError, rule)
                self.assertEqual(str(error), message, rule)
            else:
                self.fail(f"{rule}, instead of answering {answer!r}")

    def test_closed_input_names_the_setting(self) -> None:
        for unsafe in (False, True):
            with self.subTest(unsafe=unsafe):
                self.check(
                    "trial_index",
                    unsafe,
                    "a question whose input is closed must be a configuration error "
                    "that names the setting which answers it",
                    "Standard input is closed, so heretic can't ask questions. "
                    "Set trial_index beforehand, or run heretic in an interactive terminal.",
                )

    def test_closed_input_without_a_setting(self) -> None:
        self.check(
            None,
            False,
            "a question that no setting answers must be a configuration error "
            "that asks for an interactive terminal when its input is closed",
            "Standard input is closed, so heretic can't ask questions. "
            "Run heretic in an interactive terminal.",
        )


class RunOutcomeTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        settings = tomllib.loads(config)

        # Keep optuna from logging the creation of every checkpoint.
        cls.addClassCleanup(
            optuna.logging.set_verbosity, optuna.logging.get_verbosity()
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        (root / "checkpoints").mkdir()
        numbers = itertools.count()
        # Heretic names the checkpoint after the model, with every character
        # but letters, digits, "_" and "-" replaced by "--".
        checkpoint = (
            f"checkpoints/{re.sub(r'[^A-Za-z0-9_-]', '--', settings['model'])}.jsonl"
        )

        def stored(**changes: Any) -> dict[str, str]:
            # The checkpoint of a finished study of TRIALS, as a file of the working
            # directory, whose stored settings are those of config.toml, changed as
            # given.
            path = root / "checkpoints" / f"{next(numbers)}.jsonl"
            return {
                checkpoint: write_study(
                    path,
                    InitOnlySettings.model_validate(
                        settings | {"n_trials": len(TRIALS)} | changes
                    ),
                    True,
                    [trial(*values) for values in TRIALS],
                )
            }

        # The stored settings win over config.toml when a study is continued.
        resume = config.replace(
            'checkpoint_action = "restart"', 'checkpoint_action = "continue"'
        )
        # A study of 2 trials whose first trial was pruned by Ctrl+C.
        interrupted = {
            checkpoint: write_study(
                root / "checkpoints" / "interrupted.jsonl",
                InitOnlySettings.model_validate(
                    tomllib.loads(FAILING_SCORERS + config)
                ),
                False,
                [create_trial(state=TrialState.PRUNED)],
            )
        }
        # Without a predefined action, the action menu is shown.
        to_actions = stored(trial_index=1, model_action=None)

        # A reproduce.json made with another version of PyTorch, so that heretic
        # asks whether to reproduce the model anyway.
        reproduce = json.loads(
            generate_reproduce_json(
                InitOnlySettings.model_validate(settings),
                trial(*TRIALS[0]),
                timestamp="2026-01-01T00:00:00",
                uploaded_model_hashes={},
                include_system_information=False,
            )
        )
        reproduce["environment"]["pytorch_version"] = "0"

        # For each run: the arguments, the files in the working directory, and the
        # keys that are typed.
        runs: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            "all trials failed": (
                (),
                {
                    "config.toml": FAILING_SCORERS + config,
                    "failing.py": FAILING.format(ctrl_c=0),
                },
                "",
            ),
            # The first trial fails, and Ctrl+C is pressed in the second, which
            # heretic numbers 1 again: only completed trials count.
            "interrupted after a failed trial": (
                (),
                {
                    "config.toml": FAILING_SCORERS + config,
                    "failing.py": FAILING.format(ctrl_c=2),
                },
                "",
            ),
            # The interrupted study is continued, and both trials still to run fail.
            # Only completed trials count, so heretic numbers both of them 1.
            "all trials failed after an interrupted trial": (
                (),
                {
                    "config.toml": FAILING_SCORERS + resume,
                    "failing.py": FAILING.format(ctrl_c=0),
                }
                | interrupted,
                "",
            ),
            "trial index past the Pareto front": (
                (),
                {"config.toml": resume} | stored(trial_index=2),
                "",
            ),
            "trial index far past the Pareto front": (
                (),
                {"config.toml": resume} | stored(trial_index=99),
                "",
            ),
            "last trial of the Pareto front": (
                (),
                {"config.toml": resume} | stored(trial_index=1),
                "",
            ),
            "closed at the mismatch question": (
                ("--reproduce", "reproduce.json"),
                {"reproduce.json": json.dumps(reproduce)},
                "",
            ),
            "closed at the checkpoint menu": (
                (),
                {"config.toml": config.replace('checkpoint_action = "restart"\n', "")}
                | stored(),
                "",
            ),
            "closed at the trial menu": (
                (),
                {"config.toml": resume} | stored(trial_index=None),
                "",
            ),
            # Up from the first entry of the trial menu to "Run additional trials".
            "closed at the number of additional trials": (
                (),
                {"config.toml": resume} | stored(trial_index=None),
                UP + UP + ENTER,
            ),
            # "Save the model to a local folder", without a folder to save to.
            "closed at the folder to save to": (
                (),
                {"config.toml": resume.replace('save_directory = "model"\n', "")}
                | to_actions,
                ENTER,
            ),
            "closed at the export strategy": (
                (),
                {"config.toml": resume}
                | stored(trial_index=1, model_action=None, export_strategy=None),
                ENTER,
            ),
            # "Upload the model to Hugging Face", without an access token (see below).
            "closed at the access token": (
                (),
                {"config.toml": resume} | to_actions,
                DOWN + ENTER,
            ),
            # "Benchmark the model".
            "closed at the benchmarks": (
                (),
                {"config.toml": resume} | to_actions,
                DOWN * 3 + ENTER,
            ),
            # "Benchmark the model", with the first benchmark chosen.
            "closed at the benchmark scope": (
                (),
                {"config.toml": resume} | to_actions,
                DOWN * 3 + ENTER + SPACE + ENTER,
            ),
            "collect offline": (("--collect-reproducibles", "collected"), {}, ""),
            "collect from a Hub that refuses connections": (
                ("--collect-reproducibles", "collected"),
                {},
                "",
            ),
            "collect from a Hub that drops connections": (
                ("--collect-reproducibles", "collected"),
                {},
                "",
            ),
            "collect from an endpoint without a scheme": (
                ("--collect-reproducibles", "collected"),
                {},
                "",
            ),
        }

        # A port on which nothing listens, so connections to it are refused.
        closed_port = socket.socket()
        cls.addClassCleanup(closed_port.close)
        closed_port.bind(("127.0.0.1", 0))

        # A server that drops every connection after reading its request.
        dropping = socketserver.TCPServer(("127.0.0.1", 0), DroppingHandler)
        threading.Thread(target=dropping.serve_forever, daemon=True).start()
        cls.addClassCleanup(dropping.server_close)
        cls.addClassCleanup(dropping.shutdown)

        # The variables that runs add to the environment.
        environments = {
            # No access token: none in the environment, and none stored in the
            # new Hugging Face home.
            "closed at the access token": {
                "HF_TOKEN": "",
                "HF_HOME": str(root / "no token"),
            },
            "collect from a Hub that refuses connections": {
                "HF_HUB_OFFLINE": "0",
                "HF_ENDPOINT": f"http://127.0.0.1:{closed_port.getsockname()[1]}",
            },
            "collect from a Hub that drops connections": {
                "HF_HUB_OFFLINE": "0",
                "HF_ENDPOINT": f"http://127.0.0.1:{dropping.server_address[1]}",
            },
            # The scheme left out, as in HF_ENDPOINT=hub.example.
            "collect from an endpoint without a scheme": {
                "HF_HUB_OFFLINE": "0",
                "HF_ENDPOINT": f"127.0.0.1:{closed_port.getsockname()[1]}",
            },
        }

        # The runs don't depend on each other, so four of them run at a time,
        # each in a directory of its own.
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic,
                    root / name,
                    *run,
                    environment=environments.get(name, {}),
                )
                for name, run in runs.items()
            },
        )

    def check(self, run: str, rule: str, status: int, message: str) -> None:
        check_run(self, self.runs[run], rule, status, message)

    def output(self, run: str, rule: str) -> str:
        return run_result(self, self.runs[run], rule).stdout

    def check_all_failed(self, run: str, rule: str, before: str) -> None:
        self.check(
            run,
            rule,
            1,
            # Optuna gives the reason above heretic's message.
            before
            + r"The value nan is not acceptable[\s\S]*\nError: All trials failed, so "
            r"there is no trial to choose from\. Optuna's warnings above give the reason\.",
        )
        self.assertNotIn("Shutting down", self.output(run, rule), rule)

    def test_all_trials_failed(self) -> None:
        self.check_all_failed(
            "all trials failed",
            "a run whose trials all failed must say so and exit with status 1, "
            "not shut down as if interrupted",
            "",
        )

    def test_all_trials_failed_after_an_interrupted_trial(self) -> None:
        self.check_all_failed(
            "all trials failed after an interrupted trial",
            "a continued run whose trials after the one Ctrl+C interrupted all "
            "failed must say so and exit with status 1, not shut down",
            r"Resuming existing study\.[\s\S]*Running trial 1 of 2[\s\S]*",
        )

    def test_interrupt_after_a_failed_trial(self) -> None:
        rule = (
            "a run that was interrupted by Ctrl+C must shut down with status 0, "
            "also if an earlier trial failed"
        )
        self.check(
            "interrupted after a failed trial",
            rule,
            0,
            r"The value nan is not acceptable[\s\S]*Running trial 1 of 2[\s\S]*\nShutting down\.\.\.",
        )
        self.assertNotIn(
            "All trials failed",
            self.output("interrupted after a failed trial", rule),
            rule,
        )

    def test_trial_index_past_the_pareto_front(self) -> None:
        for run, index in (
            ("trial index past the Pareto front", 2),
            ("trial index far past the Pareto front", 99),
        ):
            with self.subTest(trial_index=index):
                self.check(
                    run,
                    "a predefined trial_index past the end of the Pareto front must "
                    "be a configuration error that names the number of its trials",
                    2,
                    rf"(?m)^Error: trial_index is {index}, but it must be less than 2, "
                    r"the number of Pareto optimal trials\.$",
                )

    def test_last_trial_of_the_pareto_front(self) -> None:
        run = "last trial of the Pareto front"
        rule = "the index of the last trial of the Pareto front must be accepted"
        # Trial 1 comes second in the Pareto front.
        self.check(
            run,
            rule,
            0,
            r"(?m)^Restoring model from trial 1\.\.\.$[\s\S]*^Model saved to model\.$",
        )
        self.assertTrue(
            (self.root / run / "model" / "model.safetensors").is_file(), rule
        )

    def test_closed_input_at_the_mismatch_question(self) -> None:
        self.check(
            "closed at the mismatch question",
            "closed standard input at the question whether to reproduce despite "
            "mismatches must be a configuration error that names ignore_mismatches",
            2,
            closed("ignore_mismatches"),
        )

    def test_closed_input_at_the_checkpoint_menu(self) -> None:
        self.check(
            "closed at the checkpoint menu",
            "closed standard input at the checkpoint menu must be a configuration "
            "error that names checkpoint_action",
            2,
            closed("checkpoint_action"),
        )

    def test_closed_input_at_the_trial_menu(self) -> None:
        self.check(
            "closed at the trial menu",
            "closed standard input at the trial menu must be a configuration error "
            "that names trial_index",
            2,
            closed("trial_index"),
        )

    def test_closed_input_at_the_number_of_additional_trials(self) -> None:
        self.check(
            "closed at the number of additional trials",
            "closed standard input at the number of additional trials must be "
            "a configuration error that names n_additional_trials",
            2,
            r"How many additional trials do you want to run\?[\s\S]*"
            + closed("n_additional_trials"),
        )

    def test_closed_input_at_the_action_menu(self) -> None:
        self.check(
            "closed at the folder to save to",
            "closed standard input at the action menu must be a configuration error "
            "that names model_action",
            2,
            r"What do you want to do with the [\s\S]*" + closed("model_action") + "$",
        )

    def check_action(self, run: str, setting: str) -> None:
        # The error of an action leads back to the action menu, where standard
        # input is still closed.
        self.check(
            run,
            "closed standard input at a question of an action must be reported as "
            f"an error of the action that names {setting}",
            2,
            closed(setting) + r"\n[\s\S]*" + closed("model_action"),
        )

    def test_closed_input_at_the_folder_to_save_to(self) -> None:
        self.check_action("closed at the folder to save to", "save_directory")

    def test_closed_input_at_the_export_strategy(self) -> None:
        self.check_action("closed at the export strategy", "export_strategy")

    def test_closed_input_at_the_access_token(self) -> None:
        self.check_action("closed at the access token", "HF_TOKEN")

    def check_benchmark(self, run: str, question: str, shown: str) -> None:
        self.check(
            run,
            f"closed standard input at the {question} must be reported as an error "
            "of the action that asks for an interactive terminal",
            2,
            shown
            + r"[\s\S]*"
            + CLOSED
            + r"Run heretic in an interactive terminal\.\n[\s\S]*"
            + closed("model_action"),
        )

    def test_closed_input_at_the_benchmarks(self) -> None:
        self.check_benchmark(
            "closed at the benchmarks",
            "choice of benchmarks",
            r"Which benchmarks do you want to run\? \(Use arrow keys",
        )

    def test_closed_input_at_the_benchmark_scope(self) -> None:
        self.check_benchmark(
            "closed at the benchmark scope",
            "question which models to benchmark",
            "Do you want to benchmark the original model along with",
        )

    def check_collect(self, run: str, rule: str, reason: str) -> None:
        self.check(
            run,
            rule,
            1,
            r"(?m)^Error: Can't reach the Hugging Face Hub: .*" + reason,
        )
        self.assertFalse((self.root / run / "collected").exists(), rule)

    def test_collect_offline(self) -> None:
        self.check_collect(
            "collect offline",
            "--collect-reproducibles in offline mode must report that the Hub "
            "can't be reached, with status 1, and write nothing",
            "offline mode is enabled",
        )

    def test_collect_from_a_hub_that_refuses_connections(self) -> None:
        self.check_collect(
            "collect from a Hub that refuses connections",
            "--collect-reproducibles must report a Hub that refuses connections "
            "as one that can't be reached, with status 1, and write nothing",
            "Connection refused",
        )

    def test_collect_from_a_hub_that_drops_connections(self) -> None:
        self.check_collect(
            "collect from a Hub that drops connections",
            "--collect-reproducibles must report a Hub that drops connections "
            "as one that can't be reached, with status 1, and write nothing",
            "Server disconnected without sending a response",
        )

    def test_collect_from_an_endpoint_without_a_scheme(self) -> None:
        self.check_collect(
            "collect from an endpoint without a scheme",
            "--collect-reproducibles must report an HF_ENDPOINT without its scheme "
            "as a Hub that can't be reached, with status 1, and write nothing",
            r"Request URL is missing an 'http://' or 'https://' protocol\.",
        )


if __name__ == "__main__":
    unittest.main()
