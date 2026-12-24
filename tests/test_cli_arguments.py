# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, start_runs
from pydantic_settings import CliSettingsSource

from heretic.cli import FLAGS
from heretic.config import Settings

# Every run gives 0 trials, which ends heretic at the validation of the settings,
# before any model or file is read. If the arguments mean what they say, that is the
# only error: the model is known, and every other option has its value.
ONLY_N_TRIALS = (
    "(?m)^Configuration contains 1 errors:\nn_trials: Input should be greater than 0$"
)

MODEL_IN_CONFIG = {"config.toml": 'model = "model-in-config"\n'}

# For each run: the arguments, and the files in the working directory.
RUNS: dict[str, tuple[tuple[str, ...], dict[str, str]]] = {
    "model in config.toml": (("--n-trials", "0"), MODEL_IN_CONFIG),
    "model last": (("--n-trials", "0", "some-model"), {}),
    "model first": (("some-model", "--n-trials", "0"), {}),
    "--model= and another argument": (
        ("--model=some-model", "other-model", "--n-trials", "0"),
        {},
    ),
    "flag before the model": (
        ("--n-trials", "0", "--print-debug-information", "some-model"),
        {},
    ),
    "--no- flag before the model": (
        ("--n-trials", "0", "--no-offload-outputs-to-cpu", "some-model"),
        {},
    ),
    "optional bool before the model": (
        ("--n-trials", "0", "--ignore-mismatches", "false", "some-model"),
        {},
    ),
    "--option= before the model": (("--n-trials=0", "some-model"), {}),
    "value starting with '-' last": (
        ("some-model", "--n-trials", "0", "--system-prompt", "-be terse"),
        {},
    ),
    "values starting with '-' around the model": (
        (
            "--system-prompt",
            "-be terse",
            "some-model",
            "--seed",
            "-1",
            "--n-trials",
            "0",
        ),
        {},
    ),
    "--reproduce=": (("--reproduce=old.json", "--n-trials", "0"), {}),
    "--collect-reproducibles=": (
        ("--collect-reproducibles=collected", "--n-trials", "0"),
        {},
    ),
    "two models": (("some-model", "other-model", "--n-trials", "0"), {}),
    "negative number": (("--n-trials", "0", "-1"), {}),
    "--reproduce= and a model": (
        ("--reproduce=old.json", "some-model", "--n-trials", "0"),
        {},
    ),
}


class PositionalModelTests(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # These runs end before the heavy imports, each in well under a second.
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic, root / str(i), arguments, files, "", timeout=120
                )
                for i, (name, (arguments, files)) in enumerate(RUNS.items())
            },
        )

    def check(self, run: str, rule: str, message: str = ONLY_N_TRIALS) -> None:
        arguments = " ".join(RUNS[run][0])
        check_run(self, self.runs[run], f"{rule} (heretic {arguments})", 2, message)

    def test_model_in_config_with_option_value_last(self) -> None:
        self.check(
            "model in config.toml",
            "with the model in config.toml, the last argument must stay the value "
            "of its option, not be taken for the model",
        )

    def test_model_last(self) -> None:
        self.check(
            "model last",
            "the last argument, after an option and its value, must be taken for "
            "the model",
        )

    def test_model_first(self) -> None:
        self.check(
            "model first",
            "the first argument must be taken for the model when an option and "
            "its value follow it",
        )

    def test_model_given_with_equals(self) -> None:
        self.check(
            "--model= and another argument",
            "--model=<model> must count as a given model, so another argument must "
            "be refused, not taken for the model",
            "(?m)^heretic: error: unrecognized arguments: other-model$",
        )

    def test_flag_before_model(self) -> None:
        self.check(
            "flag before the model",
            "a bool setting's flag takes no value: the argument after it must be "
            "taken for the model",
        )

    def test_negated_flag_before_model(self) -> None:
        self.check(
            "--no- flag before the model",
            "a bool setting's --no- flag takes no value: the argument after it "
            "must be taken for the model",
        )

    def test_optional_bool_before_model(self) -> None:
        self.check(
            "optional bool before the model",
            "a bool setting that can be unset takes a value, as on the command "
            "line: the argument after its value must be taken for the model",
        )

    def test_value_after_equals_before_model(self) -> None:
        self.check(
            "--option= before the model",
            "an option written as --option=<value> has its value: the argument "
            "after it must be taken for the model",
        )

    def test_value_starting_with_dash_last(self) -> None:
        self.check(
            "value starting with '-' last",
            "a value that starts with '-' is a value, not an option: the first "
            "argument must still be taken for the model",
        )

    def test_values_starting_with_dash_before_model(self) -> None:
        self.check(
            "values starting with '-' around the model",
            "a value that starts with '-' is a value, not an option, also when "
            "another argument follows it: the argument after it must be taken for "
            "the model",
            # A negative seed is refused too: -1 was taken as the seed.
            "(?m)^Configuration contains 2 errors:\nn_trials: Input should be greater "
            "than 0\nseed: Input should be greater than or equal to 0$",
        )

    def test_reproduce_with_equals(self) -> None:
        self.check(
            "--reproduce=",
            "--reproduce=<file> must count as reproduce mode, which needs no model",
        )

    def test_collect_reproducibles_with_equals(self) -> None:
        self.check(
            "--collect-reproducibles=",
            "--collect-reproducibles=<folder> must count as collect mode, which "
            "needs no model",
        )

    def test_two_models(self) -> None:
        self.check(
            "two models",
            "with two arguments that are neither options nor values, neither may "
            "be taken for the model, and argparse must name both",
            "(?m)^heretic: error: unrecognized arguments: some-model other-model$",
        )

    def test_negative_number_is_not_model(self) -> None:
        self.check(
            "negative number",
            "an argument that starts with '-' must never be taken for the model, "
            "not even a negative number",
            "(?m)^heretic: error: unrecognized arguments: -1$",
        )

    def test_model_in_reproduce_mode(self) -> None:
        self.check(
            "--reproduce= and a model",
            "in reproduce mode, an argument that is neither an option nor a value "
            "must be refused, not taken for the model",
            "(?m)^heretic: error: unrecognized arguments: some-model$",
        )


class FlagsTests(unittest.TestCase):
    def test_flags_are_the_options_without_value(self) -> None:
        # The parser that pydantic-settings builds for the command line, with the
        # arguments that Settings.settings_customise_sources gives it, except
        # cli_parse_args, which would parse the command line of this process.
        parser = CliSettingsSource(
            Settings, cli_implicit_flags=True, cli_kebab_case=True
        ).root_parser
        without_value = {
            option
            for action in parser._actions
            if action.nargs == 0
            for option in action.option_strings
        } - {"-h", "--help"}
        self.assertEqual(
            FLAGS,
            without_value,
            "the options that the argument handling takes to have no value must be "
            "exactly those that the parser of pydantic-settings gives no value, "
            "-h and --help aside",
        )
