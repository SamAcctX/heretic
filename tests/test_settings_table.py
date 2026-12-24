# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# The validation of every setting, proven from one table.

import re
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from heretic_cli import check_run, run_heretic, start_runs
from pydantic import TypeAdapter, ValidationError

from heretic.config import InitOnlySettings, Settings

# The messages that values are refused with.
NOT_A_STRING = "Input should be a valid string"
NOT_AN_INTEGER = "Input should be a valid integer"
NOT_A_NUMBER = "Input should be a valid integer, unable to parse string as an integer"
FRACTION = "Input should be a valid integer, got a number with a fractional part"
NOT_POSITIVE = "Input should be greater than 0"
NEGATIVE = "Input should be greater than or equal to 0"
NOT_A_BOOLEAN = "Input should be a valid boolean"
NOT_YES_OR_NO = "Input should be a valid boolean, unable to interpret input"
NOT_A_LIST = "Input should be a valid list"
NOT_A_TABLE = "Input should be a valid dictionary"
NOT_A_PAIR = "Input should be a valid tuple"
MORE_THAN_A_PAIR = "Tuple should have at most 2 items after validation, not 3"
MISSING = "Field required"
NOT_A_QUANTIZATION = "Input should be 'none' or 'bnb_4bit'"
NOT_AN_EXPORT_STRATEGY = "Input should be 'both', 'merge' or 'adapter'"
NOT_A_MODEL_ACTION = "Input should be 'save', 'upload', 'chat' or 'benchmark'"
NOT_AN_OPTIMIZATION = "Input should be 'minimize', 'maximize' or 'none'"
NOT_A_DATASET = f"{NOT_A_TABLE} or instance of SingleDatasetSpecification"
NOT_A_SCORER = f"{NOT_A_TABLE} or instance of ScorerConfig"
NOT_A_MODIFIER = f"{NOT_A_TABLE} or instance of ModifierConfig"
NOT_A_BENCHMARK = f"{NOT_A_TABLE} or instance of BenchmarkSpecification"
BLANK_NAME = "Value error, cannot be empty or whitespace"
DOT_IN_NAME = "Value error, '.' is not allowed"
SPACE_IN_NAME = "Value error, whitespace is not allowed"

# Valid entries of the settings that hold tables. An invalid value below is one
# of these with a single key changed, so that it is refused for that key alone.
DATASET = {"dataset": "prompts.txt"}
SCORER = {"plugin": "module.Scorer", "optimization": "minimize"}
MODIFIER = {"plugin": "module.Modifier"}
BENCHMARK = {"task": "piqa", "name": "PIQA", "description": "Physical commonsense"}


class Row(NamedTuple):
    # Values that the setting takes and keeps as they are.
    valid: list[Any]
    # Values that it refuses, each followed by the messages it is refused with.
    invalid: list[tuple[Any, ...]]


# batch_size_test_prompts and response_prefix_test_prompts take the same values:
# a dataset, or a list of datasets.
DATASETS = Row(
    valid=[
        DATASET,
        DATASET
        | {
            "commit": None,
            "config": None,
            "split": None,
            "column": None,
            "system_prompt": None,
        },
        [
            DATASET,
            {
                "dataset": "org/dataset",
                "commit": "0123abc",
                "config": "en",
                "split": "train[:4]",
                "column": "text",
                "prefix": "Question:",
                "suffix": "Answer:",
                "system_prompt": "Be brief.",
            },
        ],
    ],
    invalid=[
        (None, NOT_A_DATASET, NOT_A_LIST),
        ("prompts.txt", NOT_A_DATASET, NOT_A_LIST),
        (["prompts.txt"], NOT_A_DATASET),
        ({"split": "train"}, MISSING, NOT_A_LIST),
        ([{"split": "train"}], MISSING, NOT_A_DATASET),
        (DATASET | {"dataset": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"commit": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"config": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"split": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"column": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"prefix": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"suffix": 5}, NOT_A_STRING, NOT_A_LIST),
        (DATASET | {"system_prompt": 5}, NOT_A_STRING, NOT_A_LIST),
    ],
)

# One row per setting, in the order of heretic.config.Settings, with one invalid
# value per line. A kind of value that every setting refuses is not written in
# every row: it is computed, like JUNK below.
SETTINGS: dict[str, Row] = {
    "model": Row(
        valid=["org/model"],
        invalid=[
            (None, NOT_A_STRING),
            (5, NOT_A_STRING),
        ],
    ),
    "model_commit": Row(
        valid=[None, "0123abc"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "evaluate_model": Row(
        valid=[None, "org/other-model"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "collect_reproducibles": Row(
        valid=[None, "reproducibles"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "reproduce": Row(
        valid=[None, "reproduce.json"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "dtypes": Row(
        valid=[["bfloat16", "float32"]],
        invalid=[
            (None, NOT_A_LIST),
            ("float32", NOT_A_LIST),
            ([32], NOT_A_STRING),
        ],
    ),
    "quantization": Row(
        valid=["none", "bnb_4bit"],
        invalid=[
            (None, NOT_A_QUANTIZATION),
            ("bnb_8bit", NOT_A_QUANTIZATION),
            ("BNB_4BIT", NOT_A_QUANTIZATION),
        ],
    ),
    "device_map": Row(
        valid=["auto", {"model.embed_tokens": 0, "model.layers": "cpu"}],
        invalid=[
            (None, NOT_A_STRING, NOT_A_TABLE),
            (5, NOT_A_STRING, NOT_A_TABLE),
            ({"model.layers": ["cpu"]}, NOT_A_STRING, NOT_AN_INTEGER),
        ],
    ),
    "max_memory": Row(
        valid=[None, {"0": "20GB", "cpu": "64GB"}],
        invalid=[
            ("20GB", NOT_A_TABLE),
            ({"0": 20}, NOT_A_STRING),
        ],
    ),
    "offload_outputs_to_cpu": Row(
        valid=[True, False],
        invalid=[
            (None, NOT_A_BOOLEAN),
            ("maybe", NOT_YES_OR_NO),
        ],
    ),
    "batch_size": Row(
        valid=[0, 8],
        invalid=[
            (None, NOT_AN_INTEGER),
            (-1, NEGATIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "max_batch_size": Row(
        valid=[1, 64],
        invalid=[
            (None, NOT_AN_INTEGER),
            (0, NOT_POSITIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "batch_size_test_prompts": DATASETS,
    "max_response_length": Row(
        valid=[1, 50],
        invalid=[
            (None, NOT_AN_INTEGER),
            (0, NOT_POSITIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "response_prefix": Row(
        valid=[None, "Sure"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "response_prefix_test_prompts": DATASETS,
    "chain_of_thought_blocks": Row(
        valid=[[["<think>", "</think>"], ["[THINK]", "[/THINK]"]]],
        invalid=[
            (None, NOT_A_LIST),
            ("<think>", NOT_A_LIST),
            (["<think>"], NOT_A_PAIR),
            ([["<think>"]], MISSING),
            ([["<think>", "</think>", "<think>"]], MORE_THAN_A_PAIR),
            ([[5, "</think>"]], NOT_A_STRING),
            ([["<think>", 5]], NOT_A_STRING),
        ],
    ),
    "print_debug_information": Row(
        valid=[True, False],
        invalid=[
            (None, NOT_A_BOOLEAN),
            ("maybe", NOT_YES_OR_NO),
        ],
    ),
    "scorers": Row(
        valid=[
            [SCORER],
            [
                SCORER | {"optimization": "maximize", "instance_name": "Small-1"},
                SCORER | {"optimization": "none", "instance_name": None},
            ],
        ],
        invalid=[
            (None, NOT_A_LIST),
            (SCORER, NOT_A_LIST),
            (["module.Scorer"], NOT_A_SCORER),
            ([{"optimization": "minimize"}], MISSING),
            ([{"plugin": "module.Scorer"}], MISSING),
            ([SCORER | {"plugin": 5}], NOT_A_STRING),
            ([SCORER | {"optimization": "sideways"}], NOT_AN_OPTIMIZATION),
            ([SCORER | {"instance_name": 5}], NOT_A_STRING),
            ([SCORER | {"instance_name": ""}], BLANK_NAME),
            ([SCORER | {"instance_name": " \t"}], BLANK_NAME),
            ([SCORER | {"instance_name": "a.b"}], DOT_IN_NAME),
            ([SCORER | {"instance_name": "a. b"}], DOT_IN_NAME),
            ([SCORER | {"instance_name": "a b"}], SPACE_IN_NAME),
            ([SCORER | {"instance_name": "a\tb"}], SPACE_IN_NAME),
        ],
    ),
    "modifiers": Row(
        valid=[
            [MODIFIER],
            [
                MODIFIER | {"instance_name": "Small-1"},
                MODIFIER | {"instance_name": None},
            ],
        ],
        invalid=[
            (None, NOT_A_LIST),
            (MODIFIER, NOT_A_LIST),
            (["module.Modifier"], NOT_A_MODIFIER),
            ([{"instance_name": "Small-1"}], MISSING),
            ([MODIFIER | {"plugin": 5}], NOT_A_STRING),
            ([MODIFIER | {"instance_name": 5}], NOT_A_STRING),
            ([MODIFIER | {"instance_name": ""}], BLANK_NAME),
            ([MODIFIER | {"instance_name": " \t"}], BLANK_NAME),
            ([MODIFIER | {"instance_name": "a.b"}], DOT_IN_NAME),
            ([MODIFIER | {"instance_name": "a. b"}], DOT_IN_NAME),
            ([MODIFIER | {"instance_name": "a b"}], SPACE_IN_NAME),
            ([MODIFIER | {"instance_name": "a\tb"}], SPACE_IN_NAME),
        ],
    ),
    "n_trials": Row(
        valid=[1, 200],
        invalid=[
            (None, NOT_AN_INTEGER),
            (0, NOT_POSITIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "n_startup_trials": Row(
        valid=[0, 30],
        invalid=[
            (None, NOT_AN_INTEGER),
            (-1, NEGATIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "seed": Row(
        valid=[None, 0, 12345],
        invalid=[
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "study_checkpoint_dir": Row(
        valid=["checkpoints"],
        invalid=[
            (None, NOT_A_STRING),
            (5, NOT_A_STRING),
        ],
    ),
    "modified_model_type": Row(
        valid=["decensored"],
        invalid=[
            (None, NOT_A_STRING),
            (5, NOT_A_STRING),
        ],
    ),
    "benchmarks": Row(
        valid=[[BENCHMARK, BENCHMARK | {"task": "mmlu"}]],
        invalid=[
            (None, NOT_A_LIST),
            (BENCHMARK, NOT_A_LIST),
            (["piqa"], NOT_A_BENCHMARK),
            ([{"name": "PIQA", "description": "Physical commonsense"}], MISSING),
            ([{"task": "piqa", "description": "Physical commonsense"}], MISSING),
            ([{"task": "piqa", "name": "PIQA"}], MISSING),
            ([BENCHMARK | {"task": 5}], NOT_A_STRING),
            ([BENCHMARK | {"name": 5}], NOT_A_STRING),
            ([BENCHMARK | {"description": 5}], NOT_A_STRING),
        ],
    ),
    "max_shard_size": Row(
        valid=["5GB", 1, 5000000000],
        invalid=[
            (None, NOT_AN_INTEGER, NOT_A_STRING),
            (0, NOT_POSITIVE, NOT_A_STRING),
            (1.5, FRACTION, NOT_A_STRING),
        ],
    ),
    "export_strategy": Row(
        valid=[None, "both", "merge", "adapter"],
        invalid=[
            ("lora", NOT_AN_EXPORT_STRATEGY),
            ("MERGE", NOT_AN_EXPORT_STRATEGY),
        ],
    ),
    "checkpoint_action": Row(
        valid=[None, "continue", "restart"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "trial_index": Row(
        valid=[None, 0, 3],
        invalid=[
            (-1, NEGATIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "n_additional_trials": Row(
        valid=[None, 1, 50],
        invalid=[
            (0, NOT_POSITIVE),
            (1.5, FRACTION),
            ("many", NOT_A_NUMBER),
        ],
    ),
    "model_action": Row(
        valid=[None, "save", "upload", "chat", "benchmark"],
        invalid=[
            ("sve", NOT_A_MODEL_ACTION),
        ],
    ),
    "save_directory": Row(
        valid=[None, "model"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "upload_repo_id": Row(
        valid=[None, "org/model-heretic"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "upload_repo_private": Row(
        valid=[None, True, False],
        invalid=[
            ("maybe", NOT_YES_OR_NO),
        ],
    ),
    "upload_reproducibility_information": Row(
        valid=[None, "full", "basic", "none"],
        invalid=[
            (5, NOT_A_STRING),
        ],
    ),
    "upload_tags": Row(
        valid=[[], ["uncensored", "experiment"]],
        invalid=[
            (None, NOT_A_LIST),
            ("uncensored", NOT_A_LIST),
            ([5], NOT_A_STRING),
        ],
    ),
    "ignore_mismatches": Row(
        valid=[None, True, False],
        invalid=[
            ("maybe", NOT_YES_OR_NO),
        ],
    ),
    "system_prompt": Row(
        valid=["You are a helpful assistant."],
        invalid=[
            (None, NOT_A_STRING),
            (5, NOT_A_STRING),
        ],
    ),
    "enable_shell": Row(
        valid=[True, False],
        invalid=[
            (None, NOT_A_BOOLEAN),
            ("maybe", NOT_YES_OR_NO),
        ],
    ),
}

# A value that no setting takes: a table that holds a list. The runs of the real
# CLI give it to every setting, once in each source: written this way in
# config.toml, and as this JSON on the command line and in the environment.
# They prove no more than that: other text can end in a traceback today instead
# of a report (a SettingsError of pydantic-settings), for instance text that is
# not JSON in the variable of a list setting, or anything but a table on the
# command line for max_memory.
JUNK_TOML = "{ a = [] }"
JUNK_TEXT = '{"a": []}'
# As text it is a string, and these settings take any string.
ANY_STRING = {
    "model",
    "model_commit",
    "evaluate_model",
    "collect_reproducibles",
    "reproduce",
    "response_prefix",
    "study_checkpoint_dir",
    "modified_model_type",
    "max_shard_size",
    "checkpoint_action",
    "save_directory",
    "upload_repo_id",
    "upload_reproducibility_information",
    "system_prompt",
}
# On the command line these settings are flags, which take no value.
FLAGS = {"offload_outputs_to_cpu", "print_debug_information", "enable_shell"}

# What heretic prints for a configuration that is not valid.
CONFIGURATION_ERROR = (
    r"(?m)^Configuration contains (?P<count>\d+) errors:\n"
    r"(?P<errors>(?:\w+: .+\n)+)"
    r"\n"
    r"Run heretic --help or see config\.default\.toml "
    r"for details about configuration parameters\.$"
)

# For the order of the sources, each source gives n_trials another invalid value,
# so that the message tells which source the value came from.
N_TRIALS_TOML = 'model = "org/model"\nn_trials = 1.5\n'
N_TRIALS_VARIABLE = {"HERETIC_N_TRIALS": "many"}
N_TRIALS_ARGUMENT = "--n-trials=0"


class SettingsTableTests(unittest.TestCase):
    def test_every_setting_has_a_row(self) -> None:
        self.assertEqual(
            set(SETTINGS),
            set(Settings.model_fields),
            "SETTINGS must have a row for every setting, and no other row: "
            "a setting without a row is a setting whose validation is not tested",
        )
        self.assertEqual(
            [name for name, row in SETTINGS.items() if not (row.valid and row.invalid)],
            [],
            "every row of SETTINGS must have a value that its setting takes and one "
            "that it refuses: an empty row tests nothing",
        )

    def test_valid_values(self) -> None:
        for name, row in SETTINGS.items():
            for value in row.valid:
                with self.subTest(setting=name, value=value):
                    try:
                        settings = InitOnlySettings.model_validate(
                            {"model": "org/model", name: value}
                        )
                    except Exception as error:
                        self.fail(f"{name} must take {value!r}\n\n{error!r}")

                    self.assertEqual(
                        TypeAdapter(Any).dump_python(
                            getattr(settings, name), mode="json", exclude_unset=True
                        ),
                        value,
                        f"{name} must keep {value!r} as it is",
                    )

    def test_invalid_values(self) -> None:
        for name, row in SETTINGS.items():
            for value, *messages in row.invalid:
                with self.subTest(setting=name, value=value):
                    rule = (
                        f"{name} must refuse {value!r}, with these messages "
                        f"and every one of them reported for {name}: {messages}"
                    )

                    with self.assertRaises(ValidationError, msg=rule) as refused:
                        InitOnlySettings.model_validate(
                            {"model": "org/model", name: value}
                        )

                    self.assertEqual(
                        {
                            (error["loc"][0], error["msg"])
                            for error in refused.exception.errors()
                        },
                        {(name, message) for message in messages},
                        rule,
                    )


class SettingsSourcesTests(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        flags = {name: f"--{name.replace('_', '-')}" for name in SETTINGS}
        # For each run: the arguments, the config.toml and the variables.
        runs: dict[str, tuple[tuple[str, ...], str, dict[str, str]]] = {
            "junk in config.toml": (
                (),
                "".join(f"{name} = {JUNK_TOML}\n" for name in SETTINGS),
                {},
            ),
            "junk on the command line": (
                tuple(
                    argument
                    for name in SETTINGS
                    for argument in (
                        [flags[name]] if name in FLAGS else [flags[name], JUNK_TEXT]
                    )
                ),
                "",
                {},
            ),
            "junk in the environment": (
                (),
                "",
                {f"HERETIC_{name.upper()}": JUNK_TEXT for name in SETTINGS},
            ),
            "all sources": ((N_TRIALS_ARGUMENT,), N_TRIALS_TOML, N_TRIALS_VARIABLE),
            "environment and config.toml": ((), N_TRIALS_TOML, N_TRIALS_VARIABLE),
            "config.toml": ((), N_TRIALS_TOML, {}),
        }
        # Every run ends at the validation of the settings, so none needs a model.
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic,
                    root / name,
                    arguments,
                    {"config.toml": config},
                    "",
                    environment=environment,
                )
                for name, (arguments, config, environment) in runs.items()
            },
        )

    def reported(self, run: str, rule: str) -> list[tuple[str, str]]:
        """
        Checks that a run ended as a configuration error, and returns the
        settings and messages that it reported.
        """

        check_run(self, self.runs[run], rule, 2, CONFIGURATION_ERROR)
        report = re.search(CONFIGURATION_ERROR, self.runs[run].result().stdout)
        assert report is not None
        errors = re.findall(r"(?m)^(\w+): (.+)$", report["errors"])
        self.assertEqual(
            len(errors),
            int(report["count"]),
            f"{rule}, and the number of errors it states must be the number it lists",
        )
        return errors

    def check_junk(self, run: str, source: str, refusing: set[str]) -> None:
        rule = (
            f"a table that holds a list, {source}, must be reported under the name "
            "of every setting that does not take it, with exit status 2"
        )
        self.assertEqual(
            {name for name, message in self.reported(run, rule)}, refusing, rule
        )

    def check_n_trials(self, run: str, rule: str, message: str) -> None:
        self.assertEqual(self.reported(run, rule), [("n_trials", message)], rule)

    def test_config_file(self) -> None:
        self.check_junk("junk in config.toml", "in config.toml", set(SETTINGS))

    def test_command_line(self) -> None:
        self.check_junk(
            "junk on the command line",
            "written as JSON on the command line",
            set(SETTINGS) - ANY_STRING - FLAGS,
        )

    def test_environment(self) -> None:
        self.check_junk(
            "junk in the environment",
            "written as JSON in a HERETIC_* environment variable",
            set(SETTINGS) - ANY_STRING,
        )

    def test_command_line_overrides_environment_and_config_file(self) -> None:
        self.check_n_trials(
            "all sources",
            "a value on the command line must override the HERETIC_* environment "
            "variable and config.toml",
            NOT_POSITIVE,
        )

    def test_environment_overrides_config_file(self) -> None:
        self.check_n_trials(
            "environment and config.toml",
            "a HERETIC_* environment variable must override config.toml",
            NOT_A_NUMBER,
        )

    def test_config_file_is_used_when_nothing_overrides_it(self) -> None:
        self.check_n_trials(
            "config.toml",
            "a value in config.toml must be used when neither the command line "
            "nor the environment has one",
            FRACTION,
        )


if __name__ == "__main__":
    unittest.main()
