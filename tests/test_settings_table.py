# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# The validation of every setting, proven from one table.

import re
import subprocess
import tempfile
import unittest
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from heretic_cli import check_run, isolated_settings_sources, run_heretic, start_runs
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
EMPTY = "String should have at least 1 character"
NO_ENTRY = "List should have at least 1 item after validation, not 0"
TWO_ENTRIES = "List should have at most 1 item after validation, not 2"
SEED_TOO_LARGE = "Input should be less than or equal to 4294967295"
NOT_A_CHECKPOINT_ACTION = "Input should be 'continue' or 'restart'"
NOT_A_REPRODUCIBILITY_LEVEL = "Input should be 'full', 'basic' or 'none'"
NUL = "Value error, NUL characters are not allowed"
UNKNOWN = "Extra inputs are not permitted"


def not_a_dtype(dtype: str) -> str:
    return f"Value error, {dtype!r} is neither 'auto' nor a PyTorch dtype"


def not_a_memory_size(size: str, device: str) -> str:
    return f"Value error, {size!r} for {device!r} is not a size such as '20GB'"


def not_a_shard_size(size: str) -> str:
    return f"Value error, {size!r} is not a size such as '5GB'"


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
        (DATASET | {"colum": "text"}, UNKNOWN, NOT_A_LIST),
        ([DATASET | {"colum": "text"}], UNKNOWN, NOT_A_DATASET),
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
            ("", EMPTY),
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
        # Each default entry, and dtypes that are not in the default.
        valid=[["auto"], ["float16"], ["bfloat16", "float32"], ["float64", "half"]],
        invalid=[
            (None, NOT_A_LIST),
            ("float32", NOT_A_LIST),
            ([32], NOT_A_STRING),
            ([], NO_ENTRY),
            (["float17"], not_a_dtype("float17")),
            (["auto", "bogus"], not_a_dtype("bogus")),
            ([""], not_a_dtype("")),
            # A module of torch, not a dtype.
            (["nn"], not_a_dtype("nn")),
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
        # Accelerate takes binary units too.
        valid=[None, {"0": "20GB", "cpu": "64GB"}, {"cpu": "1.5GiB"}],
        invalid=[
            ("20GB", NOT_A_TABLE),
            ({"0": 20}, NOT_A_STRING),
            ({"0": "20GB", "cpu": "lots"}, not_a_memory_size("lots", "cpu")),
            ({"cpu": ""}, not_a_memory_size("", "cpu")),
            # Accelerate's parser raises an OverflowError for it.
            ({"cpu": "infGB"}, not_a_memory_size("infGB", "cpu")),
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
            ([], NO_ENTRY),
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
            ([SCORER | {"instance": "a"}], UNKNOWN),
        ],
    ),
    "modifiers": Row(
        valid=[
            [MODIFIER],
            [MODIFIER | {"instance_name": "Small-1"}],
            [MODIFIER | {"instance_name": None}],
        ],
        invalid=[
            (None, NOT_A_LIST),
            ([], NO_ENTRY),
            ([MODIFIER, MODIFIER | {"instance_name": "Small-1"}], TWO_ENTRIES),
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
            ([MODIFIER | {"instance_nam": "b"}], UNKNOWN),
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
        valid=[None, 0, 12345, 2**32 - 1],
        invalid=[
            (-1, NEGATIVE),
            (2**32, SEED_TOO_LARGE),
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
            ([BENCHMARK | {"limit": 5}], UNKNOWN),
        ],
    ),
    "max_shard_size": Row(
        valid=["5GB", "500mb", 1, 5000000000],
        invalid=[
            (None, NOT_AN_INTEGER, NOT_A_STRING),
            (0, NOT_POSITIVE, NOT_A_STRING),
            (1.5, FRACTION, NOT_A_STRING),
            ("banana", not_a_shard_size("banana")),
            # Saving takes only decimal units, unlike max_memory.
            ("5GiB", not_a_shard_size("5GiB")),
            ("", not_a_shard_size("")),
            # The Hub's parser raises an OverflowError for it.
            ("infGB", not_a_shard_size("infGB")),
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
            (5, NOT_A_CHECKPOINT_ACTION),
            ("contnue", NOT_A_CHECKPOINT_ACTION),
            ("", NOT_A_CHECKPOINT_ACTION),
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
            (5, NOT_A_REPRODUCIBILITY_LEVEL),
            ("fulll", NOT_A_REPRODUCIBILITY_LEVEL),
            ("", NOT_A_REPRODUCIBILITY_LEVEL),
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

# The settings that take integers. Pydantic would take true and false for 1 and 0,
# but they are refused.
INTEGERS = {
    "device_map",
    "batch_size",
    "max_batch_size",
    "max_response_length",
    "n_trials",
    "n_startup_trials",
    "seed",
    "max_shard_size",
    "trial_index",
    "n_additional_trials",
}

# The settings for which an empty string means something. Every other setting
# refuses it.
EMPTY_ALLOWED = {"response_prefix", "system_prompt"}

# A plugin table of each kind, which the settings keep as they are.
PLUGIN_TABLES = {
    "scorer": {"KeywordRate": {"markers": ["sorry"]}},
    "modifier": {"Abliteration": {"good_prompts": DATASET}},
}


def replacing(
    value: Any,
    part: Callable[[Any], bool],
    new: Callable[[Any], Any],
    tables: bool = True,
) -> Iterator[Any]:
    """
    Yields a copy of the value for each of its parts for which `part` is true, with
    that part replaced by `new(part)`. The parts are the value itself, the items of
    its lists and, if `tables`, the keys and values of its tables, at any depth.
    """

    if part(value):
        yield new(value)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            for changed in replacing(item, part, new, tables):
                yield [*value[:index], changed, *value[index + 1 :]]
    elif isinstance(value, dict) and tables:
        for key, item in value.items():
            for changed in replacing(key, part, new, tables):
                yield {(changed if k == key else k): v for k, v in value.items()}
            for changed in replacing(item, part, new, tables):
                yield value | {key: changed}


def changed_valid_values(
    part: Callable[[Any], bool], new: Callable[[Any], Any], tables: bool = True
) -> list[tuple[str, Any]]:
    """Returns the settings and values that replacing() makes of every valid value."""
    return [
        (name, changed)
        for name, row in SETTINGS.items()
        for value in row.valid
        for changed in replacing(value, part, new, tables)
    ]


def is_integer(value: Any) -> bool:
    return type(value) is int


def is_string(value: Any) -> bool:
    return isinstance(value, str)


def with_nul(text: str) -> str:
    return text[:1] + "\0" + text[1:]


def refusals(values: dict[str, Any]) -> set[tuple[tuple[Any, ...], str]]:
    """
    Returns the settings and the messages that the values are refused with,
    nothing if they are taken.
    """

    try:
        InitOnlySettings.model_validate({"model": "org/model"} | values)
    except ValidationError as error:
        return {(error["loc"][:1], error["msg"]) for error in error.errors()}

    return set()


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
    "save_directory",
    "upload_repo_id",
    "system_prompt",
}
# On the command line these settings are flags, which take no value.
FLAGS = {"offload_outputs_to_cpu", "print_debug_information", "enable_shell"}
# The plugin tables of PLUGIN_TABLES with a NUL character, which can't be given
# on the command line or in the environment.
NUL_TOML = (
    '[scorer.KeywordRate]\nmarkers = ["sor\\u0000ry"]\n'
    '[modifier.Abliteration.good_prompts]\ndataset = "prompts.txt\\u0000"\n'
)

# What heretic prints for a configuration that is not valid.
CONFIGURATION_ERROR = (
    r"(?m)^Configuration contains (?P<count>\d+) errors:\n"
    r"(?P<errors>(?:\S+: .+\n)+)"
    r"\n"
    r"Run heretic --help or see config\.default\.toml "
    r"for details about configuration parameters\.$"
)

# For the order of the sources, each source gives n_trials another invalid value,
# so that the message tells which source the value came from.
N_TRIALS_TOML = 'model = "org/model"\nn_trials = 1.5\n'
N_TRIALS_VARIABLE = {"HERETIC_N_TRIALS": "many"}
N_TRIALS_ARGUMENT = "--n-trials=0"

# Variables that name no setting: in two cases of letters, which pydantic-settings
# doesn't tell apart; one named like a plugin table, which only config.toml has;
# and the variable that names the configuration file in lower case, which heretic
# doesn't read (on Linux, where the case of a variable's name matters). Not in the
# order of their names, in which they are reported.
UNKNOWN_VARIABLES = {
    "HERETIC_N_TRAILS": "2",
    "heretic_seeed": "1",
    "HERETIC_SCORER": '{"KeywordRate": {"markers": ["x"]}}',
    "heretic_config_file": "config.toml",
}
# The variable that names the configuration file, and one that is not heretic's,
# because its name only starts like HERETIC_.
CONFIG_FILE_VARIABLE = {"HERETIC_CONFIG_FILE": "config.toml"}
OTHER_VARIABLE = {"HERETICAL_N_TRIALS": "2"}


def report(
    arguments: tuple[str, ...], config: str, environment: dict[str, str]
) -> list[tuple[str, str]]:
    """
    Returns the errors that Settings is refused with when it is built in-process
    from the given sources, each named by its location as heretic prints it.
    """

    with isolated_settings_sources(
        {"config.toml": config}, ("heretic", *arguments), environment
    ):
        try:
            Settings()
        except ValidationError as error:
            return [(".".join(map(str, e["loc"])), e["msg"]) for e in error.errors()]

    return []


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

                    try:
                        InitOnlySettings.model_validate(
                            {"model": "org/model", name: value}
                        )
                    except ValidationError as error:
                        refused = {(e["loc"][0], e["msg"]) for e in error.errors()}
                    # Any other exception ends heretic in a traceback.
                    except Exception as error:
                        self.fail(f"{rule}, not raise {error!r}")
                    else:
                        self.fail(f"{rule}; it is taken")

                    self.assertEqual(
                        refused, {(name, message) for message in messages}, rule
                    )

    def test_errors_are_located_by_their_path(self) -> None:
        rule = (
            "every error must be located by its path in the settings: the keys and "
            "list indexes down to the value, the key of a missing value included, "
            "without pydantic's names of the types a setting can take"
        )
        values = {
            "scorers": [SCORER | {"optimization": "sideways"}, {"plugin": "module.S"}],
            "modifiers": [MODIFIER | {"instance_nam": "b"}],
            "benchmarks": [BENCHMARK | {"limit": 5}],
            "batch_size_test_prompts": [{"split": "train"}],
            "response_prefix_test_prompts": DATASET | {"colum": "text"},
            "chain_of_thought_blocks": [["<think>"]],
            "device_map": {"model.layers": ["cpu"]},
            "max_shard_size": 0,
        }

        try:
            InitOnlySettings.model_validate({"model": "org/model"} | values)
        except ValidationError as error:
            located = {(e["loc"], e["msg"]) for e in error.errors()}
        except Exception as error:
            self.fail(f"{rule}, not raise {error!r}")
        else:
            self.fail(f"{rule}; the values are taken")

        self.assertEqual(
            located,
            {
                (("scorers", 0, "optimization"), NOT_AN_OPTIMIZATION),
                (("scorers", 1, "optimization"), MISSING),
                (("modifiers", 0, "instance_nam"), UNKNOWN),
                (("benchmarks", 0, "limit"), UNKNOWN),
                (("batch_size_test_prompts",), NOT_A_DATASET),
                (("batch_size_test_prompts", 0, "dataset"), MISSING),
                (("response_prefix_test_prompts", "colum"), UNKNOWN),
                (("response_prefix_test_prompts",), NOT_A_LIST),
                (("chain_of_thought_blocks", 0, 1), MISSING),
                (("device_map",), NOT_A_STRING),
                (("device_map", "model.layers"), NOT_AN_INTEGER),
                (("device_map", "model.layers"), NOT_A_STRING),
                (("max_shard_size",), NOT_POSITIVE),
                (("max_shard_size",), NOT_A_STRING),
            },
            rule,
        )

    def test_booleans_are_not_integers(self) -> None:
        cases = changed_valid_values(is_integer, lambda _: True)
        cases += changed_valid_values(is_integer, lambda _: False)
        self.assertEqual(
            {name for name, value in cases},
            INTEGERS,
            "every setting of INTEGERS must have an integer among its valid values, "
            "and no other setting: the booleans to refuse are made from them",
        )

        for name, value in cases:
            with self.subTest(setting=name, value=value):
                rule = (
                    f"{name} must refuse {value!r}, reported for {name}: true and "
                    "false are not integers"
                )
                refused = refusals({name: value})
                self.assertIn(((name,), NOT_AN_INTEGER), refused, rule)
                self.assertEqual({loc for loc, message in refused}, {(name,)}, rule)

    def test_integers_on_the_command_line(self) -> None:
        # The text of an integer is a valid size for max_shard_size only as an
        # integer, which text is not turned into, and device_map takes tables.
        integers = {
            name: next(value for value in SETTINGS[name].valid if is_integer(value))
            for name in sorted(INTEGERS - {"device_map", "max_shard_size"})
        }
        argv = [
            "heretic",
            "--model=org/model",
            *(
                f"--{name.replace('_', '-')}={value}"
                for name, value in integers.items()
            ),
        ]

        with isolated_settings_sources(argv=argv):
            settings = Settings()

        self.assertEqual(
            {name: getattr(settings, name) for name in integers},
            integers,
            "the integer settings must take integers given as text on the command line",
        )

    def test_nul_characters(self) -> None:
        cases = changed_valid_values(is_string, with_nul)

        for name, value in cases:
            with self.subTest(setting=name, value=value):
                self.assertEqual(
                    refusals({name: value}),
                    {((name,), NUL)},
                    f"{name} must refuse {value!r}, reported for {name} alone: a "
                    "NUL character is not allowed anywhere in a setting",
                )

        values = dict(cases)
        self.assertEqual(
            refusals(values),
            {((name,), NUL) for name in values},
            "a NUL character in each of several settings must be reported for each "
            "of them, not once for all",
        )

    def test_nul_characters_in_plugin_tables(self) -> None:
        settings = InitOnlySettings.model_validate(
            {"model": "org/model"} | PLUGIN_TABLES
        )
        self.assertEqual(
            settings.model_extra,
            PLUGIN_TABLES,
            "the settings must keep the plugin tables as they are",
        )

        for name, table in PLUGIN_TABLES.items():
            for value in replacing(table, is_string, with_nul):
                with self.subTest(table=name, value=value):
                    self.assertEqual(
                        refusals({name: value}),
                        {((name,), NUL)},
                        f"the plugin table {name} must be refused as {value!r}, "
                        f"reported for {name}: a NUL character is not allowed "
                        "anywhere in the settings",
                    )

    def test_empty_strings(self) -> None:
        # The strings in tables are left out: there an empty string can mean
        # something, such as the whole model as a key of device_map, or no
        # prefix for a dataset.
        cases = changed_valid_values(
            lambda value: is_string(value) and value != "", lambda _: "", tables=False
        )
        self.assertLessEqual(
            EMPTY_ALLOWED,
            {name for name, value in cases},
            "every setting of EMPTY_ALLOWED must have a string among its valid values",
        )

        for name, value in cases:
            with self.subTest(setting=name, value=value):
                refused = refusals({name: value})

                if name in EMPTY_ALLOWED:
                    self.assertEqual(
                        refused,
                        set(),
                        f"{name} must take {value!r}: an empty string means "
                        "something for it",
                    )
                else:
                    rule = (
                        f"{name} must refuse {value!r}, reported for {name}: an "
                        "empty string means nothing for it"
                    )
                    self.assertTrue(refused, rule)
                    self.assertEqual({loc for loc, message in refused}, {(name,)}, rule)


class SettingsSourcesTests(unittest.TestCase):
    sources: dict[str, tuple[tuple[str, ...], str, dict[str, str]]]
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        flags = {name: f"--{name.replace('_', '-')}" for name in SETTINGS}
        # For each run: the arguments, the config.toml and the variables.
        runs: dict[str, tuple[tuple[str, ...], str, dict[str, str]]] = {
            "junk in config.toml": (
                (),
                "".join(f"{name} = {JUNK_TOML}\n" for name in SETTINGS) + NUL_TOML,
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
                {f"HERETIC_{name.upper()}": JUNK_TEXT for name in SETTINGS}
                | UNKNOWN_VARIABLES
                | CONFIG_FILE_VARIABLE
                | OTHER_VARIABLE,
            ),
            "all sources": ((N_TRIALS_ARGUMENT,), N_TRIALS_TOML, N_TRIALS_VARIABLE),
            "environment and config.toml": ((), N_TRIALS_TOML, N_TRIALS_VARIABLE),
            "config.toml": ((), N_TRIALS_TOML, {}),
        }
        cls.sources = runs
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
        locations and messages that it reported.
        """

        check_run(self, self.runs[run], rule, 2, CONFIGURATION_ERROR)
        report = re.search(CONFIGURATION_ERROR, self.runs[run].result().stdout)
        assert report is not None
        errors = re.findall(r"(?m)^(\S+): (.+)$", report["errors"])
        self.assertEqual(
            len(errors),
            int(report["count"]),
            f"{rule}, and the number of errors it states must be the number it lists",
        )
        return errors

    def reported_in_full(self, run: str, rule: str) -> list[tuple[str, str]]:
        """
        Checks that a run reported every error that building the settings from
        its sources gives, with its full location, and returns them.
        """

        reported = self.reported(run, rule)
        self.assertEqual(
            reported,
            report(*self.sources[run]),
            f"{rule}; every error must be reported with its full location",
        )
        return reported

    def check_junk(
        self, run: str, source: str, refusing: set[str], rule: str = ""
    ) -> None:
        rule = rule or (
            f"a table that holds a list, {source}, must be reported under the name "
            "of every setting that does not take it, with exit status 2"
        )
        self.assertEqual(
            {
                location.partition(".")[0]
                for location, message in self.reported_in_full(run, rule)
            },
            refusing,
            rule,
        )

    def check_n_trials(self, run: str, rule: str, message: str) -> None:
        self.assertEqual(self.reported(run, rule), [("n_trials", message)], rule)

    def test_config_file(self) -> None:
        rule = (
            "a table that holds a list, in config.toml, must be reported under the "
            "name of every setting, and a NUL character in a plugin table under the "
            "name of the table, with exit status 2"
        )
        reported = self.reported_in_full("junk in config.toml", rule)
        self.assertEqual(
            {location.partition(".")[0] for location, message in reported},
            set(SETTINGS) | set(PLUGIN_TABLES),
            rule,
        )
        self.assertEqual(
            {(name, message) for name, message in reported if name in PLUGIN_TABLES},
            {(name, NUL) for name in PLUGIN_TABLES},
            rule,
        )

    def test_command_line(self) -> None:
        self.check_junk(
            "junk on the command line",
            "written as JSON on the command line",
            set(SETTINGS) - ANY_STRING - FLAGS,
        )

    def test_environment(self) -> None:
        rule = (
            "a table that holds a list, written as JSON in a HERETIC_* environment "
            "variable, must be reported under the name of every setting that does not "
            "take it, and a HERETIC_* variable that names no setting under its own "
            "name, whatever its case, with exit status 2, HERETIC_SCORER and "
            "heretic_config_file too, in the order of their names; HERETIC_CONFIG_FILE "
            "names no setting, but it is valid, and HERETICAL_N_TRIALS is not heretic's"
        )
        self.check_junk(
            "junk in the environment",
            "",
            set(SETTINGS) - ANY_STRING | set(UNKNOWN_VARIABLES),
            rule,
        )
        self.assertEqual(
            [
                (location, message)
                for location, message in self.reported("junk in the environment", rule)
                if location.upper().startswith("HERETIC_")
            ],
            [(name, UNKNOWN) for name in sorted(UNKNOWN_VARIABLES)],
            rule,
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
