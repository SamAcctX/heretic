# SPDX-License-Identifier: AGPL-3.0-or-later

import re
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, start_runs

# Unknown keys in an entry of each list of tables, and in a dataset specification,
# next to an invalid value.
UNKNOWN_KEYS_IN_ENTRIES = """\
model = "unused-in-test"
n_trials = 0
scorers = [ { plugin = "module.Scorer", optimization = "minimize", instance = "a" } ]
modifiers = [ { plugin = "module.Modifier", instance_nam = "b" } ]
benchmarks = [ { task = "piqa", name = "PIQA", description = "Physical commonsense", limit = 5 } ]

[[response_prefix_test_prompts]]
dataset = "prompts.txt"

[[response_prefix_test_prompts]]
dataset = "prompts.txt"
colum = "text"
"""

# Keys and a value with square brackets, which Rich would take for markup: unknown
# top-level keys, a key in a table, and a value in an error message. Not the name
# of a variable, such as HERETIC_N_TRIALS[x]: when the path of its Python is long,
# the console script is started by /bin/sh, which may drop such a name.
SQUARE_BRACKETS = """\
model = "unused-in-test"
max_shard_size = "[/]"
"a[/]b" = 1
"max_memory[cpu]" = "20GB"

[device_map]
"layers[/x]" = ["cpu"]
"""


class TestCliExitStatus(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # Configuration files that are written outside the runs' folders, because
        # they can't be written as text: one in another encoding than UTF-8, and
        # one that can't be read.
        (root / "latin-1.toml").write_bytes(b'model = "unused-in-test"\n# caf\xe9\n')
        (root / "unreadable.toml").write_text('model = "unused-in-test"\n')
        (root / "unreadable.toml").chmod(0)
        # For each run: the files in the working directory, the arguments, and the
        # environment variables.
        runs: dict[str, tuple[dict[str, str], tuple[str, ...], dict[str, str]]] = {
            "invalid toml value": (
                {"config.toml": 'model = "unused-in-test"\nbatch_size = -1\n'},
                (),
                {},
            ),
            "cli overrides valid toml value": (
                {"config.toml": 'model = "unused-in-test"\nbatch_size = 1\n'},
                ("--batch-size=-1",),
                {},
            ),
            "missing required model": ({"config.toml": "batch_size = 1\n"}, (), {}),
            "help on invalid config": (
                {"config.toml": 'model = "unused-in-test"\nbatch_size = -1\n'},
                ("--help",),
                {},
            ),
            "malformed": (
                {"config.toml": 'model = "unused-in-test"\nbatch_size = \n'},
                (),
                {},
            ),
            "not utf-8": ({}, (), {"HERETIC_CONFIG_FILE": str(root / "latin-1.toml")}),
            "unreadable": (
                {},
                (),
                {"HERETIC_CONFIG_FILE": str(root / "unreadable.toml")},
            ),
            "missing variable file": ({}, (), {"HERETIC_CONFIG_FILE": "missing.toml"}),
            "empty variable": ({}, (), {"HERETIC_CONFIG_FILE": ""}),
            "variable names a directory": (
                {"settings.toml/settings.toml": 'model = "unused-in-test"\n'},
                (),
                {"HERETIC_CONFIG_FILE": "settings.toml"},
            ),
            "config.toml is a directory": (
                {"config.toml/config.toml": 'model = "unused-in-test"\n'},
                (),
                {},
            ),
            "help with missing variable file": (
                {},
                ("--help",),
                {"HERETIC_CONFIG_FILE": "missing.toml"},
            ),
            "misspelt setting": (
                {
                    # Next to the misspelt setting, keys that start like the plugin
                    # tables, but are none of them.
                    "config.toml": 'model = "unused-in-test"\nn_trails = 2\n'
                    'modifier_x = 1\n[scorer2.KeywordRate]\nmarkers = ["x"]\n'
                },
                (),
                {},
            ),
            "unknown keys in entries": (
                {"config.toml": UNKNOWN_KEYS_IN_ENTRIES},
                (),
                {},
            ),
            "square brackets": ({"config.toml": SQUARE_BRACKETS}, (), {}),
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic,
                    root / name,
                    arguments,
                    files,
                    "",
                    environment=environment,
                )
                for name, (files, arguments, environment) in runs.items()
            },
        )

    def assert_config_error(self, run: str, rule: str, field: str) -> None:
        check_run(
            self,
            self.runs[run],
            rule,
            2,
            rf"Configuration contains[\s\S]*{field}:[\s\S]*heretic --help",
        )

    def check_error(self, run: str, rule: str, message: str) -> None:
        """
        Checks that the run ended with exit status 2 and the given error as its
        last line, and only error.
        """

        check_run(self, self.runs[run], rule, 2, f"(?m)^{re.escape(message)}$")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if "rror" in line], [message], f"{rule}, once"
        )
        self.assertEqual(lines[-1], message, f"{rule}, and stop there")

    def check_report(self, run: str, rule: str, errors: list[str]) -> None:
        """
        Checks that the run ended with exit status 2 and reported exactly the
        given configuration errors, in this order.
        """

        check_run(self, self.runs[run], rule, 2, "Configuration contains")
        report = self.runs[run].result().stdout.partition("Configuration contains")[2]
        self.assertEqual(
            report.splitlines()[: len(errors) + 2],
            [f" {len(errors)} errors:", *errors, ""],
            f"{rule}\n\n{self.runs[run].result().stdout}",
        )

    def test_config_file_problems(self) -> None:
        root = str(self.root)

        with self.subTest(run="unreadable", check="the file can't be read"):
            with self.assertRaises(
                PermissionError,
                msg="this suite can't prove the unreadable-file rule as a user who "
                "can read every file (root)",
            ):
                (self.root / "unreadable.toml").read_text()

        for run, message, rule in [
            (
                "malformed",
                (
                    "Error: Configuration file 'config.toml' is not valid TOML: "
                    "Invalid value (at line 2, column 14)"
                ),
                (
                    "a config.toml that is not valid TOML must be a configuration "
                    "error that names the file, the line and the column"
                ),
            ),
            (
                "not utf-8",
                (
                    f"Error: Configuration file '{root}/latin-1.toml' is not valid "
                    "TOML: 'utf-8' codec can't decode byte 0xe9 in position 30: "
                    "invalid continuation byte"
                ),
                (
                    "a configuration file that is not UTF-8 is not valid TOML: it must "
                    "be a configuration error that names the file"
                ),
            ),
            (
                "unreadable",
                (
                    f"Error: Configuration file '{root}/unreadable.toml' can't be read: "
                    "Permission denied"
                ),
                (
                    "a configuration file that can't be read must be a configuration "
                    "error that names the file and the reason"
                ),
            ),
            (
                "missing variable file",
                "Error: Configuration file 'missing.toml' does not exist",
                (
                    "a file named by HERETIC_CONFIG_FILE that does not exist must be a "
                    "configuration error that names the file"
                ),
            ),
            (
                "empty variable",
                "Error: HERETIC_CONFIG_FILE is empty",
                (
                    "an empty HERETIC_CONFIG_FILE must be a configuration error that "
                    "names the variable"
                ),
            ),
            (
                "variable names a directory",
                "Error: Configuration file 'settings.toml' is not a file",
                (
                    "a HERETIC_CONFIG_FILE that names a folder must be a configuration "
                    "error that says that it is not a file"
                ),
            ),
            (
                "config.toml is a directory",
                "Error: Configuration file 'config.toml' is not a file",
                (
                    "a config.toml that is a folder must be a configuration error, "
                    "not skipped"
                ),
            ),
        ]:
            with self.subTest(run=run):
                self.check_error(run, f"{rule}, with exit status 2", message)

    def test_help_does_not_read_config_file(self) -> None:
        check_run(
            self,
            self.runs["help with missing variable file"],
            "--help must exit with status 0, also when HERETIC_CONFIG_FILE names "
            "a file that does not exist",
            0,
            "(?i)usage:",
        )

    def test_misspelt_setting(self) -> None:
        self.check_report(
            "misspelt setting",
            "a key in config.toml that names no setting must be reported by its "
            "name, with exit status 2; only the tables scorer and modifier are "
            "allowed, not keys that start like them",
            [
                "n_trails: Extra inputs are not permitted",
                "modifier_x: Extra inputs are not permitted",
                "scorer2: Extra inputs are not permitted",
            ],
        )

    def test_square_brackets_are_printed_as_they_are(self) -> None:
        self.check_report(
            "square brackets",
            "a key or a value with square brackets must be reported as it is, not "
            "read as markup, with exit status 2; the keys that name no setting come "
            "after the other errors",
            [
                # The error of the other type the setting takes, a string.
                "device_map: Input should be a valid string",
                "device_map.layers[/x]: Input should be a valid integer",
                "device_map.layers[/x]: Input should be a valid string",
                "max_shard_size: Value error, '[/]' is not a size such as '5GB'",
                "a[/]b: Extra inputs are not permitted",
                "max_memory[cpu]: Extra inputs are not permitted",
            ],
        )

    def test_unknown_keys_in_entries(self) -> None:
        self.check_report(
            "unknown keys in entries",
            "an unknown key in an entry of a list of tables or in a dataset "
            "specification must be reported by its full location, next to the "
            "other errors, with exit status 2",
            [
                # The error of the other type the setting takes, a single table.
                (
                    "response_prefix_test_prompts: Input should be a valid dictionary "
                    "or instance of SingleDatasetSpecification"
                ),
                "response_prefix_test_prompts.1.colum: Extra inputs are not permitted",
                "scorers.0.instance: Extra inputs are not permitted",
                "modifiers.0.instance_nam: Extra inputs are not permitted",
                "n_trials: Input should be greater than 0",
                "benchmarks.0.limit: Extra inputs are not permitted",
            ],
        )

    def test_invalid_toml_value(self) -> None:
        self.assert_config_error(
            "invalid toml value",
            "an invalid value in config.toml must exit with status 2",
            "batch_size",
        )

    def test_cli_overrides_valid_toml_value(self) -> None:
        self.assert_config_error(
            "cli overrides valid toml value",
            "an invalid value on the command line must exit with status 2, "
            "also when config.toml has a valid one",
            "batch_size",
        )

    def test_missing_required_model(self) -> None:
        self.assert_config_error(
            "missing required model",
            "a configuration without a model must exit with status 2",
            "model",
        )

    def test_help_does_not_fail_on_invalid_config(self) -> None:
        check_run(
            self,
            self.runs["help on invalid config"],
            "--help must exit with status 0, also when config.toml is invalid",
            0,
            "(?i)usage:",
        )
