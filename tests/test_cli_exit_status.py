# SPDX-License-Identifier: AGPL-3.0-or-later

import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, start_runs


class TestCliExitStatus(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # For each run: the config.toml, and the arguments.
        runs: dict[str, tuple[str, tuple[str, ...]]] = {
            "invalid toml value": ('model = "unused-in-test"\nbatch_size = -1\n', ()),
            "cli overrides valid toml value": (
                'model = "unused-in-test"\nbatch_size = 1\n',
                ("--batch-size=-1",),
            ),
            "missing required model": ("batch_size = 1\n", ()),
            "help on invalid config": (
                'model = "unused-in-test"\nbatch_size = -1\n',
                ("--help",),
            ),
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic, root / name, arguments, {"config.toml": config}, ""
                )
                for name, (config, arguments) in runs.items()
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
