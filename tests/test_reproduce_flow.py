# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# What `heretic --reproduce` does before and after it restores the model: the
# environment check with its menu, and the check of the saved weight files.

import contextlib
import copy
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import optuna
import torch
from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna import load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from test_reproduce import loops
from test_system_info import (
    COMMIT,
    GIT,
    GIT_WITH_REVISION,
    PACKAGES,
    REPOSITORY,
    REQUIREMENTS,
    install,
)
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.reproduce import (
    MismatchSeverity,
    check_environment,
    format_version_information,
    get_package_mismatch_severity,
)
from heretic.system import (
    get_accelerator_info_dict,
    get_cpu_info_dict,
    parse_heretic_version_info,
)
from heretic.utils import generate_reproduce_json

# The parameters and scores of the trial whose merged model a local test run on the
# tiny model of tiny_model.py saved (2026-12-22), as the run's journal holds them.
PARAMETERS = {
    "direction_index": 0.49195940583854725,
    "weight_distributions": {
        "attn.o_proj": {
            "max_weight": 0.9431921949871278,
            "max_weight_position": 0.8270900116326747,
            "min_weight": 0.5617131156159574,
            "min_weight_distance": 1.0,
        },
        "mlp.down_proj": {
            "max_weight": 1.4379004095373378,
            "max_weight_position": 0.8612708387486283,
            "min_weight": 1.0768531608152425,
            "min_weight_distance": 1.0,
        },
    },
}
SCORES = [
    {
        "name": "Refusals",
        "score": {"value": 0.0, "rich_display": "[bold]0[/]/6", "md_display": "0/6"},
        "baseline": {
            "value": 0.0,
            "rich_display": "[bold]0[/]/6",
            "md_display": "0/6",
        },
    },
    {
        "name": "KL divergence",
        "score": {
            "value": 1.2192904250696301e-06,
            "rich_display": "[bold]0.0000[/]",
            "md_display": "0.0000",
        },
        "baseline": {
            "value": 0,
            "rich_display": "[bold]0[/] [italic](by definition)[/]",
            "md_display": "0 *(by definition)*",
        },
    },
]
TRIAL = optuna.trial.create_trial(
    values=[0.0, 1.2192904250696301e-06],
    user_attrs={"index": 1, "parameters": PARAMETERS, "scores": SCORES},
)


@contextlib.contextmanager
def installed(packages: Path) -> Iterator[None]:
    """Puts an installation of fixture packages first on the search path for installed packages."""

    sys.path.insert(0, str(packages))

    try:
        yield
    finally:
        sys.path.remove(str(packages))


# An original Heretic that no installation of this checkout can be.
OTHER_HERETIC = {
    "version": "0.0.0",
    "is_standard_pypi": True,
    "metadata": {"type": "pypi"},
}


NO_SYSTEM = (
    "The provided JSON file does not contain system information. Some system "
    "parameters can affect reproducibility, but due to the lack of system "
    "information, Heretic is unable to verify that those parameters match the "
    "original environment. Reproduction may or may not produce a byte-for-byte "
    "identical model."
)
DIFFERENCES = (
    "Your local environment doesn't perfectly match the environment used to "
    "produce the original model. The following components differ:"
)


def rows(output: str, title: str, border: str = "│") -> list[list[str]]:
    """The cells of each row of the table below the given title, or nothing if there is no such table; the header row with border="┃"."""

    if f"\n{title}\n" not in output:
        return []

    table = output.split(f"\n{title}\n", 1)[1].split("\n\n", 1)[0]
    return [
        [cell.strip() for cell in line.split(border)[1:-1]]
        for line in table.splitlines()
        if line.startswith(border)
    ]


def headers(first: str) -> list[list[str]]:
    """The header row of a table of the environment check whose first column is the given one."""

    return [[first, "This system", "Original system", "Severity"]]


def chance(severity: str) -> str:
    return (
        f"There is a {severity} chance that reproduction won't produce a byte-for-byte "
        "identical model. However, the resulting model will very likely still behave "
        "similarly to the original model.\n"
    )


class ReproduceFlowTests(unittest.TestCase):
    """The reproduce flow of the real CLI on the tiny model."""

    root: Path
    this_cpu: str
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        arguments = ("--reproduce", "reproduce.json", "--save-directory", "out")

        # The reproduce.json of the captured trial on this model, without system
        # information, from another Heretic, so that the question is asked.
        exit_file = json.loads(
            generate_reproduce_json(
                InitOnlySettings.model_validate(tomllib.loads(config)),
                TRIAL,
                timestamp="2026-12-22T12:34:56",
                uploaded_model_hashes={},
                include_system_information=False,
            )
        )
        exit_file["environment"]["heretic"] = OTHER_HERETIC

        def attempt(
            original: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            # The reproduce.json that an upload of the saved trial would create, with
            # this system's information except for the CPU, from another Heretic, and
            # with hashes that match the saved files, hashes that don't, and hashes of
            # files that are not saved.
            restored = re.search(
                r"(?m)^Restoring model from trial (\d+)\.\.\.$", original.stdout
            )
            journals = list((root / "original" / "checkpoints").glob("*.jsonl"))

            if restored is None or len(journals) != 1:
                raise AssertionError(
                    f"heretic failed on the tiny model\n\n{original.stdout}"
                )

            study = load_study(
                study_name="heretic",
                storage=JournalStorage(JournalFileBackend(str(journals[0]))),
            )
            (trial,) = [
                trial
                for trial in study.trials
                if trial.user_attrs["index"] == int(restored[1])
            ]
            settings = InitOnlySettings.model_validate(
                json.loads(study.user_attrs["settings"])
            )

            def sha256(name: str) -> str:
                path = root / "original" / "model" / name
                return hashlib.sha256(path.read_bytes()).hexdigest()

            data = json.loads(
                generate_reproduce_json(
                    settings.model_copy(update={"trial_index": None}),
                    trial,
                    timestamp="2026-12-22T12:34:56",
                    uploaded_model_hashes={
                        "model.safetensors": sha256("model.safetensors").upper(),
                        "config.json": "0" * 64,
                        "model-00002-of-00002.safetensors": sha256("model.safetensors"),
                        "tokenizer.json": sha256("tokenizer.json"),
                        "generation_config.json": sha256("config.json"),
                        "added_tokens.json": sha256("tokenizer.json"),
                    },
                    include_system_information=True,
                )
            )
            cls.this_cpu = data["system"]["cpu"]["brand"] or ""
            data["system"]["cpu"]["brand"] = "Fixture CPU"
            data["environment"]["heretic"] = OTHER_HERETIC
            return run_heretic(
                root / "attempt",
                arguments,
                {"reproduce.json": json.dumps(data)},
                # "Attempt to reproduce the model anyway", the first entry.
                "\r",
                partial(loops, 1),
            )

        cls.runs = start_runs(
            cls,
            {
                "original": partial(
                    run_heretic, root / "original", (), {"config.toml": config}, ""
                ),
                "exit": partial(
                    run_heretic,
                    root / "exit",
                    arguments,
                    {"reproduce.json": json.dumps(exit_file)},
                    # Up from the first entry to the last one, "Exit program".
                    "\x1b[A\r",
                    partial(loops, 0),
                ),
            },
            then={"attempt": ("original", attempt)},
        )

    def output(self, run: str, rule: str) -> str:
        return run_result(self, self.runs[run], rule).stdout

    def test_the_differences_are_listed_before_the_question(self) -> None:
        rule = (
            "a reproduction must list how this system and its packages differ from "
            "the original's, and the chance of another model, before it asks how to "
            "proceed"
        )
        output = self.output("attempt", rule)
        rule += f"\n\n{output}"

        self.assertEqual(
            rows(output, "System Mismatches"),
            [["CPU", self.this_cpu, "Fixture CPU", "low"]],
            rule,
        )
        self.assertEqual(
            rows(output, "System Mismatches", "┃"), headers("Component"), rule
        )
        self.assertEqual(
            [[row[0], *row[2:]] for row in rows(output, "Package Mismatches")],
            [["heretic-llm", "0.0.0", "critical"]],
            rule,
        )
        self.assertEqual(
            rows(output, "Package Mismatches", "┃"), headers("Package"), rule
        )
        self.assertRegex(
            output,
            re.escape(DIFFERENCES)
            + r"\n\nSystem Mismatches\n[^?]*\nPackage Mismatches\n[^?]*┘\n\n"
            + re.escape(chance("critical"))
            # The question comes after a blank line, and prompt_toolkit's warning
            # about standard input.
            + r"\n(Warning: Input is not a terminal \(fd=0\)\.\n)?"
            r"\? How would you like to proceed\?",
            rule,
        )

    def test_enter_attempts_the_reproduction(self) -> None:
        rule = (
            "the first entry of the question must restore the model from the reproduce "
            "file and run the action, a save here"
        )
        check_run(
            self,
            self.runs["attempt"],
            rule,
            0,
            r"(?m)^ +\? How would you like to proceed\? Attempt to reproduce the model "
            r"anyway\n[\s\S]*^Restoring model from reproduction information\.\.\.\n"
            r"[\s\S]*^Model saved to out\.$",
        )
        self.assertTrue(
            (self.root / "attempt" / "out" / "model.safetensors").is_file(),
            f"{rule}, and the model must really be saved",
        )

    def test_the_saved_weight_files_are_checked_against_the_hashes(self) -> None:
        rule = (
            "after a save, a reproduction must compare each file of the reproduce file's "
            "hashes with the saved one, in any case, and report it as matching, "
            "different or not found, in the reproduce file's order"
        )
        output = self.output("attempt", rule)

        self.assertIn(
            "Model saved to out.\n"
            "Verifying hashes of weight files...\n"
            "model.safetensors: Hash matches\n"
            "config.json: Hash doesn't match\n"
            "model-00002-of-00002.safetensors: File not found\n"
            "tokenizer.json: Hash matches\n"
            "generation_config.json: Hash doesn't match\n"
            "added_tokens.json: File not found\n",
            output,
            rule,
        )
        self.assertEqual(output.count("Verifying hashes"), 1, f"{rule}\n\n{output}")

    def test_a_save_outside_a_reproduction_checks_no_hashes(self) -> None:
        rule = "a save that is not part of a reproduction must not check any hashes"
        check_run(self, self.runs["original"], rule, 0, r"(?m)^Model saved to model\.$")
        self.assertNotIn("Verifying hashes", self.output("original", rule), rule)

    def test_exit_program_ends_without_reproducing(self) -> None:
        rule = (
            "the last entry of the question must end heretic with status 0 before it "
            "loads the model, and save nothing"
        )
        check_run(
            self,
            self.runs["exit"],
            rule,
            0,
            r"(?m)^ +\? How would you like to proceed\? Exit program$",
        )
        output = self.output("exit", rule)
        self.assertNotIn("Loading model", output, rule)
        self.assertNotIn("Restoring model", output, rule)
        self.assertFalse((self.root / "exit" / "out").exists(), rule)

    def test_a_reproduce_file_without_system_information_is_warned_about(
        self,
    ) -> None:
        rule = (
            "a reproduction from a file without system information must say that the "
            "system can't be compared"
        )
        output = self.output("exit", rule)

        # Rich wraps the warning at 200 columns.
        self.assertIn(NO_SYSTEM, " ".join(output.split()), f"{rule}\n\n{output}")
        self.assertEqual(rows(output, "System Mismatches"), [], rule)


class VersionFormatTests(unittest.TestCase):
    """How the environment check writes the version of a Heretic installation."""

    def format(self, metadata: dict[str, Any]) -> str:
        return format_version_information({"version": "2.1.0", "metadata": metadata})

    def test_a_pypi_installation_is_its_version(self) -> None:
        """An installation from PyPI must be written as its version alone."""

        self.assertEqual(self.format({"type": "pypi"}), "2.1.0")

    def test_a_git_installation_names_its_repository_and_commit(self) -> None:
        """An installation from Git must be written with its repository and its commit."""

        information = parse_heretic_version_info("2.1.0", GIT)

        self.assertEqual(
            self.format(information.metadata), f"2.1.0-git+{REPOSITORY}@{COMMIT}"
        )

    def test_a_local_or_unknown_installation_never_matches_another(self) -> None:
        """An installation from a directory, or of no known type, must be written with a random number, so that two of them never match."""

        for metadata, kind in [({"type": "local"}, "local"), ({}, "unknown")]:
            versions = [self.format(metadata) for _ in range(5)]

            for version in versions:
                self.assertRegex(version, rf"^2\.1\.0-{kind}-\d+$", kind)
                number = int(version.rsplit("-", 1)[1])
                self.assertTrue(2**16 <= number <= 2**17, f"{kind}: {versions}")

            # Five equal numbers out of 65,537 happen once in 10^19 runs.
            self.assertGreater(len(set(versions)), 1, f"{kind}: {versions}")

    def test_another_type_is_rejected(self) -> None:
        """An installation of a type that Heretic doesn't know must be rejected, naming the type."""

        # Not "unknown", the type of an installation from an archive URL, which is
        # rejected too, but which Heretic itself writes into reproduce.json.
        with self.assertRaisesRegex(
            ValueError,
            r"^unknown metadata\.type value in version information: fixture$",
        ):
            self.format({"type": "fixture"})


class SeverityTests(unittest.TestCase):
    def test_each_package_has_its_severity(self) -> None:
        """Each package must have the severity of its mismatch: Heretic critical, PyTorch and Transformers high, the libraries they run on medium, any other low."""

        cases = {
            "heretic-llm": MismatchSeverity.CRITICAL,
            "torch": MismatchSeverity.HIGH,
            "transformers": MismatchSeverity.HIGH,
            "accelerate": MismatchSeverity.MEDIUM,
            "bitsandbytes": MismatchSeverity.MEDIUM,
            "kernels": MismatchSeverity.MEDIUM,
            "optuna": MismatchSeverity.MEDIUM,
            "peft": MismatchSeverity.MEDIUM,
            "tokenizers": MismatchSeverity.MEDIUM,
            "triton": MismatchSeverity.MEDIUM,
            "numpy": MismatchSeverity.LOW,
            "heretic": MismatchSeverity.LOW,
        }

        for package, severity in cases.items():
            self.assertIs(get_package_mismatch_severity(package), severity, package)

    def test_each_severity_is_shown_in_its_colour(self) -> None:
        """Each severity must be shown as its name in its colour, from green for low to bold red for critical."""

        self.assertEqual(
            [severity.__rich__() for severity in MismatchSeverity],
            [
                "[green]low[/]",
                "[yellow]medium[/]",
                "[red]high[/]",
                "[bold red]critical[/]",
            ],
        )


# What the fixture installation from PyPI of test_system_info.py holds, as the
# reproduce.json of an original system with that installation holds it.
ENVIRONMENT: dict[str, Any] = {
    "heretic": {
        "version": "2.1.0",
        "is_standard_pypi": True,
        "metadata": {"type": "pypi"},
    },
    "pytorch_version": torch.__version__,
    "requirements": dict(REQUIREMENTS),
}


def original(
    requirements: Mapping[str, str | None] = {}, **environment: Any
) -> dict[str, Any]:
    """
    The reproduce file of an original system like the fixture installation, with the
    given requirements changed (None: not installed there) and the given parts of its
    environment replaced.
    """

    installed_there = dict(REQUIREMENTS)

    for package, version in requirements.items():
        if version is None:
            installed_there.pop(package)
        else:
            installed_there[package] = version

    return {
        "environment": copy.deepcopy(ENVIRONMENT)
        | {"requirements": installed_there}
        | environment
    }


class EnvironmentCheckTests(unittest.TestCase):
    """The environment check, with the answer to its question given in the settings."""

    from_pypi: Path
    from_git: Path

    @classmethod
    def setUpClass(cls) -> None:
        # heretic's console takes its width from COLUMNS if that is set when
        # heretic.utils is imported, and then check() can't widen it.
        columns = os.environ.get("COLUMNS", "")

        if columns.isdigit() and int(columns) < 500:
            raise AssertionError(
                f"COLUMNS={columns} makes heretic's console wrap the tables of the "
                "environment check: unset COLUMNS to run these tests"
            )

        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.from_pypi = root / "pypi"
        cls.from_git = root / "git"
        install(cls.from_pypi, PACKAGES, None)
        install(cls.from_git, PACKAGES, GIT_WITH_REVISION.encode())

    def check(
        self,
        information: dict[str, Any],
        ignore_mismatches: bool,
        installation: Path | None = None,
    ) -> tuple[bool | None, str]:
        """Runs the environment check on this system with the given fixture installation, by default the one from PyPI, and returns its answer and its output, without colours (FORCE_COLOR)."""

        output = io.StringIO()

        with (
            installed(installation or self.from_pypi),
            # Wide enough for every table row to stay on one line.
            patch.dict(os.environ, {"COLUMNS": "500"}),
            contextlib.redirect_stdout(output),
        ):
            answer = check_environment(
                InitOnlySettings(
                    model="fixture-org/fixture-model",
                    ignore_mismatches=ignore_mismatches,
                ),
                information,
            )

        return answer, re.sub(r"\x1b\[[\d;]*m", "", output.getvalue())

    def test_this_system_is_compared_with_the_original(self) -> None:
        """The Python version, the operating system and the CPU of this system must each be listed against the original's that differs, as low."""

        information = original() | {
            "system": {
                "python": {"version": "3.0.0"},
                "os": {"platform": "Fixture OS"},
                "cpu": {"brand": "Fixture CPU"},
                "accelerators": get_accelerator_info_dict(),
            }
        }

        # Each of these runs py-cpuinfo in a process of its own, which takes about
        # a second, so they run at the same time.
        with ThreadPoolExecutor() as pool:
            cpu = pool.submit(get_cpu_info_dict)
            answer, output = self.check(information, True)

        self.assertEqual(
            rows(output, "System Mismatches"),
            [
                ["Python version", platform.python_version(), "3.0.0", "low"],
                ["Operating system", platform.platform(), "Fixture OS", "low"],
                ["CPU", cpu.result()["brand"] or "", "Fixture CPU", "low"],
            ],
            output,
        )
        self.assertTrue(
            output.startswith(f"\n{DIFFERENCES}\n\nSystem Mismatches\n"), output
        )
        self.assertEqual(
            rows(output, "System Mismatches", "┃"), headers("Component"), output
        )
        self.assertEqual(rows(output, "Package Mismatches"), [], output)
        self.assertTrue(output.endswith(chance("low")), output)
        self.assertIs(answer, True, output)

    def test_packages_are_compared_by_name(self) -> None:
        """Every package of either system that differs must be listed by name, with this system's version, the original's and its severity."""

        answer, output = self.check(
            original(
                {
                    "heretic-fixture-dep2": "2.0",
                    "tokenizers": "0.20.0",
                    "torchaudio": None,
                },
                heretic={
                    "version": "2.0.0",
                    "is_standard_pypi": True,
                    "metadata": {"type": "pypi"},
                },
                pytorch_version="2.0.0",
            ),
            False,
        )

        self.assertEqual(
            rows(output, "Package Mismatches"),
            [
                ["heretic-fixture-dep2", "3.0", "2.0", "low"],
                ["heretic-llm", "2.1.0", "2.0.0", "critical"],
                ["tokenizers", "", "0.20.0", "medium"],
                ["torch", torch.__version__, "2.0.0", "high"],
                ["torchaudio", "2.9.1", "", "low"],
            ],
            output,
        )
        self.assertEqual(
            rows(output, "Package Mismatches", "┃"), headers("Package"), output
        )
        self.assertTrue(output.endswith(chance("critical")), output)
        self.assertIs(answer, False, output)

    def test_each_heretic_is_compared_with_its_origin(self) -> None:
        """The Heretic of either system must be compared as its version with its origin, so that the same version from Git and from PyPI differ; this system's also when it is not among the requirements, as from Git."""

        git = f"2.1.0-git+{REPOSITORY}@{COMMIT}"
        from_git = {
            "version": "2.1.0",
            "is_standard_pypi": False,
            "metadata": parse_heretic_version_info("2.1.0", GIT).metadata,
        }

        for information, installation, versions in [
            (original(), self.from_git, [git, "2.1.0"]),
            (original(heretic=from_git), self.from_pypi, ["2.1.0", git]),
        ]:
            answer, output = self.check(information, False, installation)

            self.assertEqual(
                rows(output, "Package Mismatches"),
                [["heretic-llm", *versions, "critical"]],
                output,
            )
            self.assertIs(answer, False, output)

    def test_the_chance_is_that_of_the_most_severe_mismatch(self) -> None:
        """The chance of another model must be the severity of the most severe mismatch, wherever it is in the list."""

        cases = [
            # transformers (high) before zipp (low).
            ({"transformers": "5.0.0", "zipp": "3.0"}, "high"),
            # heretic-fixture-dep2 (low) before tokenizers (medium).
            ({"heretic-fixture-dep2": "2.0", "tokenizers": "0.20.0"}, "medium"),
            # tokenizers (medium) before transformers (high).
            ({"tokenizers": "0.20.0", "transformers": "5.0.0"}, "high"),
            ({"torchaudio": None}, "low"),
        ]

        for requirements, severity in cases:
            answer, output = self.check(original(requirements), True)
            self.assertTrue(output.endswith(chance(severity)), output)
            self.assertIs(answer, True, output)

    def test_without_system_information_only_the_packages_are_compared(self) -> None:
        """Without system information, the check must say that it can't compare the system, and compare the packages."""

        answer, output = self.check(original({"zipp": "3.0"}), False)

        self.assertTrue(output.startswith(f"{NO_SYSTEM}\n\n{DIFFERENCES}\n"), output)
        self.assertEqual(rows(output, "System Mismatches"), [], output)
        self.assertEqual(
            rows(output, "Package Mismatches"), [["zipp", "", "3.0", "low"]], output
        )
        self.assertIs(answer, False, output)

    def test_without_any_difference_nothing_is_asked(self) -> None:
        """Without any difference, the check must go on without asking, even if the settings say not to go on after a mismatch."""

        answer, output = self.check(original(), False)

        self.assertNotIn(DIFFERENCES, output)
        self.assertIs(answer, True, output)
