# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import redirect_stdout
from functools import partial
from importlib.metadata import version
from io import StringIO
from pathlib import Path

from heretic_cli import (
    heretic_environment,
    isolated_settings_sources,
    run_heretic,
    run_result,
    start_runs,
)
from tiny_model import write_tiny_model

from heretic.cli import load_settings
from heretic.config import Settings

# The packages that take long to import. Nothing that runs before the configuration
# is known to be valid may import them.
HEAVY = {
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "optuna",
    "lm_eval",
    "IPython",
}

BANNER = (
    f"█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀  v{version('heretic-llm')}\n"
    "█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░  https://heretic-project.org\n"
    "▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀  https://github.com/Vinay-Umrethe/heretic\n"
    "\n"
)

# Run in a new interpreter, so that the garbage collector's state is that of a
# heretic process right after its imports, and not that of the test process.
# Then heretic is started both ways, each time with a reproduce file that it refuses
# before it loads a model: as heretic.main.main() without settings, which is how the
# console script of earlier versions calls it, and as the console script does now.
REPORT_AFTER_IMPORT = """
import gc
import json
import sys
import traceback

import heretic.main

collected = {id(item) for item in gc.get_objects()}
print(json.dumps({
    "frozen": gc.get_freeze_count(),
    "collected": len(collected),
    "modules": len(sys.modules),
    "collected_modules": sorted(
        name for name, module in sys.modules.items() if id(module) in collected
    ),
}), flush=True)

import heretic.cli

for start in (heretic.main.main, heretic.cli.main):
    print(f"=== {start.__module__}.main()", flush=True)
    sys.argv = ["heretic", "--reproduce", "old.json"]

    try:
        start()
    except SystemExit as error:
        print(f"=== exit status {error.code}", flush=True)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print("=== crashed", flush=True)
"""

# Builds the settings the way the console script does, in a new interpreter,
# and reports which modules that has imported.
VALIDATE = """
import json
import sys

from heretic.cli import load_settings

settings = load_settings()
print(json.dumps({"model": settings.model, "modules": sorted(sys.modules)}))
"""

# Values that are checked with torch, which validating them imports.
CHECKED_WITH_TORCH = (
    'model = "unused-in-test"\ndtypes = ["float64"]\nmax_memory = { cpu = "8GB" }\n'
)

# The environment variables that torch reads when it is imported, with heretic's
# defaults.
TORCH_DEFAULTS = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "TORCH_CPP_LOG_LEVEL": "ERROR",
}

# Builds the settings the way the console script does, in a new interpreter
# without those variables (importing heretic sets them in the test process), and
# reports them as they are when torch is imported.
TORCH_ENVIRONMENT = """
import json
import os
import sys

NAMES = ("PYTORCH_ALLOC_CONF", "TORCH_CPP_LOG_LEVEL")

for name in (*NAMES, "PYTORCH_CUDA_ALLOC_CONF"):
    os.environ.pop(name, None)

seen = {}

def note_environment(event, args):
    if event == "import" and args[0] == "torch" and not seen:
        seen.update({name: os.environ.get(name) for name in NAMES})

sys.addaudithook(note_environment)

from heretic.cli import load_settings

load_settings()
print(json.dumps(seen))
"""

# Imports heretic.cli with standard output replaced, as a test runner or a notebook
# replaces it, by a stream that can't be switched to UTF-8.
CAPTURED_OUTPUT = """
import io
import sys

sys.stdout = io.StringIO()

import heretic.cli
"""

# Python's own log of every module it imports, written to standard error.
IMPORT_LOG = {"PYTHONPROFILEIMPORTTIME": "1"}

# Four mistakes: a missing setting, a value out of range on the command line,
# and two in one list: a wrong value in its first entry, a missing one in its second.
FOUR_ERRORS = (
    "scorers = ["
    ' { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimise" },'
    ' { plugin = "heretic.scorers.keyword_rate.KeywordRate" } ]\n'
)

# Rich colours its output as in a terminal.
COLOUR = {"FORCE_COLOR": "1", "TTY_COMPATIBLE": "1"}

# Encodings that can't print the banner: the one of a minimal environment, and a
# system charmap of Windows.
OTHER_ENCODINGS = ("ascii", "cp1252")

# pydantic-settings fails with this before the settings are validated: the value
# of a list setting in the environment must be JSON.
NOT_JSON = {"HERETIC_DTYPES": "float32"}


def without_import_log(output: str) -> str:
    return "".join(
        line
        for line in output.splitlines(keepends=True)
        if not line.startswith("import time:")
    )


def imported_packages(output: str) -> set[str]:
    """Returns the top-level packages named in the import log in the output."""
    return {
        line.rpartition("|")[2].strip().partition(".")[0]
        for line in output.splitlines()
        if line.startswith("import time:")
    }


def run_python(
    directory: Path, script: str, config: str
) -> subprocess.CompletedProcess[str]:
    """Runs the script in a new interpreter, in a new directory with the config.toml."""
    directory.mkdir()
    (directory / "config.toml").write_text(config, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=directory,
        env=heretic_environment(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )


class ImportHeapTests(unittest.TestCase):
    longMessage = False

    child: subprocess.CompletedProcess[str]

    @classmethod
    def setUpClass(cls) -> None:
        directory = cls.enterClassContext(tempfile.TemporaryDirectory())
        Path(directory, "old.json").write_text('{"version": "3"}', encoding="utf-8")
        cls.child = subprocess.run(
            [sys.executable, "-c", REPORT_AFTER_IMPORT],
            cwd=directory,
            env=heretic_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=600,
            check=False,
        )

    def started(self, module: str, rule: str) -> str:
        """Returns what heretic printed when it was started through the given module."""
        match = re.search(
            rf"^=== {module}\.main\(\)\n(.*?)^=== (exit status \S+|crashed)$",
            self.child.stdout,
            re.MULTILINE | re.DOTALL,
        )

        if match is None or match.group(2) != "exit status 1":
            self.fail(
                f"{rule}; started through {module}.main(), heretic must refuse the "
                "reproduce file with exit status 1\n\n"
                f"{self.child.stdout}\n{self.child.stderr}"
            )

        return match.group(1)

    def assert_started_once(self, module: str, rule: str) -> None:
        output = self.started(module, rule)
        banners = output.count(BANNER)
        self.assertNotEqual(
            banners,
            0,
            f"{module}.main() must print the banner, as it is, before it reads the "
            f"reproduce file\n\n{output}",
        )
        self.assertEqual(
            banners, 1, f"{rule}; the banner is printed {banners} times\n\n{output}"
        )
        self.assertIn(
            "Loading reproduction information from old.json",
            output,
            f"{rule}\n\n{output}",
        )

    def test_import_time_heap_is_frozen(self) -> None:
        lines = self.child.stdout.splitlines()
        self.assertTrue(
            lines and lines[0].startswith("{"),
            f"Importing heretic.main failed:\n{self.child.stdout}\n{self.child.stderr}",
        )
        report = json.loads(lines[0])
        modules = report["collected_modules"]
        packages = sorted(
            {name.partition(".")[0] for name in modules if not name.startswith("_")}
        )
        # A few modules are named; many are summed up by their packages.
        listed = (
            ", ".join(modules)
            if len(modules) <= 12
            else f"from {', '.join(packages[:12])}"
            + (" and more" if len(packages) > 12 else "")
        )
        self.assertEqual(
            modules,
            [],
            "gc.freeze() must run after the imports of heretic.main, so that the "
            "collections in empty_cache() skip what the imports created. "
            f"{len(modules)} of {report['modules']} modules are still collected "
            f"({listed}); "
            f"{report['frozen']} objects are frozen, {report['collected']} are not.",
        )

    def test_main_without_settings_builds_them(self) -> None:
        self.assert_started_once(
            "heretic.main",
            "heretic.main.main() called without settings must build them from the "
            "command line once, as the console script did before heretic.cli",
        )

    def test_console_script_settings_are_not_built_again(self) -> None:
        self.assert_started_once(
            "heretic.cli",
            "heretic.cli.main() must hand the settings it has built to "
            "heretic.main.main(), which must use them instead of building them again",
        )


class EarlyStartTests(unittest.TestCase):
    longMessage = False

    runs: dict[str, Future[subprocess.CompletedProcess[str]]]
    tiny_model: str

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        tiny_config = write_tiny_model(root)
        cls.tiny_model = (root / "tiny-model").as_posix()
        # Every setting given, at its default value.
        default_config = 'model = "unused-in-test"\n' + (
            Path(__file__).parent.parent / "config.default.toml"
        ).read_text(encoding="utf-8")
        cls.runs = start_runs(
            cls,
            {
                "configuration error": partial(
                    run_heretic,
                    root / "error",
                    ("--batch-size=-1",),
                    {"config.toml": FOUR_ERRORS},
                    "",
                    environment=IMPORT_LOG,
                ),
                "configuration error in colour": partial(
                    run_heretic,
                    root / "colour",
                    ("--batch-size=-1",),
                    {"config.toml": FOUR_ERRORS},
                    "",
                    environment=COLOUR,
                ),
                "help": partial(
                    run_heretic,
                    root / "help",
                    ("--help",),
                    {},
                    "",
                    environment=IMPORT_LOG,
                ),
                "default settings": partial(
                    run_python, root / "default", VALIDATE, default_config
                ),
                "tiny model settings": partial(
                    run_python, root / "tiny", VALIDATE, tiny_config
                ),
                "captured output": partial(
                    run_python, root / "captured", CAPTURED_OUTPUT, ""
                ),
                "torch environment": partial(
                    run_python, root / "torch", TORCH_ENVIRONMENT, CHECKED_WITH_TORCH
                ),
                "crash": partial(
                    run_heretic, root / "crash", (), {}, "", environment=NOT_JSON
                ),
                **{
                    f"crash with {encoding} output": partial(
                        run_heretic,
                        root / encoding,
                        (),
                        {},
                        "",
                        environment={"PYTHONIOENCODING": encoding} | NOT_JSON,
                    )
                    for encoding in OTHER_ENCODINGS
                },
            },
        )

    def assert_imports_nothing_heavy(self, run: str, rule: str) -> None:
        result = run_result(self, self.runs[run], rule)
        packages = imported_packages(result.stdout)
        # Without the import log, the check below would pass whatever is imported.
        self.assertIn(
            "heretic",
            packages,
            f"{rule}; the import log is missing\n\n{result.stdout}",
        )
        heavy = sorted(packages & HEAVY)
        self.assertEqual(
            heavy,
            [],
            f"{rule}; imported: {', '.join(heavy)}\n\n"
            f"{without_import_log(result.stdout)}",
        )

    def assert_settings_import_nothing_heavy(
        self, run: str, model: str, rule: str
    ) -> None:
        result = run_result(self, self.runs[run], rule)
        self.assertEqual(result.returncode, 0, f"{rule}\n\n{result.stderr}")
        report = json.loads(result.stdout.splitlines()[-1])
        # The settings were read from the config.toml written for the run.
        self.assertEqual(report["model"], model, f"{rule}; model: {report['model']}")
        heavy = sorted({name.partition(".")[0] for name in report["modules"]} & HEAVY)
        self.assertEqual(heavy, [], f"{rule}; imported: {', '.join(heavy)}")

    def test_configuration_error_report(self) -> None:
        rule = (
            "a configuration error must be reported after the banner, every error "
            "on its own line under the number of errors, named by its full location "
            "(the entry and the key in a list), and end heretic with exit status 2"
        )
        result = run_result(self, self.runs["configuration error"], rule)
        output = without_import_log(result.stdout)
        self.assertEqual(result.returncode, 2, f"{rule}\n\n{output}")
        self.assertRegex(
            output,
            r"\A"
            + re.escape(BANNER)
            + r"Configuration contains 4 errors:\n"
            + r"model: [^\n]+\n"
            + r"batch_size: [^\n]+\n"
            + r"scorers\.0\.optimization: Input should be [^\n]+\n"
            + r"scorers\.1\.optimization: Field required\n"
            + r"\nRun heretic --help or see config\.default\.toml for details "
            + r"about configuration parameters\.\n\Z",
            f"{rule}\n\n{output}",
        )

    def test_configuration_error_in_colour_is_not_highlighted(self) -> None:
        rule = (
            "with colours on, the banner's version and the error messages must be "
            "printed as they are, without Rich's highlighting"
        )
        result = run_result(self, self.runs["configuration error in colour"], rule)
        output = result.stdout
        # Without colours, highlighting would not show.
        self.assertIn("\x1b[", output, f"{rule}; the run is not in colour\n\n{output}")
        # The output without its colour codes.
        plain = re.sub(r"\x1b\[[\d;]*m", "", output)

        for text in (
            f"v{version('heretic-llm')}\n",
            "Input should be greater than or equal to 0",
        ):
            self.assertIn(text, plain, f"{rule}; {text!r} is missing\n\n{plain}")
            self.assertIn(
                text, output, f"{rule}; {text!r} is broken up by colours\n\n{output!r}"
            )

    def test_configuration_error_imports_nothing_heavy(self) -> None:
        self.assert_imports_nothing_heavy(
            "configuration error",
            "a configuration error must be reported before torch, transformers and "
            "the other heavy packages are imported",
        )

    def test_help_without_banner(self) -> None:
        rule = "--help must print the usage, without the banner, and exit with status 0"
        result = run_result(self, self.runs["help"], rule)
        output = without_import_log(result.stdout)
        self.assertEqual(result.returncode, 0, f"{rule}\n\n{output}")
        self.assertRegex(output, r"\Ausage: heretic ", f"{rule}\n\n{output}")
        self.assertNotIn(BANNER, output, f"{rule}\n\n{output}")

    def test_help_imports_nothing_heavy(self) -> None:
        self.assert_imports_nothing_heavy(
            "help",
            "--help must be answered before the heavy packages are imported",
        )

    def test_default_settings_import_nothing_heavy(self) -> None:
        self.assert_settings_import_nothing_heavy(
            "default settings",
            "unused-in-test",
            "validating the settings must import none of the heavy packages "
            "when every setting is at its default value",
        )

    def test_tiny_model_settings_import_nothing_heavy(self) -> None:
        self.assert_settings_import_nothing_heavy(
            "tiny model settings",
            self.tiny_model,
            "validating the settings that the tests run heretic with must import "
            "none of the heavy packages",
        )

    def test_torch_environment_is_set_before_validation_imports_torch(self) -> None:
        rule = (
            "heretic's defaults for the environment variables that torch reads must "
            "be set before validating a dtype or max_memory imports torch"
        )
        result = run_result(self, self.runs["torch environment"], rule)
        self.assertEqual(result.returncode, 0, f"{rule}\n\n{result.stderr}")
        seen = json.loads(result.stdout.splitlines()[-1])
        # Without torch imported, the check below would prove nothing.
        self.assertNotEqual(seen, {}, f"{rule}; validating imported no torch")
        self.assertEqual(
            seen, TORCH_DEFAULTS, f"{rule}; when torch was imported: {seen}"
        )

    def test_import_with_captured_output(self) -> None:
        rule = (
            "importing heretic.cli must work when standard output is a stream that "
            "can't be switched to UTF-8, such as the capture of a test runner"
        )
        result = run_result(self, self.runs["captured output"], rule)
        self.assertEqual(result.returncode, 0, f"{rule}\n\n{result.stderr}")

    def test_early_crash_has_rich_traceback(self) -> None:
        rule = (
            "an unexpected error before the heavy imports must be shown with "
            "Rich's traceback, as after them"
        )
        result = run_result(self, self.runs["crash"], rule)
        self.assertEqual(result.returncode, 1, f"{rule}\n\n{result.stdout}")
        self.assertRegex(
            result.stdout,
            r"╭─+ Traceback \(most recent call last\) ─+╮[\s\S]*\nSettingsError: ",
            f"{rule}\n\n{result.stdout}",
        )

    def test_output_is_utf8_on_any_encoding(self) -> None:
        rule = (
            "standard output and standard error must be switched to UTF-8 before "
            "the banner is printed, also when their encoding is another"
        )

        for encoding in OTHER_ENCODINGS:
            with self.subTest(encoding=encoding):
                run = f"crash with {encoding} output"
                result = run_result(self, self.runs[run], rule)
                output = f"{rule} (PYTHONIOENCODING={encoding})\n\n{result.stdout}"
                # The banner goes to standard output, the traceback's frame to
                # standard error.
                self.assertTrue(result.stdout.startswith(BANNER), output)
                self.assertIn("╭─", result.stdout, output)


class LoadSettingsTests(unittest.TestCase):
    longMessage = False

    def load(
        self, argv: list[str], files: Mapping[str, str] = {}
    ) -> tuple[object, str]:
        """
        Returns the settings that load_settings() builds from the given command line
        and files, or the exit status if it ends the program, and what it printed.
        """

        output = StringIO()

        with (
            isolated_settings_sources(files, ["heretic", *argv]),
            redirect_stdout(output),
        ):
            try:
                return load_settings(), output.getvalue()
            except SystemExit as error:
                return error.code, output.getvalue()

    def test_command_line_forms(self) -> None:
        config = {"config.toml": 'model = "from-config"\n'}
        # For each command line: the files, and the settings it must give.
        forms: list[tuple[list[str], dict[str, str], dict[str, object]]] = [
            (["m"], {}, {"model": "m"}),
            (["--n-trials", "5", "m"], {}, {"model": "m", "n_trials": 5}),
            ([], config, {"model": "from-config"}),
            (["--n-trials=5"], config, {"model": "from-config", "n_trials": 5}),
            # A negative number is an option's value, not an option or a model.
            (
                ["--system-prompt", "-1"],
                config,
                {"model": "from-config", "system_prompt": "-1"},
            ),
            (["--model", "m"], {}, {"model": "m"}),
            (
                ["--collect-reproducibles", "d"],
                {},
                {"model": "", "collect_reproducibles": "d"},
            ),
            (["--reproduce", "r"], {}, {"model": "", "reproduce": "r"}),
            (
                ["--reproduce", "r", "--model", "m"],
                {},
                {"model": "m", "reproduce": "r"},
            ),
        ]

        for argv, files, expected in forms:
            with self.subTest(argv=argv, files=files):
                settings, output = self.load(argv, files)
                rule = (
                    f"{' '.join(['heretic', *argv])} must give the settings {expected}"
                )
                rule += " with the model in config.toml" if files else ""
                self.assertIsInstance(settings, Settings, f"{rule}\n\n{output}")
                actual = {name: getattr(settings, name) for name in expected}
                self.assertEqual(actual, expected, f"{rule}, not {actual}\n\n{output}")

    def test_short_help_without_banner(self) -> None:
        rule = "-h must print the usage, without the banner, and exit with status 0"
        status, output = self.load(["-h"])
        self.assertEqual(status, 0, f"{rule}\n\n{output}")
        self.assertRegex(output, r"\Ausage: heretic ", f"{rule}\n\n{output}")
        self.assertNotIn(BANNER, output, f"{rule}\n\n{output}")
