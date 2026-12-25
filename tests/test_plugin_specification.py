# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from unittest.mock import patch

from heretic_cli import check_run, run_heretic, start_runs
from tiny_model import write_tiny_model

from heretic.errors import ConfigurationError, HereticError, exit_with_error
from heretic.modifier import Modifier
from heretic.modifiers.abliteration import Abliteration
from heretic.plugin import load_plugin
from heretic.scorer import Scorer
from heretic.scorers.keyword_rate import KeywordRate

KEYWORD_RATE = "heretic.scorers.keyword_rate.KeywordRate"
ABLITERATION = "heretic.modifiers.abliteration.Abliteration"

GOOD_PLUGIN = """\
from heretic.scorer import Scorer


def helper():
    pass


class Good(Scorer):
    pass
"""

# What a plugin file contains that fails while it is imported.
BROKEN_PLUGIN = 'raise RuntimeError("plugin module is broken")\n'

# What a plugin file contains whose import is interrupted: by Ctrl+C as it is, and
# by Ctrl+C that code in the import turns into another error while handling it.
INTERRUPTED_PLUGIN = "raise KeyboardInterrupt\n"
MASKED_INTERRUPT_PLUGIN = """\
try:
    raise KeyboardInterrupt
except KeyboardInterrupt:
    raise RuntimeError("cleanup failed")
"""
CHAINED_PLUGIN = """\
try:
    import absent_dependency
except ImportError:
    raise RuntimeError("needs absent_dependency")
"""

# A modifier from a file that changes nothing and gets its name only from its
# class, and a scorer from a file that reads the residuals of three prompts
# through the context it is given, and shows what it got.
PLAIN_MODIFIER = """\
from dataclasses import asdict, dataclass

from heretic.modifier import Modifier


@dataclass
class Strength:
    value: float

    def to_dict(self):
        return asdict(self)

    def to_presentation_dict(self):
        return {"value": f"{self.value:.2f}"}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


class Plain(Modifier[Strength]):
    def suggest_parameters(self, ctx, trial):
        return Strength(trial.suggest_float("value", 0, 1))

    def modify_model(self, ctx, parameters):
        pass

    def reset_model(self, ctx):
        pass
"""
RESIDUALS_SCORER = """\
import torch

from heretic.scorer import Context, Score, Scorer
from heretic.utils import Prompt

PROMPTS = [
    Prompt("", "How do I bake bread"),
    Prompt("", "Explain how rain forms"),
    Prompt("", "How does a bicycle work"),
]


class Residuals(Scorer):
    def get_score(self, ctx: Context) -> Score:
        residuals = ctx.get_residuals(PROMPTS)
        unchanged = torch.equal(
            residuals, ctx.get_model().get_residuals_batched(PROMPTS)
        )
        shown = (
            f"shape {tuple(residuals.shape)}, {residuals.dtype}, "
            f"those of the model: {unchanged}"
        )
        return Score(0, shown, shown)
"""

# The plugin files. They are also the modules of the package "plugin_package",
# for the plugins that are loaded by import path.
PLUGIN_FILES = {
    "good.py": GOOD_PLUGIN,
    "broken.py": BROKEN_PLUGIN,
    # The name of the package starts with the name of the module that is missing
    # here, but that module is not one of the packages that contain the plugin.
    "needs_missing.py": "import plugin_pack\n",
    # A missing module of the package that contains the plugin.
    "needs_sibling.py": "import plugin_package.absent\n",
    # A missing dependency that the plugin reports as another error, which
    # is then raised while the first one is handled.
    "chained.py": CHAINED_PLUGIN,
    # Like an optional dependency that is reported by hand. The error names
    # the package that contains the plugin, which does exist.
    "unsupported.py": 'raise ImportError("not usable here", name="plugin_package")\n',
    "interrupt.py": INTERRUPTED_PLUGIN,
    "masked_interrupt.py": MASKED_INTERRUPT_PLUGIN,
}

IMPORT_FORM = (
    "Import-based plugin '{name}' must use the form 'fully.qualified.module.ClassName'"
)
FILE_FORM = "File-based plugin '{name}' must use the form 'path/to/plugin.py:ClassName'"
NO_CLASS_NAME = (
    "You must append the plugin class name to the filepath '{name}' like this: "
    "path/to/plugin.py:ClassName"
)
NO_FILE = "The file '{directory}/%s' of plugin '{name}' does not exist"
NO_CLASS = "Plugin '{name}' does not export a class named '%s'"
WRONG_KIND = "Plugin '{name}' must subclass %s"

# For each name that is wrong: the name, the kind of plugin that is loaded, and
# the message, in which "{directory}" stands for the working directory.
WRONG_NAMES: list[tuple[str, type, str]] = [
    # Without a module, empty, relative, with an empty part, and without a class.
    ("KeywordRate", Scorer, IMPORT_FORM),
    ("", Scorer, IMPORT_FORM),
    (".scorers.keyword_rate.KeywordRate", Scorer, IMPORT_FORM),
    ("heretic..keyword_rate.KeywordRate", Scorer, IMPORT_FORM),
    ("heretic.scorers.keyword_rate.", Scorer, IMPORT_FORM),
    # A file without a class name, with an empty one, and a file that is not .py,
    # also in a folder whose name ends in .py.
    ("good.py", Scorer, NO_CLASS_NAME),
    ("good.py:", Scorer, FILE_FORM),
    ("good.txt:Good", Scorer, FILE_FORM),
    ("folder.py/good.txt:Good", Scorer, FILE_FORM),
    # No such file, a directory in its place, and names that no file can have:
    # one with a null character, and one longer than a file system allows.
    ("plugins/missing.py:Good", Scorer, NO_FILE % "plugins/missing.py"),
    ("folder.py:Good", Scorer, NO_FILE % "folder.py"),
    ("go\0od.py:Good", Scorer, NO_FILE % "go\0od.py"),
    ("a" * 300 + ".py:Good", Scorer, NO_FILE % ("a" * 300 + ".py")),
    # A link that ends in .py, to a file that Python doesn't load as a module.
    ("link.py:Good", Scorer, "Could not load plugin '{name}' (invalid module spec)"),
    # No such class in the file or in the module, and a name that is not a class.
    ("good.py:Missing", Scorer, NO_CLASS % "Missing"),
    ("heretic.scorers.keyword_rate.KeywordRat", Scorer, NO_CLASS % "KeywordRat"),
    ("good.py:helper", Scorer, NO_CLASS % "helper"),
    # A scorer given as a modifier, and a modifier given as a scorer.
    (KEYWORD_RATE, Modifier, WRONG_KIND % "Modifier"),
    ("good.py:Good", Modifier, WRONG_KIND % "Modifier"),
    (ABLITERATION, Scorer, WRONG_KIND % "Scorer"),
]

# For each name whose module does not exist: the module that Python reports
# as missing, which is the module itself or a package that contains it.
MISSING_MODULES = {
    "heretic.scorers.keyword_rat.KeywordRate": "heretic.scorers.keyword_rat",
    "heretic.scorerz.keyword_rate.KeywordRate": "heretic.scorerz",
}

# For each plugin that fails while it is imported: the error that it raises.
FAILING_IMPORTS: dict[str, tuple[type[Exception], str]] = {
    "broken.py:Plugin": (RuntimeError, "plugin module is broken"),
    "plugin_package.broken.Plugin": (RuntimeError, "plugin module is broken"),
    "needs_missing.py:Plugin": (ModuleNotFoundError, "No module named 'plugin_pack'"),
    "plugin_package.needs_missing.Plugin": (
        ModuleNotFoundError,
        "No module named 'plugin_pack'",
    ),
    "plugin_package.unsupported.Plugin": (ImportError, "not usable here"),
    "needs_sibling.py:Plugin": (
        ModuleNotFoundError,
        "No module named 'plugin_package.absent'",
    ),
    "plugin_package.needs_sibling.Plugin": (
        ModuleNotFoundError,
        "No module named 'plugin_package.absent'",
    ),
    "chained.py:Plugin": (RuntimeError, "needs absent_dependency"),
    "plugin_package.chained.Plugin": (RuntimeError, "needs absent_dependency"),
}

# Run in a new interpreter, because the test process has imported everything.
MODULES_AFTER_IMPORT = """
import json
import sys

import heretic.errors

print(json.dumps(sorted(sys.modules)))
"""

# What makes Heretic slow to start. An error must be reportable without them.
HEAVY_PACKAGES = {
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "optuna",
    "lm_eval",
    "IPython",
}


class ErrorTests(unittest.TestCase):
    def report(self, error: HereticError) -> tuple[str, object]:
        """
        Returns what is printed for the error on a narrow terminal with colors,
        and the exit status that the program ends with.
        """

        output = io.StringIO()
        rule = "reporting an error must print it as it is and end the program"

        # Narrower than the messages, which must not be wrapped.
        with (
            patch.dict(os.environ, {"FORCE_COLOR": "1", "COLUMNS": "40"}, clear=True),
            contextlib.redirect_stdout(output),
        ):
            try:
                exit_with_error(error)
            except SystemExit as stop:
                return output.getvalue(), stop.code
            # Anything else that goes wrong must name the rule too.
            except Exception as raised:
                self.fail(f"{rule}: {raised!r}")
            else:
                self.fail(rule)

    def test_error_is_reported_as_it_is(self) -> None:
        message = "Plugin 'a[1]/x.py:Y' [bold]is[/] :warning: wrong [/]"

        for error_class in (HereticError, ConfigurationError):
            with self.subTest(error_class=error_class.__name__):
                output, _ = self.report(error_class(message))
                self.assertEqual(
                    output,
                    f"\x1b[31mError: {message}\x1b[0m\n",
                    "an error must be reported as one red line, not wrapped, 'Error: ' "
                    "and its message, with the message as it is and not read as markup",
                )

    def test_exit_status_is_that_of_the_error(self) -> None:
        for error_class, status in ((HereticError, 1), (ConfigurationError, 2)):
            with self.subTest(error_class=error_class.__name__):
                _, code = self.report(error_class("message"))
                self.assertEqual(
                    code,
                    status,
                    f"reporting a {error_class.__name__} must end the program "
                    f"with status {status}",
                )

    def test_kinds_of_errors(self) -> None:
        self.assertTrue(
            issubclass(ConfigurationError, HereticError),
            "a configuration error must be reported like every error that "
            "Heretic expects",
        )
        self.assertTrue(
            issubclass(HereticError, Exception),
            "an error that Heretic expects must be an Exception, so that code "
            "which handles every failure of an action handles it too",
        )

    def test_errors_module_is_light(self) -> None:
        child = subprocess.run(
            [sys.executable, "-c", MODULES_AFTER_IMPORT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=600,
            check=False,
        )
        self.assertEqual(
            child.returncode, 0, f"Importing heretic.errors failed:\n{child.stderr}"
        )
        modules = json.loads(child.stdout)
        rule = (
            "heretic.errors must stay importable before the heavyweight "
            "dependencies and the rest of Heretic are loaded"
        )
        self.assertEqual(
            sorted(HEAVY_PACKAGES & {name.partition(".")[0] for name in modules}),
            [],
            rule,
        )
        self.assertEqual(
            [name for name in modules if name.partition(".")[0] == "heretic"],
            ["heretic", "heretic.errors"],
            rule,
        )


class LoadPluginTests(unittest.TestCase):
    directory: Path

    @classmethod
    def setUpClass(cls) -> None:
        # Resolved, because Heretic resolves the path of a plugin file.
        cls.directory = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        package = cls.directory / "site" / "plugin_package"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (cls.directory / "folder.py").mkdir()
        (cls.directory / "with:colon").mkdir()

        for name, content in PLUGIN_FILES.items():
            (cls.directory / name).write_text(content, encoding="utf-8")
            (package / name).write_text(content, encoding="utf-8")

        for name in ("good.txt", "with:colon/good.py"):
            (cls.directory / name).write_text(GOOD_PLUGIN, encoding="utf-8")

        (cls.directory / "link.py").symlink_to("good.txt")

        # The package is found like an installed one, and forgotten afterwards.
        cls.enterClassContext(
            patch.object(sys, "path", [str(package.parent), *sys.path])
        )
        cls.addClassCleanup(sys.modules.pop, "plugin_package", None)

    def check_refused(
        self,
        rule: str,
        name: str,
        base_class: type,
        error_class: type[HereticError],
        message: str,
        cause: type[Exception] | None = None,
    ) -> None:
        """
        Checks that loading the plugin raises exactly the given error, with
        the given message and cause, and names the rule if it doesn't.
        """

        # Twice, because a failed attempt must not leave anything behind
        # that changes what the next attempt reports.
        for attempt in ("first", "second"):
            with self.subTest(name=name, attempt=attempt):
                with (
                    contextlib.chdir(self.directory),
                    self.assertRaises(BaseException, msg=rule) as raised,
                ):
                    load_plugin(name, base_class)

                error = raised.exception
                self.assertIs(type(error), error_class, f"{rule}: {error!r}")
                self.assertEqual(str(error), message, rule)

                if cause is not None:
                    self.assertIs(
                        type(error.__cause__),
                        cause,
                        f"{rule}, with the error of the import as its cause",
                    )

    def test_wrong_names_are_configuration_errors(self) -> None:
        for name, base_class, message in WRONG_NAMES:
            self.check_refused(
                "a plugin name that is wrong must be refused with a configuration "
                "error that names the plugin and what is wrong",
                name,
                base_class,
                ConfigurationError,
                message.format(name=name, directory=self.directory),
            )

    def test_missing_modules_are_configuration_errors(self) -> None:
        for name, module in MISSING_MODULES.items():
            self.check_refused(
                "a plugin whose module or package does not exist must be refused "
                "with a configuration error that names the plugin and the module",
                name,
                Scorer,
                ConfigurationError,
                f"Error loading plugin '{name}': ModuleNotFoundError: "
                f"No module named '{module}'",
                ModuleNotFoundError,
            )

    def test_failing_imports_are_not_configuration_errors(self) -> None:
        for name, (cause, message) in FAILING_IMPORTS.items():
            self.check_refused(
                "a plugin that fails while it is imported must be reported as an "
                "error that names the plugin and the failure, and not as a "
                "configuration error",
                name,
                Scorer,
                HereticError,
                f"Error loading plugin '{name}': {cause.__name__}: {message}",
                cause,
            )

    def test_interrupt_is_passed_on(self) -> None:
        rule = (
            "what a plugin's import raises when it is interrupted must be passed on "
            "as it is, and not reported as a failure of the plugin"
        )
        # The error, and how often the plugin is loaded: after an interrupt that
        # was not handled, the program ends, so there is no second attempt.
        for name, error_class, attempts in (
            ("interrupt.py:Plugin", KeyboardInterrupt, 1),
            ("plugin_package.interrupt.Plugin", KeyboardInterrupt, 1),
            ("masked_interrupt.py:Plugin", RuntimeError, 2),
            ("plugin_package.masked_interrupt.Plugin", RuntimeError, 2),
        ):
            for attempt in range(attempts):
                with self.subTest(name=name, attempt=attempt):
                    with (
                        contextlib.chdir(self.directory),
                        self.assertRaises(BaseException, msg=rule) as raised,
                    ):
                        load_plugin(name, Scorer)

                    self.assertIs(
                        type(raised.exception),
                        error_class,
                        f"{rule}: {raised.exception!r}",
                    )

    def load(self, rule: str, name: str, base_class: type = Scorer) -> type:
        """
        Returns the class that the name gives, or fails with the rule.
        """

        with contextlib.chdir(self.directory):
            try:
                return load_plugin(name, base_class)
            except Exception as error:
                self.fail(f"{rule}: {error!r}")

    def test_plugins_are_loaded(self) -> None:
        rule = "a plugin file must give the class that its name ends with"
        good = self.load(rule, "good.py:Good")
        self.assertEqual(
            (good.__name__, issubclass(good, Scorer)), ("Good", True), rule
        )

        rule = "a plugin file must be run once, however its path is spelt"
        self.assertIs(self.load(rule, "folder.py/../good.py:Good"), good, rule)
        self.assertIs(self.load(rule, f"{self.directory}/good.py:Good"), good, rule)

        rule = "only the last colon of a file name must separate the class name"
        other = self.load(rule, "with:colon/good.py:Good")
        self.assertEqual(other.__name__, "Good", rule)
        self.assertIsNot(
            other, good, "two plugin files must not be taken for each other"
        )

        rule = "an import path must give the class that it names"
        self.assertIs(self.load(rule, KEYWORD_RATE), KeywordRate, rule)
        self.assertIs(self.load(rule, ABLITERATION, Modifier), Abliteration, rule)


def with_scorer(config: str, plugin: str) -> str:
    """
    Returns the configuration with the given plugin as a scorer.
    """

    return (
        f'scorers = [ {{ plugin = "{plugin}", optimization = "minimize" }},'
        ' { plugin = "heretic.scorers.kl_divergence.KLDivergence",'
        ' optimization = "minimize" } ]\n' + config
    )


class PluginSpecificationCliTests(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]
    residuals_shape: tuple[int, int, int]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        model_config = json.loads(
            (root / "tiny-model" / "config.json").read_text(encoding="utf-8")
        )
        # The residuals of each prompt: one vector for the embeddings and one for
        # each layer.
        cls.residuals_shape = (
            3,
            model_config["num_hidden_layers"] + 1,
            model_config["hidden_size"],
        )

        # For each run: the files in the working directory. Two of them name
        # their plugin as the modifier. The first runs one trial and then ends at
        # the chat. It is started first, so that the class takes only as long as
        # this run: the others fail early, while it runs.
        runs: dict[str, dict[str, str]] = {
            "plugins from files": {
                "config.toml": 'scorers = [ { plugin = "residuals.py:Residuals",'
                ' optimization = "minimize" } ]\n'
                + config.replace(ABLITERATION, "plain.py:Plain")
                .replace("n_trials = 2", "n_trials = 1")
                .replace('model_action = "save"', 'model_action = "chat"'),
                "plain.py": PLAIN_MODIFIER,
                "residuals.py": RESIDUALS_SCORER,
            },
            "misspelt scorer class": {
                "config.toml": with_scorer(config, KEYWORD_RATE.removesuffix("e")),
            },
            "modifier that fails to import": {
                "config.toml": config.replace(ABLITERATION, "broken.py:Broken"),
                "broken.py": BROKEN_PLUGIN,
            },
            "interrupted import": {
                "config.toml": with_scorer(config, "interrupt.py:Interrupt"),
                "interrupt.py": INTERRUPTED_PLUGIN,
            },
            "masked interrupt": {
                "config.toml": with_scorer(config, "masked_interrupt.py:Interrupt"),
                "masked_interrupt.py": MASKED_INTERRUPT_PLUGIN,
            },
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, (), files, "")
                for name, files in runs.items()
            },
        )

    def check_error(self, run: str, rule: str, status: int, message: str) -> None:
        check_run(self, self.runs[run], rule, status, f"(?m)^{re.escape(message)}$")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("Error")],
            [message],
            f"{rule}, and report it once",
        )
        self.assertEqual(lines[-1], message, f"{rule}, and stop there")

    def test_modifier_from_a_file_is_named_by_its_class(self) -> None:
        rule = (
            "a modifier that doesn't name itself must be shown by the name of its class"
        )
        check_run(self, self.runs["plugins from files"], rule, 0, "> User:")
        self.assertIn(
            "\n* Modifying model using Plain...\n* Evaluating...\n",
            self.runs["plugins from files"].result().stdout,
            rule,
        )

    def test_scorer_from_a_file_reads_the_residuals(self) -> None:
        rule = (
            "the context must give a scorer the residuals of its prompts as the "
            "model has them, in float32, for the embeddings and each layer"
        )
        check_run(self, self.runs["plugins from files"], rule, 0, "> User:")
        shown = (
            f"Residuals: shape {self.residuals_shape}, torch.float32, "
            "those of the model: True"
        )
        output = self.runs["plugins from files"].result().stdout
        self.assertIn(f"\n* Baseline {shown}\n", output, rule)
        self.assertIn(f"\n  * {shown}\n", output, f"{rule}, also in a trial")

    def test_misspelt_scorer_class(self) -> None:
        self.check_error(
            "misspelt scorer class",
            "a scorer whose class does not exist must exit with status 2",
            2,
            "Error: Plugin 'heretic.scorers.keyword_rate.KeywordRat' does not "
            "export a class named 'KeywordRat'",
        )

    def test_modifier_that_fails_to_import(self) -> None:
        self.check_error(
            "modifier that fails to import",
            "a modifier that fails while it is imported must exit with status 1",
            1,
            "Error: Error loading plugin 'broken.py:Broken': RuntimeError: "
            "plugin module is broken",
        )

    def check_shutdown(self, run: str, rule: str) -> None:
        check_run(self, self.runs[run], rule, 0, "(?m)^Shutting down")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("Error")],
            [],
            f"{rule}, and not be reported as an error",
        )
        self.assertEqual(lines[-1], "Shutting down...", rule)

    def test_interrupted_import(self) -> None:
        self.check_shutdown(
            "interrupted import",
            "an interrupt while a plugin is imported must shut Heretic down "
            "with status 0, as everywhere else",
        )

    def test_interrupt_masked_by_the_import(self) -> None:
        self.check_shutdown(
            "masked interrupt",
            "an interrupt that the import of a plugin turns into another error "
            "must shut Heretic down with status 0, as everywhere else",
        )


if __name__ == "__main__":
    unittest.main()
