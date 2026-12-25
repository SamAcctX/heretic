# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, run_result, start_runs
from tiny_model import write_tiny_model

# A repo ID of the right form, which can't be found offline.
HUB_ID = "nonexistent-user/nonexistent-model"

# The code of a model, which transformers runs once the user agrees.
# Its import is interrupted, as by Ctrl+C.
INTERRUPTED_CODE = "raise KeyboardInterrupt\n"

# The same, but the interrupt is handled, and the handler fails. main() takes
# an error raised while an interrupt was handled for the interrupt.
MASKED_INTERRUPT_CODE = """\
try:
    raise KeyboardInterrupt
except KeyboardInterrupt:
    raise RuntimeError("cleanup failed")
"""

# Code of a model that fails with an error without a message, as bare raise
# statements and asserts do. In the first, the error's message is only whitespace,
# which counts as none, it has a cause with a message, and it is raised while
# another error is handled; in the second, it is raised while an error with a
# message is handled; the third has no message anywhere.
EMPTY_ERROR_WITH_A_CAUSE_CODE = """\
try:
    raise KeyError("an error handled before")
except KeyError:
    raise RuntimeError(" \\n") from ValueError("hidden_size must be a multiple of num_heads")
"""
EMPTY_ERROR_IN_A_HANDLER_CODE = """\
try:
    int("twelve")
except ValueError:
    raise RuntimeError
"""
BARE_ASSERTION_CODE = 'assert "rope_scaling" in {}\n'

# The answer to transformers' question whether to run the code of a model.
AGREE = "y\n"

NOT_A_MODEL = "is neither a directory nor a valid Hugging Face repo ID"

# How many dtypes are tried by default.
DTYPES = 4


class ModelLoadingCliTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]
    paths: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        tiny_model = root / "tiny-model"
        model_config = json.loads(
            (tiny_model / "config.json").read_text(encoding="utf-8")
        )

        def variant(name: str, files: dict[str, str | None]) -> str:
            """
            Returns a copy of the tiny model, in which the given files are
            replaced by the given content, or deleted for None.
            """

            directory = root / name
            shutil.copytree(tiny_model, directory)

            for file, content in files.items():
                if content is None:
                    (directory / file).unlink()
                else:
                    (directory / file).write_text(content, encoding="utf-8")

            return str(directory)

        def code_variant(name: str, code: str) -> str:
            """
            Returns a copy of the tiny model with the given code of its own,
            which transformers asks to run.
            """

            return variant(
                name,
                {
                    "config.json": json.dumps(
                        model_config
                        | {
                            "model_type": name,
                            "auto_map": {"AutoConfig": "configuration.Configuration"},
                        }
                    ),
                    "configuration.py": code,
                },
            )

        cls.paths = {
            "tiny model": str(tiny_model),
            "missing": str(root / "missing-model"),
            "file": str(root / "good_prompts.txt"),
            "no weights": variant("no-weights", {"model.safetensors": None}),
            "no config": variant("no-config", {"config.json": None}),
            "corrupt weights": variant(
                "corrupt-weights", {"model.safetensors": "not a safetensors file"}
            ),
            "no chat template": variant(
                "no-chat-template", {"chat_template.jinja": None}
            ),
            # A multimodal model, whose processor can't be loaded.
            "broken processor": variant(
                "broken-processor",
                {
                    "config.json": json.dumps(model_config | {"vision_config": {}}),
                    "processor_config.json": "not JSON",
                },
            ),
            "broken config": variant("broken-config", {"config.json": "not JSON"}),
            "interrupting": code_variant("interrupting", INTERRUPTED_CODE),
            "masked interrupt": code_variant("masked-interrupt", MASKED_INTERRUPT_CODE),
            "empty error with a cause": code_variant(
                "empty-error-with-a-cause", EMPTY_ERROR_WITH_A_CAUSE_CODE
            ),
            "empty error in a handler": code_variant(
                "empty-error-in-a-handler", EMPTY_ERROR_IN_A_HANDLER_CODE
            ),
            "bare assertion": code_variant("bare-assertion", BARE_ASSERTION_CODE),
        }

        # For each run: the model, further arguments, which override config.toml,
        # and the keys typed. The model is always given, so that no other value
        # can be taken for it.
        tiny = cls.paths["tiny model"]
        runs: dict[str, tuple[str, tuple[str, ...], str]] = {
            "missing model": (cls.paths["missing"], (), ""),
            "model is a file": (cls.paths["file"], (), ""),
            "missing evaluate_model": (
                tiny,
                ("--evaluate-model", cls.paths["missing"]),
                "",
            ),
            "unreachable repo": (HUB_ID, (), ""),
            "no weights": (cls.paths["no weights"], (), ""),
            "no config": (cls.paths["no config"], (), ""),
            "corrupt weights": (cls.paths["corrupt weights"], (), ""),
            "unusable device map": (tiny, ("--device-map", "nowhere"), ""),
            "broken processor": (cls.paths["broken processor"], (), ""),
            # Not an OSError, unlike the other causes.
            "evaluate_model with corrupt weights": (
                tiny,
                ("--evaluate-model", cls.paths["corrupt weights"]),
                "",
            ),
            "evaluate_model with a broken config": (
                tiny,
                ("--evaluate-model", cls.paths["broken config"]),
                "",
            ),
            "no dtypes": (tiny, ("--dtypes", "[]"), ""),
            # Each fails with a cause that names it.
            "dtypes that fail differently": (
                tiny,
                ("--dtypes", '["float8_e4m3fn", "float8_e5m2"]'),
                "",
            ),
            "no chat template": (cls.paths["no chat template"], (), ""),
            "offloaded weights": (tiny, ("--max-memory", '{"cpu": "1KB"}'), ""),
            "interrupted load": (cls.paths["interrupting"], (), AGREE),
            "masked interrupt in the evaluate_model load": (
                tiny,
                ("--evaluate-model", cls.paths["masked interrupt"]),
                AGREE,
            ),
            "empty error with a cause": (
                cls.paths["empty error with a cause"],
                (),
                AGREE,
            ),
            "empty error in a handler": (
                cls.paths["empty error in a handler"],
                (),
                AGREE,
            ),
            "bare assertion": (cls.paths["bare assertion"], (), AGREE),
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic,
                    root / name,
                    ("--model", model, *arguments),
                    {"config.toml": config},
                    keys,
                    # Transformers copies the code of a model there before running it.
                    environment={"HF_MODULES_CACHE": str(root / name / "modules")},
                )
                for name, (model, arguments, keys) in runs.items()
            },
        )

    def check_error(self, run: str, rule: str, status: int, message: str) -> str:
        """
        Checks that the run ended with the given exit status after reporting a
        single error, whose message matches the regular expression `message`
        from its start, and returns the output.
        """

        check_run(self, self.runs[run], rule, status, f"(?m)^Error: {message}")
        output = self.runs[run].result().stdout
        self.assertEqual(
            len([line for line in output.splitlines() if line.startswith("Error")]),
            1,
            f"{rule}, and report it once",
        )
        return output

    def check_order(self, output: str, lines: list[str], rule: str) -> None:
        """Checks that the output has the given lines once each, in this order."""

        self.assertEqual(
            [line for line in output.splitlines() if line in lines],
            lines,
            f"{rule}\n\n{output}",
        )

    def check_not_loaded(self, run: str, rule: str, field: str, message: str) -> None:
        output = self.check_error(
            run, f"{rule} (exit status 2)", 2, f"{re.escape(f'{field}: {message}')}$"
        )
        self.assertNotIn("Loading model", output, f"{rule}, before any model is loaded")

    def test_missing_model(self) -> None:
        self.check_not_loaded(
            "missing model",
            "a model that is neither a directory nor a repo ID must be "
            "a configuration error",
            "model",
            f"'{self.paths['missing']}' {NOT_A_MODEL}",
        )

    def test_model_is_a_file(self) -> None:
        self.check_not_loaded(
            "model is a file",
            "a model that is a file must be a configuration error",
            "model",
            f"'{self.paths['file']}' is not a directory",
        )

    def test_missing_evaluate_model(self) -> None:
        self.check_not_loaded(
            "missing evaluate_model",
            "an evaluate_model that is neither a directory nor a repo ID must be "
            "a configuration error",
            "evaluate_model",
            f"'{self.paths['missing']}' {NOT_A_MODEL}",
        )

    def check_load_failure(
        self, run: str, rule: str, model: str, cause: str, attempts: int
    ) -> str:
        """
        Checks that the run ended with status 1 after an error that names the model
        and the cause given by the regular expression `cause`, after the given
        number of attempts to load the weights, and returns the output.
        """

        output = self.check_error(
            run,
            f"{rule} (exit status 1)",
            1,
            re.escape(f"Could not load model '{model}': ") + cause,
        )
        self.assertEqual(
            output.count("* Trying dtype"),
            attempts,
            f"{rule}, after trying {attempts} dtypes\n\n{output}",
        )
        return output

    def test_unreachable_repo(self) -> None:
        self.check_load_failure(
            "unreachable repo",
            "a repo that can't be reached must be reported as a load failure "
            "with its cause",
            HUB_ID,
            re.escape("We couldn't connect to 'https://huggingface.co'"),
            0,
        )

    def test_no_weights(self) -> None:
        self.check_load_failure(
            "no weights",
            "a model without weights must be reported with the cause, "
            "after every dtype",
            self.paths["no weights"],
            "Error no file named model.safetensors",
            DTYPES,
        )

    def test_no_config(self) -> None:
        self.check_load_failure(
            "no config",
            "a model without config.json must be reported with the cause, "
            "after every dtype",
            self.paths["no config"],
            "Unrecognized model in ",
            DTYPES,
        )

    def test_corrupt_weights(self) -> None:
        self.check_load_failure(
            "corrupt weights",
            "a model with corrupt weights must be reported with the cause, "
            "after every dtype",
            self.paths["corrupt weights"],
            "Error while deserializing header",
            DTYPES,
        )

    def test_unusable_device_map(self) -> None:
        self.check_load_failure(
            "unusable device map",
            "a device map that can't be used must be reported with the cause, "
            "after every dtype",
            self.paths["tiny model"],
            "When passing device_map as a string, .* but found nowhere",
            DTYPES,
        )

    def test_broken_processor(self) -> None:
        self.check_load_failure(
            "broken processor",
            "a processor that can't be loaded must be reported as a load failure "
            "with its cause",
            self.paths["broken processor"],
            ".*processor_config\\.json' is not a valid JSON file",
            0,
        )

    def check_evaluate_model_failure(
        self, run: str, rule: str, variant: str, cause: str
    ) -> None:
        output = self.check_load_failure(run, rule, self.paths[variant], cause, 1)
        self.check_order(
            output,
            [
                f"Loading model {self.paths['tiny model']}...",
                "* Transformer model with 2 layers",
                f"Loading model {self.paths[variant]}...",
            ],
            f"{rule}, once the main model has loaded",
        )

    def test_evaluate_model_corrupt_weights(self) -> None:
        self.check_evaluate_model_failure(
            "evaluate_model with corrupt weights",
            "an evaluate_model with corrupt weights must be reported with the cause",
            "corrupt weights",
            "Error while deserializing header",
        )

    def test_evaluate_model_broken_config(self) -> None:
        self.check_evaluate_model_failure(
            "evaluate_model with a broken config",
            "an evaluate_model whose config.json can't be read must be reported "
            "with the cause",
            "broken config",
            ".*config\\.json' is not a valid JSON file",
        )

    def test_no_dtypes(self) -> None:
        # The settings refuse an empty list of dtypes, before the model is loaded.
        rule = (
            "an empty list of dtypes must be reported as the cause, as a "
            "configuration error (exit status 2)"
        )
        check_run(
            self,
            self.runs["no dtypes"],
            rule,
            2,
            "(?m)^Configuration contains 1 errors:\n"
            "dtypes: List should have at least 1 item after validation, not 0$",
        )
        output = self.runs["no dtypes"].result().stdout
        self.assertNotIn("Loading model", output, f"{rule}, before any model is loaded")

    def test_cause_of_last_dtype(self) -> None:
        self.check_load_failure(
            "dtypes that fail differently",
            "a model that fails with every dtype must be reported with the cause "
            "of the last dtype tried",
            self.paths["tiny model"],
            ".*Float8_e5m2",
            2,
        )

    def test_no_chat_template(self) -> None:
        rule = "a model without a chat template must be reported as such"
        output = self.check_error(
            "no chat template",
            f"{rule} (exit status 1)",
            1,
            re.escape(
                "Heretic needs a model with a chat template, "
                f"and '{self.paths['no chat template']}' has none"
            )
            + "$",
        )
        self.assertNotIn(
            "* Trying dtype", output, f"{rule}, before the weights are loaded"
        )

    def test_offloaded_weights(self) -> None:
        rule = "a model that doesn't fit into memory must be reported as such"
        output = self.check_error(
            "offloaded weights",
            f"{rule} (exit status 1)",
            1,
            "The model does not fit into the available device memory: ",
        )
        self.assertEqual(
            output.splitlines()[-1],
            '* Enable 4-bit quantization (quantization = "bnb_4bit").',
            f"{rule}, with the remedies",
        )
        self.assertEqual(
            output.count("* Trying dtype"),
            1,
            f"{rule}, without trying another dtype\n\n{output}",
        )

    def check_model_code_failure(self, run: str, rule: str, cause: str) -> None:
        """
        Checks that the run ended with status 1 after a single error, which names
        the model and the cause given by the regular expression `cause`, and is
        the end of the output. Transformers' question whether to run the model's
        code ends without a newline, and the answer comes from a pipe, so the error
        follows the question on its line.
        """

        result = run_result(self, self.runs[run], rule)
        output = result.stdout
        self.assertEqual(result.returncode, 1, f"{rule} (exit status 1)\n\n{output}")
        model = self.paths[run]
        self.assertRegex(
            output,
            re.escape(
                "Do you wish to run the custom code? [y/N] "
                f"Error: Could not load model '{model}': "
            )
            + cause
            + "\n\\Z",
            f"{rule}, as a load failure that ends the output",
        )
        self.assertEqual(output.count("Error: "), 1, f"{rule}, and report it once")

    def test_cause_of_an_empty_error(self) -> None:
        self.check_model_code_failure(
            "empty error with a cause",
            "an error without a message, or with only whitespace, must be reported "
            "with the message of its cause, not with that of the error handled when "
            "it was raised",
            re.escape("hidden_size must be a multiple of num_heads"),
        )

    def test_error_handled_before_an_empty_error(self) -> None:
        self.check_model_code_failure(
            "empty error in a handler",
            "an error without a message or a cause must be reported with the "
            "message of the error handled when it was raised",
            re.escape("invalid literal for int() with base 10: 'twelve'"),
        )

    def test_traceback_of_an_error_without_any_message(self) -> None:
        self.check_model_code_failure(
            "bare assertion",
            "an error without a message in itself or the errors before it must be "
            "reported with its traceback, which shows the line that failed",
            re.escape("Traceback (most recent call last):\n")
            + "(?s:.*)"
            + re.escape('configuration.py", line 1, in <module>\n')
            + re.escape('    assert "rope_scaling" in {}\n')
            + "(?s:.*)\n"
            + re.escape("AssertionError"),
        )

    def check_interrupt(self, run: str, rule: str) -> str:
        check_run(self, self.runs[run], rule, 0, "(?m)^Shutting down")
        output = self.runs[run].result().stdout
        self.assertIn(
            "Do you wish to run the custom code?",
            output,
            f"{rule} (the model's code must be what was interrupted)",
        )
        self.assertTrue(
            list((self.root / run / "modules").glob("**/configuration.py")),
            f"{rule} (the model's code must have been copied to the run's folder)",
        )
        self.assertEqual(
            [line for line in output.splitlines() if line.startswith("Error")],
            [],
            f"{rule}, and not be reported as an error",
        )
        self.assertEqual(output.splitlines()[-1], "Shutting down...", rule)
        return output

    def test_interrupted_load(self) -> None:
        rule = (
            "an interrupt while the model is loaded must shut Heretic down "
            "with status 0, as everywhere else"
        )
        output = self.check_interrupt("interrupted load", rule)
        self.assertNotIn("* Trying dtype", output, f"{rule}, before the weights")

    def test_masked_interrupt_in_evaluate_model_load(self) -> None:
        rule = (
            "an error raised while an interrupt is handled, as evaluate_model is "
            "loaded, must shut Heretic down with status 0, as everywhere else"
        )
        output = self.check_interrupt(
            "masked interrupt in the evaluate_model load", rule
        )
        self.check_order(
            output,
            [
                f"Loading model {self.paths['tiny model']}...",
                "* Transformer model with 2 layers",
                f"Loading model {self.paths['masked interrupt']}...",
            ],
            f"{rule}, once the main model has loaded",
        )


if __name__ == "__main__":
    unittest.main()
