# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of what the other tests stand on: heretic_cli.py and tiny_model.py.

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, wait
from functools import partial
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

from heretic_cli import (
    check_run,
    heretic_environment,
    run_heretic,
    run_result,
    start_runs,
)
from safetensors.torch import load_file
from tiny_model import write_tiny_model


def run_test_config(directory: Path) -> subprocess.CompletedProcess[str]:
    """
    Runs test_config.py from a new directory holding a config.toml with an
    invalid value, with HERETIC_* variables that are invalid as well.
    """

    directory.mkdir()
    (directory / "config.toml").write_text("batch_size = -1\n", encoding="utf-8")

    return subprocess.run(
        [
            *(sys.executable, "-m", "unittest", "discover"),
            *("-s", Path(__file__).parent, "-p", "test_config.py"),
        ],
        cwd=directory,
        # Heretic reads its variables whatever their case.
        env=os.environ | {"HERETIC_BATCH_SIZE": "-1", "heretic_n_trials": "0"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )


def finished(status: int, output: str) -> Future[subprocess.CompletedProcess[str]]:
    """
    Returns a run that has ended with the given status and output.
    """

    run = Future()
    run.set_result(subprocess.CompletedProcess(["heretic"], status, output))
    return run


def timed_out(output: str) -> Future[subprocess.CompletedProcess[str]]:
    """
    Returns a run that did not end in time, after printing the given output.
    """

    run = Future()
    run.set_exception(subprocess.TimeoutExpired(["heretic"], 5, output))
    return run


# What a Python prints that starts with the test run's PYTHONPATH.
PYTHON_PATH_MARKER = "sitecustomize.py of the test run's PYTHONPATH"


class HereticCliTests(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]
    stop_calls: list[str]
    child_pid_files: dict[str, Path]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        python_path = root / "python-path"
        python_path.mkdir()
        (python_path / "sitecustomize.py").write_text(
            f"print({PYTHON_PATH_MARKER!r})\n", encoding="utf-8"
        )
        decoy = root / "bin" / "heretic"
        decoy.parent.mkdir()
        decoy.write_text(
            "#!/bin/sh\necho another heretic, found on PATH\nexit 3\n", encoding="utf-8"
        )
        decoy.chmod(0o755)
        # What heretic must not get from the test run: its width, its Python path,
        # and another heretic first on its PATH.
        cls.enterClassContext(
            patch.dict(
                os.environ,
                {
                    "COLUMNS": "40",
                    "PYTHONPATH": str(python_path),
                    "PATH": f"{decoy.parent}{os.pathsep}{os.environ['PATH']}",
                },
            )
        )
        cls.stop_calls = []

        def stop(output: str) -> bool:
            cls.stop_calls.append(output)
            return output.count("\n") == 2

        # Runs that are stopped at their first line, while heretic imports what it
        # needs: with 1000 trials, it would not end by itself for minutes. In the
        # second, heretic ignores SIGTERM, as if it were where Python can't run
        # signal handlers.
        busy = ("--n-trials", "1000")
        config = {"config.toml": write_tiny_model(root)}
        ignoring = root / "ignoring"
        ignoring.mkdir()
        (ignoring / "sitecustomize.py").write_text(
            "import signal\n\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n",
            encoding="utf-8",
        )

        # Heretic starts a process that writes to heretic's output too, as the
        # workers of a process pool do, and then waits.
        spawning = root / "spawning"
        spawning.mkdir()
        (spawning / "sitecustomize.py").write_text(
            "import os\nimport subprocess\nimport time\n\n"
            "child = subprocess.Popen(['sleep', '120'])\n"
            "with open(os.environ['CHILD_PID_FILE'], 'w') as file:\n"
            "    file.write(str(child.pid))\n"
            "print('child started', flush=True)\n"
            "time.sleep(300)\n",
            encoding="utf-8",
        )
        cls.child_pid_files = {
            name: root / f"{name}.pid" for name in ("abandoned", "stopped child")
        }

        cls.runs = start_runs(
            cls,
            {
                "test_config": partial(run_test_config, root / "test_config"),
                "help": partial(run_heretic, root / "help", ("--help",), {}, ""),
                # Heretic reports this on standard error, before the heavy imports.
                "error": partial(
                    run_heretic, root / "error", ("--model", "--help"), {}, ""
                ),
                "stopped": partial(
                    run_heretic, root / "stopped", ("--help",), {}, "", stop
                ),
                "timeout": partial(
                    run_heretic, root / "timeout", (), {}, "", timeout=0
                ),
                "terminated": partial(
                    run_heretic, root / "terminated", busy, config, "", lambda _: True
                ),
                "killed": partial(
                    run_heretic,
                    root / "killed",
                    busy,
                    config,
                    "",
                    lambda _: True,
                    timeout=60,
                    environment={"PYTHONPATH": str(ignoring)},
                ),
                **{
                    name: partial(
                        run_heretic,
                        root / name,
                        (),
                        {},
                        "",
                        condition,
                        timeout=10,
                        environment={
                            "PYTHONPATH": str(spawning),
                            "CHILD_PID_FILE": str(cls.child_pid_files[name]),
                        },
                    )
                    for name, condition in (
                        ("abandoned", lambda _: False),
                        ("stopped child", lambda output: "child started\n" in output),
                    )
                },
                # Variables given to a run: one that the environment of the runs
                # sets as well, and one that it leaves out.
                "wide": partial(
                    run_heretic,
                    root / "wide",
                    ("--help",),
                    {},
                    "",
                    environment={"COLUMNS": "300"},
                ),
                "added": partial(
                    run_heretic,
                    root / "added",
                    ("--help",),
                    {},
                    "",
                    environment={"PYTHONPATH": str(python_path)},
                ),
            },
        )

    def test_test_config_ignores_the_surroundings_of_the_test_run(self) -> None:
        result = self.runs["test_config"].result()

        self.assertEqual(
            result.returncode,
            0,
            "test_config.py must pass when it is run from a folder with a config.toml "
            "of its own, and with HERETIC_* variables set: the settings it builds must "
            f"read neither\n\n{result.stderr}",
        )
        self.assertRegex(
            result.stderr,
            r"(?m)^Ran [1-9]\d* tests? in ",
            "the run of test_config.py from such a folder must run its tests, "
            f"or it proves nothing\n\n{result.stderr}",
        )

    def test_environment(self) -> None:
        self.assertEqual(
            heretic_environment(
                {
                    "PATH": "/usr/bin",
                    "HERETIC_BATCH_SIZE": "-1",
                    "heretic_n_trials": "0",
                    "HF_HOME": "/elsewhere",
                    "hf_endpoint": "http://localhost:9",
                    "HF_HUB_OFFLINE": "0",
                    "HF_TOKEN": "hf_real",
                    "FORCE_COLOR": "1",
                    "PY_COLORS": "1",
                    "PYTHONHOME": "/elsewhere",
                    "PYTHONPATH": "/elsewhere",
                    "COLUMNS": "40",
                    "TTY_COMPATIBLE": "1",
                    "OMP_NUM_THREADS": "32",
                }
            ),
            {
                "PATH": "/usr/bin",
                "COLUMNS": "200",
                "TTY_COMPATIBLE": "0",
                "HF_HUB_OFFLINE": "1",
                "HF_TOKEN": "not-a-real-token",
                "OMP_NUM_THREADS": "1",
                "DISABLE_MULTIPROC": "1",
            },
            "heretic must run without the settings, the Hugging Face configuration, "
            "the output options and the Python paths of the test run, offline, "
            "with a fake token, one thread, and lm-eval without its process pool",
        )

    def test_hub_environment(self) -> None:
        self.assertEqual(
            heretic_environment(
                {
                    "PATH": "/usr/bin",
                    "HF_HOME": "/elsewhere",
                    "HF_HUB_OFFLINE": "1",
                    "HF_TOKEN": "hf_real",
                    "hf_token": "hf_real",
                    "HF_HUB_VERBOSITY": "debug",
                    "HUGGING_FACE_HUB_TOKEN": "hf_real",
                    "HUGGINGFACE_HUB_CACHE": "/elsewhere/cache",
                },
                Path("/runs/huggingface"),
            ),
            {
                "PATH": "/usr/bin",
                "COLUMNS": "200",
                "TTY_COMPATIBLE": "0",
                "HF_HOME": "/runs/huggingface",
                "HF_HUB_VERBOSITY": "error",
                "OMP_NUM_THREADS": "1",
                "DISABLE_MULTIPROC": "1",
            },
            "with a Hugging Face home, heretic must read from the real Hub as an "
            "anonymous caller: online, with neither the test run's token nor a fake "
            "one, in that home, and without the Hub's notes",
        )

    def test_heretic_gets_that_environment(self) -> None:
        rule = (
            "the heretic installed for the test run's Python must run in the "
            "environment that run_heretic builds"
        )
        check_run(self, self.runs["help"], rule, 0, "(?m)^usage: heretic")
        output = self.runs["help"].result().stdout

        self.assertGreater(
            max(map(len, output.splitlines())),
            100,
            f"{rule}, with 200 columns instead of the test run's 40",
        )
        self.assertNotIn(
            PYTHON_PATH_MARKER, output, f"{rule}, without the test run's PYTHONPATH"
        )

    def test_given_variables_replace_those_of_that_environment(self) -> None:
        rule = (
            "a variable given to run_heretic must replace the one of the same name "
            "in the environment that it builds"
        )
        check_run(self, self.runs["wide"], rule, 0, "(?m)^usage: heretic")

        self.assertGreater(
            max(map(len, self.runs["wide"].result().stdout.splitlines())),
            200,
            f"{rule}: 300 columns were given",
        )

    def test_given_variables_are_added_to_that_environment(self) -> None:
        rule = (
            "a variable given to run_heretic must be added to the environment that "
            "it builds, also one that it leaves out, and the rest of that "
            "environment must stay"
        )
        check_run(self, self.runs["added"], rule, 0, "(?m)^usage: heretic")
        output = self.runs["added"].result().stdout

        self.assertIn(PYTHON_PATH_MARKER, output, f"{rule}: a PYTHONPATH was given")
        self.assertGreater(
            max(map(len, output.splitlines())),
            100,
            f"{rule}, with its 200 columns instead of the test run's 40",
        )

    def test_standard_error_is_part_of_the_output(self) -> None:
        check_run(
            self,
            self.runs["error"],
            "what heretic prints to standard error must be part of its output",
            2,
            "(?m)^heretic: error: argument --model: expected one argument",
        )

    def test_stop(self) -> None:
        output = self.runs["stopped"].result().stdout

        self.assertRegex(
            output,
            r"\Ausage: heretic.*\n.*\n\Z",
            "a run must be stopped at the first line after which its stop condition "
            "holds for the output so far",
        )
        self.assertEqual(
            self.stop_calls,
            list(accumulate(output.splitlines(keepends=True))),
            "the stop condition must be asked after every line, about the output "
            "so far with that line, and not again once it holds",
        )

    def test_stopped_run_is_terminated(self) -> None:
        rule = (
            "a run that is stopped must get SIGTERM first, on which coverage saves "
            "what the run executed"
        )
        result = run_result(self, self.runs["terminated"], rule)

        self.assertEqual(
            result.returncode, -signal.SIGTERM, f"{rule}\n\n{result.stdout}"
        )

    def test_stopped_run_that_ignores_sigterm_is_killed(self) -> None:
        rule = "a stopped run that does not end on SIGTERM must be killed"
        result = run_result(self, self.runs["killed"], rule)

        self.assertEqual(
            result.returncode, -signal.SIGKILL, f"{rule}\n\n{result.stdout}"
        )

    def test_timeout(self) -> None:
        with self.assertRaisesRegex(
            Exception,
            "^a run must end in time, instead of running forever",
            msg="a run that does not end in time must be stopped and reported",
        ):
            check_run(self, self.runs["timeout"], "a run must end in time", 0, "")

        # Stopped at 0 s, heretic has printed nothing: it prints only after its
        # imports.
        self.assertEqual(
            getattr(self.runs["timeout"].exception(), "output", None),
            "",
            "a run that does not end in time must be stopped then, and its output "
            "so far reported, not left to end by itself",
        )

    def assert_child_ended(self, name: str, rule: str) -> None:
        status = Path(
            f"/proc/{self.child_pid_files[name].read_text(encoding='utf-8')}/status"
        )

        # It has ended once it is gone or a zombie: its parent has ended too.
        for _ in range(100):
            try:
                if "(zombie)" in status.read_text(encoding="utf-8"):
                    return
            except FileNotFoundError:
                return

            time.sleep(0.1)

        self.fail(f"{rule}: the process that heretic started still runs")

    def test_run_that_does_not_end_in_time_ends_with_its_processes(self) -> None:
        rule = (
            "a run that does not end in time must be killed then with the processes "
            "it started, or those that keep its output open keep the test waiting"
        )
        run = self.runs["abandoned"]

        self.assertTrue(
            wait([run], timeout=60).done, f"{rule}, here within 60 s of its 10 s"
        )
        self.assertIsInstance(run.exception(), subprocess.TimeoutExpired, rule)
        self.assertIn(
            "child started", str(getattr(run.exception(), "output", "")), rule
        )
        self.assert_child_ended("abandoned", rule)

    def test_stopped_run_ends_with_its_processes(self) -> None:
        rule = "a run that is stopped must end with the processes it started"
        result = run_result(self, self.runs["stopped child"], rule)

        self.assertIn("child started", result.stdout, rule)
        self.assert_child_ended("stopped child", rule)

    def test_check_passes_a_run_that_followed_the_rule(self) -> None:
        check_run(self, finished(1, "Error: model\n"), "rule", 1, "(?m)^Error: model")

    def test_check_fails_a_run_that_did_not(self) -> None:
        for run, failure in (
            (finished(0, "Error: model\n"), " : rule\n\nError: model\n"),
            (finished(1, "Other error\n"), " : rule, and report what happened$"),
            (finished(1, "Error: model\nTraceback\n"), " : rule, without crashing$"),
            (
                timed_out("Loading model\n"),
                (
                    "^rule, instead of running forever\n\n"
                    ".+ timed out after 5 seconds\n\nLoading model\n$"
                ),
            ),
        ):
            with (
                self.subTest(failure=failure),
                self.assertRaisesRegex(
                    Exception,
                    failure,
                    msg="the shared check must fail a run with a wrong exit status, "
                    "without the expected message, with a traceback, or that did "
                    "not end in time, and name the rule and show the output",
                ),
            ):
                check_run(self, run, "rule", 1, "(?m)^Error: model")


class RunHereticCleanupTests(unittest.TestCase):
    def test_time_limit_ends_with_the_run(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        before = set(threading.enumerate())

        def mistake(output: str) -> bool:
            raise ValueError("a mistake in a stop condition")

        with self.assertRaisesRegex(ValueError, "^a mistake in a stop condition$"):
            run_heretic(root / "help", ("--help",), {}, "", mistake)

        timers = [
            thread
            for thread in set(threading.enumerate()) - before
            if isinstance(thread, threading.Timer)
        ]

        for timer in timers:
            timer.join(10)

        self.assertEqual(
            [timer for timer in timers if timer.is_alive()],
            [],
            "the time limit of a run must end with the run, also when the run "
            "fails, or the test process waits for it to run out",
        )


# The values of the model's config that write_tiny_model sets.
TINY_CONFIG = {
    "vocab_size": 51,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 2,
}


class TinyModelTests(unittest.TestCase):
    def test_config_overrides(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        # The model without overrides is written second, so that overrides that
        # stay behind for the next model are found too.
        for name, overrides, layers, rule in (
            (
                "one layer",
                {"num_hidden_layers": 1},
                {"0"},
                "write_tiny_model must pass its overrides to the model's config",
            ),
            (
                "default",
                {},
                {"0", "1"},
                (
                    "without overrides, write_tiny_model must write the model it "
                    "always wrote, also after a model with overrides"
                ),
            ),
        ):
            directory = root / name
            directory.mkdir()
            write_tiny_model(directory, **overrides)
            model = directory / "tiny-model"
            config = json.loads((model / "config.json").read_text(encoding="utf-8"))
            saved_layers = {
                key.split(".")[2]
                for key in load_file(model / "model.safetensors")
                if key.startswith("model.layers.")
            }

            with self.subTest(name):
                self.assertEqual(
                    {key: config[key] for key in TINY_CONFIG},
                    TINY_CONFIG | overrides,
                    rule,
                )
                self.assertEqual(saved_layers, layers, f"{rule}, and build it so")


if __name__ == "__main__":
    unittest.main()
