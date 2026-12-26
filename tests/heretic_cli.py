# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# What the tests that run the real heretic CLI share, and the way to build
# Settings in-process without reading the surroundings of the test run.

import contextlib
import os
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

T = TypeVar("T")

# The installed console script: the tests run the real CLI in a subprocess.
HERETIC = Path(sysconfig.get_path("scripts")) / "heretic"

# run_unit_tests.py runs several test files at a time. In this variable, it names
# a folder with one file per heretic process that may run at a time, in all of
# them together: each takes hundreds of megabytes of memory.
SLOTS_VARIABLE = "UNIT_TEST_HERETIC_SLOTS"

# How many seconds a run that is stopped gets to end after SIGTERM, before it is
# killed.
STOP_GRACE = 5


def heretic_environment(
    variables: Mapping[str, str] = os.environ, hub_home: Path | None = None
) -> dict[str, str]:
    """
    Returns the environment in which the tests run heretic: the given variables
    without heretic's settings, Hugging Face's configuration and what changes
    the output or the Python that runs, plus what makes the runs repeatable.
    Heretic runs offline, unless a new Hugging Face home `hub_home` is given:
    then it reads from the real Hub, without an access token.
    """

    environment = {
        name: value
        for name, value in variables.items()
        # Heretic reads its variables whatever their case.
        if not name.upper().startswith(("HERETIC_", "HF_", "HUGGING"))
        and name.upper() not in {"FORCE_COLOR", "PY_COLORS", "PYTHONHOME", "PYTHONPATH"}
    }
    # Keeps Rich from wrapping or coloring the messages that the tests check.
    environment["COLUMNS"] = "200"
    environment["TTY_COMPATIBLE"] = "0"

    if hub_home is None:
        # The model and the prompts are local: nothing may be downloaded,
        # and no real access token may be used.
        environment["HF_HUB_OFFLINE"] = "1"
        environment["HF_TOKEN"] = "not-a-real-token"
    else:
        # A new home holds no stored token, so heretic calls the Hub anonymously.
        environment["HF_HOME"] = str(hub_home)
        # The Hub's notes to anonymous callers would land in the middle of
        # heretic's lines.
        environment["HF_HUB_VERBOSITY"] = "error"

    # One thread is enough for the tiny model. With more, the runs that are
    # started at the same time slow each other down.
    environment["OMP_NUM_THREADS"] = "1"
    # lm-eval computes the standard error of a perplexity in a pool of processes,
    # which it ends with SIGTERM as soon as their work is done. Under coverage with
    # sigterm = true, every process of the pool catches SIGTERM, and a process that
    # has not yet run since its fork loses the signal: CPython drops the signals
    # that arrive before it has set up the new process. The pool then waits for it
    # forever, and so does heretic. Without the pool, lm-eval computes the same
    # values in heretic's own process.
    environment["DISABLE_MULTIPROC"] = "1"
    return environment


@contextlib.contextmanager
def heretic_slot() -> Iterator[None]:
    """
    Holds one of the slots for a heretic process, after waiting for a free one.
    Without the variable that names their folder, there is no limit.
    """

    folder = os.environ.get(SLOTS_VARIABLE)

    if folder is None:
        yield
        return

    # Only where run_unit_tests.py runs: Windows does not have this module.
    import fcntl

    while True:
        for slot in Path(folder).iterdir():
            # The lock ends with the file, also if the test process is stopped.
            with open(slot, "rb") as file:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue

                yield
                return

        time.sleep(0.1)


def kill_group(process: subprocess.Popen[str]) -> None:
    """
    Kills heretic, unless it has ended, and the processes it started, which share
    its process group: also those that would keep its output open, such as the
    workers of a process pool.
    """

    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def run_heretic(
    directory: Path,
    arguments: tuple[str, ...],
    files: Mapping[str, str],
    keys: str,
    stop: Callable[[str], bool] = lambda output: False,
    timeout: float = 600,
    environment: Mapping[str, str] = {},
    hub: bool = False,
) -> subprocess.CompletedProcess[str]:
    """
    Runs heretic in a new directory containing the given files, typing the given
    keys, and returns its output. Heretic is stopped as soon as `stop` is true
    for its output so far: with SIGTERM, then SIGKILL if it has not ended after
    STOP_GRACE seconds. If it runs longer than `timeout` seconds, it is killed
    then, and TimeoutExpired is raised with its output so far. Once heretic is
    stopped or killed, so are the processes it started. The variables in
    `environment` are added to those of heretic_environment(). With `hub`, it
    reads from the real Hub, with its Hugging Face home in the directory.
    """

    directory.mkdir()

    for name, content in files.items():
        (directory / name).parent.mkdir(exist_ok=True)
        (directory / name).write_text(content, encoding="utf-8")

    timed_out = threading.Event()

    def kill() -> None:
        timed_out.set()
        kill_group(process)

    timer = threading.Timer(timeout, kill)

    try:
        # The slot is held until heretic has ended.
        with (
            heretic_slot(),
            subprocess.Popen(
                [HERETIC, *arguments],
                cwd=directory,
                env=heretic_environment(
                    hub_home=directory / "huggingface" if hub else None
                )
                | dict(environment),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                # A process group of its own, which kill_group() kills.
                start_new_session=True,
            ) as process,
        ):
            assert process.stdin is not None and process.stdout is not None
            timer.start()
            process.stdin.write(keys)
            process.stdin.close()
            output = ""
            ended = False

            try:
                for line in process.stdout:
                    output += line

                    if stop(output):
                        # Heretic doesn't catch SIGTERM, so it ends as it would
                        # with SIGKILL, but coverage, which does, saves what the
                        # run executed first.
                        process.terminate()

                        with contextlib.suppress(subprocess.TimeoutExpired):
                            process.wait(STOP_GRACE)

                        break
                else:
                    ended = True
            finally:
                # Also after an error, such as a stop condition that fails.
                if not ended:
                    kill_group(process)
    finally:
        # Only once heretic has ended, because it might not end after `stop`
        # either, and also after an error, or the timer keeps the test process
        # alive until it runs out.
        timer.cancel()

    if timed_out.is_set():
        raise subprocess.TimeoutExpired(process.args, timeout, output)

    return subprocess.CompletedProcess(process.args, process.returncode, output)


def start_runs(
    test_class: type[unittest.TestCase],
    runs: Mapping[str, Callable[[], T]],
    then: Mapping[str, tuple[str, Callable[[T], T]]] = {},
) -> dict[str, Future[T]]:
    """
    Starts the given runs from setUpClass, four at a time, in a pool that is shut
    down after the tests of the class, and returns their futures by name. A run
    in `then` names a run whose result it needs: it waits for that run and is
    called with its result. The run it names must come before it.
    """

    pool = test_class.enterClassContext(ThreadPoolExecutor(max_workers=4))
    futures = {name: pool.submit(run) for name, run in runs.items()}

    for name, (before, run) in then.items():
        futures[name] = pool.submit(
            lambda before, run: run(before.result()), futures[before], run
        )

    return futures


def run_result(
    test: unittest.TestCase,
    run: Future[subprocess.CompletedProcess[str]],
    rule: str,
) -> subprocess.CompletedProcess[str]:
    """
    Returns the result of a run, or fails with the rule that the run proves and
    the output so far if the run did not end in time.
    """

    try:
        return run.result()
    except subprocess.TimeoutExpired as error:
        test.fail(f"{rule}, instead of running forever\n\n{error}\n\n{error.output}")


def check_run(
    test: unittest.TestCase,
    run: Future[subprocess.CompletedProcess[str]],
    rule: str,
    status: int,
    message: str,
) -> None:
    """
    Checks that a run ended with the given exit status and printed what matches
    the regular expression `message`, without a traceback. Every failure names
    the rule that the run proves.
    """

    result = run_result(test, run, rule)
    test.assertEqual(result.returncode, status, f"{rule}\n\n{result.stdout}")
    test.assertRegex(result.stdout, message, f"{rule}, and report what happened")
    test.assertNotIn("Traceback", result.stdout, f"{rule}, without crashing")


@contextlib.contextmanager
def isolated_settings_sources(
    files: Mapping[str, str] = {},
    argv: Sequence[str] = ("heretic",),
    environment: Mapping[str, str] = {},
) -> Iterator[None]:
    """
    Lets Settings be built in-process from the given sources only: a new working
    directory holding the given files, the given HERETIC_* variables instead of
    those of the test run, and the given command line.
    """

    with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
        for name, content in files.items():
            Path(directory, name).write_text(content, encoding="utf-8")

        variables = {
            name: value
            for name, value in os.environ.items()
            # Heretic reads its variables whatever their case.
            if not name.upper().startswith("HERETIC_")
        }

        with (
            patch.dict(os.environ, variables | dict(environment), clear=True),
            patch.object(sys, "argv", list(argv)),
        ):
            yield
