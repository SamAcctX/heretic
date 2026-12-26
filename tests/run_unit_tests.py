# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Runs the unit tests like
#
#     python -m unittest discover -s tests -p 'test_*.py'
#
# but each test file in a process of its own, several at a time, and stops a file
# that takes too long. This is how the CI runs them. Each file is run exactly as
# when it is run alone:
#
#     python -m unittest discover -v -s tests -p test_config.py
#
# With --json FILE, it writes the results to that file as well, for ci_summary.py:
# for each file, its verdict, counts, exit status and seconds, and the outcomes
# that it recorded itself (RUN_FILE below), or null if it ended before its tests
# had run.
#
# It needs a POSIX system, for the process groups and the file locks. If it is
# stopped itself, it does not stop the test files. After Ctrl-C, it still runs
# those that are left, and then ends without a report. When it is killed, those
# that are running go on without a time limit.

import argparse
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NamedTuple

from heretic_cli import SLOTS_VARIABLE

# The end of unittest's output: the number of tests it ran and, unless they all
# passed, the numbers of failures and errors.
SUMMARY = re.compile(
    r"^Ran (\d+) tests? in .*\n\n"
    r"(?:FAILED \((?:failures=(\d+))?(?:, )?(?:errors=(\d+))?)?",
    re.MULTILINE,
)

# The colours of unittest's output, which Python 3.14 and later print also into
# a pipe if FORCE_COLOR or PYTHON_COLORS asks for them.
COLOURS = re.compile(r"\x1b\[[\d;]*m")

# Runs a test file as python -m unittest does, with the arguments that follow the
# first, and writes the outcomes of its tests to the file that the first names: how
# many passed, and for each that failed or ended in an error, its name and the first
# line of its message. A subtest that fails counts as one, and a test that passes
# although it is expected to fail as a failure.
RUN_FILE = """
import json
import os
import sys
import unittest

outcomes = {"passed": 0, "failed": [], "errors": []}


def record(kind, test, error):
    message = str(error[1]).strip().partition("\\n")[0]
    name = error[0].__name__
    outcomes[kind].append([test.id(), f"{name}: {message}" if message else name])


class Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        outcomes["passed"] += 1

    def addFailure(self, test, error):
        super().addFailure(test, error)
        record("failed", test, error)

    def addError(self, test, error):
        super().addError(test, error)
        record("errors", test, error)

    def addSubTest(self, test, subtest, error):
        super().addSubTest(test, subtest, error)

        if error is not None:
            failed = issubclass(error[0], test.failureException)
            record("failed" if failed else "errors", subtest, error)

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        outcomes["failed"].append([test.id(), "passed, but is expected to fail"])

    def stopTestRun(self):
        super().stopTestRun()

        with open(path, "w", encoding="utf-8") as file:
            json.dump(outcomes, file)


class Runner(unittest.TextTestRunner):
    resultclass = Result


path = sys.argv.pop(1)
# What python -m unittest has in them.
sys.argv[0] = "python -m unittest"
sys.path[0] = os.getcwd()
unittest.main(module=None, testRunner=Runner)
"""


class Result(NamedTuple):
    file: str
    verdict: str
    tests: int
    failures: int
    errors: int
    status: int
    seconds: float
    output: str
    outcomes: dict[str, Any] | None

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def line(self) -> str:
        return (
            f"{self.verdict:<7} {self.file}: {self.tests} tests, "
            f"{self.failures} failures, {self.errors} errors, "
            f"exit status {self.status}, {self.seconds:.1f} s"
        )


def run_file(
    file: Path,
    directory: Path,
    environment: dict[str, str],
    time_limit: float,
    outcomes: Path,
) -> Result:
    record = outcomes / f"{file.name}.json"
    started = time.monotonic()
    process = subprocess.Popen(
        [
            # With the name of each test before it runs: that is how the output
            # of a file that was stopped shows which test did not end.
            *(sys.executable, "-c", RUN_FILE, record, "discover", "-v"),
            *("-s", directory, "-p", file.name),
        ],
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # Text, also if not all of it can be decoded.
        errors="replace",
        # A process group of its own, so that the file can be stopped together
        # with the processes that it started.
        start_new_session=True,
    )

    try:
        output, _ = process.communicate(timeout=time_limit)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        timed_out = True

    # A test can print the summary of a unittest run that it started itself.
    # The file's own summary is the last one.
    summaries = SUMMARY.findall(COLOURS.sub("", output))
    tests, failures, errors = (
        int(number or 0) for number in (summaries or [("", "", "")])[-1]
    )

    try:
        recorded = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # It ended before its tests had run, or was stopped.
        recorded = None

    if timed_out:
        verdict = "TIMEOUT"
    # A file in a folder without __init__.py is not found by unittest, which then
    # runs no test, and before Python 3.12 exits with status 0.
    elif process.returncode != 0 or tests == 0:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    return Result(
        str(file.relative_to(directory.parent)),
        verdict,
        tests,
        failures,
        errors,
        process.returncode,
        time.monotonic() - started,
        output,
        recorded,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Runs each unit test file in a process of its own, several at a time."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(__file__).parent,
        help="the folder of the test files (default: the folder of this script)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count(),
        help=(
            "how many test files run at a time, and how many heretic processes "
            "all of them together (default: the number of CPU cores)"
        ),
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=1200,
        help="the seconds after which a test file is stopped (default: %(default)s)",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="NAME",
        help="the name of a test file not to run; can be given more than once",
    )
    parser.add_argument(
        "--json",
        type=Path,
        metavar="FILE",
        help="a file to write the results to as well, as JSON",
    )
    arguments = parser.parse_args()

    if arguments.jobs < 1:
        parser.error("argument --jobs: must be at least 1")

    # Not a number is refused as well. The wait for a test file cannot take
    # infinity, or more than about 24 days.
    if not 0 < arguments.time_limit <= 86400:
        parser.error("argument --time-limit: must be above 0 and at most 86400")

    directory = arguments.directory.resolve()
    # The files that start processes take the longest: they go first, the
    # largest first, so that the short ones fill the gaps at the end.
    files = sorted(
        directory.rglob("test_*.py"),
        key=lambda file: (
            not re.search(b"run_heretic|subprocess", file.read_bytes()),
            -file.stat().st_size,
            file,
        ),
    )
    names = [file.name for file in files]
    # unittest selects a file by its name alone, so files of the same name could
    # not be run without each other.
    same_name = [
        str(file.relative_to(directory)) for file in files if names.count(file.name) > 1
    ]

    if not files:
        sys.exit(f"No test file (test_*.py) was found in {directory}.")

    if same_name:
        sys.exit(
            "Test files in different folders have the same name: "
            + ", ".join(same_name)
        )

    for name in arguments.exclude:
        if name not in names:
            parser.error(f"argument --exclude: no test file is named {name}")

    files = [file for file in files if file.name not in arguments.exclude]

    # A run that runs nothing would pass.
    if not files:
        sys.exit(f"Every test file in {directory} is excluded.")

    if arguments.json:
        try:
            # Whether it can be written, before a test runs. It is not emptied, so
            # a run that is stopped leaves what it held.
            arguments.json.open("a", encoding="utf-8").close()
        except OSError as error:
            parser.error(f"argument --json: {error}")

    results = []

    with (
        tempfile.TemporaryDirectory() as slots,
        tempfile.TemporaryDirectory() as outcomes,
        ThreadPoolExecutor(max_workers=arguments.jobs) as pool,
    ):
        for number in range(arguments.jobs):
            Path(slots, str(number)).touch()

        environment = os.environ | {SLOTS_VARIABLE: slots}

        for run in as_completed(
            [
                pool.submit(
                    run_file,
                    file,
                    directory,
                    environment,
                    arguments.time_limit,
                    Path(outcomes),
                )
                for file in files
            ]
        ):
            results.append(run.result())
            # A file that hangs shows as the one that is not reported.
            print(results[-1].line(), flush=True)

    # The files that did not pass come last, where a log is read first.
    results.sort(key=lambda result: (not result.passed, result.file))
    failed = [result for result in results if not result.passed]

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                [
                    {
                        key: value
                        for key, value in result._asdict().items()
                        if key != "output"
                    }
                    for result in results
                ],
                indent=1,
            ),
            encoding="utf-8",
        )

    # What the files printed can contain workflow commands of its own.
    token = secrets.token_hex()

    for result in results:
        if result.passed:
            print(f"::group::{result.line()}")
        else:
            print(f"::error file={result.file},title=Unit tests::{result.line()}")

        print(f"::stop-commands::{token}")
        print(result.output.rstrip("\n"))
        print(f"::{token}::")

        if result.passed:
            print("::endgroup::")

    for result in results:
        print(result.line())

    for result in failed:
        print(
            "To run it alone: "
            + shlex.join(
                [
                    *("python", "-m", "unittest", "discover", "-v"),
                    *("-s", os.path.relpath(directory), "-p", Path(result.file).name),
                ]
            )
        )

    print(f"{len(failed)} of {len(results)} unit test files failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
