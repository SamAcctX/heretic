# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of run_unit_tests.py, which runs the unit test files several at a time,
# and of the slots with which heretic_cli.py keeps the heretic processes of all
# those files within a limit. The real runner is run on folders of small test
# files that import nothing heavy, and the slots are tested with the real heretic.

import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import psutil
from heretic_cli import SLOTS_VARIABLE, heretic_slot, run_heretic

TESTS = Path(__file__).parent
RUNNER = TESTS / "run_unit_tests.py"

# What unittest does when it ran no test: before Python 3.12, it reports success.
NO_TESTS_STATUS = 5 if sys.version_info >= (3, 12) else 0
NO_TESTS_END = "NO TESTS RAN" if sys.version_info >= (3, 12) else "OK"
# Python 3.12 exits with the status for "no test ran" also after an error in
# setUpClass.
NO_TESTS_ERROR_STATUS = 5 if sys.version_info[:2] == (3, 12) else 1

# How every test file of the fixtures starts: its first line of output says how
# many slots for heretic processes the runner offers, and whether the file has
# the environment of the run of the runner.
HEADER = f"""\
import os
import sys
import time
import unittest
from pathlib import Path

print(
    "output of",
    Path(__file__).name,
    "with",
    len(os.listdir(os.environ[{SLOTS_VARIABLE!r}])),
    "slots, FROM_THE_TEST_RUN:",
    os.environ.get("FROM_THE_TEST_RUN"),
    flush=True,
)
"""

TWO_TESTS = """
class Tests(unittest.TestCase):
    def test_one(self):
        self.assertEqual(sys.stdin.read(), "", "standard input must be empty")

    def test_two(self):
        pass
"""

TWO_TESTS_PASSED = (
    r"(?:test_\w+ \(\S+\) \.\.\. ok\n){2}\n-{70}\nRan 2 tests in Ss\n\nOK"
)

# What colours unittest's output on Python 3.14 and later.
COLOUR_VARIABLES = ("FORCE_COLOR", "PYTHON_COLORS", "NO_COLOR")


class Kind(NamedTuple):
    """
    A kind of test file: its source, what the runner has to say about it, and a
    regular expression for all that it prints, in which HEADER stands for its
    first line and Ss for a number of seconds.
    """

    source: str
    verdict: str
    counts: str
    output: str


PASSING = Kind(
    HEADER + TWO_TESTS,
    "PASS",
    "2 tests, 0 failures, 0 errors, exit status 0",
    rf"HEADER\n{TWO_TESTS_PASSED}",
)

ONE_TEST = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    def test_one(self):
        pass
""",
    "PASS",
    "1 tests, 0 failures, 0 errors, exit status 0",
    r"HEADER\ntest_one \(\S+\) \.\.\. ok\n\n-{70}\nRan 1 test in Ss\n\nOK",
)

# The counts differ from each other and from those of the other kinds.
FAILING = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    def test_1_error(self):
        raise RuntimeError("first error")

    def test_2_error(self):
        raise RuntimeError("second error")

    def test_3_error(self):
        raise RuntimeError("third error")

    def test_4_failure(self):
        self.fail("first failure")

    def test_5_failure(self):
        self.fail("second failure")

    def test_6_passes(self):
        pass

    def test_7_passes(self):
        pass
""",
    "FAIL",
    "7 tests, 2 failures, 3 errors, exit status 1",
    r"HEADER\n(?:test_\d_error \(\S+\) \.\.\. ERROR\n){3}"
    r"(?:test_\d_failure \(\S+\) \.\.\. FAIL\n){2}"
    r"(?:test_\d_passes \(\S+\) \.\.\. ok\n){2}\n={70}\n"
    r"ERROR: test_1_error (?s:.*)\n-{70}\n"
    r"Ran 7 tests in Ss\n\nFAILED \(failures=2, errors=3\)",
)

# Files whose only failure is a subtest that fails, or a test that passes
# although it is expected to fail.
SUBTEST_FAILURE = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    def test_subtests(self):
        for number in range(3):
            with self.subTest(number=number):
                self.assertNotEqual(number, 1, "one is wrong")

    def test_two(self):
        pass
""",
    "FAIL",
    "2 tests, 1 failures, 0 errors, exit status 1",
    r"HEADER\ntest_subtests \(\S+\) \.\.\. \n"
    r"  test_subtests \(\S+\) \(number=1\) \.\.\. FAIL\n"
    r"test_two \(\S+\) \.\.\. ok\n\n={70}\n"
    r"FAIL: test_subtests \(\S+\) \(number=1\)\n(?s:.*)\n"
    r"AssertionError: 1 == 1 : one is wrong\n\n-{70}\n"
    r"Ran 2 tests in Ss\n\nFAILED \(failures=1\)",
)

UNEXPECTED_SUCCESS = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    @unittest.expectedFailure
    def test_passes(self):
        pass

    def test_two(self):
        pass
""",
    "FAIL",
    "2 tests, 0 failures, 0 errors, exit status 1",
    r"HEADER\ntest_passes \(\S+\) \.\.\. unexpected success\n"
    r"test_two \(\S+\) \.\.\. ok\n\n={70}\n"
    r"UNEXPECTED SUCCESS: test_passes \(\S+\)\n-{70}\n"
    r"Ran 2 tests in Ss\n\nFAILED \(unexpected successes=1\)",
)

# A test that fails with the output of another unittest run in its message, as
# the tests of this file do.
QUOTING = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    def test_quotes_another_run(self):
        self.fail(
            "another run printed:\\n"
            "Ran 99 tests in 0.5s\\n\\nFAILED (failures=98, errors=97)"
        )
""",
    "FAIL",
    "1 tests, 1 failures, 0 errors, exit status 1",
    r"HEADER\ntest_quotes_another_run \(\S+\) \.\.\. FAIL\n\n={70}\n"
    r"FAIL: test_quotes_another_run (?s:.*)\n"
    r"Ran 99 tests in Ss\n\nFAILED \(failures=98, errors=97\)\n\n-{70}\n"
    r"Ran 1 test in Ss\n\nFAILED \(failures=1\)",
)

IMPORT_ERROR = Kind(
    HEADER + "\nimport a_module_that_does_not_exist\n",
    "FAIL",
    "1 tests, 0 failures, 1 errors, exit status 1",
    r"HEADER\n\S+ \(unittest\.loader\._FailedTest\.\S+\) \.\.\. ERROR\n\n={70}\n"
    r"ERROR: \S+ \(unittest\.loader\._FailedTest\.\S+\)\n(?s:.*)\n"
    r"ModuleNotFoundError: No module named 'a_module_that_does_not_exist'\n\n\n"
    r"-{70}\nRan 1 test in Ss\n\nFAILED \(errors=1\)",
)

# What a class that shares its runs of heretic does when one cannot start.
SET_UP_CLASS_ERROR = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raise RuntimeError("the shared runs could not start")

    def test_one(self):
        pass

    def test_two(self):
        pass
""",
    "FAIL",
    f"0 tests, 0 failures, 1 errors, exit status {NO_TESTS_ERROR_STATUS}",
    r"HEADER\nsetUpClass \(\S+\) \.\.\. ERROR\n\n={70}\n"
    r"ERROR: setUpClass \((?s:.*)\n"
    r"RuntimeError: the shared runs could not start\n\n-{70}\n"
    r"Ran 0 tests in Ss\n\nFAILED \(errors=1\)",
)

NO_TESTS = Kind(
    HEADER,
    "FAIL",
    f"0 tests, 0 failures, 0 errors, exit status {NO_TESTS_STATUS}",
    rf"HEADER\n\n-{{70}}\nRan 0 tests in Ss\n\n{NO_TESTS_END}",
)

# A file that passes, but in a folder without __init__.py, where unittest does
# not look for it.
UNREACHABLE = Kind(
    PASSING.source,
    "FAIL",
    NO_TESTS.counts,
    rf"\n-{{70}}\nRan 0 tests in Ss\n\n{NO_TESTS_END}",
)

# On every Python version, what unittest does before Python 3.12 when it ran no
# test: the process ends with status 0.
SILENT_EXIT = Kind(
    HEADER + "\nos._exit(0)\n",
    "FAIL",
    "0 tests, 0 failures, 0 errors, exit status 0",
    "HEADER",
)

# Tests that pass in a process that then fails, as when it crashes at its end.
FAILING_EXIT = Kind(
    HEADER + "\nimport atexit\n\natexit.register(os._exit, 3)\n" + TWO_TESTS,
    "FAIL",
    "2 tests, 0 failures, 0 errors, exit status 3",
    PASSING.output,
)

# Tests that pass in a process that a signal then ends, as when it crashes or is
# killed at its end.
KILLED_AT_EXIT = Kind(
    HEADER
    + "\nimport atexit\nimport signal\n\n"
    + "atexit.register(os.kill, os.getpid(), signal.SIGTERM)\n"
    + TWO_TESTS,
    "FAIL",
    "2 tests, 0 failures, 0 errors, exit status -15",
    PASSING.output,
)

# A test that takes ten minutes, after starting a process of its own.
HANGING = Kind(
    HEADER
    + """
import subprocess


class Tests(unittest.TestCase):
    def test_hangs(self):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        Path(__file__).with_suffix(".pid").write_text(f"{os.getpid()} {child.pid}")
        print("started a process, and hangs", flush=True)
        time.sleep(600)
""",
    "TIMEOUT",
    "0 tests, 0 failures, 0 errors, exit status -9",
    # The name of the test that did not end.
    r"HEADER\ntest_hangs \(test_\d_hangs\.Tests\.test_hangs\) \.\.\. "
    r"started a process, and hangs",
)

# Output that is not UTF-8.
UNDECODABLE = Kind(
    HEADER
    + '\nsys.stdout.buffer.write(b"caf\\xe9\\n")\nsys.stdout.flush()\n'
    + TWO_TESTS,
    PASSING.verdict,
    PASSING.counts,
    rf"HEADER\ncaf\ufffd\n{TWO_TESTS_PASSED}",
)

# A file that starts processes, and takes longer than the files after it.
SLOW_SUBPROCESS = Kind(
    HEADER
    + """
import subprocess


class Tests(unittest.TestCase):
    def test_slow(self):
        time.sleep(0.3)

    def test_two(self):
        pass
"""
    + "#" * 2000,
    PASSING.verdict,
    PASSING.counts,
    PASSING.output,
)

SMALL_RUN_HERETIC = Kind(
    HEADER + "\n# A file that calls run_heretic.\n" + TWO_TESTS,
    PASSING.verdict,
    PASSING.counts,
    PASSING.output,
)

# Larger than every other file, without starting a process.
LARGE = Kind(
    PASSING.source + "#" * 4000,
    PASSING.verdict,
    PASSING.counts,
    PASSING.output,
)

# A file that passes only if the runner has printed the line of the file that
# ran before it, while other files are still running.
WATCHING = Kind(
    HEADER
    + """
class Tests(unittest.TestCase):
    def test_line_of_the_file_that_has_ended(self):
        printed = Path(os.environ["RUNNER_OUTPUT"])
        deadline = time.monotonic() + 3

        while "PASS    tests/test_2_large.py: " not in printed.read_text():
            self.assertLess(time.monotonic(), deadline, "the line is not printed")
            time.sleep(0.01)

    def test_two(self):
        pass
""",
    PASSING.verdict,
    PASSING.counts,
    PASSING.output,
)


def partner(name: str) -> Kind:
    """
    Returns a test file that passes only if it holds a slot of the runner while
    the file of the given name holds one.
    """

    return Kind(
        HEADER
        + f"""
sys.path.insert(0, {str(TESTS)!r})

from heretic_cli import heretic_slot


class Tests(unittest.TestCase):
    def test_runs_while_its_partner_runs(self):
        partner = Path(__file__).with_name({name + ".has_a_slot"!r})
        deadline = time.monotonic() + 20

        with heretic_slot():
            Path(__file__).with_suffix(".has_a_slot").touch()

            while not partner.exists():
                self.assertLess(time.monotonic(), deadline, "the partner never ran")
                time.sleep(0.01)

        print("ran while its partner ran", flush=True)

    def test_two(self):
        pass
""",
        PASSING.verdict,
        PASSING.counts,
        r"HEADER\ntest_runs_while_its_partner_runs \(\S+\) \.\.\. "
        r"ran while its partner ran\nok\ntest_two \(\S+\) \.\.\. ok\n\n-{70}\n"
        r"Ran 2 tests in Ss\n\nOK",
    )


class Run(NamedTuple):
    """
    A run of the runner: its arguments, the test files of its folder by their
    path in it, the empty files that the folder holds as well, whether the
    runner is started from that folder, and the variables that its environment
    has in addition.
    """

    arguments: tuple[str, ...]
    files: dict[str, Kind]
    empty_files: tuple[str, ...] = ()
    from_the_tests_folder: bool = False
    variables: Mapping[str, str] = {}

    @property
    def jobs(self) -> int | None:
        return int(self.arguments[1]) if self.arguments else os.cpu_count()

    def expected_files(self) -> list[str]:
        """
        Returns the test files in the order of the report: those that pass, then
        the others, each by their path.
        """

        return sorted(
            self.files, key=lambda file: (self.files[file].verdict != "PASS", file)
        )

    def expected_line(self, file: str) -> str:
        kind = self.files[file]
        return f"{kind.verdict:<7} tests/{file}: {kind.counts}, S s"

    def failed(self) -> list[str]:
        return [
            file for file in self.expected_files() if self.files[file].verdict != "PASS"
        ]


def with_two(kind: Kind) -> Run:
    """
    Returns a run on two files of the given kind and two that pass, in a folder
    whose listing by name mixes them.
    """

    return Run(
        ("--jobs", "2", "--time-limit", "60"),
        {
            "test_1_of_the_kind.py": kind,
            "test_2_passes.py": PASSING,
            "test_3_of_the_kind.py": kind,
            "test_4_passes.py": PASSING,
        },
    )


# The seconds after which the runner stops the files that hang.
TIME_LIMIT = 5

RUNS = {
    # The first, because it takes the longest. Its third job runs the file that
    # passes, and then the one that looks for its line, next to the two that hang.
    "hanging": Run(
        ("--jobs", "3", "--time-limit", str(TIME_LIMIT)),
        {
            "test_1_hangs.py": HANGING,
            "test_2_large.py": LARGE,
            "test_3_hangs.py": HANGING,
            "test_4_watches.py": WATCHING,
        },
    ),
    "passing": Run(
        ("--jobs", "2", "--time-limit", "30"),
        {
            "test_partner_1.py": partner("test_partner_2"),
            "test_partner_2.py": partner("test_partner_1"),
            "package/test_in_a_package.py": UNDECODABLE,
        },
        ("package/__init__.py",),
    ),
    # Without arguments: the runner is run from a copy in the folder of the
    # test files.
    "defaults": Run((), {"test_passes.py": ONE_TEST}),
    # One file at a time. They start in this order: those that start processes,
    # then the others, in both groups the largest first, and those of the same
    # size by their path.
    "order": Run(
        ("--jobs", "1", "--time-limit", "60"),
        {
            "test_9_slow_subprocess.py": SLOW_SUBPROCESS,
            "test_8_small_run_heretic.py": SMALL_RUN_HERETIC,
            "test_7_large.py": LARGE,
            "package/test_6_same_size.py": PASSING,
            "test_1_same_size.py": PASSING,
            "test_2_same_size.py": PASSING,
            "test_3_same_size.py": PASSING,
            "test_4_same_size.py": PASSING,
            "test_5_same_size.py": PASSING,
        },
        ("package/__init__.py",),
    ),
    # On Python 3.14 and later, unittest prints it in colour.
    "failing": with_two(FAILING)._replace(variables={"FORCE_COLOR": "1"}),
    "subtest failure": with_two(SUBTEST_FAILURE),
    "unexpected success": with_two(UNEXPECTED_SUCCESS),
    "quoting": with_two(QUOTING),
    "import error": with_two(IMPORT_ERROR)._replace(from_the_tests_folder=True),
    "setUpClass error": with_two(SET_UP_CLASS_ERROR),
    "no tests": with_two(NO_TESTS),
    "silent exit": with_two(SILENT_EXIT),
    "failing exit": with_two(FAILING_EXIT),
    # A single file that does not pass, with the longest time limit.
    "killed at exit": Run(
        ("--jobs", "2", "--time-limit", "86400"),
        {
            "test_1_passes.py": PASSING,
            "test_2_killed_at_exit.py": KILLED_AT_EXIT,
            "test_3_passes.py": PASSING,
            "test_4_passes.py": PASSING,
        },
    ),
    "unreachable": Run(
        ("--jobs", "2", "--time-limit", "60"),
        {
            "folder/test_1_unreachable.py": UNREACHABLE,
            "test_2_passes.py": PASSING,
            "package/folder/test_3_unreachable.py": UNREACHABLE,
            "test_4_passes.py": PASSING,
        },
        ("package/__init__.py",),
    ),
    # The excluded files are empty, so each would fail if it ran: it runs no test.
    "excluding": Run(
        (
            *("--jobs", "2", "--time-limit", "60"),
            *("--exclude", "test_2_excluded.py", "--exclude", "test_4_excluded.py"),
        ),
        {"test_1_passes.py": PASSING, "test_3_passes.py": PASSING},
        ("test_2_excluded.py", "package/__init__.py", "package/test_4_excluded.py"),
    ),
}

# Runs that must end before a test file is run: the arguments, the test files of
# the folder, the exit status, and what standard error must say.
REFUSED_RUNS = {
    "same names": (
        (),
        (
            "test_same.py",
            "package/test_same.py",
            "test_twin.py",
            "folder/test_twin.py",
            "test_unique.py",
        ),
        1,
        (
            r"\ATest files in different folders have the same name: "
            r"folder/test_twin\.py, package/test_same\.py, test_same\.py, "
            r"test_twin\.py\n\Z"
        ),
    ),
    "no test file": (
        (),
        ("tests.py", "my_test_config.py", "test_config.txt"),
        1,
        r"\ANo test file \(test_\*\.py\) was found in \S+/no test file/project/tests\.\n\Z",
    ),
    "no folder": (
        (),
        (),
        1,
        r"\ANo test file \(test_\*\.py\) was found in \S+/no folder/project/tests\.\n\Z",
    ),
    "excluded name of no file": (
        ("--exclude", "test_passes.py", "--exclude", "test_missing.py"),
        ("test_passes.py", "test_also_passes.py"),
        2,
        r"error: argument --exclude: no test file is named test_missing\.py\n\Z",
    ),
    "every file excluded": (
        ("--exclude", "test_passes.py", "--exclude", "test_in_a_package.py"),
        ("test_passes.py", "package/test_in_a_package.py"),
        1,
        r"\AEvery test file in \S+/every file excluded/project/tests is excluded\.\n\Z",
    ),
    "jobs 0": (
        ("--jobs", "0"),
        ("test_passes.py",),
        2,
        r"error: argument --jobs: must be at least 1\n\Z",
    ),
    "jobs -1": (
        ("--jobs", "-1"),
        ("test_passes.py",),
        2,
        r"error: argument --jobs: must be at least 1\n\Z",
    ),
    "jobs not a number": (
        ("--jobs", "two"),
        ("test_passes.py",),
        2,
        r"error: argument --jobs: invalid int value: 'two'\n\Z",
    ),
    **{
        f"time limit {limit}": (
            ("--time-limit", limit),
            ("test_passes.py",),
            2,
            r"error: argument --time-limit: must be above 0 and at most 86400\n\Z",
        )
        for limit in ("0", "-1", "nan", "inf", "86400.1")
    },
}


class Ran(NamedTuple):
    """
    What a run of the runner returned, what it wrote to its standard output and
    standard error, and its seconds.
    """

    returncode: int
    stdout: str
    stderr: str
    seconds: float


def run_runner(
    folder: Path,
    directory: Path,
    environment: Mapping[str, str],
    *arguments: str | Path,
) -> Ran:
    """
    Runs Python with the given arguments from the given directory, with the given
    environment and text on its standard input, and writes its output to files.
    """

    with (
        open(folder / "stdout", "w+", encoding="utf-8") as stdout,
        open(folder / "stderr", "w+", encoding="utf-8") as stderr,
    ):
        started = time.monotonic()
        status = subprocess.run(
            [sys.executable, *arguments],
            cwd=directory,
            env={**environment, "RUNNER_OUTPUT": stdout.name},
            input="standard input of the test run\n",
            stdout=stdout,
            stderr=stderr,
            encoding="utf-8",
            timeout=120,
            check=False,
        ).returncode
        seconds = time.monotonic() - started
        stdout.seek(0)
        stderr.seek(0)
        return Ran(status, stdout.read(), stderr.read(), seconds)


def wait_until(condition: Callable[[], bool], seconds: float) -> bool:
    """
    Waits until the condition holds, for the given seconds at most, and returns
    whether it holds.
    """

    deadline = time.monotonic() + seconds

    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)

    return condition()


def is_running(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class Report(NamedTuple):
    """
    What the runner printed, with S for seconds and TOKEN for its token: the
    lines while the files ran, the lines after that with <output> for what each
    file printed, those outputs, and the token.
    """

    progress: list[str]
    rest: list[str]
    outputs: list[str]
    token: str


class RunUnitTestsTests(unittest.TestCase):
    root: Path
    results: dict[str, Future[Ran]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # What the runner must not take from the test run: another Python first on
        # its PATH, the slots of a runner that runs this file, and colours.
        decoys = cls.root / "decoys"
        (decoys / "slots").mkdir(parents=True)

        for number in range(7):
            (decoys / "slots" / str(number)).touch()

        for name in ("python", "python3"):
            (decoys / name).write_text(
                "#!/bin/sh\necho another python, found on PATH\nexit 3\n",
                encoding="utf-8",
            )
            (decoys / name).chmod(0o755)

        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in COLOUR_VARIABLES
        } | {
            "FROM_THE_TEST_RUN": "yes",
            "PATH": f"{decoys}{os.pathsep}{os.environ['PATH']}",
            SLOTS_VARIABLE: str(decoys / "slots"),
        }
        # Two runs of the runner at a time.
        pool = cls.enterClassContext(ThreadPoolExecutor(max_workers=2))
        cls.addClassCleanup(cls.stop_left_processes)
        cls.results = {}

        for name, run in RUNS.items():
            folder = cls.root / name
            tests = folder / "project" / "tests"

            for file in run.empty_files:
                (tests / file).parent.mkdir(parents=True, exist_ok=True)
                (tests / file).touch()

            for file, kind in run.files.items():
                (tests / file).parent.mkdir(parents=True, exist_ok=True)
                (tests / file).write_text(kind.source, encoding="utf-8")

            directory = tests if run.from_the_tests_folder else folder
            arguments = (RUNNER, *run.arguments, os.path.relpath(tests, directory))

            if not run.arguments:
                shutil.copy(TESTS / "heretic_cli.py", tests)
                arguments = (shutil.copy(RUNNER, tests),)

            cls.results[name] = pool.submit(
                run_runner,
                folder,
                directory,
                {**environment, **run.variables},
                *arguments,
            )

        for name, (arguments, files, _, _) in REFUSED_RUNS.items():
            folder = cls.root / name
            folder.mkdir()

            for file in files:
                file = folder / "project" / "tests" / file
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(PASSING.source, encoding="utf-8")

            cls.results[name] = pool.submit(
                run_runner,
                folder,
                folder,
                environment,
                RUNNER,
                *arguments,
                "project/tests",
            )

        (cls.root / "help").mkdir()
        cls.results["help"] = pool.submit(
            run_runner, cls.root / "help", cls.root, environment, RUNNER, "--help"
        )

    @classmethod
    def stop_left_processes(cls) -> None:
        for file in cls.root.rglob("*.pid"):
            for pid in map(int, file.read_text().split()):
                if is_running(pid):
                    os.kill(pid, 9)

    def report(self, name: str) -> Report:
        result = self.results[name].result()
        output = re.sub(r"\x1b\[[\d;]*m", "", result.stdout)
        output = re.sub(r"\d+\.\d s$", "S s", output, flags=re.MULTILINE)
        output = re.sub(r"(Ran \d+ tests? in )\d+\.\d+s", r"\1Ss", output)
        token = re.search(r"^::stop-commands::(\w+)$", output, re.MULTILINE)

        if token is None:
            self.fail(
                "the runner must print what the files printed between "
                f"::stop-commands::<token> and ::<token>::\n\n{result.stdout}"
                f"\n\n{result.stderr}"
            )

        output = output.replace(token[1], "TOKEN")
        outputs = re.compile(
            r"^(::stop-commands::TOKEN\n)((?:.*\n)*?)(::TOKEN::)$", re.MULTILINE
        )
        lines = outputs.sub(r"\1<output>\n\3", output).splitlines()
        count = len(RUNS[name].files)

        return Report(
            lines[:count],
            lines[count:],
            [printed.removesuffix("\n") for _, printed, _ in outputs.findall(output)],
            token[1],
        )

    def test_exit_status(self) -> None:
        for name, run in RUNS.items():
            result = self.results[name].result()

            with self.subTest(name):
                self.assertEqual(
                    result.returncode,
                    1 if run.failed() else 0,
                    "the runner must exit with status 1 if a test file fails (also "
                    "only by a subtest, or by a test that passes although it is "
                    "expected to fail), errors, runs no test, ends with another "
                    "status than 0 or is stopped at the time limit, and else with "
                    "status 0"
                    f"\n\n{result.stdout}\n\n{result.stderr}",
                )

    def test_line_for_each_file_when_it_has_ended(self) -> None:
        for name, run in RUNS.items():
            with self.subTest(name):
                self.assertEqual(
                    sorted(self.report(name).progress),
                    sorted(map(run.expected_line, run.files)),
                    "the runner must first print one line for each test file, when "
                    "the file has ended, with its verdict, the tests that it ran, "
                    "its failures and errors, its exit status and its seconds",
                )

    def test_files_start_in_order_of_expected_duration(self) -> None:
        run = RUNS["order"]

        self.assertEqual(
            self.report("order").progress,
            list(map(run.expected_line, run.files)),
            "with one job, the test files must run one at a time, in this order: "
            "those that start processes first, then the others, in both groups "
            "the largest first, and those of the same size by their path",
        )

    def test_seconds_of_a_file_are_its_own(self) -> None:
        result = self.results["order"].result()
        count = len(RUNS["order"].files)
        # The last item of each line that the runner printed while the files ran.
        seconds = [
            float(line.rsplit(", ", 1)[1].removesuffix(" s"))
            for line in result.stdout.splitlines()[:count]
        ]

        self.assertLessEqual(
            sum(seconds),
            # Each is rounded to a tenth.
            result.seconds + 0.05 * count,
            "the seconds of a test file must be counted from when it starts: with "
            "one job, those of all files together cannot be more than the seconds "
            f"of the runner ({result.seconds:.2f} s here)\n\n{result.stdout}",
        )

    def test_output_of_each_file_in_one_piece(self) -> None:
        for name, run in RUNS.items():
            outputs = self.report(name).outputs
            files = run.expected_files()

            with self.subTest(name):
                self.assertEqual(
                    len(outputs),
                    len(files),
                    "the runner must print the output of every test file",
                )

            for file, output in zip(files, outputs):
                header = (
                    f"output of {Path(file).name} with {run.jobs} slots, "
                    "FROM_THE_TEST_RUN: yes"
                )
                expected = run.files[file].output.replace("HEADER", re.escape(header))

                with self.subTest(name, file=file):
                    self.assertRegex(
                        output,
                        rf"\A{expected}\Z",
                        "after the lines, the runner must print all that each test "
                        "file printed in one piece, also what was printed before "
                        "the file was stopped, with the name of the test that did "
                        "not end, the files that passed first. Each "
                        "file must run alone, with the environment of the runner, "
                        "nothing on standard input, and as many slots for heretic "
                        "processes as the runner has jobs",
                    )

    def test_passed_files_are_folded_and_the_others_reported_as_errors(self) -> None:
        for name, run in RUNS.items():
            expected = []

            for file in run.expected_files():
                line = run.expected_line(file)
                passed = file not in run.failed()
                expected += [
                    f"::group::{line}"
                    if passed
                    else f"::error file=tests/{file},title=Unit tests::{line}",
                    "::stop-commands::TOKEN",
                    "<output>",
                    "::TOKEN::",
                    *(["::endgroup::"] if passed else []),
                ]

            with self.subTest(name):
                self.assertEqual(
                    self.report(name).rest[: len(expected)],
                    expected,
                    "the runner must print the output of each test file that "
                    "passed in a group that GitHub folds, then, unfolded, the "
                    "output of each other file after an error annotation for the "
                    "file, by its path from the folder that holds the tests "
                    "folder, and stop workflow commands for every output",
                )

    def test_report_ends_with_the_lines_the_commands_and_the_count(self) -> None:
        for name, run in RUNS.items():
            failed = run.failed()
            expected = [
                *map(run.expected_line, run.expected_files()),
                *(
                    "To run it alone: python -m unittest discover -v -s "
                    f"{'.' if run.from_the_tests_folder else 'project/tests'} "
                    f"-p {Path(file).name}"
                    for file in failed
                ),
                f"{len(failed)} of {len(run.files)} unit test files failed.",
            ]

            with self.subTest(name):
                self.assertEqual(
                    self.report(name).rest[-len(expected) :],
                    expected,
                    "the runner must end with the line of every test file, the "
                    "files that did not pass last, then for each of those the "
                    "command that runs it alone, with the tests folder as seen "
                    "from the working directory, and how many files failed",
                )

    def test_report_has_nothing_else(self) -> None:
        for name, run in RUNS.items():
            report = self.report(name)

            with self.subTest(name):
                self.assertEqual(
                    (len(report.progress), len(report.rest)),
                    # Five lines for the output of a file that passed, four and
                    # a command for each other file.
                    (len(run.files), 6 * len(run.files) + 1),
                    "the runner must print nothing but a line for each test file, "
                    "the output of each with the lines around it, the lines "
                    "again, a command for each failed file, and the count"
                    f"\n\n{self.results[name].result().stdout}",
                )
                self.assertEqual(
                    self.results[name].result().stderr,
                    "",
                    "the runner must print its report to standard output only",
                )

    def test_token_is_new_for_every_run(self) -> None:
        tokens = [self.report(name).token for name in RUNS]

        self.assertEqual(
            len(set(tokens)),
            len(tokens),
            "the token after which workflow commands count again must differ "
            f"from run to run, or the output of a test file could contain it: {tokens}",
        )

    def test_hanging_file_is_stopped_at_the_time_limit(self) -> None:
        result = self.results["hanging"].result()
        seconds = [
            float(seconds)
            for seconds in re.findall(
                r"TIMEOUT .*, (\d+\.\d) s$", result.stdout, re.MULTILINE
            )
        ]

        self.assertEqual(
            (
                len(seconds),
                [s for s in seconds if not TIME_LIMIT <= s < 2 * TIME_LIMIT],
            ),
            # Each of the two files has a line when it ends, a line above its
            # output, and a line at the end.
            (6, []),
            f"a test file that runs for longer than the time limit ({TIME_LIMIT} s "
            f"here) must be stopped then, not earlier or much later\n\n{result.stdout}",
        )

    def test_stopped_file_takes_its_processes_with_it(self) -> None:
        self.results["hanging"].result()
        pids = [
            int(file.read_text().split()[1])
            for file in (self.root / "hanging").rglob("*.pid")
        ]

        self.assertEqual(
            (
                len(pids),
                [pid for pid in pids if wait_until(lambda: not is_running(pid), 10)],
            ),
            (2, pids),
            "the processes that a test file started must be stopped with it at "
            "the time limit, or a heretic that hangs keeps running",
        )

    def test_excluded_files_are_not_run(self) -> None:
        output = self.results["excluding"].result().stdout

        self.assertEqual(
            sorted(set(re.findall(r"^[A-Z]+ +(\S+):", output, re.MULTILINE))),
            ["tests/test_1_passes.py", "tests/test_3_passes.py"],
            "the runner must run every test file but those whose names --exclude "
            f"gives, also one in a package\n\n{output}",
        )

    def test_refused_runs(self) -> None:
        for name, (_, _, status, message) in REFUSED_RUNS.items():
            result = self.results[name].result()

            with self.subTest(name):
                self.assertEqual(
                    (result.returncode, result.stdout),
                    (status, ""),
                    "the runner must not run a test file, and exit with status 2 "
                    "for an invalid argument, the name of no test file to exclude "
                    "among them, and with status 1 if it finds no test file, "
                    "excludes every test file, or finds test files of the same "
                    "name, which unittest cannot run without each other"
                    f"\n\n{result.stderr}",
                )
                self.assertRegex(
                    result.stderr, message, "and it must name what is wrong"
                )

    def test_default_time_limit(self) -> None:
        self.assertRegex(
            # argparse wraps the text.
            " ".join(self.results["help"].result().stdout.split()),
            r"--time-limit TIME_LIMIT the seconds after which a test file is "
            r"stopped \(default: 1200\)",
            "the time limit must be 20 minutes by default: longer than the time "
            "limits inside the test files, shorter than the one of the CI job",
        )


class HereticSlotTests(unittest.TestCase):
    root: Path
    slots: Path
    pool: ThreadPoolExecutor

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.slots = self.root / "slots"
        self.slots.mkdir()
        (self.slots / "0").touch()
        self.enterContext(patch.dict(os.environ, {SLOTS_VARIABLE: str(self.slots)}))
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=2))
        # A run that still waits for a slot when its test has failed gets this
        # one, or the test process never ends.
        self.addCleanup((self.slots / "after the test").touch)

    def is_free(self, slot: str) -> bool:
        with open(self.slots / slot, "rb") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False

            return True

    def test_run_waits_for_a_free_slot(self) -> None:
        first_runs = threading.Event()
        first_may_end = threading.Event()
        # Also if an assertion fails, or the first run would wait for it.
        self.addCleanup(first_may_end.set)

        def hold(output: str) -> bool:
            first_runs.set()
            first_may_end.wait(60)
            return False

        first = self.pool.submit(
            run_heretic, self.root / "first", ("--help",), {}, "", hold
        )
        self.assertTrue(first_runs.wait(60), "heretic --help must print its help")
        second = self.pool.submit(
            run_heretic, self.root / "second", ("--help",), {}, ""
        )
        # The second run creates its directory, then it needs the slot.
        self.assertTrue(
            wait_until((self.root / "second").exists, 60), "the second run must start"
        )
        time.sleep(0.5)

        self.assertEqual(
            (len(psutil.Process().children()), second.done()),
            (1, False),
            "with one slot, a second heretic must not be started, and its run "
            "not end, while the first heretic runs",
        )

        first_may_end.set()

        self.assertEqual(
            (first.result(60).returncode, second.result(60).returncode),
            (0, 0),
            "the second heretic must run once the first has ended",
        )

    def test_failed_run_frees_its_slot(self) -> None:
        def mistake(output: str) -> bool:
            raise ValueError("a mistake in a stop condition")

        # The error is kept, as for a run of start_runs.
        run = self.pool.submit(
            run_heretic, self.root / "failed", ("--help",), {}, "", mistake
        )

        self.assertIsInstance(run.exception(60), ValueError)
        self.assertTrue(
            self.is_free("0"),
            "the slot of a run that failed must be free again, also while its "
            "error is kept, or the runs of every other test file wait for it",
        )

    def test_any_free_slot_is_taken(self) -> None:
        (self.slots / "1").touch()

        for taken, free in (("0", "1"), ("1", "0")):
            with open(self.slots / taken, "rb") as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                entered = threading.Event()
                may_leave = threading.Event()
                self.addCleanup(may_leave.set)

                def hold() -> None:
                    with heretic_slot():
                        entered.set()
                        may_leave.wait(60)

                held = self.pool.submit(hold)
                took_the_free_slot = entered.wait(10) and not self.is_free(free)
                may_leave.set()

            held.result(60)

            with self.subTest(taken=taken):
                self.assertTrue(
                    took_the_free_slot,
                    "a slot that is free must be taken and held, whichever of "
                    "the slots are taken",
                )

    def test_no_slot_is_needed_without_the_variable(self) -> None:
        del os.environ[SLOTS_VARIABLE]

        with heretic_slot():
            self.assertTrue(
                self.is_free("0"),
                "without the variable that names the folder of the slots, as "
                "when a test file is run alone, a run must not wait for a slot",
            )


if __name__ == "__main__":
    unittest.main()
