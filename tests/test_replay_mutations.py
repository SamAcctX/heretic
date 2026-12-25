# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import unittest
import venv
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil

# These tests run the real replay tool on small projects that are written to
# a temporary directory. The projects contain planted mutations whose outcome is known.
# Nothing is mocked, and heretic itself is not started.

TOOL = Path(__file__).with_name("replay_mutations.py")
# The folder of the packages that the tool needs, for the environments that planted
# projects are installed in. Not site.getsitepackages(): when these tests run in the
# environment of a copy that the tool made, their packages are not in its site-packages.
PACKAGES = str(Path(psutil.__file__).parent.parent)

# Every planted test file records that it was run, so that the tests don't have
# to take the tool's word for which mutations it replayed.
RECORD_RUN = """\
import os

with open(os.environ["PLANTED_RUNS"], "a", encoding="utf-8") as runs:
    runs.write(__name__ + "\\n")
"""

PLANTED = """\
import os

LIMIT = 10


def double(number):
    return number * 2


def is_even(number):
    return number % 2 == 0


def halve(number):
    return number / 2


def clamp(number):
    return min(number, LIMIT)


def greet(name):
    return "hello " + name


def prepare():
    return "ready"


def stay():
    return os.getpid() > 0


def flawed(number):
    return number + 1


def unused():
    return 1
"""

SECOND = """\
def triple(number):
    return number * 3
"""

HELPER = """\
def shout(text):
    return text.upper()
"""

BINARY = b"\xff\xfe needle \x00\xff"

TEST_PLANTED = (
    RECORD_RUN
    + """\
import subprocess
import sys
import unittest
from pathlib import Path

import helper
import planted
import second

PROJECT = Path(__file__).resolve().parent.parent


class PlantedTests(unittest.TestCase):
    def test_copy(self):
        self.assertEqual(
            sorted(
                path.relative_to(PROJECT).as_posix()
                for path in PROJECT.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            ),
            [
                ".gitignore",
                ".replayed",
                "src/binary.dat",
                "src/na\\u00efve file.txt",
                "src/planted.py",
                "src/second.py",
                "tests/helper.py",
                "tests/mutations.txt",
                "tests/replay_mutations.py",
                "tests/sub/test_deep.py",
                "tests/test_expected.py",
                "tests/test_many.py",
                "tests/test_other.py",
                "tests/test_planted.py",
                "tests/test_setup.py",
            ],
            "the copy must hold the files of the project and nothing else",
        )

    def test_double(self):
        print("printed by a test")
        self.assertEqual(planted.double(3), 6, "double must return twice the number")

    def test_double_again(self):
        self.assertEqual(planted.double(5), 10, "double must also double 5")

    def test_keyboard(self):
        self.assertEqual(sys.stdin.read(), "", "nothing must come from the keyboard")

    def test_program_with_another_environment(self):
        result = subprocess.run(
            [sys.executable, "-c", "print('fine')"],
            env={
                name: value
                for name, value in os.environ.items()
                if not name.startswith("REPLAY_")
            },
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(
            (result.stdout, result.stderr),
            ("fine\\n", ""),
            "a program that is started without the variables of the replay must run",
        )

    def test_is_even(self):
        self.assertTrue(planted.is_even(4), "4 must be even")

    def test_halve(self):
        self.assertEqual(planted.halve(4), 2, "halve must return half the number")

    def test_clamp(self):
        for number, expected in ((5, 5), (20, 10)):
            with self.subTest(number=number):
                self.assertEqual(
                    planted.clamp(number), expected, "clamp must respect the limit"
                )

    def test_shout(self):
        self.assertEqual(helper.shout("a"), "A", "shout must return capitals")

    def test_greet_in_a_child(self):
        output = subprocess.run(
            [sys.executable, "-c", "import planted; print(planted.greet('you'))"],
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
        self.assertEqual(
            output, "hello you\\n", "greet must also greet in a program of its own"
        )

    def test_triple(self):
        self.assertEqual(second.triple(2), 6, "triple must return three times 2")

    def test_binary_marker(self):
        self.assertIn(
            b"needle",
            (PROJECT / "src" / "binary.dat").read_bytes(),
            "the binary file must hold a needle",
        )

    def test_binary_frame(self):
        content = (PROJECT / "src" / "binary.dat").read_bytes()
        self.assertEqual(
            (content[:3], content[-3:]),
            (b"\\xff\\xfe ", b" \\x00\\xff"),
            "the bytes around the needle must stay as they are",
        )

    def test_stay(self):
        self.assertTrue(planted.stay(), "stay must not leave")
"""
)

TEST_OTHER = (
    RECORD_RUN
    + """\
import unittest

import second


class OtherTests(unittest.TestCase):
    def test_triple(self):
        self.assertEqual(second.triple(3), 9, "triple must return three times 3")

    def test_triple_again(self):
        self.assertEqual(second.triple(1), 3, "triple must return three times 1")
"""
)

TEST_DEEP = (
    RECORD_RUN
    + """\
import unittest

import planted


class DeepTests(unittest.TestCase):
    def test_halve(self):
        self.assertEqual(planted.halve(8), 4, "halve must return half of 8")
"""
)

TEST_SETUP = (
    RECORD_RUN
    + """\
import unittest

import planted


class SetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = planted.prepare().upper()

    def test_prepared(self):
        self.assertEqual(self.state, "READY", "prepare must report that it is ready")
"""
)

TEST_MANY = (
    RECORD_RUN
    + """\
import unittest

import planted


class ManyTests(unittest.TestCase):
"""
    + "".join(
        f"""\
    def test_{letter}(self):
        self.assertEqual(planted.unused(), 1, "unused must return 1 ({letter})")

"""
        for letter in "fdbace"
    )
)

TEST_EXPECTED = (
    RECORD_RUN
    + """\
import unittest

import planted


class ExpectedTests(unittest.TestCase):
    def test_flawed(self):
        self.assertEqual(planted.flawed(1), 2, "flawed must add 1")

    @unittest.expectedFailure
    def test_known_flaw(self):
        self.assertEqual(planted.flawed(2), 4, "flawed is known not to double 2")
"""
)

T = "test_planted.PlantedTests."


def declare(
    name: str, file: str, old: str, new: str, *tests: str, checks: tuple[str, ...] = ()
) -> str:
    return (
        "[[mutation]]\n"
        f"name = {json.dumps(name)}\n"
        f"file = {json.dumps(file)}\n"
        f"old = {json.dumps(old)}\n"
        f"new = {json.dumps(new)}\n"
        f"tests = {json.dumps(list(tests))}\n"
        + (f"checks = {json.dumps(list(checks))}\n" if checks else "")
        + "\n"
    )


def git(project: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=project, capture_output=True, check=True)


def create_project(project: Path, files: dict[str, str | bytes]) -> None:
    """
    Writes a project with a copy of the tool, which replays the mutations of
    the project that it is in.
    """

    for name, content in files.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_bytes(
            content if isinstance(content, bytes) else content.encode("utf-8")
        )

    (project / "tests").mkdir(exist_ok=True)
    shutil.copy(TOOL, project / "tests")
    git(project, "init", "--quiet")


def run_tool(
    project: Path, *arguments: str, **variables: str
) -> subprocess.CompletedProcess[str]:
    # The tool gets a temporary directory of its own, which must be empty again
    # when it ends, and is started from another directory than the project's.
    # Something is typed, which no planted test may get to read.
    (project.parent / "tmp").mkdir(exist_ok=True)

    return subprocess.run(
        [sys.executable, project / "tests" / "replay_mutations.py", *arguments],
        cwd=project.parent,
        env=os.environ
        | {
            "TMPDIR": str(project.parent / "tmp"),
            "PLANTED_RUNS": str(project.parent / "runs"),
        }
        | variables,
        input="typed\n",
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def get_runs(scenario: Path) -> list[str]:
    """
    Returns the names of the planted test files that were run, once per run, sorted.
    """

    return sorted(read(scenario / "runs").split())


def read(path: Path) -> str:
    """
    Returns the text of a file, or nothing if the tool didn't write it.
    """

    return path.read_text(encoding="utf-8") if path.is_file() else ""


def get_kept(project: Path) -> list[str]:
    """
    Returns the names of the files that the tool keeps about the mutations of a project.
    """

    kept = project / ".replay"
    return sorted(os.listdir(kept)) if kept.is_dir() else []


def get_hashes(project: Path) -> dict[str, str]:
    """
    Returns the hash of every file of a project, except for what the tool keeps.
    """

    return {
        path.relative_to(project).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in project.rglob("*")
        if path.is_file() and ".replay" not in path.parts and ".git" not in path.parts
    }


def run_verdicts(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            ".gitignore": "ignored.txt\n",
            "ignored.txt": "",
            "gone.txt": "",
            ".replay/earlier.log": "",
            # Not in the folders that are left out, although the names start alike.
            ".replayed": "",
            "tests/mutations.txt": "",
            "src/planted.py": PLANTED,
            "src/second.py": SECOND,
            "src/binary.dat": BINARY,
            "src/na\u00efve file.txt": "",
            "tests/test_planted.py": TEST_PLANTED,
            "tests/test_other.py": TEST_OTHER,
            "tests/test_setup.py": TEST_SETUP,
            "tests/test_many.py": TEST_MANY,
            "tests/test_expected.py": TEST_EXPECTED,
            "tests/sub/test_deep.py": TEST_DEEP,
            # The second file is written first, and must still be read second.
            "tests/mutations/two.toml": declare(
                "survivor", "src/planted.py", "return 1", "return 2", T + "test_double"
            )
            + declare(
                "half-survivor",
                "src/planted.py",
                "% 2 == 0",
                "% 2 != 0",
                T + "test_double",
                T + "test_is_even",
            )
            + declare(
                "extra", "src/planted.py", "number * 2", "number * 4", T + "test_double"
            )
            + declare(
                "extra-in-another-file",
                "src/second.py",
                "number * 3",
                "number * 5",
                "test_other.OtherTests.test_triple",
            )
            + declare(
                "many-extras",
                "src/planted.py",
                "return 1",
                "return 3",
                "test_many.ManyTests.test_a",
            )
            # The other test of the file is expected to fail, and passes.
            + declare(
                "unexpected-success",
                "src/planted.py",
                "number + 1",
                "number + 2",
                "test_expected.ExpectedTests.test_flawed",
            )
            + declare(
                "error", "src/planted.py", "number / 2", "number / 0", T + "test_halve"
            )
            + declare(
                "error-in-a-subtest",
                "src/planted.py",
                "min(number, LIMIT)",
                "[7][number // 20]",
                T + "test_clamp",
            )
            + declare(
                "set-up-error",
                "src/planted.py",
                'return "ready"',
                "return None",
                "test_setup.SetupTests.test_prepared",
            )
            + declare(
                "import-error",
                "src/planted.py",
                "import os",
                "import missing",
                T + "test_double",
            )
            + declare(
                "crash",
                "src/planted.py",
                "os.getpid() > 0",
                "os._exit(3)",
                T + "test_stay",
            ),
            "tests/mutations/one.toml": declare(
                "project",
                "src/planted.py",
                "number * 2",
                "number * 3",
                T + "test_double",
                T + "test_double_again",
            )
            + declare(
                "hook", "src/planted.py", "% 2 == 0", "% 2 == 1", T + "test_is_even"
            )
            + declare(
                "subtests-fail",
                "src/planted.py",
                "min(number, LIMIT)",
                "max(number, LIMIT)",
                T + "test_clamp",
            )
            + declare(
                "helper-mutated",
                "tests/helper.py",
                "text.upper()",
                "text.lower()",
                T + "test_shout",
            )
            + declare(
                "seen-by-a-child",
                "src/planted.py",
                '"hello "',
                '"bye "',
                T + "test_greet_in_a_child",
            )
            + declare(
                "two-files",
                "src/second.py",
                "number * 3",
                "number * 4",
                "test_other.OtherTests.test_triple",
                "test_other.OtherTests.test_triple_again",
                T + "test_triple",
            )
            + declare(
                "only-named-files",
                "src/planted.py",
                "number / 2",
                "number / 4",
                "sub.test_deep.DeepTests.test_halve",
            )
            + declare(
                "binary-kept",
                "src/binary.dat",
                "needle",
                "thread",
                T + "test_binary_marker",
            )
            + declare(
                "checked-by-ci",
                "src/planted.py",
                "number * 2",
                "number * 6",
                checks=("ci-one", "ci-two"),
            ),
        },
    )
    # The project has tracked files, a tracked file that was deleted, an ignored
    # file, a new file that is not tracked yet, and what an earlier replay kept.
    git(project, "add", "--all")
    (project / "gone.txt").unlink()
    (project / "tests" / "helper.py").write_text(HELPER, encoding="utf-8")
    before = get_hashes(project)
    result = run_tool(project)

    return {
        "result": result,
        "unchanged": get_hashes(project) == before,
        "left over": os.listdir(scenario / "tmp"),
    }


VERDICTS_OUTPUT = """\
checked by CI, not replayed: checked-by-ci (ci-one, ci-two)
caught: project
caught: hook
caught: subtests-fail
caught: helper-mutated
caught: seen-by-a-child
caught: two-files
caught: only-named-files
caught: binary-kept
NOT CAUGHT: survivor
    did not fail: test_planted.PlantedTests.test_double
    The output of the tests is in {replay}/survivor.log
NOT CAUGHT: half-survivor
    did not fail: test_planted.PlantedTests.test_double
    The output of the tests is in {replay}/half-survivor.log
NOT CAUGHT: extra
    unexpected: test_planted.PlantedTests.test_double_again
    The output of the tests is in {replay}/extra.log
NOT CAUGHT: extra-in-another-file
    unexpected: test_other.OtherTests.test_triple_again
    The output of the tests is in {replay}/extra-in-another-file.log
NOT CAUGHT: many-extras
    unexpected: test_many.ManyTests.test_b
    unexpected: test_many.ManyTests.test_c
    unexpected: test_many.ManyTests.test_d
    unexpected: test_many.ManyTests.test_e
    unexpected: test_many.ManyTests.test_f
    The output of the tests is in {replay}/many-extras.log
NOT CAUGHT: unexpected-success
    unexpected: test_expected.ExpectedTests.test_known_flaw (unexpected success)
    The output of the tests is in {replay}/unexpected-success.log
NOT CAUGHT: error
    error instead of a failed assertion: test_planted.PlantedTests.test_halve
    The output of the tests is in {replay}/error.log
NOT CAUGHT: error-in-a-subtest
    error instead of a failed assertion: test_planted.PlantedTests.test_clamp
    The output of the tests is in {replay}/error-in-a-subtest.log
NOT CAUGHT: set-up-error
    did not fail: test_setup.SetupTests.test_prepared
    unexpected: setUpClass (test_setup.SetupTests)
    The output of the tests is in {replay}/set-up-error.log
NOT CAUGHT: import-error
    did not fail: test_planted.PlantedTests.test_double
    unexpected: unittest.loader._FailedTest.test_planted
    The output of the tests is in {replay}/import-error.log
NOT CAUGHT: crash
    did not fail: test_planted.PlantedTests.test_stay
    unexpected: the tests ended with exit status 3 and no result
    The output of the tests is in {replay}/crash.log
8 of 19 mutations were caught (0 of them without being replayed).
1 mutations are checked by CI, and were not replayed.
"""


HANG_TESTS = (
    RECORD_RUN
    + """\
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import planted


class HangTests(unittest.TestCase):
    def test_patience(self):
        seconds = planted.patience()

        if seconds:
            # A program that starts another one. Both outlive the test, unless
            # they are stopped with it, and both ignore a request to end: the
            # second one inherits that from the first.
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import signal, subprocess, sys, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "print(subprocess.Popen([sys.executable, '-c', "
                    f"'import time; time.sleep({seconds})']).pid, flush=True); "
                    f"time.sleep({seconds})",
                ],
                stdout=subprocess.PIPE,
                encoding="utf-8",
            )
            Path(tempfile.mkstemp(dir=os.environ["PLANTED_PIDS"])[1]).write_text(
                f"{child.pid} {child.stdout.readline()}", encoding="utf-8"
            )
            time.sleep(seconds)

        self.assertEqual(seconds, 0, "patience must be 0")
"""
)


def run_hang(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": "def patience():\n    return 0\n",
            "tests/test_hang.py": HANG_TESTS,
            "tests/mutations/hang.toml": "".join(
                declare(
                    name,
                    "src/planted.py",
                    "return 0",
                    f"return {seconds}",
                    "test_hang.HangTests.test_patience",
                )
                # The time limit is 4 seconds.
                for name, seconds in (
                    ("hang-one", 600),
                    ("quick", 0.01),
                    ("hang-two", 601),
                    ("over-the-limit", 6),
                )
            ),
        },
    )
    (scenario / "pids").mkdir()
    before = get_hashes(project)
    result = run_tool(
        project,
        *("--jobs", "4"),
        *("--timeout", "4"),
        PLANTED_PIDS=str(scenario / "pids"),
    )
    pids = [
        int(pid)
        for path in (scenario / "pids").iterdir()
        for pid in path.read_text(encoding="utf-8").split()
    ]
    deadline = time.monotonic() + 20

    # The programs that were stopped take a moment to disappear.
    while any(map(psutil.pid_exists, pids)) and time.monotonic() < deadline:
        time.sleep(0.05)

    return {
        "result": result,
        "pids": pids,
        "running": [pid for pid in pids if psutil.pid_exists(pid)],
        "unchanged": get_hashes(project) == before,
        "left over": os.listdir(scenario / "tmp"),
    }


HANG_OUTPUT = """\
NOT CAUGHT: hang-one
    did not fail: test_hang.HangTests.test_patience
    unexpected: the tests were stopped after 4 seconds
    The output of the tests is in {replay}/hang-one.log
caught: quick
NOT CAUGHT: hang-two
    did not fail: test_hang.HangTests.test_patience
    unexpected: the tests were stopped after 4 seconds
    The output of the tests is in {replay}/hang-two.log
NOT CAUGHT: over-the-limit
    did not fail: test_hang.HangTests.test_patience
    unexpected: the tests were stopped after 4 seconds
    The output of the tests is in {replay}/over-the-limit.log
1 of 4 mutations were caught (0 of them without being replayed).
"""

IN_TIME_TESTS = (
    RECORD_RUN
    + """\
import time
import unittest

import planted


class InTimeTests(unittest.TestCase):
    def test_patience(self):
        time.sleep(planted.patience())
        self.assertEqual(planted.patience(), 0, "patience must be 0")
"""
)


def run_in_time(scenario: Path) -> subprocess.CompletedProcess[str]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": "def patience():\n    return 0\n",
            "tests/test_in_time.py": IN_TIME_TESTS,
            # The tests take a little more than half of the time limit, so that a slow
            # machine has nearly as long again to start them.
            "tests/mutations/in-time.toml": declare(
                "in-time",
                "src/planted.py",
                "return 0",
                "return 4.2",
                "test_in_time.InTimeTests.test_patience",
            ),
        },
    )

    return run_tool(project, "--timeout", "8")


DOUBLE = "def double(number):\n    return number * 2\n"

TEST_STUCK = (
    RECORD_RUN
    + """\
import time
import unittest


class StuckTests(unittest.TestCase):
    def test_stuck(self):
        time.sleep(600)
"""
)


def run_stuck(scenario: Path) -> subprocess.CompletedProcess[str]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": DOUBLE,
            "tests/test_stuck.py": TEST_STUCK,
            "tests/mutations/stuck.toml": declare(
                "refused",
                "src/planted.py",
                "number * 2",
                "number * 3",
                "test_stuck.StuckTests.test_stuck",
            ),
        },
    )

    return run_tool(project, "--timeout", "1.5")


STUCK_OUTPUT = """\
NOT CAUGHT: refused
    without the mutation: the tests were stopped after 1.5 seconds
    The output of the tests is in {replay}/unmutated test_stuck.log
0 of 1 mutations were caught (0 of them without being replayed).
"""

TEST_BROKEN = (
    RECORD_RUN
    + """\
import unittest

import planted


class BrokenTests(unittest.TestCase):
    def test_fine(self):
        self.assertEqual(planted.double(3), 6, "double must return twice the number")

    def test_error(self):
        raise RuntimeError("broken on purpose")

    @unittest.expectedFailure
    def test_fixed(self):
        self.assertEqual(planted.double(3), 6, "expected to fail, and passes")

"""
    + "".join(
        f"""\
    def test_{letter}(self):
        self.assertEqual(planted.double(3), 7, "broken on purpose ({letter})")

"""
        for letter in "dbace"
    )
)

TEST_FINE = (
    RECORD_RUN
    + """\
import unittest

import planted


class FineTests(unittest.TestCase):
    def test_double(self):
        self.assertEqual(planted.double(3), 6, "double must return twice the number")
"""
)


def run_broken(scenario: Path) -> subprocess.CompletedProcess[str]:
    project = scenario / "project"
    fine = "test_fine.FineTests.test_double"
    broken = "test_broken.BrokenTests.test_fine"
    create_project(
        project,
        {
            "src/planted.py": DOUBLE,
            "tests/test_broken.py": TEST_BROKEN,
            "tests/test_fine.py": TEST_FINE,
            "tests/mutations/broken.toml": declare(
                "refused", "src/planted.py", "number * 2", "number * 3", broken
            )
            + declare("replayed", "src/planted.py", "number * 2", "number * 4", fine)
            + declare(
                "refused-with-the-other-file",
                "src/planted.py",
                "number * 2",
                "number * 5",
                fine,
                broken,
            ),
        },
    )

    return run_tool(project)


BROKEN = """\
    without the mutation: test_broken.BrokenTests.test_a
    without the mutation: test_broken.BrokenTests.test_b
    without the mutation: test_broken.BrokenTests.test_c
    without the mutation: test_broken.BrokenTests.test_d
    without the mutation: test_broken.BrokenTests.test_e
    without the mutation: test_broken.BrokenTests.test_error
    without the mutation: test_broken.BrokenTests.test_fixed (unexpected success)
"""

BROKEN_OUTPUT = (
    "NOT CAUGHT: refused\n"
    + BROKEN
    + """\
    The output of the tests is in {replay}/unmutated test_broken.log
caught: replayed
NOT CAUGHT: refused-with-the-other-file
"""
    + BROKEN
    + """\
    The output of the tests is in {replay}/unmutated test_fine test_broken.log
1 of 3 mutations were caught (0 of them without being replayed).
"""
)

# A test file that reads something of the project in its own way.
# All of them are run unmutated, and none of the mutations changes what they read.
READS = {
    "file": 'open(THINGS / "file.txt").close()',
    "folder": 'os.listdir(THINGS / "folder")',
    "working-directory": 'os.chdir(THINGS / "cwd"); os.listdir(); os.chdir(HERE)',
    "root": "os.scandir(THINGS.parent).close()",
    "missing-file": "with contextlib.suppress(FileNotFoundError):\n"
    '            open(THINGS / "missing.txt").close()',
    "relative-path": 'open("../things/relative.txt").close()',
    "bytes-path": 'open(os.fsencode(THINGS / "bytes.txt")).close()',
    "descriptor": 'open(os.open(THINGS / "descriptor.txt", os.O_RDONLY)).close()',
    "child": "subprocess.run([sys.executable, '-c', "
    "'import sys; open(sys.argv[1]).close()', "
    'THINGS / "child.txt"], check=True)',
    # What was read before a program is started must not be lost.
    "file-before-a-child": 'open(THINGS / "before.txt").close(); '
    "subprocess.run([sys.executable, '-c', 'pass'], check=True)",
    # This program ends without tidying up, as if it had been killed.
    "killed-child": "subprocess.run([sys.executable, '-c', "
    "'import os, sys; open(sys.argv[1]).close(); os._exit(0)', "
    'THINGS / "killed.txt"], check=True)',
    "nothing": "pass",
    # The folder that is listed keeps its entries.
    "unchanged-folder": 'os.listdir(THINGS / "outer")',
}

READ_EDITS: dict[str, tuple[str, str]] = {
    "file": ("things/file.txt", "changed"),
    "folder": ("things/folder/new.txt", ""),
    "working-directory": ("things/cwd/new.txt", ""),
    "root": ("new.txt", ""),
    "missing-file": ("things/missing.txt", ""),
    "relative-path": ("things/relative.txt", "changed"),
    "bytes-path": ("things/bytes.txt", "changed"),
    "descriptor": ("things/descriptor.txt", "changed"),
    "child": ("things/child.txt", "changed"),
    "file-before-a-child": ("things/before.txt", "changed"),
    "killed-child": ("things/killed.txt", "changed"),
    "unchanged-folder": ("things/outer/inner/new.txt", ""),
}


def get_read_files() -> dict[str, str | bytes]:
    files: dict[str, str | bytes] = {
        "things/file.txt": "",
        "things/folder/one.txt": "",
        "things/cwd/one.txt": "",
        "things/relative.txt": "",
        "things/bytes.txt": "",
        "things/descriptor.txt": "",
        "things/child.txt": "",
        "things/before.txt": "",
        "things/killed.txt": "",
        "things/outer/inner/one.txt": "",
        "things/unread.txt": "a needle\n",
    }
    declarations = ""

    for kind, read in READS.items():
        module = f"read_{kind.replace('-', '_')}"
        files[f"src/{module}.py"] = f'def value():\n    return "{kind}"\n'
        files[f"tests/test_{module}.py"] = (
            RECORD_RUN
            + f"""\
import contextlib
import subprocess
import sys
import unittest
from pathlib import Path

import {module}

HERE = Path(__file__).resolve().parent
THINGS = HERE.parent / "things"


class ReadTests(unittest.TestCase):
    def test_value(self):
        {read}
        self.assertEqual({module}.value(), "{kind}", "value must be {kind}")
"""
        )
        declarations += declare(
            kind,
            f"src/{module}.py",
            f'return "{kind}"',
            'return "mutated"',
            f"test_{module}.ReadTests.test_value",
        )

    # The mutated file itself is read by a program that leaves no trace:
    # this Python is started without site, so the recorder is not imported.
    files["tests/test_unread.py"] = (
        RECORD_RUN
        + """\
import subprocess
import sys
import unittest
from pathlib import Path

UNREAD = Path(__file__).resolve().parent.parent / "things" / "unread.txt"


class UnreadTests(unittest.TestCase):
    def test_needle(self):
        output = subprocess.run(
            [sys.executable, "-S", "-c", "print(open(__import__('sys').argv[1]).read())", UNREAD],
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
        self.assertIn("needle", output, "the file must hold a needle")
"""
    )
    files["tests/mutations/reads.toml"] = declarations + declare(
        "mutated-file",
        "things/unread.txt",
        "needle",
        "thread",
        "test_unread.UnreadTests.test_needle",
    )

    return files


def run_reads(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(project, get_read_files())
    # The temporary directory is reached through a symbolic link.
    (scenario / "elsewhere").mkdir()
    (scenario / "tmp").symlink_to("elsewhere")
    first = run_tool(project, "--jobs", "2")
    runs = get_runs(scenario)

    for name, content in READ_EDITS.values():
        (project / name).write_text(content, encoding="utf-8")

    with open(project / "things" / "unread.txt", "a", encoding="utf-8") as file:
        file.write("more\n")

    second = run_tool(project, "--jobs", "2")

    return {"first": first, "runs": runs, "second": second}


TEST_DECLARED = (
    RECORD_RUN
    + """\
import unittest

import planted


class DeclaredTests(unittest.TestCase):
"""
    + "".join(
        f"""\
    def test_{name}(self):
        self.assertEqual(planted.{name}(), 2, "{name} must return 2")

"""
        for name in ("new", "old", "file", "tests", "tests_again", "same")
    )
)


def get_declarations(changed: bool) -> str:
    d = "test_declared.DeclaredTests."

    return (
        declare(
            "new-changed",
            "src/planted.py",
            "1 + 1  # new",
            "1 + 3  # new" if changed else "1 + 2  # new",
            d + "test_new",
        )
        + declare(
            "old-changed",
            "src/planted.py",
            "return 1 + 1  # old" if changed else "1 + 1  # old",
            "1 + 2  # old",
            d + "test_old",
        )
        + declare(
            "file-changed",
            "src/twin.py" if changed else "src/planted.py",
            "1 + 1  # file",
            "1 + 2  # file",
            d + "test_file",
        )
        + declare(
            "tests-changed",
            "src/planted.py",
            "1 + 1  # tests",
            "1 + 2  # tests",
            *(
                (d + "test_tests_again", d + "test_tests")
                if changed
                else (d + "test_tests", d + "test_tests_again")
            ),
        )
        + declare(
            "same", "src/planted.py", "1 + 1  # same", "1 + 2  # same", d + "test_same"
        )
    )


# Every run lists the folder of these files, because it is its working directory.
# They are enough that two programs don't name the entries of the folder in the same
# order by chance.
MANY_FILES: dict[str, str | bytes] = {
    f"tests/unused_{number}.py": "" for number in range(10)
}


def run_declarations(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            **MANY_FILES,
            "src/planted.py": "import twin\n\n\n"
            + "".join(
                f"def {name}():\n    return 1 + 1  # {name}\n\n\n"
                for name in ("new", "old", "tests", "same")
            )
            + "def file():\n    own = 1 + 1  # file\n    return max(own, twin.file())\n"
            "\n\ndef tests_again():\n    return tests()\n",
            "src/twin.py": "def file():\n    return 1 + 1  # file\n",
            "tests/test_declared.py": TEST_DECLARED,
            "tests/mutations/declared.toml": get_declarations(changed=False),
        },
    )
    first = run_tool(project)
    runs = get_runs(scenario)
    (project / "tests" / "mutations" / "declared.toml").write_text(
        get_declarations(changed=True), encoding="utf-8"
    )
    second = run_tool(project)

    return {"first": first, "runs": runs, "second": second}


TEST_CHAIN = (
    RECORD_RUN
    + """\
import unittest

import planted


class ChainTests(unittest.TestCase):
    def test_double(self):
        self.assertEqual(planted.double(3), 6, "double must return twice the number")

    def test_unused(self):
        self.assertEqual(planted.unused(), 1, "unused must return 1")
"""
)


CHAIN = ("three", "four", "five", "six")


def run_chain(scenario: Path) -> list[tuple[subprocess.CompletedProcess[str], int]]:
    """
    Replays the same four mutations again and again, with a change before each replay.
    Returns the result of each replay, and how often the planted tests had run by then.
    """

    project = scenario / "project"
    replay = project / ".replay"
    packages = scenario / "packages" / "planted_extra-1.0.dist-info"
    create_project(
        project,
        {
            "README.md": "",
            "src/planted.py": DOUBLE + "\n\ndef unused():\n    return 1\n",
            **MANY_FILES,
            "tests/test_chain.py": TEST_CHAIN,
            "tests/mutations/chain.toml": "".join(
                declare(
                    name,
                    "src/planted.py",
                    "number * 2",
                    f"number * {factor}",
                    "test_chain.ChainTests.test_double",
                )
                for factor, name in enumerate(CHAIN, start=3)
            )
            + declare(
                "survivor",
                "src/planted.py",
                "number * 2",
                "number * 2.0",
                "test_chain.ChainTests.test_double",
            ),
        },
    )
    packages.mkdir(parents=True)
    (packages / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: planted-extra\nVersion: 1.0\n", encoding="utf-8"
    )
    steps: list[tuple[subprocess.CompletedProcess[str], int]] = []

    def step(**variables: str) -> None:
        result = run_tool(project, **variables)
        steps.append((result, len(get_runs(scenario))))

    # 0: Nothing is known yet.
    step()
    # 1: Nothing has changed.
    step()
    # 2: What is known about three of the mutations is damaged.
    replay.mkdir(exist_ok=True)
    (replay / "three.json").write_text("{", encoding="utf-8")
    (replay / "four.json").write_text("[]", encoding="utf-8")
    (replay / "five.json").write_text(
        json.dumps(json.loads(read(replay / "five.json") or "{}") | {"inputs": 5}),
        encoding="utf-8",
    )
    step()
    # 3: Files that no test reads have changed, and one was added.
    (project / "README.md").write_text("changed", encoding="utf-8")
    (project / "notes").mkdir()
    (project / "notes" / "new.txt").write_text("", encoding="utf-8")
    step()
    # 4: The tool has changed.
    with open(project / "tests" / "replay_mutations.py", "a", encoding="utf-8") as file:
        file.write("\n# Changed.\n")
    step()
    # 5: Another package is installed.
    step(PYTHONPATH=str(packages.parent))
    # 6: The source has changed.
    with open(project / "src" / "planted.py", "a", encoding="utf-8") as file:
        file.write("\n# Changed.\n")
    step(PYTHONPATH=str(packages.parent))
    # 7: The package has another version.
    (packages / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: planted-extra\nVersion: 2.0\n", encoding="utf-8"
    )
    step(PYTHONPATH=str(packages.parent))
    # 8: The package has another name.
    (packages / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: planted-other\nVersion: 2.0\n", encoding="utf-8"
    )
    step(PYTHONPATH=str(packages.parent))

    return steps


def get_chain_output(replayed: tuple[str, ...]) -> str:
    return (
        "".join(
            f"caught, not replayed: {name}\n" for name in CHAIN if name not in replayed
        )
        + "".join(f"caught: {name}\n" for name in CHAIN if name in replayed)
        + """\
NOT CAUGHT: survivor
    did not fail: test_chain.ChainTests.test_double
    The output of the tests is in {replay}/survivor.log
"""
        + f"4 of 5 mutations were caught ({4 - len(replayed)} of them "
        "without being replayed).\n"
    )


def run_names(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": DOUBLE,
            "src/second.py": SECOND,
            "tests/test_fine.py": TEST_FINE,
            "tests/test_other.py": TEST_OTHER.replace("test_triple_again", "unused"),
            "tests/mutations/names.toml": declare(
                "first",
                "src/planted.py",
                "number * 2",
                "number * 3",
                "test_fine.FineTests.test_double",
            )
            + declare(
                "second",
                "src/second.py",
                "number * 3",
                "number * 4",
                "test_other.OtherTests.test_triple",
            )
            + declare(
                "third",
                "src/planted.py",
                "number * 2",
                "number * 4",
                "test_fine.FineTests.test_double",
            )
            + declare(
                "checked",
                "src/planted.py",
                "number * 2",
                "number * 5",
                checks=("ci-step",),
            ),
        },
    )
    unknown = run_tool(project, "first", "fourth", "third", "fifth")
    runs = get_runs(scenario)
    named = run_tool(project, "third", "first")
    kept = get_kept(project)
    checked = run_tool(project, "checked")

    return {
        "unknown": unknown,
        "runs": runs,
        "named": named,
        "kept": kept,
        "checked": checked,
        "all kept": get_kept(project),
    }


TEST_PYTHON = (
    RECORD_RUN
    + """\
import sys
import unittest

import planted


class PythonTests(unittest.TestCase):
    def test_python(self):
        self.assertEqual(
            (os.path.realpath(sys.executable), planted.answer()),
            (os.environ["PLANTED_PYTHON"], 1),
            "the tests must be run by the Python that runs the tool, and answer 1",
        )
"""
)

TEST_EXECUTABLE = (
    RECORD_RUN
    + """\
import unittest
from pathlib import Path

import planted

SCRIPT = Path(__file__).resolve().parent.parent / "script.sh"


class ExecutableTests(unittest.TestCase):
    def test_executable(self):
        self.assertEqual(
            (os.access(SCRIPT, os.X_OK), planted.answer()),
            (True, 1),
            "the script must be a file that can be executed, and the answer 1",
        )
"""
)


def run_surroundings(scenario: Path) -> dict[str, subprocess.CompletedProcess[str]]:
    project = scenario / "project"
    create_project(
        project,
        {
            "script.sh": "#!/bin/sh\n",
            "src/planted.py": "def answer():\n    return 1\n",
            "tests/test_python.py": TEST_PYTHON,
            "tests/test_executable.py": TEST_EXECUTABLE,
            "tests/mutations/surroundings.toml": declare(
                "python",
                "src/planted.py",
                "return 1",
                "return 2",
                "test_python.PythonTests.test_python",
            )
            + declare(
                "executable",
                "src/planted.py",
                "return 1",
                "return 3",
                "test_executable.ExecutableTests.test_executable",
            ),
        },
    )
    (project / "script.sh").chmod(0o755)
    (scenario / "bin").mkdir()

    # The programs that PATH names as Python fail, whatever the tests themselves
    # were started with.
    for name in ("python", "python3"):
        (scenario / "bin" / name).write_text("#!/bin/sh\nexit 9\n", encoding="utf-8")
        (scenario / "bin" / name).chmod(0o755)

    return {
        "python": run_tool(
            project,
            "python",
            PATH=os.pathsep.join([str(scenario / "bin"), os.environ["PATH"]]),
            # The environment of the tests has a Python of its own,
            # which is the tool's Python under another name.
            PLANTED_PYTHON=os.path.realpath(sys.executable),
        ),
        "executable": run_tool(project, "executable"),
    }


INSTALLED = """\
import sys


def imported():
    return "imported"


def script():
    return "script"


def found():
    return "found"


def shell():
    return "shell"


def main():
    print(globals()[sys.argv[1]]())
"""

TEST_INSTALLED = (
    RECORD_RUN
    + """\
import subprocess
import sys
import sysconfig
import unittest
from pathlib import Path

import extra
import flat
import more
import planted

PROJECT = Path(__file__).resolve().parent.parent
# Like heretic's tests, the programs are started without PYTHONPATH.
ENVIRONMENT = {
    name: value for name, value in os.environ.items() if name != "PYTHONPATH"
}


def run(*command):
    return subprocess.run(
        command, cwd=PROJECT, env=ENVIRONMENT, capture_output=True, encoding="utf-8"
    ).stdout


class InstalledTests(unittest.TestCase):
    def test_imported(self):
        self.assertEqual(
            (planted.imported(), extra.EXTRA, more.MORE),
            ("imported", "extra", "more"),
            "the tests must import the source, the packages of the environment and "
            "the modules on the tool's PYTHONPATH",
        )

    def test_flat(self):
        self.assertEqual(
            flat.flat(),
            "flat",
            "the tests must import the modules of the project's folder from the copy",
        )

    def test_script(self):
        self.assertEqual(
            run(Path(sysconfig.get_path("scripts")) / "planted-cli", "script"),
            "script\\n",
            "the script of the environment must run the source",
        )

    def test_found(self):
        self.assertEqual(
            run("planted-link", "found"),
            "found\\n",
            "the script that PATH names must run the source",
        )

    def test_other_programs(self):
        self.assertEqual(
            (
                run("planted-tool"),
                run("planted-wrapper"),
                (Path(sysconfig.get_path("scripts")) / "planted-data").read_text(),
            ),
            ("tool\\n", "wrapper\\n", "# " + os.environ["PLANTED_DATA"] + "\\n"),
            "the other programs of the environment must be there as they are",
        )

    def test_other_folders(self):
        self.assertEqual(
            run("planted-more"),
            "more\\n",
            "the other folders of PATH must stay on it",
        )

    def test_tests_folder(self):
        self.assertEqual(
            run(
                sys.executable,
                "-c",
                "import importlib.util; print(importlib.util.find_spec('test_installed'))",
            ),
            "None\\n",
            "a program that a test starts must not find the tests",
        )
"""
)


def run_installed(scenario: Path) -> subprocess.CompletedProcess[str]:
    """
    Replays mutations of a project that is installed in a virtual environment
    of its own, as heretic is, with the Python of that environment.
    """

    project = scenario / "project"
    create_project(
        project,
        {
            ".gitignore": ".venv/\n",
            "src/planted.py": INSTALLED,
            "flat.py": 'def flat():\n    return "flat"\n',
            "tests/test_installed.py": TEST_INSTALLED,
            "tests/mutations/installed.toml": "".join(
                declare(
                    name,
                    file,
                    f'return "{name}"',
                    'return "mutated"',
                    f"test_installed.InstalledTests.test_{name}",
                )
                for name, file in [
                    ("imported", "src/planted.py"),
                    ("script", "src/planted.py"),
                    ("found", "src/planted.py"),
                    ("flat", "flat.py"),
                ]
            ),
        },
    )
    # The environment is reached through a symbolic link, as a project may be.
    link = scenario / "link"
    link.symlink_to("project")
    environment = project / ".venv"
    venv.EnvBuilder(symlinks=True).create(environment)
    folders = {"base": str(environment)}
    modules = Path(sysconfig.get_path("purelib", "venv", folders))
    scripts = Path(sysconfig.get_path("scripts", "venv", folders))
    # The tool's packages, and the source of the project, which is installed in the
    # environment as heretic is. A module in the folder of the project is installed
    # as well, as a project without a src folder would be.
    (modules / "planted.pth").write_text(
        "\n".join([PACKAGES, str(link / "src"), str(link)]), encoding="utf-8"
    )
    (modules / "extra.py").write_text('EXTRA = "extra"\n', encoding="utf-8")
    # Not in the project, although the project's path is the start of its path.
    (scenario / "project-more").mkdir()
    (scenario / "project-more" / "more.py").write_text(
        'MORE = "more"\n', encoding="utf-8"
    )
    programs = {
        "planted-cli": f"#!{scripts / 'python'}\n",
        "planted-link": f"#!{link / '.venv' / 'bin' / 'python'}\n",
    }

    for name, first in programs.items():
        (scripts / name).write_text(
            first + "import sys\nfrom planted import main\nsys.exit(main())\n",
            encoding="utf-8",
        )

    # Shell scripts: one that Python can't split, and one that starts the Python
    # of the environment, but not as uv and pip start a Python script.
    (scripts / "planted-tool").write_text(
        "#!/bin/sh\necho tool  # it's not Python\n", encoding="utf-8"
    )
    (scripts / "planted-wrapper").write_text(
        f"#!/bin/sh\nexec {scripts / 'python'} -c \"print('wrapper')\"\n",
        encoding="utf-8",
    )
    # A line that names the Python of the environment, but not after #!.
    (scripts / "planted-data").write_text(f"# {scripts / 'python'}\n", encoding="utf-8")
    # A folder on PATH whose path starts with that of the programs of the environment.
    more = Path(f"{scripts}-more")
    more.mkdir()
    (more / "planted-more").write_text("#!/bin/sh\necho more\n", encoding="utf-8")
    (more / "planted-more").chmod(0o755)

    for name in (
        "planted-cli",
        "planted-link",
        "planted-tool",
        "planted-wrapper",
        "planted-data",
    ):
        (scripts / name).chmod(0o755)

    (project.parent / "tmp").mkdir()

    return subprocess.run(
        [link / ".venv" / "bin" / "python", project / "tests" / "replay_mutations.py"],
        cwd=scenario,
        env=os.environ
        | {
            "TMPDIR": str(scenario / "tmp"),
            "PLANTED_RUNS": str(scenario / "runs"),
            "PLANTED_DATA": str(scripts / "python"),
            "PATH": os.pathsep.join(
                [str(link / ".venv" / "bin"), str(more), os.environ["PATH"]]
            ),
            # A folder of the tool's own, and the source of the project once more.
            "PYTHONPATH": os.pathsep.join(
                [str(scenario / "project-more"), str(link / "src")]
            ),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


TEST_COPIED = (
    RECORD_RUN
    + """\
import subprocess
import sysconfig
import unittest
from pathlib import Path

import planted


class CopiedTests(unittest.TestCase):
    def test_imported(self):
        self.assertEqual(
            planted.imported(),
            "imported",
            "the tests must import the source, not the copy of it that is installed",
        )

    def test_shell(self):
        self.assertEqual(
            subprocess.run(
                [Path(sysconfig.get_path("scripts")) / "planted-shell", "shell"],
                capture_output=True,
                encoding="utf-8",
            ).stdout,
            "shell\\n",
            "the script that the shell starts must run the source",
        )
"""
)


def run_copied(scenario: Path) -> subprocess.CompletedProcess[str]:
    """
    Replays mutations of a project that is installed as a copy, not by its path,
    in a virtual environment whose path has spaces in it.
    """

    project = scenario / "the project's folder"
    create_project(
        project,
        {
            ".gitignore": ".venv/\n",
            "src/planted.py": INSTALLED,
            "tests/test_copied.py": TEST_COPIED,
            "tests/mutations/copied.toml": "".join(
                declare(
                    name,
                    "src/planted.py",
                    f'return "{name}"',
                    'return "mutated"',
                    f"test_copied.CopiedTests.test_{name}",
                )
                for name in ("imported", "shell")
            ),
        },
    )
    environment = project / ".venv"
    venv.EnvBuilder(symlinks=True).create(environment)
    folders = {"base": str(environment)}
    modules = Path(sysconfig.get_path("purelib", "venv", folders))
    scripts = Path(sysconfig.get_path("scripts", "venv", folders))
    # The tool's packages, and a copy of the source.
    (modules / "planted.pth").write_text(PACKAGES, encoding="utf-8")
    shutil.copy(project / "src" / "planted.py", modules)
    # As uv writes a script for a Python whose path has spaces in it. The script
    # may import from __future__, which must come first.
    (scripts / "planted-shell").write_text(
        "#!/bin/sh\n"
        f"'''exec' {shlex.quote(str(scripts / 'python'))} \"$0\" \"$@\"\n"
        "' '''\n"
        "from __future__ import annotations\n"
        "import sys\nfrom planted import main\nsys.exit(main())\n",
        encoding="utf-8",
    )
    (scripts / "planted-shell").chmod(0o755)
    (scenario / "tmp").mkdir()

    return subprocess.run(
        [scripts / "python", project / "tests" / "replay_mutations.py"],
        cwd=scenario,
        env=os.environ
        | {"TMPDIR": str(scenario / "tmp"), "PLANTED_RUNS": str(scenario / "runs")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


GATE_TESTS = (
    RECORD_RUN
    + """\
import time
import unittest
from pathlib import Path

import planted


class GateTests(unittest.TestCase):
    def test_gate(self):
        if planted.is_open():
            # Waits for another mutation that is replayed at the same time.
            gate = Path(os.environ["PLANTED_GATE"])
            started = time.time()
            (gate / f"{os.getpid()}.started").touch()
            deadline = time.monotonic() + float(os.environ["PLANTED_WAIT"])

            while (
                len(list(gate.glob("*.started"))) < 2 and time.monotonic() < deadline
            ):
                time.sleep(0.01)

            (gate / f"{os.getpid()}.txt").write_text(
                f"{started} {time.time()}", encoding="utf-8"
            )

        self.assertFalse(planted.is_open(), "the gate must stay shut")
"""
)


def run_gate(scenario: Path, wait: str, *arguments: str) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": "def is_open():\n    return False\n",
            "tests/test_gate.py": GATE_TESTS,
            "tests/mutations/gate.toml": "".join(
                declare(
                    name,
                    "src/planted.py",
                    "return False",
                    f"return {value}",
                    "test_gate.GateTests.test_gate",
                )
                for name, value in (("one", "True"), ("two", "1"))
            ),
        },
    )
    (scenario / "gate").mkdir()
    result = run_tool(
        project, *arguments, PLANTED_GATE=str(scenario / "gate"), PLANTED_WAIT=wait
    )

    return {
        "result": result,
        # When each mutated run started and ended, in the order in which they started.
        "runs": sorted(
            tuple(map(float, path.read_text().split()))
            for path in (scenario / "gate").glob("*.txt")
        ),
    }


SLOW_TESTS = (
    RECORD_RUN
    + """\
import time
import unittest

import planted


class SlowTests(unittest.TestCase):
    def test_slow(self):
        if planted.is_slow():
            time.sleep(0.7)

        self.assertFalse(planted.is_slow(), "nothing must be slow")
"""
)


# Enough mutations that some are still waiting when the tool is interrupted,
# also if it replays one more at a time than it should.
INTERRUPTED = ("one", "two", "three", "four", "five", "six", "seven", "eight")


def run_interrupted(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": "def is_slow():\n    return False\n",
            "tests/test_slow.py": SLOW_TESTS,
            "tests/mutations/slow.toml": "".join(
                declare(
                    name,
                    "src/planted.py",
                    "return False",
                    f"return {number}",
                    "test_slow.SlowTests.test_slow",
                )
                for number, name in enumerate(INTERRUPTED, start=1)
            ),
        },
    )
    (scenario / "tmp").mkdir()

    with subprocess.Popen(
        [sys.executable, project / "tests" / "replay_mutations.py"],
        env=os.environ
        | {"TMPDIR": str(scenario / "tmp"), "PLANTED_RUNS": str(scenario / "runs")},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
    ) as process:
        assert process.stdout is not None
        # Nobody listens after the first line, which interrupts the tool
        # when it reports the next mutation.
        line = process.stdout.readline()
        runs = len(get_runs(scenario))
        process.stdout.close()

        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            raise

    return {
        "line": line,
        "runs when the line came": runs,
        "runs": len(get_runs(scenario)),
        "left over": os.listdir(scenario / "tmp"),
    }


TEST_VALID = """\
import unittest


class PlantedTests(unittest.TestCase):
    limit = 1

    def test_double(self):
        pass


class HelperTests(unittest.TestCase):
    def test_only_here(self):
        pass
"""

VALID = ("src/planted.py", "number * 2", "number * 3", T + "test_double")

# What is wrong with a declaration, and the declaration: the valid one, with these
# keys changed or left out.
INVALID: list[tuple[str, dict[str, object]]] = [
    ("name must be a str", {"name": None}),
    ("file must be a str", {"file": None}),
    ("old must be a str", {"old": None}),
    ("", {}),
    ("new must be a str", {"new": None}),
    ("tests must be a list", {"tests": None}),
    ("name must be a str", {"name": 5}),
    ("file must be a str", {"file": ["src/planted.py"]}),
    ("old must be a str", {"old": True}),
    ("new must be a str", {"new": 1.5}),
    ("tests must be a list", {"tests": "test_planted.PlantedTests.test_double"}),
    ("unknown key test", {"test": ["test_planted.PlantedTests.test_double"]}),
    ("name must be in kebab case", {"name": "Capital"}),
    ("name must be in kebab case", {"name": "snake_case"}),
    ("name must be in kebab case", {"name": "trailing-"}),
    ("name must be in kebab case", {"name": "-leading"}),
    ("name must be in kebab case", {"name": "double--hyphen"}),
    ("name must be in kebab case", {"name": ""}),
    ("name must be in kebab case", {"name": "../escape"}),
    ("name must be in kebab case", {"name": "two\nlines"}),
    ("name must be in kebab case", {"name": "nul\0"}),
    ("name is already used by another mutation", {"name": "mutation-4"}),
    ("file src/missing.py is not a file of the project", {"file": "src/missing.py"}),
    ("file ../outside.py is not a file of the project", {"file": "../outside.py"}),
    (
        "file {project}/src/planted.py is not a file of the project",
        {"file": "{project}/src/planted.py"},
    ),
    ("file src is not a file of the project", {"file": "src"}),
    ("file ignored.py is not a file of the project", {"file": "ignored.py"}),
    (
        "file tests/mutations/z-valid.toml is not a file of the project",
        {"file": "tests/mutations/z-valid.toml"},
    ),
    ("file .replay/kept.py is not a file of the project", {"file": ".replay/kept.py"}),
    (
        "old must occur once in src/planted.py, but occurs 0 times",
        {"old": "number * 9"},
    ),
    ("old must occur once in src/planted.py, but occurs 2 times", {"old": "number"}),
    (
        f"old must occur once in src/planted.py, but occurs {len(DOUBLE) + 1} times",
        {"old": ""},
    ),
    ("new is the same as old", {"new": "number * 2"}),
    ("the mutated file is not valid Python: ", {"new": "number * ("}),
    ("the mutated file is not valid Python: ", {"new": "number * 2\0"}),
    ("tests is empty", {"tests": []}),
    ("test 5 is not of the form module.Class.method", {"tests": [5]}),
    (
        "test 'PlantedTests.test_double' is not of the form module.Class.method",
        {"tests": ["PlantedTests.test_double"]},
    ),
    (
        "test test_planted.PlantedTests.test_double is named more than once",
        {"tests": ["test_planted.PlantedTests.test_double"] * 2},
    ),
    (
        "test test_missing.PlantedTests.test_double was not found in tests/test_missing.py",
        {"tests": ["test_missing.PlantedTests.test_double"]},
    ),
    (
        "test test_planted.OtherTests.test_double was not found in tests/test_planted.py",
        {"tests": ["test_planted.OtherTests.test_double"]},
    ),
    (
        "test test_planted.PlantedTests.test_triple was not found in tests/test_planted.py",
        {"tests": ["test_planted.PlantedTests.test_triple"]},
    ),
    (
        "test test_planted.PlantedTests.test_only_here was not found in tests/test_planted.py",
        {"tests": ["test_planted.PlantedTests.test_only_here"]},
    ),
    (
        "test test_broken.PlantedTests.test_double was not found in tests/test_broken.py",
        {"tests": ["test_broken.PlantedTests.test_double"]},
    ),
    (
        "test test_nul.PlantedTests.test_double was not found in tests/test_nul.py",
        {"tests": ["test_nul.PlantedTests.test_double"]},
    ),
    (
        "test sub.test_planted.PlantedTests.test_double was not found in tests/sub/test_planted.py",
        {"tests": ["sub.test_planted.PlantedTests.test_double"]},
    ),
    (
        "test test_planted.PlantedTests.test_second was not found in tests/test_planted.py",
        {"tests": [T + "test_double", T + "test_second"]},
    ),
    ("checks must be a list", {"tests": [], "checks": "ci"}),
    ("checks must be a list", {"tests": [], "checks": 5}),
    ("tests must be empty if checks are named", {"checks": ["ci"]}),
    ("checks is empty", {"tests": [], "checks": []}),
    ("check 5 is not a name", {"tests": [], "checks": [5]}),
    ("check '' is not a name", {"tests": [], "checks": [""]}),
    ("check ci is named more than once", {"tests": [], "checks": ["ci", "ci"]}),
    ("check 5 is not a name", {"tests": [], "checks": ["ci", 5]}),
    ("check b is named more than once", {"tests": [], "checks": ["a", "b", "b"]}),
    ("unknown key check", {"tests": [], "check": ["ci"]}),
    (
        "old must occur once in src/planted.py, but occurs 0 times",
        {"old": "number * 9", "tests": [], "checks": ["ci"]},
    ),
    ("new is the same as old", {"new": "number * 2", "tests": [], "checks": ["ci"]}),
    (
        "the mutated file is not valid Python: ",
        {"new": "number * (", "tests": [], "checks": ["ci"]},
    ),
    (
        "file src is not a file of the project",
        {"file": "src", "tests": [], "checks": ["ci"]},
    ),
]


def run_invalid(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    entries = "".join(
        "[[mutation]]\n"
        + "".join(
            f"{key} = {json.dumps(value).replace('{project}', project.as_posix())}\n"
            for key, value in (
                {"name": f"mutation-{number}"}
                | dict(zip(("file", "old", "new"), VALID))
                | {"tests": [VALID[3]]}
                | changes
            ).items()
            if value is not None
        )
        + "\n"
        for number, (_, changes) in enumerate(INVALID, start=1)
    )
    create_project(
        project,
        {
            ".gitignore": "ignored.py\n",
            "ignored.py": DOUBLE,
            ".replay/kept.py": DOUBLE,
            "src/planted.py": DOUBLE,
            "tests/test_planted.py": TEST_VALID,
            "tests/test_broken.py": "class PlantedTests(:\n",
            "tests/test_nul.py": b"\0",
            "tests/mutations/a-not-toml.toml": "[[mutation]\n",
            "tests/mutations/b-not-text.toml": b"\xff",
            "tests/mutations/c-another-key.toml": 'title = "x"\n\n'
            + declare("in-c", *VALID),
            "tests/mutations/d-not-a-list.toml": 'mutation = "x"\n',
            "tests/mutations/e-empty.toml": "",
            "tests/mutations/f-not-tables.toml": 'mutation = [1, "x"]\n',
            "tests/mutations/g-entries.toml": entries,
            "tests/mutations/sub/h-empty.toml": "",
            # The names that the files above could not declare are free.
            "tests/mutations/z-valid.toml": declare("in-z", *VALID)
            + declare("mutation-1", *VALID)
            + declare("mutation-4", *VALID)
            + declare("in-c", *VALID),
        },
    )
    (scenario / "outside.py").write_text(DOUBLE, encoding="utf-8")
    kept = get_kept(project)

    return {
        "verify": run_tool(project, "--verify"),
        "replay": run_tool(project),
        "named": run_tool(project, "in-z"),
        "kept": get_kept(project) == kept,
        "runs": get_runs(scenario),
    }


def run_valid(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": DOUBLE,
            "src/data.txt": "a needle\n",
            "tests/test_planted.py": TEST_VALID,
            "tests/sub/test_deep.py": TEST_VALID,
            "tests/mutations/valid.toml": declare("python", *VALID)
            + declare(
                "not-python",
                "src/data.txt",
                "needle",
                "thread (",
                "sub.test_deep.HelperTests.test_only_here",
                "test_planted.PlantedTests.test_double",
            ),
        },
    )
    without_checks = run_tool(project, "--verify")
    (project / "tests" / "mutations" / "checked.toml").write_text(
        declare(
            "checked-by-ci",
            "src/data.txt",
            "needle",
            "thread",
            checks=("ci-one", "ci-two"),
        ),
        encoding="utf-8",
    )

    return {
        "without checks": without_checks,
        "result": run_tool(project, "--verify"),
        "kept": (project / ".replay").exists(),
        "runs": get_runs(scenario),
    }


def run_nothing_declared(scenario: Path) -> list[subprocess.CompletedProcess[str]]:
    results = []

    for name, files in (
        ("no-folder", {}),
        ("no-toml-file", {"tests/mutations/notes.txt": declare("in-notes", *VALID)}),
        ("nothing-valid", {"tests/mutations/empty.toml": ""}),
    ):
        project = scenario / name / "project"
        create_project(
            project,
            {"src/planted.py": DOUBLE, "tests/test_planted.py": TEST_VALID} | files,
        )
        results += [run_tool(project, "--verify"), run_tool(project)]

    return results


def run_without_git(scenario: Path) -> dict[str, subprocess.CompletedProcess[str]]:
    files: dict[str, str | bytes] = {
        "src/planted.py": DOUBLE,
        "tests/test_planted.py": TEST_VALID,
        "tests/mutations/valid.toml": declare("python", *VALID),
    }
    create_project(scenario / "no-git" / "project", files)
    create_project(scenario / "no-repository" / "project", files)
    shutil.rmtree(scenario / "no-repository" / "project" / ".git")
    (scenario / "empty").mkdir()

    return {
        "no git": run_tool(
            scenario / "no-git" / "project", "--verify", PATH=str(scenario / "empty")
        ),
        # Git must not find a repository that the temporary directory is in.
        "no repository": run_tool(
            scenario / "no-repository" / "project",
            "--verify",
            GIT_CEILING_DIRECTORIES=str(scenario / "no-repository"),
        ),
    }


# Arguments that can't be used, and what is reported about them.
WRONG_ARGUMENTS = [
    (("--jobs", "0"), "--jobs must be at least 1"),
    (("--jobs", "-1"), "--jobs must be at least 1"),
    (("--jobs", "1.5"), "argument --jobs: invalid int value: '1.5'"),
    (("--jobs", "many"), "argument --jobs: invalid int value: 'many'"),
    (("--timeout", "0"), "--timeout must be more than 0"),
    (("--timeout", "-1"), "--timeout must be more than 0"),
    (("--timeout", "long"), "argument --timeout: invalid float value: 'long'"),
    (("--unknown",), "unrecognized arguments: --unknown"),
]


def run_wrong_arguments(scenario: Path) -> dict[str, Any]:
    project = scenario / "project"
    create_project(
        project,
        {
            "src/planted.py": DOUBLE,
            "tests/test_fine.py": TEST_FINE,
            "tests/mutations/valid.toml": declare(
                "python",
                "src/planted.py",
                "number * 2",
                "number * 3",
                "test_fine.FineTests.test_double",
            ),
        },
    )

    return {
        "results": [run_tool(project, *arguments) for arguments, _ in WRONG_ARGUMENTS],
        "help": run_tool(project, "--help"),
        "runs": get_runs(scenario),
        # The smallest values that are accepted.
        "accepted": run_tool(project, *("--jobs", "1"), *("--timeout", "60.5")),
    }


# The scenarios that take longest come first, so that the last ones to end are short.
SCENARIOS: dict[str, Callable[[Path], Any]] = {
    "chain": run_chain,
    "reads": run_reads,
    "verdicts": run_verdicts,
    "in time": run_in_time,
    "hang": run_hang,
    # Two seconds for a second mutation to start: on a busy machine, half a second
    # was not always enough for two runs started together.
    "one at a time": lambda scenario: run_gate(scenario, "2"),
    "declarations": run_declarations,
    "wrong arguments": run_wrong_arguments,
    "interrupted": run_interrupted,
    "nothing declared": run_nothing_declared,
    "invalid": run_invalid,
    "stuck": run_stuck,
    "broken": run_broken,
    "names": run_names,
    "without git": run_without_git,
    "two at a time": lambda scenario: run_gate(scenario, "60", "--jobs", "2"),
    "valid": run_valid,
    "surroundings": run_surroundings,
    "installed": run_installed,
    "copied": run_copied,
}


class ReplayMutationsTests(unittest.TestCase):
    root: Path
    scenarios: dict[str, Future[Any]]
    # The whole output of the tool is shown when it is not the one expected.
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        # The scenarios don't depend on each other, so four of them run at a time,
        # to save time. Each of them works in a directory of its own.
        pool = cls.enterClassContext(ThreadPoolExecutor(max_workers=4))
        cls.scenarios = {
            name: pool.submit(run, cls.root / name) for name, run in SCENARIOS.items()
        }

    def get(self, scenario: str) -> Any:
        try:
            return self.scenarios[scenario].result()
        except (OSError, ValueError, LookupError, subprocess.SubprocessError) as error:
            self.fail(
                f"the tool must replay the planted project {scenario!r} to the end, "
                f"but: {error!r}"
            )

    def replay_folder(self, scenario: str) -> str:
        return str(self.root / scenario / "project" / ".replay")

    def check(
        self,
        result: subprocess.CompletedProcess[str],
        rule: str,
        status: int,
        output: str,
    ) -> None:
        """
        Checks the exit status of the tool and everything that it printed.
        """

        self.assertEqual(result.stdout, output, rule)
        self.assertEqual(result.stderr, "", f"{rule}, without any other message")
        self.assertEqual(result.returncode, status, rule)

    def check_line(self, scenario: str, rule: str, lines: str) -> None:
        output = self.get(scenario)["result"].stdout
        self.assertIn(lines, output, rule)

    # What counts as caught.

    def test_caught_mutation(self) -> None:
        for name in ("project", "hook"):
            self.check_line(
                "verdicts",
                "a mutation must be reported as caught if exactly the tests that it "
                f"names fail an assertion ({name})",
                f"caught: {name}\n",
            )

    def test_surviving_mutation(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if the test that it names "
            "passes",
            "NOT CAUGHT: survivor\n"
            "    did not fail: test_planted.PlantedTests.test_double\n",
        )

    def test_one_named_test_passing(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if one of the tests that it "
            "names passes, although another one fails",
            "NOT CAUGHT: half-survivor\n"
            "    did not fail: test_planted.PlantedTests.test_double\n"
            "    The output",
        )

    def test_another_test_failing(self) -> None:
        for name, test in (
            ("extra", "test_planted.PlantedTests.test_double_again"),
            ("extra-in-another-file", "test_other.OtherTests.test_triple_again"),
        ):
            self.check_line(
                "verdicts",
                "a mutation must be reported as not caught if a test fails that it "
                f"doesn't name ({name})",
                f"NOT CAUGHT: {name}\n    unexpected: {test}\n",
            )

    def test_unexpected_failures_are_sorted(self) -> None:
        self.check_line(
            "verdicts",
            "the tests that fail unexpectedly must be listed in alphabetical order",
            "NOT CAUGHT: many-extras\n"
            + "".join(
                f"    unexpected: test_many.ManyTests.test_{letter}\n"
                for letter in "bcdef"
            ),
        )

    def test_error_is_not_a_failed_assertion(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if the test that it names "
            "ends in an error instead of failing an assertion",
            "NOT CAUGHT: error\n"
            "    error instead of a failed assertion: "
            "test_planted.PlantedTests.test_halve\n",
        )

    def test_error_in_one_subtest(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if one subtest of the test "
            "that it names ends in an error, although another one fails an assertion",
            "NOT CAUGHT: error-in-a-subtest\n"
            "    error instead of a failed assertion: "
            "test_planted.PlantedTests.test_clamp\n",
        )

    def test_failed_subtests_count_as_their_test(self) -> None:
        self.check_line(
            "verdicts",
            "a test whose subtests fail an assertion must count as one failed test",
            "caught: subtests-fail\n",
        )

    def test_unexpected_success_is_not_caught(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if a test that it doesn't "
            "name passes although it is expected to fail",
            "NOT CAUGHT: unexpected-success\n"
            "    unexpected: test_expected.ExpectedTests.test_known_flaw "
            "(unexpected success)\n",
        )

    def test_set_up_error_is_not_caught(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if the tests that it names "
            "are not run because setUpClass ends in an error",
            "NOT CAUGHT: set-up-error\n"
            "    did not fail: test_setup.SetupTests.test_prepared\n"
            "    unexpected: setUpClass (test_setup.SetupTests)\n",
        )

    def test_import_error_is_not_caught(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught if the test file can't be "
            "imported",
            "NOT CAUGHT: import-error\n"
            "    did not fail: test_planted.PlantedTests.test_double\n"
            "    unexpected: unittest.loader._FailedTest.test_planted\n",
        )

    def test_crash_is_not_caught(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation must be reported as not caught, with the exit status, if "
            "the tests end without a result",
            "NOT CAUGHT: crash\n"
            "    did not fail: test_planted.PlantedTests.test_stay\n"
            "    unexpected: the tests ended with exit status 3 and no result\n",
        )

    def test_mutation_of_a_test_helper(self) -> None:
        self.check_line(
            "verdicts",
            "the tests must be run from the copy of the project, so that a mutation "
            "of a file in tests is caught",
            "caught: helper-mutated\n",
        )

    def test_mutation_is_seen_by_started_programs(self) -> None:
        self.check_line(
            "verdicts",
            "a program that a test starts must load the mutated copy of the source",
            "caught: seen-by-a-child\n",
        )

    def test_tests_in_two_files(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation may name tests in more than one test file",
            "caught: two-files\n",
        )

    def test_only_named_test_files_are_run(self) -> None:
        self.check_line(
            "verdicts",
            "only the test files of the named tests must be run, also if they are "
            "in a subfolder",
            "caught: only-named-files\n",
        )

    def test_bytes_that_are_not_text_are_kept(self) -> None:
        self.check_line(
            "verdicts",
            "a mutation of a file that is not text must leave the other bytes alone",
            "caught: binary-kept\n",
        )

    def test_mutation_checked_by_ci_is_not_replayed(self) -> None:
        output = self.get("verdicts")["result"].stdout
        rule = (
            "a mutation that names checks of CI instead of tests must be listed "
            "with its checks and not be replayed, and it must not count as caught"
        )
        self.assertIn(
            "checked by CI, not replayed: checked-by-ci (ci-one, ci-two)\n",
            output,
            rule,
        )
        self.assertNotIn("caught: checked-by-ci\n", output, rule)
        self.assertIn(
            "8 of 19 mutations were caught (0 of them without being replayed).\n"
            "1 mutations are checked by CI, and were not replayed.\n",
            output,
            rule,
        )

    def test_whole_report(self) -> None:
        self.check(
            self.get("verdicts")["result"],
            "a replay must report every mutation once, in the order of the "
            "declarations, files in alphabetical order, then the number of mutations "
            "caught, and exit with status 1 if a mutation was not caught",
            1,
            VERDICTS_OUTPUT.format(replay=self.replay_folder("verdicts")),
        )

    def test_test_files_are_run_once_per_mutation(self) -> None:
        self.get("verdicts")
        self.assertEqual(
            {
                name: get_runs(self.root / "verdicts").count(name)
                for name in set(get_runs(self.root / "verdicts"))
            },
            {
                # Unmutated alone and with test_other, then once for each mutation
                # that names one of its tests.
                "test_planted": 2 + 14,
                "test_other": 2 + 2,
                "test_many": 1 + 1,
                "test_expected": 1 + 1,
                "test_setup": 1 + 1,
                "sub.test_deep": 1 + 1,
            },
            "each set of test files must be run once without a mutation, "
            "and once for each mutation that names tests in it",
        )

    def test_output_of_the_tests_is_kept(self) -> None:
        self.get("verdicts")

        for name, message in (
            ("project", "AssertionError: 9 != 6 : double must return twice the number"),
            ("project", "test_is_even (test_planted.PlantedTests.test_is_even) ... ok"),
            ("hook", "printed by a test"),
            ("extra", "AssertionError: 20 != 10 : double must also double 5"),
            ("error", "ZeroDivisionError: division by zero"),
        ):
            self.assertIn(
                message,
                read(Path(self.replay_folder("verdicts"), f"{name}.log")),
                "the output of the tests of a mutation must be kept, so that the "
                "message of each failed test can be read, which tests passed, "
                f"and what they printed ({name})",
            )

    def test_output_of_an_earlier_replay_is_replaced(self) -> None:
        self.get("chain")
        self.assertEqual(
            read(Path(self.replay_folder("chain"), "survivor.log")).count("\nRan "),
            1,
            "the output that is kept of a mutation must be that of its last replay, "
            "without the output of the replays before it",
        )

    def test_tests_are_run_by_the_python_of_the_tool(self) -> None:
        self.check(
            self.get("surroundings")["python"],
            "the tests must be run by the Python that runs the tool, also if PATH "
            "names another program as Python",
            0,
            "caught: python\n"
            "1 of 1 mutations were caught (0 of them without being replayed).\n",
        )

    def test_tests_run_in_the_environment_of_the_copy(self) -> None:
        self.check(
            self.get("installed"),
            "the tests must run in the tool's virtual environment with the copy in "
            "place of the project, also when they start its scripts directly or "
            "through PATH without PYTHONPATH, as heretic's tests do, and also when "
            "the project is installed there by its src folder and by its own folder "
            "and named on PYTHONPATH, through a symbolic link. The other programs of "
            "the environment must stay as they are, the other folders of PATH must "
            "stay on it, the other folders on the tool's PYTHONPATH must be on the "
            "path of the tests, and a program that a test starts must not find the "
            "tests",
            0,
            "caught: imported\n"
            "caught: script\n"
            "caught: found\n"
            "caught: flat\n"
            "4 of 4 mutations were caught (0 of them without being replayed).\n",
        )

    def test_tests_run_the_source_of_a_project_installed_as_a_copy(self) -> None:
        self.check(
            self.get("copied"),
            "the copy's src folder must come before the tool's packages, so that a "
            "copy of the project installed there is not imported in its place, and "
            "a script of the environment that the shell starts, as uv and pip write "
            "it for a Python whose path has spaces in it, must run with the Python "
            "of the copy's environment",
            0,
            "caught: imported\n"
            "caught: shell\n"
            "2 of 2 mutations were caught (0 of them without being replayed).\n",
        )

    def test_executable_files_stay_executable(self) -> None:
        self.check(
            self.get("surroundings")["executable"],
            "a file of the project that can be executed must be one in the copy too",
            0,
            "caught: executable\n"
            "1 of 1 mutations were caught (0 of them without being replayed).\n",
        )

    def test_project_is_not_changed(self) -> None:
        for scenario in ("verdicts", "hang"):
            self.assertTrue(
                self.get(scenario)["unchanged"],
                "a replay must leave every file of the project as it was, also if "
                f"the tests crash or are stopped ({scenario})",
            )

    def test_copies_are_removed(self) -> None:
        for scenario in ("verdicts", "hang", "interrupted"):
            self.assertEqual(
                self.get(scenario)["left over"],
                [],
                "a replay must remove the copies of the project from the temporary "
                f"directory, also if the tests crash or are stopped ({scenario})",
            )

    # Tests that take too long.

    def test_tests_are_stopped_after_the_time_limit(self) -> None:
        hang = self.get("hang")
        self.check(
            hang["result"],
            "a mutation must be reported as not caught, with the time limit, if its "
            "tests take longer than --timeout allows (here 4 seconds, and tests "
            "that take 6 seconds), and the other mutations must still be replayed",
            1,
            HANG_OUTPUT.format(replay=self.replay_folder("hang")),
        )

    def test_tests_within_the_time_limit_are_not_stopped(self) -> None:
        self.check(
            self.get("in time"),
            "tests that end within --timeout must not be stopped (here 8 seconds, "
            "and tests that take 4.2 seconds)",
            0,
            "caught: in-time\n"
            "1 of 1 mutations were caught (0 of them without being replayed).\n",
        )

    def test_unmutated_tests_are_stopped_after_the_time_limit(self) -> None:
        self.check(
            self.get("stuck"),
            "a mutation must be reported as not caught, with the time limit, if its "
            "tests take longer than --timeout allows without the mutation",
            1,
            STUCK_OUTPUT.format(replay=self.replay_folder("stuck")),
        )
        self.assertEqual(
            get_runs(self.root / "stuck"),
            ["test_stuck"],
            "a mutation must not be replayed if its tests are stopped without it",
        )

    def test_started_programs_are_stopped_with_the_tests(self) -> None:
        hang = self.get("hang")
        self.assertEqual(
            len(hang["pids"]),
            8,
            "each of the four planted tests must have recorded the two programs "
            f"that it started, but the tool reported: {hang['result'].stdout}",
        )
        self.assertEqual(
            hang["running"],
            [],
            "the programs that the tests started, and the programs that those "
            "started, must be stopped with the tests, also if they ignore a request "
            "to end",
        )

    # Tests that fail without the mutation.

    def test_broken_tests_prove_nothing(self) -> None:
        self.check(
            self.get("broken"),
            "a mutation must be reported as not caught, with the tests that fail, "
            "end in an error or pass although they are expected to fail, in "
            "alphabetical order, if the test files that it names don't pass without it",
            1,
            BROKEN_OUTPUT.format(replay=self.replay_folder("broken")),
        )

    def test_mutation_is_not_replayed_on_broken_tests(self) -> None:
        self.get("broken")
        runs = get_runs(self.root / "broken")
        self.assertEqual(
            (runs.count("test_broken"), runs.count("test_fine")),
            # Unmutated: test_broken alone and with test_fine, test_fine alone.
            # Mutated: test_fine once.
            (2, 3),
            "a mutation must not be replayed if its tests fail without it",
        )

    def test_output_of_the_unmutated_tests_is_kept(self) -> None:
        self.get("broken")
        self.assertIn(
            "AssertionError: 6 != 7 : broken on purpose (a)",
            read(Path(self.replay_folder("broken"), "unmutated test_broken.log")),
            "the output of the tests without the mutation must be kept",
        )

    # What is replayed again.

    def check_chain(self, step: int, rule: str, replayed: tuple[str, ...]) -> None:
        chain = self.get("chain")
        self.check(
            chain[step][0],
            rule,
            1,
            get_chain_output(replayed).format(replay=self.replay_folder("chain")),
        )
        self.assertEqual(
            chain[step][1] - (chain[step - 1][1] if step else 0),
            # The tests are run unmutated once, then once for each mutation that is
            # replayed. The one that is not caught is replayed every time.
            1 + len(replayed) + 1,
            f"{rule}, and not only be reported that way",
        )

    def test_unknown_mutations_are_replayed(self) -> None:
        self.check_chain(
            0, "every mutation must be replayed if nothing is known about it yet", CHAIN
        )

    def test_caught_mutations_are_not_replayed_again(self) -> None:
        self.check_chain(
            1,
            "a mutation that was caught must not be replayed again if nothing has "
            "changed, and one that was not caught must be",
            (),
        )

    def test_damaged_knowledge_is_not_used(self) -> None:
        self.check_chain(
            2,
            "a mutation must be replayed again if what is kept about it can't be "
            "used: text that is not JSON, a list, inputs that are a number",
            ("three", "four", "five"),
        )

    def test_unrelated_changes_cause_no_replay(self) -> None:
        self.check_chain(
            3,
            "a mutation must not be replayed again if only files changed or "
            "appeared that its tests didn't read",
            (),
        )

    def test_change_of_the_tool_causes_a_replay(self) -> None:
        self.check_chain(
            4, "every mutation must be replayed again if the tool has changed", CHAIN
        )

    def test_change_of_the_installed_packages_causes_a_replay(self) -> None:
        self.check_chain(
            5,
            "every mutation must be replayed again if the installed packages "
            "have changed",
            CHAIN,
        )

    def test_change_of_the_mutated_file_causes_a_replay(self) -> None:
        self.check_chain(
            6,
            "every mutation must be replayed again if the file that it mutates "
            "has changed",
            CHAIN,
        )

    def test_change_of_a_package_causes_a_replay(self) -> None:
        self.check_chain(
            7,
            "every mutation must be replayed again if an installed package has "
            "another version",
            CHAIN,
        )
        self.check_chain(
            8,
            "every mutation must be replayed again if an installed package has "
            "another name",
            CHAIN,
        )

    def test_change_of_what_the_tests_read_causes_a_replay(self) -> None:
        reads = self.get("reads")
        names = [*READS, "mutated-file"]
        unread = ("nothing", "unchanged-folder")
        self.check(
            reads["first"],
            "every mutation must be caught, whichever way its tests read the project",
            0,
            "".join(f"caught: {name}\n" for name in names)
            + "14 of 14 mutations were caught (0 of them without being replayed).\n",
        )
        self.check(
            reads["second"],
            "a mutation must be replayed again if something that its tests read "
            "has changed: a file, also if it was opened through a relative path, "
            "through a path that is given as bytes, through a descriptor, before a "
            "program was started or by a program that the tests started, also one "
            "that was killed; the entries of a folder, also of the working "
            "directory and of the project's folder; a file that was missing; the "
            "mutated file. A mutation whose tests read none of this, or listed "
            "a folder whose entries are the same, must not be replayed",
            0,
            "".join(f"caught, not replayed: {name}\n" for name in unread)
            + "".join(f"caught: {name}\n" for name in names if name not in unread)
            + "14 of 14 mutations were caught (2 of them without being replayed).\n",
        )

    def test_replays_after_a_change_are_real(self) -> None:
        reads = self.get("reads")
        runs = get_runs(self.root / "reads")
        self.assertEqual(
            (
                len(reads["runs"]),
                len(runs),
                runs.count("test_read_nothing"),
                runs.count("test_read_unchanged_folder"),
            ),
            # Fourteen test files, each run unmutated and mutated; twelve of them twice.
            (28, 52, 2, 2),
            "the tests of a mutation must be run again if what they read has "
            "changed, and not otherwise",
        )

    def test_change_of_a_declaration_causes_a_replay(self) -> None:
        declarations = self.get("declarations")
        names = ("new-changed", "old-changed", "file-changed", "tests-changed")
        self.check(
            declarations["first"],
            "every mutation must be caught",
            0,
            "".join(f"caught: {name}\n" for name in (*names, "same"))
            + "5 of 5 mutations were caught (0 of them without being replayed).\n",
        )
        self.check(
            declarations["second"],
            "a mutation must be replayed again if its declaration has changed "
            "(the new text, the old text, the file or the tests), "
            "and the others must not",
            0,
            "caught, not replayed: same\n"
            + "".join(f"caught: {name}\n" for name in names)
            + "5 of 5 mutations were caught (1 of them without being replayed).\n",
        )
        self.assertEqual(
            (
                len(declarations["runs"]),
                len(get_runs(self.root / "declarations")),
            ),
            (1 + 5, 1 + 5 + 1 + 4),
            "exactly the mutations whose declaration has changed must be replayed",
        )

    # Which mutations are replayed.

    def test_named_mutations(self) -> None:
        names = self.get("names")
        self.check(
            names["named"],
            "only the mutations that are named on the command line must be "
            "replayed, in the order of their declarations",
            0,
            "caught: first\n"
            "caught: third\n"
            "2 of 2 mutations were caught (0 of them without being replayed).\n",
        )
        self.assertEqual(
            (get_runs(self.root / "names"), names["kept"]),
            (
                ["test_fine"] * 3,
                [
                    "first.json",
                    "first.log",
                    "third.json",
                    "third.log",
                    "unmutated test_fine.log",
                ],
            ),
            "the mutations that are not named must not be replayed",
        )

    def test_named_mutation_checked_by_ci(self) -> None:
        names = self.get("names")
        self.check(
            names["checked"],
            "a named mutation that names checks of CI instead of tests must be "
            "listed with its checks and not be replayed, and it must not count as "
            "caught",
            0,
            "checked by CI, not replayed: checked (ci-step)\n"
            "0 of 0 mutations were caught (0 of them without being replayed).\n"
            "1 mutations are checked by CI, and were not replayed.\n",
        )
        self.assertEqual(
            names["all kept"],
            names["kept"],
            "nothing must be run or kept for a mutation that CI checks",
        )

    def test_unknown_name(self) -> None:
        names = self.get("names")
        self.check(
            names["unknown"],
            "names that no mutation has must be reported, with exit status 1",
            1,
            "No mutation is named fourth.\nNo mutation is named fifth.\n",
        )
        self.assertEqual(
            names["runs"],
            [],
            "nothing must be replayed if a name is unknown",
        )

    def test_one_mutation_at_a_time(self) -> None:
        gate = self.get("one at a time")
        self.check(
            gate["result"],
            "every mutation must be caught",
            0,
            "caught: one\ncaught: two\n"
            "2 of 2 mutations were caught (0 of them without being replayed).\n",
        )
        rule = "without --jobs, one mutation must be replayed at a time"
        self.assertEqual(len(gate["runs"]), 2, rule)
        (_, first_ended), (second_started, _) = gate["runs"]
        self.assertLessEqual(first_ended, second_started, rule)

    def test_several_mutations_at_a_time(self) -> None:
        gate = self.get("two at a time")
        self.check(
            gate["result"],
            "every mutation must be caught",
            0,
            "caught: one\ncaught: two\n"
            "2 of 2 mutations were caught (0 of them without being replayed).\n",
        )
        rule = "with --jobs 2, two mutations must be replayed at the same time"
        self.assertEqual(len(gate["runs"]), 2, rule)
        (_, first_ended), (second_started, _) = gate["runs"]
        self.assertLess(second_started, first_ended, rule)

    def test_verdicts_are_reported_at_once(self) -> None:
        interrupted = self.get("interrupted")
        self.assertEqual(
            interrupted["line"],
            "caught: one\n",
            "the first mutation must be caught",
        )
        self.assertLess(
            interrupted["runs when the line came"],
            1 + len(INTERRUPTED),
            "each verdict must be printed as soon as it is known, and not when "
            "all mutations have been replayed",
        )

    def test_interrupted_replay_stops(self) -> None:
        self.assertLess(
            self.get("interrupted")["runs"],
            1 + len(INTERRUPTED),
            "if the replay is interrupted, the mutations that are still waiting "
            "must not be replayed",
        )

    # What is wrong with the declarations.

    def get_problems(self) -> str:
        project = (self.root / "invalid" / "project").as_posix()

        return (
            "a-not-toml.toml: \n"
            "b-not-text.toml: 'utf-8' codec can't decode byte 0xff in position 0: "
            "invalid start byte\n"
            "c-another-key.toml: must contain [[mutation]] tables only\n"
            "d-not-a-list.toml: must contain [[mutation]] tables only\n"
            "e-empty.toml: must contain [[mutation]] tables only\n"
            "f-not-tables.toml, mutation 1: is not a table\n"
            "f-not-tables.toml, mutation 2: is not a table\n"
            + "".join(
                f"g-entries.toml, mutation {number}: "
                f"{problem.replace('{project}', project)}\n"
                for number, (problem, _) in enumerate(INVALID, start=1)
                if problem
            )
            + "sub/h-empty.toml: must contain [[mutation]] tables only\n"
            "z-valid.toml, mutation 3: name is already used by another mutation\n"
        )

    def check_problems(self, run: str, rule: str) -> None:
        result = self.get("invalid")[run]
        # What Python says about text that it can't parse depends on its version.
        expected = self.get_problems().splitlines()
        lines = [
            line[: len(problem)] if problem.endswith(": ") else line
            for line, problem in zip(result.stdout.splitlines(), expected)
        ]
        self.assertEqual(lines, expected, rule)
        self.assertEqual(len(result.stdout.splitlines()), len(expected), rule)
        self.assertEqual(result.stderr, "", f"{rule}, without any other message")
        self.assertEqual(result.returncode, 1, rule)

    def test_every_problem_of_the_declarations_is_reported(self) -> None:
        self.check_problems(
            "verify",
            "--verify must report every declaration that can't be used, with its "
            "file, its position in the file and what is wrong with it, also in a "
            "folder below tests/mutations, and exit with status 1",
        )

    def test_messages_of_python_are_passed_on(self) -> None:
        output = self.get("invalid")["verify"].stdout
        self.assertRegex(
            output,
            r"(?m)^a-not-toml\.toml: .*line 1, column \d+",
            "the place where a declarations file stops being TOML must be reported",
        )
        self.assertRegex(
            output,
            r"(?m)^g-entries\.toml, mutation \d+: the mutated file is not valid Python: "
            r".*\(planted\.py, line 2\)",
            "the place where a mutated file stops being Python must be reported",
        )

    def test_nothing_is_replayed_with_invalid_declarations(self) -> None:
        for run in ("replay", "named"):
            self.check_problems(
                run,
                "a replay must report every declaration that can't be used and "
                f"exit with status 1 ({run})",
            )

        invalid = self.get("invalid")
        self.assertEqual(
            (invalid["runs"], invalid["kept"]),
            ([], True),
            "nothing must be replayed or kept if a declaration can't be used, "
            "also if the others can, or if only valid ones are named",
        )

    def test_valid_declarations(self) -> None:
        valid = self.get("valid")
        self.check(
            valid["result"],
            "--verify must accept declarations that apply: also of a file that is "
            "not Python, of tests in a subfolder, and of checks of CI instead of "
            "tests, and count those",
            0,
            "3 mutations are declared, and all of them apply.\n"
            "1 of them are checked by CI, and are not replayed.\n",
        )
        self.check(
            valid["without checks"],
            "--verify must not mention checks of CI if no mutation names them",
            0,
            "2 mutations are declared, and all of them apply.\n",
        )
        self.assertEqual(
            (valid["runs"], valid["kept"]),
            ([], False),
            "--verify must not replay or keep anything",
        )

    def test_no_declarations(self) -> None:
        results = self.get("nothing declared")

        for result in results[:4]:
            self.check(
                result,
                "a project without declarations must be reported, with exit status 1",
                1,
                "No mutation is declared in tests/mutations.\n",
            )

        for result in results[4:]:
            self.check(
                result,
                "only what is wrong with the declarations must be reported "
                "if none of them can be used",
                1,
                "empty.toml: must contain [[mutation]] tables only\n",
            )

    def check_message(
        self, result: subprocess.CompletedProcess[str], rule: str, message: str
    ) -> None:
        self.assertRegex(result.stderr, message, rule)
        self.assertNotIn("Traceback", result.stderr, f"{rule}, without crashing")
        self.assertEqual(
            (result.returncode, result.stdout), (1, ""), f"{rule}, and nothing else"
        )

    def test_git_is_missing(self) -> None:
        self.check_message(
            self.get("without git")["no git"],
            "if git can't be started, that must be reported, with exit status 1",
            "^git could not be run: .*'git'\n$",
        )

    def test_project_is_not_a_repository(self) -> None:
        self.check_message(
            self.get("without git")["no repository"],
            "if git can't list the files of the project, what it says must be "
            "reported, with exit status 1",
            "^git could not list the files of the project: fatal: not a git repository",
        )

    def test_wrong_arguments(self) -> None:
        wrong = self.get("wrong arguments")

        for (arguments, message), result in zip(WRONG_ARGUMENTS, wrong["results"]):
            rule = (
                "arguments that can't be used must be reported with the usage and "
                f"what is wrong with them ({message}), and exit with status 2 "
                f"({' '.join(arguments)})"
            )
            self.assertRegex(
                result.stderr,
                rf"^usage: [\s\S]*\n[^\n]*: error: {re.escape(message)}\n$",
                rule,
            )
            self.assertEqual((result.returncode, result.stdout), (2, ""), rule)

        self.assertEqual(
            wrong["runs"],
            [],
            "nothing must be replayed with such arguments, or when the help is shown",
        )
        self.check(
            wrong["accepted"],
            "one job and a time limit that is not a whole number must be accepted",
            0,
            "caught: python\n"
            "1 of 1 mutations were caught (0 of them without being replayed).\n",
        )

    def test_help_names_the_defaults(self) -> None:
        result = self.get("wrong arguments")["help"]
        # The help is wrapped to the width of the terminal.
        text = " ".join(result.stdout.split())

        for option, sentence in (
            ("--jobs", "how many mutations to replay at the same time (default: 1)"),
            (
                "--timeout",
                "how many seconds a mutation's tests may take (default: 3600)",
            ),
        ):
            self.assertIn(
                sentence,
                text,
                f"--help must name the value that {option} has when it is not given: "
                f"{sentence}",
            )

        self.assertEqual(
            (result.returncode, result.stderr),
            (0, ""),
            "--help must exit with status 0 and report nothing else",
        )


if __name__ == "__main__":
    unittest.main()
