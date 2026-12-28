# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of ci_summary.py, which writes the report of a CI run, of the results that
# run_unit_tests.py and run_tests.py write for it with --json, and of
# record_deprecations.py, which records the deprecation warnings for it. The real
# runners run on small test folders, the real recorder in a new virtual environment,
# ty on a small file, and the real ci_summary.py on small projects in a temporary
# folder, with coverage data that coverage measured there. Written by hand are only
# the list of the jobs, as GitHub's API gives it, and the results of an end-to-end
# run that passed: the runner would have to run heretic for them.

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tomli_w
from manual_passes import NAMESPACE, describe, fingerprint, proof_file, read_passes

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

# The test files of a unit test run that fails, by their names.
FAILING_FILES = {
    "test_1_passes.py": """
import os
import sys
import unittest


class Tests(unittest.TestCase):
    def test_one(self):
        pass

    def test_runs_as_python_m_unittest_runs_it(self):
        self.assertEqual(sys.argv[:3], ["python -m unittest", "discover", "-v"])
        # Not "", which would follow the working directory when it changes.
        self.assertEqual(sys.path[1], os.getcwd())

    def test_two(self):
        pass
""",
    "test_2_fails.py": """
import unittest


class Tests(unittest.TestCase):
    def test_1_failure(self):
        self.fail("\\n\\nthe rule that it checks | <b>x</b> *y*\\nthe details")

    def test_2_error(self):
        raise ValueError()

    def test_3_subtests(self):
        for number in range(4):
            with self.subTest(number=number):
                if number == 1:
                    self.fail("one is wrong")

                if number == 2:
                    raise KeyError("two")

    @unittest.expectedFailure
    def test_4_unexpected_success(self):
        pass

    def test_5_long_message(self):
        self.fail("x" * 300)

    def test_6_message_of_200_characters(self):
        self.fail("y" * 184)

    def test_7_passes(self):
        pass
""",
    # Ends before its tests have run. It and the next hold the word subprocess, so that
    # the runner runs them first, the larger first: this one would find the outcomes of
    # the next if the outcomes of each file were not kept apart.
    "test_3_ends_early.py": "# subprocess\nimport os\n\nos._exit(3)\n",
    # Its tests pass, but the process then fails.
    "test_4_fails_at_exit.py": """# subprocess
import atexit
import os
import unittest

atexit.register(os._exit, 4)


class Tests(unittest.TestCase):
    def test_one(self):
        pass
""",
    "test_5_hangs.py": """
import time
import unittest


class Tests(unittest.TestCase):
    def test_hangs(self):
        time.sleep(60)
""",
    # Ends while it writes its outcomes.
    "test_6_ends_while_writing.py": """
import os

import __main__

with open(__main__.path, "w", encoding="utf-8") as file:
    file.write('{"passed": ')

os._exit(6)
""",
    # Ends with status 0 before its tests have run.
    "test_7_exits_silently.py": "import os\n\nos._exit(0)\n",
}

PASSING_FILES = {
    "test_1_passes.py": FAILING_FILES["test_1_passes.py"],
    "test_2_passes.py": """
import unittest


class Tests(unittest.TestCase):
    def test_one(self):
        pass
""",
}

# Raises warnings in a virtual environment with the recorder, one of them of a subclass
# of DeprecationWarning, as pydantic's are, and starts a Python that raises one more.
# Its line numbers are those that the recorder must record.
PROBE = """\
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path

sys.path[:0] = ["src", str(Path(sysconfig.get_path("purelib")).parent)]
import heretic.sample
import oldstd
import olddep.tests.olddep

for number in (0, 1, 1):
    warnings.warn(f"number {number}", DeprecationWarning)
warnings.warn("first line\\nsecond line", DeprecationWarning)
warnings.warn("not a deprecation", UserWarning)
with warnings.catch_warnings(record=True):
    warnings.warn("caught", DeprecationWarning)
code = "import warnings; warnings.warn('in another process', DeprecationWarning)"
subprocess.run([sys.executable, "-c", code], check=True)
warnings.warn("\\nof a subclass", type("SubclassWarning", (DeprecationWarning,), {}))
"""

# The modules that it imports: its own, one of the standard library and one of a
# dependency, in a tests folder of that dependency.
PROBED = {
    "src/heretic/__init__.py": "",
    "src/heretic/sample.py": "import warnings\n\n"
    'warnings.warn("pending", PendingDeprecationWarning)\n',
}
STANDARD = 'import warnings\n\nwarnings.warn("old module", DeprecationWarning)\n'
DEPENDENCY = 'import warnings\n\n\nwarnings.warn("old package", DeprecationWarning)\n'

# The code that the manual passes of the projects are for.
SAMPLE = """
def upload():
    return "uploaded"


def create():
    return "created"


def driver():
    return "driver"
"""

# Code that coverage measures, of which 5 of 7 statements and branches run.
MEASURED = """
def choose(value):
    if value:
        return 1
    return 2


choose(True)
"""

COVERAGE_TABLE = """\
| Name        |    Stmts |     Miss |   Branch |   BrPart |     Cover |
|------------ | -------: | -------: | -------: | -------: | --------: |
| measured.py |        5 |        1 |        2 |        1 |     71.4% |
| **TOTAL**   |    **5** |    **1** |    **2** |    **1** | **71.4%** |"""

# A call that ty reports as deprecated on Python 3.15, and not before, and an error.
TYPED = 'import os.path\n\nos.path.commonprefix(["a", "b"])\nnumber: int = "one"\n'

MUTATIONS = {
    "test_b.toml": [
        {"name": "b-1", "file": "f", "old": "x", "new": "y", "tests": ["t.A.b"]},
        {"name": "b-2", "file": "f", "old": "x", "new": "z", "tests": ["t.A.b"]},
    ],
    "ci.toml": [
        {
            "name": "c-1",
            "file": "f",
            "old": "x",
            "new": "y",
            "tests": [],
            "checks": ["a"],
        },
        {"name": "c-2", "file": "f", "old": "x", "new": "z", "tests": ["t.A.c"]},
    ],
    "folder/test_a.toml": [
        {"name": "a-1", "file": "f", "old": "x", "new": "y", "tests": ["t.A.a"]},
    ],
}

MANUAL = """\
## Tested only by hand

`tests/manual/hf_upload.py` needs a Hugging Face account, and writes to the Hub.

| Code that it tests | State |
|---|---|
| src/sample.py: upload() | (optional) passed since its last change |
| src/sample.py: create() | (optional) changed since the last manual pass on 2026-01-02: run tests/manual/hf_upload.py |

`tests/manual/gpu.py` needs NVIDIA GPUs, which the CI runners don't have.

| Code that it tests | State |
|---|---|
| src/sample.py: driver() | has never passed its manual tests: run tests/manual/gpu.py |

No suite tests the code for the other accelerators (AMD ROCm, Intel XPU, Cambricon MLU, Tecorigin SDAA, Moore Threads MUSA, Ascend NPU and Apple MPS, in `src/heretic/system.py`): there is no such hardware to run it on, and it is not mocked.
"""

MUTATIONS_TEXT = (
    "When it was declared, each mutation was seen caught by exactly the tests that "
    "it lists: they fail an assertion under it, and no other test of their files "
    "fails. Those checked by CI steps are mutations of the CI configuration, which "
    "the checks that they name catch. This run does not replay them. The mutations "
    "that no test catches, and those left out, are in `tests/mutations/left-out.md` "
    "and in the commit messages."
)

MUTATIONS_TABLE = """\
<details><summary>Mutations per declarations file</summary>

| File | Caught by tests | Checked by CI steps |
|---|--:|--:|
| ci.toml | 1 | 1 |
| folder/test_a.toml | 1 | 0 |
| test_b.toml | 2 | 0 |

</details>"""

# The jobs of a run in which much failed, in the order of GitHub's list, which has the
# versions out of order.
FAILED_JOBS = {
    "Lint and format": "success",
    "Typing": "failure",
    "Mutation precheck": "failure",
    "Unit tests (Python 3.13)": "failure",
    "Unit tests (Python 3.12)": "failure",
    "Unit tests (Python 3.11)": "success",
    "End-to-end tests (Python 3.12)": "success",
    "End-to-end tests (Python 3.11)": "failure",
    "End-to-end tests (Python 3.13)": "cancelled",
    "Package build": "timed_out",
    "Manual test passes recorded": "failure",
}

PASSED_JOBS = {
    "Lint and format": "success",
    "Typing": "success",
    "Mutation precheck": "success",
    "Unit tests (Python 3.12)": "success",
    "End-to-end tests (Python 3.12)": "success",
    "Package build": "success",
    "Manual test passes recorded": "success",
}


def environment(**variables: str) -> dict[str, str]:
    # Coverage, when it measures the tests, must not measure what they run, and the
    # warnings that they raise on purpose must not be recorded for CI's report.
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("COVERAGE")
        and name not in {"RECORD_DEPRECATIONS", "PYTHONWARNINGS"}
    } | variables


def run(
    directory: Path, *arguments: str | Path, **variables: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*arguments],
        cwd=directory,
        env=environment(**variables),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )


def python(
    directory: Path, *arguments: str | Path, **variables: str
) -> subprocess.CompletedProcess[str]:
    return run(directory, sys.executable, *arguments, **variables)


def checked(result: subprocess.CompletedProcess[str]) -> None:
    if result.returncode != 0:
        raise AssertionError(f"{result.args} failed:\n{result.stdout}{result.stderr}")


def write(folder: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content, encoding="utf-8")


def write_jobs(folder: Path, jobs: dict[str, str]) -> None:
    """Writes the jobs as GitHub's API lists them, with the report, which runs."""

    listed: list[dict[str, str | None]] = [
        {"name": name, "status": "completed", "conclusion": result}
        for name, result in jobs.items()
    ]
    listed.append({"name": "Report", "status": "in_progress", "conclusion": None})
    write(
        folder, {"jobs.json": json.dumps({"total_count": len(listed), "jobs": listed})}
    )


def make_project(folder: Path, floor: int, key: Path) -> None:
    """
    Writes a project with coverage data, mutation declarations and manual passes:
    of the code that the hf_upload.py suite tests, which is optional, one piece
    passed and one has changed since, and that of the gpu.py suite never passed.
    """

    upload = {
        "suite": "hf_upload.py",
        "file": "src/sample.py",
        "function": "upload",
        "optional": True,
    }
    create = upload | {"function": "create"}
    driver = {"suite": "gpu.py", "file": "src/sample.py", "function": "driver"}
    public = " ".join(Path(f"{key}.pub").read_text(encoding="utf-8").split()[:2])
    write(
        folder,
        {
            "pyproject.toml": "[tool.coverage.run]\nbranch = true\n\n"
            f"[tool.coverage.report]\nfail_under = {floor}\nprecision = 1\n",
            "measured.py": MEASURED,
            "src/sample.py": SAMPLE,
            "tests/manual/passes.toml": tomli_w.dumps(
                {"guarded": [upload, create, driver]}
            ),
            "tests/manual/allowed_signers": f"owner@example.com {public}\n",
        }
        | {
            f"tests/mutations/{name}": tomli_w.dumps({"mutation": entries})
            for name, entries in MUTATIONS.items()
        },
    )
    proof = {
        "suite": "hf_upload.py",
        "date": "2026-01-02",
        "fingerprints": {
            describe(upload): fingerprint(folder, upload),
            describe(create): "0" * 64,
        },
    }
    path = proof_file(folder, "hf_upload.py")
    write(folder, {str(path.relative_to(folder)): json.dumps(proof)})
    checked(run(folder, "ssh-keygen", "-Y", "sign", "-n", NAMESPACE, "-f", key, path))
    checked(python(folder, "-m", "coverage", "run", "measured.py"))


def unescaped(output: str) -> str:
    """Returns the output without the backslashes that escape punctuation."""

    return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", output)


def sections(output: str) -> dict[str, str]:
    """
    Returns the sections of a report by their titles, without their escapes, and with S
    for the seconds of each test file.
    """

    output = re.sub(
        r"\| \d+\.\d (\| [A-Z]+ \|)$", r"| S \1", unescaped(output), flags=re.MULTILINE
    ).rstrip("\n")
    return {
        section.partition("\n")[0]: f"## {section}"
        for section in f"{output}\n".removeprefix("## ").split("\n## ")
    }


class CISummaryTests(unittest.TestCase):
    maxDiff = None
    root: Path
    install: subprocess.CompletedProcess[str]
    probe: subprocess.CompletedProcess[str]
    unrecorded: subprocess.CompletedProcess[str]
    recorded: list[list[tuple[str, str, int, str]]]
    unit: dict[str, subprocess.CompletedProcess[str]]
    reports: dict[str, subprocess.CompletedProcess[str]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        pool = cls.enterClassContext(ThreadPoolExecutor(max_workers=4))
        e2e = root / "e2e"

        for name, files in (("failing", FAILING_FILES), ("passing", PASSING_FILES)):
            write(root / name / "tests", files)

        # The end-to-end runner fails these tests before it would run heretic, and
        # skips the one without a hash file, which comes first by its name.
        write(
            e2e,
            {
                "c-noconfig/SHA256SUMS.ci": f"{'0' * 64} *config.json\n",
                "b-empty/config.toml": "",
                "b-empty/SHA256SUMS.ci": "\n",
                "a-nohash/config.toml": "",
            },
        )
        shutil.copy(TESTS / "run_tests.py", e2e)

        runner = TESTS / "run_unit_tests.py"
        # One file at a time, so that a file can only find the outcomes of another
        # file if they are not kept apart.
        options = ("--jobs", "1", "--time-limit", "5", "--json", "results.json")
        runs = {
            name: pool.submit(python, root / name, runner, *options, "tests")
            for name in ("failing", "passing")
        }
        runs["e2e"] = pool.submit(python, e2e, "run_tests.py", "--json", "results.json")
        runs["unit refused"] = pool.submit(
            python, root, runner, "--json", "missing/results.json", "passing/tests"
        )
        runs["e2e refused"] = pool.submit(
            python, e2e, "run_tests.py", "--json", "missing/results.json"
        )

        # ty on Python 3.14 and 3.15, as the job Typing runs it.
        write(root / "typed", {"typed.py": TYPED})
        typing = {
            version: pool.submit(
                run,
                root / "typed",
                # ty, which the dev dependencies install.
                *(sys.executable, "-m", "ty", "check", "--output-format=gitlab"),
                "--error-on-warning",
                *("--python-version", version, "typed.py"),
            )
            for version in ("3.14", "3.15")
        }

        # The recorder, installed in a new virtual environment, which has a module
        # of the standard library and a dependency that raise warnings.
        venv = root / "venv"
        checked(python(root, "-m", "venv", "--without-pip", venv))
        venv_python = venv / "bin" / "python"
        packages = Path(
            run(
                root,
                venv_python,
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ).stdout.strip()
        )
        cls.install = run(root, venv_python, TESTS / "record_deprecations.py")
        write(
            packages.parent,
            {"oldstd.py": STANDARD, "site-packages/olddep/tests/olddep.py": DEPENDENCY},
        )
        probed = root / "probed"
        write(probed, PROBED | {"tests/probe.py": PROBE})
        # As ci.yml sets it.
        warnings = {
            "PYTHONWARNINGS": "default::DeprecationWarning,"
            "default::PendingDeprecationWarning"
        }
        log = root / "log"
        cls.probe = run(
            probed,
            venv_python,
            "tests/probe.py",
            RECORD_DEPRECATIONS=str(log),
            **warnings,
        )
        cls.unrecorded = run(probed, venv_python, "tests/probe.py", **warnings)
        # What each process recorded, with the names of the files only.
        cls.recorded = sorted(
            sorted(
                (warning["category"], Path(warning["file"]).name, warning["line"])
                + (warning["message"],)
                for warning in map(json.loads, path.read_text("utf-8").splitlines())
            )
            for path in log.glob("*.jsonl")
        )

        # The results that the jobs of a run that failed uploaded, and of one that
        # passed.
        cls.unit = {name: future.result() for name, future in runs.items()}
        failed = root / "failed-results"
        passed = root / "passed-results"
        copies = {
            failed / "unit-3.12/unit-tests.json": root / "failing/results.json",
            failed / "unit-3.11/unit-tests.json": root / "passing/results.json",
            failed / "e2e-3.11/e2e-tests.json": e2e / "results.json",
            passed / "unit-3.12/unit-tests.json": root / "passing/results.json",
        }

        for version, future in typing.items():
            result = future.result()
            write(
                failed / "typing",
                {
                    f"{version}.status": f"{result.returncode}\n",
                    f"{version}.json": result.stdout,
                },
            )

        for folder in ("unit-3.12", "e2e-3.11"):
            # The recorder may have recorded nothing.
            if log.is_dir():
                shutil.copytree(log, failed / folder / "deprecations")

        for copy, source in copies.items():
            copy.parent.mkdir(parents=True, exist_ok=True)

            # A runner that wrote nothing fails the tests that read its results.
            if source.is_file():
                shutil.copy(source, copy)

        write(
            failed,
            {
                "e2e-3.12/e2e-tests.json": json.dumps(
                    {
                        "passed": ["b-empty"],
                        "failed": [["d-model", ["config.json", "model.safetensors"]]],
                        "skipped": ["a-nohash"],
                    }
                ),
                # Left by jobs that were stopped while they ran.
                "unit-3.13/unit-tests.json": "",
                "e2e-3.13/e2e-tests.json": '{"passed": ["a-',
            },
        )
        write(
            passed,
            {
                "e2e-3.12/e2e-tests.json": json.dumps(
                    {"passed": ["b-model", "a-model"], "failed": [], "skipped": []}
                ),
                "typing/3.12.status": "0\n",
                "typing/3.12.json": "[]\n",
            },
        )
        write_jobs(failed, FAILED_JOBS)
        write_jobs(passed, PASSED_JOBS)

        # A job that passed, but whose results are missing.
        lost = root / "lost-results"
        write_jobs(lost, PASSED_JOBS)
        # Jobs that failed before they uploaded anything.
        empty = root / "empty-results"
        write_jobs(
            empty,
            PASSED_JOBS
            | {
                "Typing": "failure",
                "Unit tests (Python 3.12)": "failure",
                "Unit tests (Python 3.13)": "skipped",
                "End-to-end tests (Python 3.12)": "cancelled",
            },
        )

        # A throwaway key that signs the manual pass of the projects.
        key = root / "key"
        checked(
            run(
                root, "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", key
            )
        )

        for name, floor in {"failed": 72, "passed": 71}.items():
            make_project(root / name, floor, key)

        # In this one, nothing can be read.
        broken = root / "broken"
        write(
            broken,
            {
                "tests/mutations/test_a.toml": "[[mutation]\n",
                "tests/manual/passes.toml": tomli_w.dumps(
                    {"guarded": [{"suite": "tpu.py", "file": "a.py", "function": "f"}]}
                ),
            },
        )

        summary = TESTS / "ci_summary.py"
        reports = {
            "failed": ("failed", failed, "failure"),
            "passed": ("passed", passed, "success"),
            "lost": ("passed", lost, "success"),
            "empty": ("passed", empty, "success"),
            "skipped": ("passed", passed, "skipped"),
            "broken": ("broken", root / "nothing", "success"),
            "unknown outcome": ("passed", passed, "passed"),
            "this project": (ROOT, passed, "skipped"),
        }
        futures = {
            name: pool.submit(
                python, root / folder, summary, results, "--coverage", outcome
            )
            for name, (folder, results, outcome) in reports.items()
        }
        cls.reports = {name: future.result() for name, future in futures.items()}

    def report(self, name: str, status: int = 0) -> dict[str, str]:
        result = self.reports[name]
        self.assertEqual(
            result.returncode,
            status,
            f"the report must exit with status {status}: 1 only if a section could "
            f"not be written\n\n{result.stdout}\n{result.stderr}",
        )
        return sections(result.stdout)

    def test_jobs_are_listed_with_their_results(self) -> None:
        self.assertEqual(
            self.report("failed")["Jobs"],
            textwrap.dedent("""\
                ## Jobs

                **9 of 12 did not pass:** Typing, Mutation precheck, Unit tests (Python 3.13), Unit tests (Python 3.12), End-to-end tests (Python 3.11), End-to-end tests (Python 3.13), Package build, Manual test passes recorded, Report: the coverage check.

                | Job | Result |
                |---|---|
                | Lint and format | passed |
                | Typing | **failed** |
                | Mutation precheck | **failed** |
                | Unit tests (Python 3.13) | **failed** |
                | Unit tests (Python 3.12) | **failed** |
                | Unit tests (Python 3.11) | passed |
                | End-to-end tests (Python 3.12) | passed |
                | End-to-end tests (Python 3.11) | **failed** |
                | End-to-end tests (Python 3.13) | was cancelled |
                | Package build | timed_out |
                | Manual test passes recorded | **failed** |
                | Report: the coverage check | **failed** |
                """),
            "each job that has ended must be listed with its result, the coverage "
            "check of the report's own job too, and those that did not pass named "
            "first",
        )
        self.assertIn(
            "**All 8 passed.**",
            self.report("passed")["Jobs"],
            "a run in which every job passed must say so",
        )
        jobs = self.report("skipped")["Jobs"]
        rule = (
            "a coverage check that did not run must be said so, and not count as passed"
        )
        self.assertIn(
            "**1 of 8 did not pass:** Report: the coverage check.", jobs, rule
        )
        self.assertIn("\n| Report: the coverage check | did not run |", jobs, rule)

    def test_failed_unit_tests_are_listed_with_the_first_line_of_their_message(
        self,
    ) -> None:
        long = "AssertionError: " + "x" * 183 + "…"
        longest = "AssertionError: " + "y" * 184
        self.assertEqual(
            self.report("failed")["Unit tests"],
            textwrap.dedent(f"""\
                ## Unit tests

                | Python | Passed | Failed | Errors | Test files | Did not pass |
                |---|--:|--:|--:|--:|--:|
                | 3.11 | 4 | 0 | 0 | 2 | 0 |
                | 3.12 | 5 | 5 | 2 | 7 | 6 |
                | 3.13 | no results: the job **failed** | | | | |

                | Python | Test | First line of its message |
                |---|---|---|
                | 3.12 | test_2_fails.Tests.test_1_failure | AssertionError: the rule that it checks | <b>x</b> *y* |
                | 3.12 | test_2_fails.Tests.test_3_subtests (number=1) | AssertionError: one is wrong |
                | 3.12 | test_2_fails.Tests.test_4_unexpected_success | passed, but is expected to fail |
                | 3.12 | test_2_fails.Tests.test_5_long_message | {long} |
                | 3.12 | test_2_fails.Tests.test_6_message_of_200_characters | {longest} |
                | 3.12 | test_2_fails.Tests.test_2_error | ValueError |
                | 3.12 | test_2_fails.Tests.test_3_subtests (number=2) | KeyError: 'two' |
                | 3.12 | tests/test_3_ends_early.py | FAIL, exit status 3: it recorded no results |
                | 3.12 | tests/test_4_fails_at_exit.py | FAIL, exit status 4: no test failed |
                | 3.12 | tests/test_5_hangs.py | TIMEOUT, exit status -9: it recorded no results |
                | 3.12 | tests/test_6_ends_while_writing.py | FAIL, exit status 6: it recorded no results |
                | 3.12 | tests/test_7_exits_silently.py | FAIL, exit status 0: it recorded no results |

                <details><summary>Python 3.11: each test file</summary>

                | File | Passed | Failed | Errors | Seconds | Result |
                |---|--:|--:|--:|--:|---|
                | tests/test_1_passes.py | 3 | 0 | 0 | S | PASS |
                | tests/test_2_passes.py | 1 | 0 | 0 | S | PASS |

                </details>

                <details><summary>Python 3.12: each test file</summary>

                | File | Passed | Failed | Errors | Seconds | Result |
                |---|--:|--:|--:|--:|---|
                | tests/test_1_passes.py | 3 | 0 | 0 | S | PASS |
                | tests/test_2_fails.py | 1 | 5 | 2 | S | FAIL |
                | tests/test_3_ends_early.py | - | - | - | S | FAIL |
                | tests/test_4_fails_at_exit.py | 1 | 0 | 0 | S | FAIL |
                | tests/test_5_hangs.py | - | - | - | S | TIMEOUT |
                | tests/test_6_ends_while_writing.py | - | - | - | S | FAIL |
                | tests/test_7_exits_silently.py | - | - | - | S | FAIL |

                </details>
                """),
            "each version must have its totals, in the order of the versions; each "
            "test that failed or ended in an error must be listed by its version and "
            "name with the first line of its message (no more than 200 characters), "
            "each file that did not pass without such a test with why, and each file "
            "with its counts, which add up to the totals; a version without results "
            "must say what its job did",
        )

    def test_messages_are_escaped_for_markdown(self) -> None:
        self.assertIn(
            "\n| 3.12 | test\\_2\\_fails\\.Tests\\.test\\_1\\_failure | "
            "AssertionError\\: the rule that it checks \\| \\<b\\>x\\<\\/b\\> \\*y\\* |\n",
            self.reports["failed"].stdout,
            "every punctuation character of a name or message must be escaped, so "
            "that Markdown shows it as it is and the table keeps its columns",
        )

    def test_unit_tests_that_passed(self) -> None:
        self.assertEqual(
            self.report("passed")["Unit tests"],
            textwrap.dedent("""\
                ## Unit tests

                | Python | Passed | Failed | Errors | Test files | Did not pass |
                |---|--:|--:|--:|--:|--:|
                | 3.12 | 4 | 0 | 0 | 2 | 0 |

                <details><summary>Python 3.12: each test file</summary>

                | File | Passed | Failed | Errors | Seconds | Result |
                |---|--:|--:|--:|--:|---|
                | tests/test_1_passes.py | 3 | 0 | 0 | S | PASS |
                | tests/test_2_passes.py | 1 | 0 | 0 | S | PASS |

                </details>
                """),
            "a run that passed must have its totals and each file, and no list of "
            "failed tests",
        )

    def test_end_to_end_tests_of_each_version(self) -> None:
        self.assertEqual(
            self.report("failed")["End-to-end tests"],
            textwrap.dedent("""\
                ## End-to-end tests

                | Python | Passed | Failed | Skipped |
                |---|--:|--:|--:|
                | 3.11 | 0 | 2 | 1 |
                | 3.12 | 1 | 1 | 1 |
                | 3.13 | no results: the job was cancelled | | |

                | Test | 3.11 | 3.12 |
                |---|---|---|
                | a-nohash | skipped: no hash file | skipped: no hash file |
                | b-empty | **failed:** no hashes listed | passed |
                | c-noconfig | **failed:** no config.toml | - |
                | d-model | - | **failed:** config.json, model.safetensors |
                """),
            "each end-to-end test must be listed by its name, with whether it passed, "
            "why it failed or was skipped on each version, and the totals of each",
        )

    def test_end_to_end_tests_that_passed(self) -> None:
        self.assertEqual(
            self.report("passed")["End-to-end tests"],
            textwrap.dedent("""\
                ## End-to-end tests

                | Python | Passed | Failed | Skipped |
                |---|--:|--:|--:|
                | 3.12 | 2 | 0 | 0 |

                | Test | 3.12 |
                |---|---|
                | a-model | passed |
                | b-model | passed |
                """),
            "each end-to-end test that passed must be listed by its name",
        )

    def test_typing_of_each_version(self) -> None:
        message = (
            "The overload of `commonprefix` is deprecated: Deprecated since Python "
            "3.15; use os.path.commonpath() for path prefixes."
        )
        error = 'Object of type `Literal["one"]` is not assignable to `int`'
        self.assertEqual(
            self.report("failed")["Typing"],
            textwrap.dedent(f"""\
                ## Typing

                `ty check --error-on-warning --python-version` on each version.

                | Python | Result | Diagnostics |
                |---|---|--:|
                | 3.14 | **failed**, exit status 1 | 1 |
                | 3.15 | **failed**, exit status 1 | 2 |

                | Python | Where | Rule | Message |
                |---|---|---|---|
                | 3.14 | typed.py:4 | invalid-assignment | {error} |
                | 3.15 | typed.py:3 | deprecated | {message} |
                | 3.15 | typed.py:4 | invalid-assignment | {error} |
                """),
            "each version must be listed with ty's result, and each diagnostic with "
            "its version, place, rule and message",
        )
        self.assertNotIn(
            "| Python | Where |",
            self.report("passed")["Typing"],
            "without diagnostics, there must be no table of them",
        )

    def test_recorder_records_each_deprecation_warning_once_per_place(self) -> None:
        rule = (
            "each DeprecationWarning and PendingDeprecationWarning, or warning of a "
            "subclass of them, that a process of the environment shows must be recorded "
            "once per message and place, with its "
            "category, file, line and message, in a file of each process"
        )
        self.assertEqual(
            self.install.returncode,
            0,
            f"{rule}: the recorder must install itself\n\n{self.install.stderr}",
        )
        self.assertEqual(self.probe.returncode, 0, f"{rule}\n\n{self.probe.stderr}")
        self.assertEqual(
            self.recorded,
            [
                [("DeprecationWarning", "<string>", 1, "in another process")],
                [
                    ("DeprecationWarning", "olddep.py", 4, "old package"),
                    ("DeprecationWarning", "oldstd.py", 3, "old module"),
                    ("DeprecationWarning", "probe.py", 13, "number 0"),
                    ("DeprecationWarning", "probe.py", 13, "number 1"),
                    ("DeprecationWarning", "probe.py", 14, "first line\nsecond line"),
                    ("PendingDeprecationWarning", "sample.py", 3, "pending"),
                    ("SubclassWarning", "probe.py", 20, "\nof a subclass"),
                ],
            ],
            rule,
        )
        self.assertIn(
            "olddep.py:4: DeprecationWarning: old package",
            self.probe.stderr,
            "a recorded warning must still be shown",
        )
        self.assertIn(
            "probe.py:15: UserWarning: not a deprecation",
            self.probe.stderr,
            "the other warnings must be shown as before",
        )

    def test_nothing_is_recorded_without_a_folder(self) -> None:
        self.assertEqual(
            (self.unrecorded.returncode, list((self.root / "probed").rglob("*.jsonl"))),
            (0, []),
            "without RECORD_DEPRECATIONS, nothing must be recorded",
        )
        self.assertIn(
            "olddep.py:4: DeprecationWarning: old package",
            self.unrecorded.stderr,
            "without RECORD_DEPRECATIONS, the warnings must be shown as before",
        )

    def test_deprecation_warnings_are_listed_with_their_versions(self) -> None:
        typed = (
            "The overload of `commonprefix` is deprecated: Deprecated since Python "
            "3.15; use os.path.commonpath() for path prefixes."
        )
        self.assertEqual(
            self.report("failed")["Deprecation warnings"],
            textwrap.dedent(f"""\
                ## Deprecation warnings

                Those that ty reported, which fail the job Typing, and those that Python raised while the tests ran, which fail nothing, by the place that raised them. Recorded in the jobs of these tests: e2e 3.11, e2e 3.12, e2e 3.13, unit 3.11, unit 3.12, unit 3.13.

                **In heretic's code: 5.**

                | Where | Warning | Message | Python |
                |---|---|---|---|
                | src/heretic/sample.py:3 | PendingDeprecationWarning | pending | 3.11, 3.12 |
                | tests/probe.py:13 | DeprecationWarning | number 0 | 3.11, 3.12 |
                | tests/probe.py:14 | DeprecationWarning | first line | 3.11, 3.12 |
                | tests/probe.py:20 | SubclassWarning | of a subclass | 3.11, 3.12 |
                | typed.py:3 | ty | {typed} | 3.15 |

                **In dependencies: 3.**

                <details><summary>Each warning</summary>

                | Where | Warning | Message | Python |
                |---|---|---|---|
                | <string>:1 | DeprecationWarning | in another process | 3.11, 3.12 |
                | olddep/tests/olddep.py:4 | DeprecationWarning | old package | 3.11, 3.12 |
                | oldstd.py:3 | DeprecationWarning | old module | 3.11, 3.12 |

                </details>
                """),
            "each warning must be listed once, with its place and the versions it "
            "was raised on, heretic's own apart from those of dependencies and of "
            "Python itself, which are shown without the folder they are in",
        )
        self.assertEqual(
            self.report("passed")["Deprecation warnings"].partition("\n\n**")[2],
            "In heretic's code: 0.**\n\n**In dependencies: 0.**\n",
            "without warnings, both counts must be 0, without tables",
        )
        self.assertIn(
            "Recorded in the jobs of these tests: none, as no job uploaded its results.",
            self.report("lost", 1)["Deprecation warnings"],
            "without the results of the tests, the report must not claim that "
            "they raised no warning",
        )

    def test_coverage_below_the_floor_fails(self) -> None:
        self.assertEqual(
            self.report("failed")["Coverage"],
            "## Coverage\n\n**Total: 71.4%.** The floor, `fail_under` in "
            "pyproject.toml, is 72%. The coverage check **failed**. The HTML and "
            "XML reports are in the artifact `reports`.\n\n"
            "<details><summary>Coverage by file</summary>\n\n"
            f"{COVERAGE_TABLE}\n\n</details>\n",
            "the total, the floor and the outcome of the check must be given, with "
            "coverage's own table of the files",
        )

    def test_coverage_at_the_floor_passes(self) -> None:
        self.assertEqual(
            self.report("passed")["Coverage"],
            "## Coverage\n\n**Total: 71.4%.** The floor, `fail_under` in "
            "pyproject.toml, is 71%. The coverage check passed. The HTML and XML "
            "reports are in the artifact `reports`.\n\n"
            "<details><summary>Coverage by file</summary>\n\n"
            f"{COVERAGE_TABLE}\n\n</details>\n",
            "a check that passed must be reported as passed",
        )

    def test_coverage_check_that_did_not_run(self) -> None:
        self.assertEqual(
            self.report("skipped")["Coverage"],
            "## Coverage\n\n**The coverage check did not run:** a step of the job "
            "Report failed.\n",
            "a check that did not run must be reported as such, without a total",
        )

    def test_mutations_are_counted_per_declarations_file(self) -> None:
        for name, verdict in (("failed", "**failed**"), ("passed", "passed")):
            with self.subTest(name):
                self.assertEqual(
                    self.report(name)["Mutations"],
                    "## Mutations\n\n**5 mutations are declared** in "
                    "`tests/mutations`: 4 caught by tests, and 1 checked by CI "
                    "steps. The job Mutation precheck, which checks that all of them "
                    "apply to this tree (`replay_mutations.py --verify`), "
                    f"{verdict}.\n\n{MUTATIONS_TEXT}\n\n{MUTATIONS_TABLE}\n",
                    "the mutations must be counted per declarations file and in "
                    "total, those that name checks apart, with the result of the "
                    "job that checks that they apply and what a declaration means",
                )

    def test_manual_passes_are_reported_with_their_state(self) -> None:
        self.assertEqual(
            self.report("failed")["Tested only by hand"],
            MANUAL,
            "each piece of code that only a manual suite can test must be listed "
            "under its suite, with why the suite can't run in CI, whether it is "
            "optional, and whether it passed since its last change, changed since "
            "its pass or never passed",
        )

    def test_sections_are_written_in_order(self) -> None:
        self.assertEqual(
            list(self.report("failed")),
            [
                "Jobs",
                "Unit tests",
                "End-to-end tests",
                "Typing",
                "Deprecation warnings",
                "Coverage",
                "Mutations",
                "Tested only by hand",
            ],
            "the sections must be written in this order",
        )

    def test_jobs_that_uploaded_nothing(self) -> None:
        report = self.report("empty")
        self.assertEqual(
            {
                title: report[title]
                for title in ("Unit tests", "End-to-end tests", "Typing")
            },
            {
                "Unit tests": textwrap.dedent("""\
                    ## Unit tests

                    | Python | Passed | Failed | Errors | Test files | Did not pass |
                    |---|--:|--:|--:|--:|--:|
                    | 3.12 | no results: the job **failed** | | | | |
                    | 3.13 | no results: the job did not run | | | | |
                    """),
                "End-to-end tests": textwrap.dedent("""\
                    ## End-to-end tests

                    | Python | Passed | Failed | Skipped |
                    |---|--:|--:|--:|
                    | 3.12 | no results: the job was cancelled | | |

                    | Test |
                    |---|
                    """),
                "Typing": "## Typing\n\nNo results: the job Typing **failed**.\n",
            },
            "a job that failed, was cancelled or did not run, and uploaded no results, "
            "must be reported so, without results that it does not have",
        )

    def test_results_of_a_job_that_passed_must_be_there(self) -> None:
        report = self.report("lost", 1)
        lost = self.root / "lost-results"
        self.assertEqual(
            {
                title: report[title]
                for title in ("Unit tests", "End-to-end tests", "Typing")
            },
            {
                "Unit tests": "## Unit tests\n\n**This section could not be written:** "
                f"ValueError: {lost}/unit-3.12/unit-tests.json is missing or not "
                "JSON, but its job Unit tests (Python 3.12) passed\n",
                "End-to-end tests": "## End-to-end tests\n\n**This section could not "
                f"be written:** ValueError: {lost}/e2e-3.12/e2e-tests.json is missing "
                "or not JSON, but its job End-to-end tests (Python 3.12) passed\n",
                "Typing": "## Typing\n\n**This section could not be written:** "
                f"FileNotFoundError: {lost}/typing is empty, but its job "
                "Typing passed\n",
            },
            "the results of a job that passed must not be missing from the report",
        )

    def test_sections_that_cannot_be_written_say_why(self) -> None:
        report = self.report("broken", 1)
        nothing = self.root / "nothing" / "jobs.json"
        # Its words differ between versions of Python.
        self.assertRegex(
            report.pop("Mutations"),
            r"\A## Mutations\n\n\*\*This section could not be written:\*\* "
            r"TOMLDecodeError: .+\n\Z",
            "a declarations file that can't be read must be reported",
        )
        missing = (
            "**This section could not be written:** FileNotFoundError: [Errno 2] "
            f"No such file or directory: '{nothing}'\n"
        )
        self.assertEqual(
            report,
            {
                "Jobs": f"## Jobs\n\n{missing}",
                "Unit tests": f"## Unit tests\n\n{missing}",
                "End-to-end tests": f"## End-to-end tests\n\n{missing}",
                "Typing": f"## Typing\n\n{missing}",
                "Deprecation warnings": "## Deprecation warnings\n\nThose that ty "
                "reported, which fail the job Typing, and those that Python raised "
                "while the tests ran, which fail nothing, by the place that raised "
                "them. Recorded in the jobs of these tests: none, as no job uploaded "
                "its results.\n\n**In heretic's code: 0.**\n\n"
                "**In dependencies: 0.**\n",
                "Coverage": "## Coverage\n\n**This section could not be written:** "
                "RuntimeError: coverage report failed: No data to report.\n",
                "Tested only by hand": "## Tested only by hand\n\n**This section "
                "could not be written:** LookupError: tests/ci_summary.py doesn't "
                "say why tests/manual/tpu.py can't run in CI\n",
            },
            "each section whose input can't be read must say why, and the others "
            "must still be written",
        )

    def test_unknown_outcome_of_the_coverage_check_is_refused(self) -> None:
        result = self.reports["unknown outcome"]
        self.assertEqual(
            (result.returncode, result.stdout),
            (2, ""),
            "an outcome that GitHub doesn't give must be refused",
        )
        # Python 3.12.8 and later no longer quote the choices.
        self.assertIn(
            "ci_summary.py: error: argument --coverage: invalid choice: 'passed' ",
            result.stderr,
            "the refusal must name the option and the outcome",
        )

    def test_runners_refuse_a_results_file_that_they_cannot_write(self) -> None:
        for name, runner in (
            ("unit refused", "run_unit_tests.py"),
            ("e2e refused", "run_tests.py"),
        ):
            with self.subTest(name):
                result = self.unit[name]
                error = (
                    f"{runner}: error: argument --json: [Errno 2] No such file or "
                    "directory: 'missing/results.json'"
                )
                self.assertEqual(
                    (result.returncode, result.stdout, result.stderr.splitlines()[-1]),
                    (2, "", error),
                    "a runner must refuse a results file that it can't write, "
                    "before it runs a test",
                )

    def test_the_report_of_this_project(self) -> None:
        report = self.report("this project")
        declared = sum(
            path.read_text(encoding="utf-8").splitlines().count("[[mutation]]")
            for path in (ROOT / "tests" / "mutations").rglob("*.toml")
        )
        self.assertIn(
            f"**{declared} mutations are declared**",
            report["Mutations"],
            "every mutation declared in tests/mutations must be counted",
        )

        for entry in read_passes(ROOT)["guarded"]:
            self.assertIn(
                f"\n| {describe(entry)} | ",
                report["Tested only by hand"],
                "every piece of code that only a manual suite can test must be "
                "listed, and every suite must have a reason",
            )


if __name__ == "__main__":
    unittest.main()
