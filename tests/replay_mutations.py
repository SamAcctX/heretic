# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Replays the mutations that the tests are known to catch. A mutation is a small,
# deliberate bug. It is declared in a .toml file in tests/mutations, or in a folder
# below it, together with the tests that it makes fail:
#
#     [[mutation]]
#     name = "status-2-instead-of-1"    # Unique, in kebab case.
#     file = "src/heretic/main.py"      # Path from the root of the project.
#     old = '''exact text, occurring once in the file'''
#     new = '''its replacement'''
#     tests = ["test_main.ExitStatusTests.test_failed_predefined_save"]
#
# Each mutation is applied to a copy of the project of its own. The test files of the
# tests that it names are run on that copy, and the mutation counts as caught if exactly
# the named tests fail an assertion. It is not caught if one of them passes or ends in
# an error, if any other test of those files fails, ends in an error or passes although
# it is expected to fail, or if those files don't pass without the mutation.
#
# A mutation that no test catches, such as one of the configuration of CI, names the
# checks that catch it instead, and no tests. It is verified like any other, but it is
# not replayed, and it does not count as caught:
#
#     tests = []
#     checks = ["coverage-check"]       # Unique within the mutation.
#
#     uv run tests/replay_mutations.py             # Replays every mutation.
#     uv run tests/replay_mutations.py NAME...     # Replays the named mutations.
#     uv run tests/replay_mutations.py --jobs 4    # Replays four of them at a time.
#     uv run tests/replay_mutations.py --verify    # Only checks the declarations.
#
# A mutation that was caught is not replayed again while nothing that its run read has
# changed. What is known about each mutation is kept in the folder .replay, next to the
# output of its last run. Delete that folder to replay everything.
#
# What a run read is what its Python programs opened or listed in the copy. Nothing else
# that a run depends on is known, so a change to it does not cause a replay:
#
# - a file that is only checked for existence;
# - an environment variable;
# - a file that is read by a program that is not Python, by a Python that is not the
#   one of the copy's environment (below) or runs without site (-S), or by a Python
#   that was started without the variables REPLAY_ROOT and REPLAY_LOG;
# - a file that is named relative to an open folder (dir_fd) instead of by its path.
#
# The tests of a copy run in a virtual environment of its own: the tool's, with each
# folder of the project replaced by the same folder of the copy. Its Python finds the
# copy's src folder first, then the tool's packages and the copy's other modules. The
# programs of the tool's environment that are Python scripts, heretic among them, run
# with that Python: those that name the tool's Python after #!, and those that start
# it through the shell as uv and pip write them when its path is long or has spaces.
# It takes the place of the tool's environment on PATH, and PYTHONPATH is not passed
# on, so the tests find the copy however they start Python or heretic. Not supported:
# an environment whose scripts find their Python relative to themselves (uv venv
# --relocatable). Its scripts run the project, not the copy, so every mutation whose
# tests start them is reported as not caught.

import argparse
import ast
import functools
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
import tomllib
import venv
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path

import psutil

PROJECT = Path(__file__).resolve().parent.parent
DECLARATIONS = "tests/mutations"
CACHE = PROJECT / ".replay"
# The folder of the programs of the tool's environment.
SCRIPTS = os.path.realpath(sysconfig.get_path("scripts"))

# Runs the given test modules, and writes the names of the tests that failed
# an assertion and of those that ended in an error to the given file.
# A test that passed although it is expected to fail is written with the errors.
RUN_TESTS = """
import json
import sys
import unittest

result = unittest.TextTestRunner(verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromNames(sys.argv[2:])
)


def names(outcomes):
    # A subtest counts as its test.
    return [getattr(test, "test_case", test).id() for test, _ in outcomes]


# A test that passes although it is expected to fail makes the run fail as well.
unexpected = [
    f"{test.id()} (unexpected success)" for test in result.unexpectedSuccesses
]

with open(sys.argv[1], "w", encoding="utf-8") as file:
    json.dump([names(result.failures), names(result.errors) + unexpected], file)
"""

# Imported by every Python of the environment of a copy when it starts. It writes the
# path of each file that is opened, and of each folder that is listed, in the copy of
# the project to a log.
RECORDER = """
import os
import sys

ROOT = os.environ.get("REPLAY_ROOT")

if ROOT:
    # Unbuffered, so that each path is written in one piece,
    # whichever thread or process reads it.
    LOG = open(os.environ["REPLAY_LOG"], "ab", buffering=0)

    def record(event, arguments):
        if event in ("open", "os.listdir", "os.scandir"):
            try:
                # Listing None means listing the working directory.
                path = os.path.abspath(os.fsdecode(arguments[0] or "."))
            except TypeError:
                # A file descriptor.
                return

            if (path + os.sep).startswith(ROOT):
                LOG.write(os.fsencode(path) + b"\\0")

    sys.addaudithook(record)
"""

# A verdict also depends on the Python version, the installed packages and this tool.
ENVIRONMENT = [
    sys.version,
    [f"{package.name} {package.version}" for package in distributions()],
    hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
]


@dataclass(frozen=True)
class Mutation:
    name: str
    file: str
    old: str
    new: str
    tests: tuple[str, ...]
    checks: tuple[str, ...]

    @property
    def modules(self) -> tuple[str, ...]:
        # The test files to run are the ones of the named tests, in their order.
        return tuple(dict.fromkeys(test.rsplit(".", 2)[0] for test in self.tests))

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(
                [self.file, self.old, self.new, self.tests, ENVIRONMENT]
            ).encode()
        ).hexdigest()


def get_project_files() -> list[str]:
    """
    Returns the files of the project as git sees them: tracked or new, and not ignored.
    The declarations and what this tool keeps are left out. They are not copied,
    so no run can depend on them.
    """

    try:
        listing = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=PROJECT,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as error:
        sys.exit(f"git could not be run: {error}")

    if listing.returncode != 0:
        sys.exit(f"git could not list the files of the project: {listing.stderr}")

    return [
        name
        for name in listing.stdout.split("\0")
        if (PROJECT / name).is_file()
        and not name.startswith((f"{DECLARATIONS}/", f"{CACHE.name}/"))
    ]


# Each test file is read once, however many of its tests are named.
@functools.cache
def get_tests(test_file: str) -> set[str]:
    """
    Returns the tests of a test file, each as Class.method.
    """

    # Test methods that are inherited or generated are not found.
    # Load the tests with unittest if such tests appear.
    try:
        nodes = ast.parse((PROJECT / test_file).read_bytes()).body
    except SyntaxError:
        return set()

    return {
        f"{node.name}.{item.name}"
        for node in nodes
        if isinstance(node, ast.ClassDef)
        for item in node.body
        if isinstance(item, ast.FunctionDef)
    }


def find_problem(entry: object, files: Collection[str], names: Collection[str]) -> str:
    """
    Returns what is wrong with an entry of a declarations file, or an empty string.
    """

    keys = {"name": str, "file": str, "old": str, "new": str, "tests": list}

    if not isinstance(entry, dict):
        return "is not a table"

    for key, kind in keys.items():
        if not isinstance(entry.get(key), kind):
            return f"{key} must be a {kind.__name__}"

    if not isinstance(entry.get("checks", []), list):
        return "checks must be a list"

    for key in entry:
        if key not in keys and key != "checks":
            return f"unknown key {key}"

    if not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", entry["name"]):
        return "name must be in kebab case"

    if entry["name"] in names:
        return "name is already used by another mutation"

    if entry["file"] not in files:
        return f"file {entry['file']} is not a file of the project"

    # Bytes that are not text are kept as they are.
    source = (PROJECT / entry["file"]).read_bytes().decode("utf-8", "surrogateescape")

    if source.count(entry["old"]) != 1:
        return (
            f"old must occur once in {entry['file']}, "
            f"but occurs {source.count(entry['old'])} times"
        )

    if entry["new"] == entry["old"]:
        return "new is the same as old"

    if entry["file"].endswith(".py"):
        try:
            compile(source.replace(entry["old"], entry["new"]), entry["file"], "exec")
        except SyntaxError as error:
            return f"the mutated file is not valid Python: {error}"

    if "checks" in entry:
        if entry["tests"]:
            return "tests must be empty if checks are named"

        if not entry["checks"]:
            return "checks is empty"

        for check in entry["checks"]:
            if not isinstance(check, str) or not check:
                return f"check {check!r} is not a name"

            if entry["checks"].count(check) != 1:
                return f"check {check} is named more than once"

        return ""

    if not entry["tests"]:
        return "tests is empty"

    for test in entry["tests"]:
        if not isinstance(test, str) or test.count(".") < 2:
            return f"test {test!r} is not of the form module.Class.method"

        if entry["tests"].count(test) != 1:
            return f"test {test} is named more than once"

        module, class_name, method = test.rsplit(".", 2)
        test_file = f"tests/{module.replace('.', '/')}.py"

        if test_file not in files or f"{class_name}.{method}" not in get_tests(
            test_file
        ):
            return f"test {test} was not found in {test_file}"

    return ""


def load_mutations(files: Collection[str]) -> tuple[list[Mutation], list[str]]:
    """
    Returns the declared mutations, and what is wrong with the declarations.
    """

    mutations: list[Mutation] = []
    problems: list[str] = []

    for path in sorted((PROJECT / DECLARATIONS).rglob("*.toml")):
        # A file in a folder below the declarations is named with that folder.
        name = str(path.relative_to(PROJECT / DECLARATIONS))

        try:
            entries = tomllib.loads(path.read_bytes().decode("utf-8"))
        except ValueError as error:
            problems.append(f"{name}: {error}")
            continue

        if list(entries) != ["mutation"] or not isinstance(entries["mutation"], list):
            problems.append(f"{name}: must contain [[mutation]] tables only")
            continue

        for number, entry in enumerate(entries["mutation"], start=1):
            names = [mutation.name for mutation in mutations]
            problem = find_problem(entry, files, names)

            if problem:
                problems.append(f"{name}, mutation {number}: {problem}")
            else:
                mutations.append(
                    Mutation(
                        entry["name"],
                        entry["file"],
                        entry["old"],
                        entry["new"],
                        tuple(entry["tests"]),
                        tuple(entry.get("checks", [])),
                    )
                )

    if not mutations and not problems:
        problems.append(f"No mutation is declared in {DECLARATIONS}.")

    return mutations, problems


def get_state(path: str, hashes: dict[str, str]) -> str:
    """
    Returns what a run finds at a path of the project: the hash of a file,
    the entries of a folder, or nothing.
    """

    if path in hashes:
        return hashes[path]

    prefix = "" if path == "." else f"{path}/"

    return "/".join(
        sorted(
            {
                name.removeprefix(prefix).split("/")[0]
                for name in hashes
                if name.startswith(prefix)
            }
        )
    )


def is_cached(mutation: Mutation, hashes: dict[str, str]) -> bool:
    """
    Tells whether the mutation was caught by a run that would read the same today.
    """

    try:
        record = json.loads(
            (CACHE / f"{mutation.name}.json").read_bytes().decode("utf-8")
        )
    except (OSError, ValueError):
        return False

    return (
        isinstance(record, dict)
        and isinstance(record.get("inputs"), dict)
        and record
        == {
            "identity": mutation.identity,
            "inputs": {path: get_state(path, hashes) for path in record["inputs"]},
        }
    )


def make_environment(copy: Path) -> Path:
    """
    Makes the virtual environment in which the tests of a copy run, and returns
    its Python.
    """

    environment = Path(f"{copy}.venv")
    venv.EnvBuilder(symlinks=True).create(environment)
    folders = {"base": str(environment)}
    modules = Path(sysconfig.get_path("purelib", "venv", folders))
    scripts = Path(sysconfig.get_path("scripts", "venv", folders))
    python = scripts / "python"

    def in_copy(path: str) -> str:
        # A folder that the project has is replaced by the copy's.
        real = Path(os.path.realpath(path))

        if real.is_relative_to(PROJECT) and (copy / real.relative_to(PROJECT)).is_dir():
            return str(copy / real.relative_to(PROJECT))

        return path

    (modules / "replay_recorder.py").write_text(RECORDER, encoding="utf-8")
    # The first folder of sys.path is the one of this tool, not of its environment.
    (modules / "replay.pth").write_text(
        "\n".join(
            ["import replay_recorder", str(copy / "src"), *map(in_copy, sys.path[1:])]
        ),
        encoding="utf-8",
    )

    for program in Path(SCRIPTS).iterdir():
        # The new environment has a Python of its own.
        if (scripts / program.name).exists():
            continue

        with open(program, "rb") as file:
            first = file.readline(4096)
            interpreter = os.fsdecode(first[2:].strip())

            # uv and pip start a Python script through the shell if the path of its
            # Python is too long for a #! line or has spaces in it:
            # #!/bin/sh, then '''exec' PYTHON "$0" "$@", then ' '''.
            if first == b"#!/bin/sh\n":
                try:
                    words = shlex.split(os.fsdecode(file.readline(4096)))
                except ValueError:
                    # A shell script that Python can't split.
                    words = []

                if words[:1] + words[2:] == ["exec", "$0", "$@"]:
                    interpreter = words[1]
                    file.readline(4096)

            # A Python script of the tool's environment.
            if (
                first.startswith(b"#!")
                and os.path.realpath(os.path.dirname(interpreter)) == SCRIPTS
            ):
                # Started by the shell, because a #! line can't name a path with spaces.
                (scripts / program.name).write_bytes(
                    f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''\n".encode()
                    + file.read()
                )
                (scripts / program.name).chmod(program.stat().st_mode)
                continue

        (scripts / program.name).symlink_to(program)

    return python


def run_tests(
    work: Path,
    name: str,
    modules: tuple[str, ...],
    mutation: Mutation | None,
    timeout: float,
) -> tuple[set[str], set[str], set[str]]:
    """
    Runs the given test modules on a copy of the project, with the given mutation.
    Returns the tests that failed an assertion, the tests that ended in an error
    together with anything else that went wrong, and the paths that the run read.
    """

    copy = work / name
    result_file = work / f"{name}.json"
    reads_file = work / f"{name}.reads"
    shutil.copytree(work / "_project", copy)

    if mutation is not None:
        path = copy / mutation.file
        source = path.read_bytes().decode("utf-8", "surrogateescape")
        path.write_bytes(
            source.replace(mutation.old, mutation.new).encode(
                "utf-8", "surrogateescape"
            )
        )

    python = make_environment(copy)

    with (
        open(CACHE / f"{name}.log", "w", encoding="utf-8") as output,
        subprocess.Popen(
            [python, "-c", RUN_TESTS, result_file, *modules],
            cwd=copy / "tests",
            env={
                variable: value
                for variable, value in os.environ.items()
                if variable != "PYTHONPATH"
            }
            | {
                "PATH": os.pathsep.join(
                    str(python.parent) if os.path.realpath(path) == SCRIPTS else path
                    for path in os.get_exec_path()
                ),
                "REPLAY_ROOT": f"{copy}{os.sep}",
                "REPLAY_LOG": str(reads_file),
            },
            # A test that waits for the keyboard must not wait forever.
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            # The programs that the tests have started must not be left running.
            processes = psutil.Process(process.pid).children(recursive=True)

            for child in [process, *processes]:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass

            return set(), {f"the tests were stopped after {timeout:g} seconds"}, set()

    try:
        failures, errors = json.loads(result_file.read_bytes())
    except OSError:
        return (
            set(),
            {f"the tests ended with exit status {process.returncode} and no result"},
            set(),
        )

    return (
        set(failures),
        set(errors),
        {
            Path(path).relative_to(copy).as_posix()
            for path in os.fsdecode(reads_file.read_bytes()).split("\0")
            if path
        },
    )


def replay(
    work: Path, mutation: Mutation, hashes: dict[str, str], timeout: float
) -> list[str]:
    """
    Replays a mutation, and returns why it was not caught, or an empty list.
    """

    failures, errors, reads = run_tests(
        work, mutation.name, mutation.modules, mutation, timeout
    )
    problems = [
        f"error instead of a failed assertion: {test}"
        if test in errors
        else f"did not fail: {test}"
        for test in mutation.tests
        if test not in failures or test in errors
    ] + [
        f"unexpected: {entry}"
        for entry in sorted((failures | errors) - set(mutation.tests))
    ]

    if not problems:
        (CACHE / f"{mutation.name}.json").write_text(
            json.dumps(
                {
                    "identity": mutation.identity,
                    "inputs": {
                        path: get_state(path, hashes)
                        for path in reads | {mutation.file}
                    },
                }
            ),
            encoding="utf-8",
        )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replays the mutations declared in tests/mutations."
    )
    parser.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help="a mutation to replay (default: all of them)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="only check that the declarations apply to the project",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="how many mutations to replay at the same time (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600,
        help="how many seconds a mutation's tests may take (default: %(default)s)",
    )
    arguments = parser.parse_args()

    if arguments.jobs < 1:
        parser.error("--jobs must be at least 1")

    if arguments.timeout <= 0:
        parser.error("--timeout must be more than 0")

    files = get_project_files()
    mutations, problems = load_mutations(files)
    declared = {mutation.name for mutation in mutations}
    problems += [
        f"No mutation is named {name}."
        for name in arguments.names
        if name not in declared
    ]

    if problems:
        print("\n".join(problems))
        return 1

    if arguments.verify:
        print(f"{len(mutations)} mutations are declared, and all of them apply.")
        checked = [mutation for mutation in mutations if mutation.checks]

        if checked:
            print(f"{len(checked)} of them are checked by CI, and are not replayed.")

        return 0

    if arguments.names:
        mutations = [
            mutation for mutation in mutations if mutation.name in arguments.names
        ]

    # The tests can't catch what CI checks, so a replay would prove nothing.
    checked = [mutation for mutation in mutations if mutation.checks]
    mutations = [mutation for mutation in mutations if not mutation.checks]

    CACHE.mkdir(exist_ok=True)
    failed = 0
    # Each verdict is shown as soon as it is known, also if the output is not a terminal.
    report = functools.partial(print, flush=True)

    with (
        tempfile.TemporaryDirectory() as directory,
        ThreadPoolExecutor(max_workers=arguments.jobs) as pool,
    ):
        # Symbolic links in the path would hide the copies from the log of what is read.
        work = Path(directory).resolve()
        # The mutations are applied to copies of one copy, so that the project
        # may change during the replay without the runs differing from each other.
        # No mutation has a name with an underscore.
        for name in files:
            (work / "_project" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(PROJECT / name, work / "_project" / name)

        hashes = {
            name: hashlib.sha256((work / "_project" / name).read_bytes()).hexdigest()
            for name in files
        }
        cached = [mutation for mutation in mutations if is_cached(mutation, hashes)]
        pending = [mutation for mutation in mutations if mutation not in cached]

        for mutation in checked:
            report(
                f"checked by CI, not replayed: {mutation.name} "
                f"({', '.join(mutation.checks)})"
            )

        for mutation in cached:
            report(f"caught, not replayed: {mutation.name}")

        def run_unmutated(modules: tuple[str, ...]) -> tuple[str, list[str]]:
            name = f"unmutated {' '.join(modules)}"
            failures, errors, _ = run_tests(
                work, name, modules, None, arguments.timeout
            )
            return name, sorted(failures | errors)

        def judge(mutation: Mutation) -> tuple[str, list[str]]:
            name, broken = unmutated[mutation.modules]

            # The tests must pass without the mutation, or their failures prove nothing.
            if broken:
                return name, [f"without the mutation: {entry}" for entry in broken]

            return mutation.name, replay(work, mutation, hashes, arguments.timeout)

        module_sets = list(dict.fromkeys(mutation.modules for mutation in pending))
        unmutated = dict(zip(module_sets, pool.map(run_unmutated, module_sets)))

        # If the replay is interrupted here, the mutations that are waiting are not
        # replayed: the iterator of the results cancels them when it is discarded.
        for mutation, (log, reasons) in zip(pending, pool.map(judge, pending)):
            if reasons:
                failed += 1
                report(f"NOT CAUGHT: {mutation.name}")
                report("\n".join(f"    {reason}" for reason in reasons))
                report(f"    The output of the tests is in {CACHE / log}.log")
            else:
                report(f"caught: {mutation.name}")

    print(
        f"{len(mutations) - failed} of {len(mutations)} mutations were caught "
        f"({len(cached)} of them without being replayed)."
    )

    if checked:
        print(f"{len(checked)} mutations are checked by CI, and were not replayed.")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
