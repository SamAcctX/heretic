# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Writes the report of a CI run in Markdown to standard output, for the summary page
# that GitHub shows for the run (the last job of ci.yml appends it to
# $GITHUB_STEP_SUMMARY): the result of each job, the tests of each version of Python,
# the typing, the deprecation warnings, the coverage, the declared mutations, and the
# code that only the manual test suites can test. Run it from the root of the project,
# after the coverage data of the run has been combined there:
#
#     uv run tests/ci_summary.py results --coverage success
#
# results is the folder that holds what the jobs uploaded, each job's results in a
# folder of its own (unit-3.12, e2e-3.12, typing), and jobs.json, the jobs of the run
# as GitHub's REST API lists them.
# --coverage gives the outcome of the step that checked the coverage. The results of
# a job that passed must be there. A section that can't be written says why, and the
# exit status is then 1.

import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import coverage
from manual_passes import check, describe, read_passes

# Why each manual test suite can't run in CI.
REASONS = {
    "hf_upload.py": "needs a Hugging Face account, and writes to the Hub",
    "gpu.py": "needs NVIDIA GPUs, which the CI runners don't have",
}

# What the outcome of a step or the result of a job means.
OUTCOMES = {
    "success": "passed",
    "failure": "**failed**",
    "cancelled": "was cancelled",
    "skipped": "did not run",
}

# The longest message that a table shows.
LONGEST = 200


def text(value: object) -> str:
    """
    Returns the value as text that Markdown shows as it is, also in a table cell.
    """

    # CommonMark lets a backslash escape every ASCII punctuation character.
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", str(value))


def message(line: str) -> str:
    return text(line if len(line) <= LONGEST else line[: LONGEST - 1] + "…")


def outcome(result: str) -> str:
    return OUTCOMES.get(result, text(result))


def details(summary: str, lines: list[str]) -> list[str]:
    """Returns the lines in a block that is shown when its summary is clicked."""

    return [f"<details><summary>{summary}</summary>", "", *lines, "", "</details>"]


def read_jobs(results: Path) -> dict[str, str]:
    """Returns the result of each job of the run that has ended, by its name."""

    jobs = json.loads((results / "jobs.json").read_text(encoding="utf-8"))["jobs"]
    return {
        job["name"]: job["conclusion"] for job in jobs if job["status"] == "completed"
    }


def by_version(
    results: Path, jobs: dict[str, str], kind: str, folder: str, file: str
) -> list[tuple[str, str, Any]]:
    """
    Returns, for each version of Python that a job of the kind ran on, in order, its
    result and the results that it uploaded, or None if there are none: then the job
    must have failed. A job that was stopped while it ran can leave its file empty or
    cut short.
    """

    found = []

    for name, result in jobs.items():
        if match := re.fullmatch(rf"{kind} \(Python (\d+\.\d+)\)", name):
            version = match[1]
            path = results / f"{folder}-{version}" / file

            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                if result == "success":
                    raise ValueError(
                        f"{path} is missing or not JSON, but its job {name} passed"
                    ) from error

                data = None

            found.append((version, result, data))

    # As text, which is their order from 3.10 to 3.99.
    return sorted(found)


def missing(version: str, result: str, columns: int) -> str:
    return f"| {version} | no results: the job {outcome(result)} |{' |' * columns}"


def jobs_section(jobs: dict[str, str], checked: str) -> list[str]:
    results = {**jobs, "Report: the coverage check": checked}
    failed = [name for name, result in results.items() if result != "success"]
    verdict = (
        f"**{len(failed)} of {len(results)} did not pass:** "
        + ", ".join(text(name) for name in failed)
        + "."
        if failed
        else f"**All {len(results)} passed.**"
    )
    return [
        verdict,
        "",
        "| Job | Result |",
        "|---|---|",
        *(f"| {text(name)} | {outcome(result)} |" for name, result in results.items()),
    ]


def unit_section(results: Path, jobs: dict[str, str]) -> list[str]:
    totals = [
        "| Python | Passed | Failed | Errors | Test files | Did not pass |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    failures = []
    files: list[str] = []

    for version, result, data in by_version(
        results, jobs, "Unit tests", "unit", "unit-tests.json"
    ):
        if data is None:
            totals.append(missing(version, result, 4))
            continue

        # A file has none if it ended before its tests had run, or was stopped.
        outcomes = [entry["outcomes"] for entry in data if entry["outcomes"]]
        bad = [entry for entry in data if entry["verdict"] != "PASS"]
        totals.append(
            f"| {version} | {sum(outcome['passed'] for outcome in outcomes)} "
            f"| {sum(len(outcome['failed']) for outcome in outcomes)} "
            f"| {sum(len(outcome['errors']) for outcome in outcomes)} "
            f"| {len(data)} | {len(bad)} |"
        )

        for entry in bad:
            recorded = entry["outcomes"]
            listed = [*recorded["failed"], *recorded["errors"]] if recorded else []
            failures += [
                f"| {version} | {text(test)} | {message(first)} |"
                for test, first in listed
            ]

            if not listed:
                why = "no test failed" if recorded else "it recorded no results"
                failures.append(
                    f"| {version} | {text(entry['file'])} | {entry['verdict']}, "
                    f"exit status {entry['status']}: {why} |"
                )

        table = [
            "| File | Passed | Failed | Errors | Seconds | Result |",
            "|---|--:|--:|--:|--:|---|",
        ]

        for entry in data:
            recorded = entry["outcomes"]
            counts = (
                f"{recorded['passed']} | {len(recorded['failed'])} "
                f"| {len(recorded['errors'])}"
                if recorded
                else "- | - | -"
            )
            table.append(
                f"| {text(entry['file'])} | {counts} | {entry['seconds']:.1f} "
                f"| {entry['verdict']} |"
            )

        files += ["", *details(f"Python {version}: each test file", table)]

    if failures:
        totals += [
            "",
            "| Python | Test | First line of its message |",
            "|---|---|---|",
            *failures,
        ]

    return [*totals, *files]


def e2e_section(results: Path, jobs: dict[str, str]) -> list[str]:
    totals = ["| Python | Passed | Failed | Skipped |", "|---|--:|--:|--:|"]
    cells: dict[str, dict[str, str]] = {}
    versions = []

    for version, result, data in by_version(
        results, jobs, "End-to-end tests", "e2e", "e2e-tests.json"
    ):
        if data is None:
            totals.append(missing(version, result, 2))
            continue

        versions.append(version)
        totals.append(
            f"| {version} | {len(data['passed'])} | {len(data['failed'])} "
            f"| {len(data['skipped'])} |"
        )

        for name in data["passed"]:
            cells.setdefault(name, {})[version] = "passed"

        for name, reasons in data["failed"]:
            cells.setdefault(name, {})[version] = (
                f"**failed:** {text(', '.join(reasons))}"
            )

        for name in data["skipped"]:
            cells.setdefault(name, {})[version] = "skipped: no hash file"

    return [
        *totals,
        "",
        f"| Test |{''.join(f' {version} |' for version in versions)}",
        f"|---|{'---|' * len(versions)}",
        *(
            f"| {text(name)} |"
            + "".join(f" {cells[name].get(version, '-')} |" for version in versions)
            for name in sorted(cells)
        ),
    ]


def typing_section(results: Path, jobs: dict[str, str]) -> list[str]:
    folder = results / "typing"
    statuses = sorted(folder.glob("*.status"))

    if not statuses:
        if jobs["Typing"] == "success":
            raise FileNotFoundError(f"{folder} is empty, but its job Typing passed")

        return [f"No results: the job Typing {outcome(jobs['Typing'])}."]

    rows = []
    found = []

    for path in statuses:
        version = path.stem
        status = int(path.read_text(encoding="utf-8"))
        diagnostics = json.loads((folder / f"{version}.json").read_text("utf-8"))
        result = "passed" if status == 0 else f"**failed**, exit status {status}"
        rows.append(f"| {version} | {result} | {len(diagnostics)} |")

        for diagnostic in diagnostics:
            rule = diagnostic["check_name"]
            line = diagnostic["location"]["positions"]["begin"]["line"]
            found.append(
                f"| {version} | {text(diagnostic['location']['path'])}:{line} "
                f"| {text(rule)} "
                f"| {message(diagnostic['description'].removeprefix(f'{rule}: '))} |"
            )

    lines = [
        "`ty check --error-on-warning --python-version` on each version.",
        "",
        "| Python | Result | Diagnostics |",
        "|---|---|--:|",
        *rows,
    ]

    if found:
        lines += [
            "",
            "| Python | Where | Rule | Message |",
            "|---|---|---|---|",
            *found,
        ]

    return lines


def place(file: str) -> tuple[bool, str]:
    """
    Returns whether a file that raised a warning is heretic's own, and its path as
    the report shows it.
    """

    if match := re.search(r"/site-packages/(.+)", file):
        return False, match[1]

    # The standard library.
    if match := re.search(r"/lib/python\d+\.\d+/(.+)", file):
        return False, match[1]

    if match := re.search(r"(?:^|/)((?:src/heretic|tests)/.+)", file):
        return True, match[1]

    return False, file


def deprecations_section(results: Path) -> list[str]:
    # By whether it is heretic's own, file, line and kind: the versions of Python and
    # the messages, which can differ from one process to the next.
    seen: dict[tuple[bool, str, int, str], tuple[set[str], set[str]]] = {}
    runs = []

    # The folders of the results of the tests: e2e-3.12, unit-3.12.
    folders = sorted(folder for folder in results.glob("*-*") if folder.is_dir())

    for folder in folders:
        version = folder.name.partition("-")[2]
        runs.append(folder.name.replace("-", " "))

        for log in (folder / "deprecations").glob("*.jsonl"):
            for line in log.read_text(encoding="utf-8").splitlines():
                warning = json.loads(line)
                key = (*place(warning["file"]), warning["line"], warning["category"])
                versions, messages = seen.setdefault(key, (set(), set()))
                versions.add(version)
                messages.add(warning["message"].strip().partition("\n")[0])

    for path in (results / "typing").glob("*.json"):
        for diagnostic in json.loads(path.read_text(encoding="utf-8")):
            if diagnostic["check_name"] == "deprecated":
                location = diagnostic["location"]
                line = location["positions"]["begin"]["line"]
                versions, messages = seen.setdefault(
                    (True, location["path"], line, "ty"), (set(), set())
                )
                versions.add(path.stem)
                messages.add(diagnostic["description"].removeprefix("deprecated: "))

    lines = [
        "Those that ty reported, which fail the job Typing, and those that Python "
        "raised while the tests ran, which fail nothing, by the place that raised "
        "them. Recorded in the jobs of these tests: "
        + (", ".join(runs) if runs else "none, as no job uploaded its results")
        + ".",
    ]

    for own, title in ((True, "In heretic's code"), (False, "In dependencies")):
        rows = [
            f"| {text(where)}:{line} | {kind} | {message(min(messages))} "
            f"| {', '.join(sorted(versions))} |"
            for (mine, where, line, kind), (versions, messages) in sorted(seen.items())
            if mine == own
        ]
        lines += ["", f"**{title}: {len(rows)}.**"]

        if rows:
            table = [
                "| Where | Warning | Message | Python |",
                "|---|---|---|---|",
                *rows,
            ]
            lines += ["", *(table if own else details("Each warning", table))]

    return lines


def coverage_section(checked: str) -> list[str]:
    if checked == "skipped":
        return ["**The coverage check did not run:** a step of the job Report failed."]

    def report(*options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "coverage", "report", *options],
            capture_output=True,
            encoding="utf-8",
            check=False,
        )

    total = report("--format=total")

    # Status 2 means that the total is below the floor.
    if total.returncode not in (0, 2):
        output = f"{total.stdout}{total.stderr}".strip()
        raise RuntimeError(f"coverage report failed: {output}")

    # The first line; the second says why it failed, if it did.
    percent = total.stdout.partition("\n")[0]
    floor = coverage.Coverage().get_option("report:fail_under")
    table = report("--format=markdown", "--fail-under=0")
    return [
        (
            f"**Total: {percent}%.** The floor, `fail_under` in pyproject.toml, is "
            f"{floor:g}%. The coverage check {outcome(checked)}. The HTML and XML "
            "reports are in the artifact `reports`."
        ),
        "",
        *details("Coverage by file", table.stdout.splitlines()),
    ]


def mutations_section(jobs: Callable[[], dict[str, str]]) -> list[str]:
    folder = Path("tests", "mutations")
    rows = []
    caught = checked = 0

    for path in sorted(folder.rglob("*.toml")):
        entries = tomllib.loads(path.read_text(encoding="utf-8"))["mutation"]
        # Those that no test catches name the checks that do.
        by_checks = sum(1 for entry in entries if entry.get("checks"))
        rows.append(
            f"| {text(path.relative_to(folder).as_posix())} "
            f"| {len(entries) - by_checks} | {by_checks} |"
        )
        caught += len(entries) - by_checks
        checked += by_checks

    precheck = jobs()["Mutation precheck"]
    return [
        (
            f"**{caught + checked} mutations are declared** in `tests/mutations`: "
            f"{caught} caught by tests, and {checked} checked by CI steps. "
            f"The job Mutation precheck, which checks that all of them apply to "
            f"this tree (`replay_mutations.py --verify`), {outcome(precheck)}."
        ),
        "",
        (
            "When it was declared, each mutation was seen caught by exactly the "
            "tests that it lists: they fail an assertion under it, and no other test "
            "of their files fails. Those checked by CI steps are mutations of the CI "
            "configuration, which the checks that they name catch. This run does "
            "not replay them. The mutations that no test catches, and those left "
            "out, are in `tests/mutations/left-out.md` and in the commit messages."
        ),
        "",
        *details(
            "Mutations per declarations file",
            [
                "| File | Caught by tests | Checked by CI steps |",
                "|---|--:|--:|",
                *rows,
            ],
        ),
    ]


def manual_section() -> list[str]:
    root = Path.cwd()
    entries = read_passes(root)["guarded"]
    problems = check(root, optional=True)
    lines = []

    for suite in dict.fromkeys(entry["suite"] for entry in entries):
        if suite not in REASONS:
            raise LookupError(
                f"tests/ci_summary.py doesn't say why tests/manual/{suite} "
                "can't run in CI"
            )

        lines += [
            f"`tests/manual/{suite}` {REASONS[suite]}.",
            "",
            "| Code that it tests | State |",
            "|---|---|",
        ]

        for entry in entries:
            if entry["suite"] == suite:
                code = describe(entry)
                state = next(
                    (
                        problem.removeprefix(f"{code} ")
                        for problem in problems
                        if problem.startswith(f"{code} ")
                    ),
                    "passed since its last change",
                )

                if entry.get("optional") is True:
                    state = f"(optional) {state}"

                lines.append(f"| {text(code)} | {text(state)} |")

        lines.append("")

    return [
        *lines,
        (
            "No suite tests the code for the other accelerators (AMD ROCm, Intel "
            "XPU, Cambricon MLU, Tecorigin SDAA, Moore Threads MUSA, Ascend NPU and "
            "Apple MPS, in `src/heretic/system.py`): there is no such hardware to "
            "run it on, and it is not mocked."
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Writes the report of a CI run in Markdown to standard output."
    )
    parser.add_argument(
        "results",
        type=Path,
        help="the folder of the artifacts of the run, and of its jobs.json",
    )
    parser.add_argument(
        "--coverage",
        required=True,
        choices=OUTCOMES,
        metavar="OUTCOME",
        help="the outcome of the step that checked the coverage: "
        + ", ".join(OUTCOMES),
    )
    arguments = parser.parse_args()
    results = arguments.results
    jobs = cache(lambda: read_jobs(results))
    sections: list[tuple[str, Callable[[], list[str]]]] = [
        ("Jobs", lambda: jobs_section(jobs(), arguments.coverage)),
        ("Unit tests", lambda: unit_section(results, jobs())),
        ("End-to-end tests", lambda: e2e_section(results, jobs())),
        ("Typing", lambda: typing_section(results, jobs())),
        ("Deprecation warnings", lambda: deprecations_section(results)),
        ("Coverage", lambda: coverage_section(arguments.coverage)),
        ("Mutations", lambda: mutations_section(jobs)),
        ("Tested only by hand", manual_section),
    ]
    failed = False

    for title, write in sections:
        try:
            lines = write()
        except Exception as error:
            failed = True
            lines = [
                "**This section could not be written:** "
                + text(f"{type(error).__name__}: {error}")
            ]

        print("\n".join([f"## {title}", "", *lines, ""]))

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
