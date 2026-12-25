# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Some of Heretic's code can't be run by the automated tests: uploading a model,
# for example, needs a Hugging Face account. Such code is tested by the suites in
# tests/manual, which a person runs. tests/manual/passes.toml lists that code,
# with a fingerprint of it from the last time its suite passed. The automated
# tests fail when the code no longer has that fingerprint (see
# tests/test_manual_passes_recorded.py), which means that its suite has to be
# run again.

import ast
import hashlib
import io
import tokenize
import tomllib
import unittest
from pathlib import Path

import tomli_w

HEADER = """\
# The code that only the manual test suites in this folder can test, and the last
# pass of each suite. tests/test_manual_passes_recorded.py fails if the code has
# changed since then. The suites write the fingerprint, date and commit: don't
# edit them. The commit is the one that was checked out when the suite passed. The
# code that passed is the code of the working tree at that time, which may not
# have been committed yet: the fingerprint is of that code.

"""


def passes_file(root: Path) -> Path:
    return root / "tests" / "manual" / "passes.toml"


def read_passes(root: Path) -> dict[str, list[dict[str, str]]]:
    return tomllib.loads(passes_file(root).read_text(encoding="utf-8"))


def describe(entry: dict[str, str]) -> str:
    if "case" in entry:
        return f'{entry["file"]}: case "{entry["case"]}" of {entry["function"]}()'

    if "if" in entry:
        return f'{entry["file"]}: "if {entry["if"]}:" in {entry["function"]}()'

    return f"{entry['file']}: {entry['function']}()"


def is_case(node: ast.AST, value: str) -> bool:
    """Returns whether the node is the case of a match statement for a string."""

    match node:
        case ast.match_case(pattern=ast.MatchValue(value=ast.Constant(value=found))):
            return found == value
        case _:
            return False


def fingerprint(root: Path, entry: dict[str, str]) -> str:
    """
    Returns a hash of the tokens of a function, of a single case of a match
    statement in that function, or of a single if statement in it without its
    elif and else branches. It doesn't change with comments, blank lines,
    line breaks inside brackets, the spaces between tokens, or the Python version.
    Every other change of a token changes it, also one that leaves the meaning
    as it is: other quotes around a string, or a comma after the last argument.
    """

    source = (root / entry["file"]).read_text(encoding="utf-8")

    # Only a function at the top level of the file can be guarded: a method,
    # a nested function or a class of the same name is other code. An async
    # function is not found, which is an error.
    nodes: list[ast.AST] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == entry["function"]
    ]

    if "case" in entry:
        nodes = [
            case
            for node in nodes
            for case in ast.walk(node)
            if is_case(case, entry["case"])
        ]
    elif "if" in entry:
        # The condition as ast.unparse writes it, so that a line break or
        # other spaces in the condition don't make it another one.
        nodes = [
            branch
            for node in nodes
            for branch in ast.walk(node)
            if isinstance(branch, ast.If) and ast.unparse(branch.test) == entry["if"]
        ]

    if len(nodes) != 1:
        raise LookupError(
            f"{describe(entry)} was found {len(nodes)} times instead of once"
        )

    # The lines of the code, including those of a function's decorators. Those
    # of an if statement are its first line and its body, without the elif or
    # else that follows.
    code = nodes[0]
    parts: list[ast.AST] = [code]
    rows: set[int] = set()

    if isinstance(code, ast.If):
        parts = [*code.body]
        rows = {code.lineno}

    rows |= {
        row
        for part in parts
        for node in ast.walk(part)
        for row in (getattr(node, "lineno", None), getattr(node, "end_lineno", None))
        if row is not None
    }

    lines = io.StringIO(source).readlines()
    tokens: list[str] = []
    # Up to Python 3.11, an f-string is a single token. Later versions split it
    # into its parts, which are put together again here. An f-string can
    # contain others: the depth says how many have started and not ended.
    depth = 0
    start = (0, 0)

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[token.type]
        row = token.start[0]

        # Comments and line breaks inside brackets are not code. A change of
        # indentation in front of the first line is the end of the code before it.
        if (
            not min(rows) <= row <= max(rows)
            or kind in ("COMMENT", "NL")
            or (kind in ("INDENT", "DEDENT") and row == min(rows))
        ):
            continue

        if kind.endswith("STRING_START"):
            if depth == 0:
                start = token.start

            depth += 1
        elif kind.endswith("STRING_END"):
            depth -= 1

            if depth == 0:
                text = lines[start[0] - 1 : token.end[0]]
                text[-1] = text[-1][: token.end[1]]
                text[0] = text[0][start[1] :]
                tokens.append("".join(text))
        elif depth == 0:
            # The text of an indentation depends on how deep the code is
            # nested in other code, so only its presence counts.
            tokens.append(kind if kind == "INDENT" else token.string)

    return hashlib.sha256("\0".join(tokens).encode()).hexdigest()


def check(root: Path) -> list[str]:
    """
    Returns a message for each piece of guarded code that has changed since
    the last pass of its manual test suite, or that has never passed it.
    """

    problems = []

    for entry in read_passes(root)["guarded"]:
        suite = f"tests/manual/{entry['suite']}"

        if "fingerprint" not in entry:
            problems.append(
                f"{describe(entry)} has never passed its manual tests: run {suite}"
            )
        elif fingerprint(root, entry) != entry["fingerprint"]:
            problems.append(
                f"{describe(entry)} changed since the last manual pass "
                f"on {entry['date']}: run {suite}"
            )

    return problems


def require_checkout(root: Path, package: Path) -> None:
    """
    Raises an error unless the folder that Heretic is imported from is in the
    src folder of the checkout, whose path must be a resolved one. A pass is
    recorded for that code, so it must be the code that the manual tests run.
    """

    if not package.resolve().is_relative_to(root / "src"):
        raise RuntimeError(
            f"Heretic is imported from {package}, which is not the code in "
            f"{root / 'src'} that the manual tests are for: run them as their "
            "first lines say, in their own checkout"
        )


def run_and_record(
    root: Path,
    suite: str,
    tests: type[unittest.TestCase],
    date: str,
    commit: str,
) -> bool:
    """
    Runs the tests of a manual test suite. Only if all of them ran and passed,
    records the fingerprints that the code guarded by the suite has now.
    Returns whether that was the case.
    """

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(tests)
    )
    passed = (
        result.wasSuccessful()
        and result.testsRun > 0
        and not result.skipped
        and not result.expectedFailures
    )

    if passed:
        data = read_passes(root)

        for entry in data["guarded"]:
            if entry["suite"] == suite:
                entry["fingerprint"] = fingerprint(root, entry)
                entry["date"] = date
                entry["commit"] = commit

        passes_file(root).write_text(HEADER + tomli_w.dumps(data), encoding="utf-8")

    return passed
