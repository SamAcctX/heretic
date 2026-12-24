# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Inline lint and type disables (`# noqa`, `# ty: ignore` and the like) are banned: when a
tool reports something, the code changes.

The disables that existed when the ban came are listed in ALLOWED, as (file, comment)
without line numbers. The list only shrinks: a new disable fails the test, and so does
a listed one that is gone, until its entry is deleted.
"""

import re
import tempfile
import tokenize
import unittest
from collections import Counter
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent

# The disables of ruff (its linter, isort and formatter), ty, mypy, pyright, pylint and
# coverage, in any case and spacing, anywhere in a comment. Every directive of ruff,
# isort, the formatters, mypy, pyright and pylint counts, so that a kind a tool adds
# later is caught too. Only comments are read: coverage also honours its pragma inside
# a string, which this doesn't find.
DISABLE = re.compile(
    r"\b(noqa"
    r"|(ty|type)\s*:\s*ignore"
    r"|(ruff|isort|fmt|yapf|mypy|pyright|pylint)\s*:"
    r"|pragma[:\s]?\s*no\s*(cover|branch))",
    re.IGNORECASE,
)

ALLOWED = Counter(
    [
        ("src/heretic/main.py", "# type: ignore"),
        ("src/heretic/main.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/main.py", "# ty: ignore[invalid-argument-type]"),
        ("src/heretic/main.py", "# ty: ignore[invalid-argument-type]"),
        ("src/heretic/main.py", "# ty:ignore[invalid-argument-type]"),
        ("src/heretic/main.py", "# ty:ignore[call-non-callable]"),
        (
            "src/heretic/model.py",
            "# ty: ignore[unresolved-attribute, invalid-return-type]",
        ),
        (
            "src/heretic/model.py",
            "# ty: ignore[unresolved-attribute, invalid-return-type]",
        ),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty:ignore[not-iterable, unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty:ignore[not-iterable, unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty:ignore[not-iterable, unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty:ignore[not-iterable, unresolved-attribute]"),
        ("src/heretic/model.py", "# ty: ignore[unresolved-attribute]"),
        ("src/heretic/model.py", "# ty:ignore[call-non-callable]"),
        ("src/heretic/model.py", "# ty:ignore[call-non-callable]"),
        ("src/heretic/modifier.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/modifiers/abliteration.py", "# ty:ignore[invalid-argument-type]"),
        ("src/heretic/progress.py", "# ty:ignore[invalid-assignment]"),
        ("src/heretic/progress.py", "# ty:ignore[invalid-assignment]"),
        ("src/heretic/reproduce.py", "# ty: ignore[unresolved-attribute]"),
        (
            "src/heretic/scorers/benchmark_score.py",
            "# ty: ignore[invalid-argument-type]",
        ),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# noqa: S110"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/system.py", "# ty:ignore[unresolved-attribute]"),
        ("src/heretic/utils.py", "# type: ignore[arg-type]"),
    ]
)


def find_disables(root: Path) -> Counter[tuple[str, str]]:
    """
    Returns the disable comments in the Python files under src/ and tests/ of root, as
    (path relative to root, comment), with the number of times each occurs.
    """

    disables: Counter[tuple[str, str]] = Counter()
    for directory in ("src", "tests"):
        for path in (root / directory).rglob("*.py"):
            with tokenize.open(path) as file:
                for token in tokenize.generate_tokens(file.readline):
                    if token.type == tokenize.COMMENT and DISABLE.search(token.string):
                        disables[(path.relative_to(root).as_posix(), token.string)] += 1
    return disables


def differences(
    found: Counter[tuple[str, str]],
    allowed: Counter[tuple[str, str]],
) -> list[str]:
    """
    Returns a message for every disable that is found more often than it is allowed,
    and for every allowed one that is found less often, each in file order.
    """

    return [
        f"{path}: new inline disable {comment!r}. Inline lint and type disables are "
        "banned: change the code so that the tool has nothing to report."
        for path, comment in sorted((found - allowed).elements())
    ] + [
        f"{path}: {comment!r} is listed in ALLOWED but no longer in the code. Delete "
        "its entry: the list only shrinks."
        for path, comment in sorted((allowed - found).elements())
    ]


class TestInlineDisables(unittest.TestCase):
    def test_inline_disables_match_the_list(self) -> None:
        # Without this, a wrong root would pass once the list is empty.
        self.assertTrue(
            (REPOSITORY / "src" / "heretic").is_dir(),
            f"{REPOSITORY} must be the root of the repository",
        )
        problems = differences(find_disables(REPOSITORY), ALLOWED)
        if problems:
            self.fail("\n".join(problems))


# Every kind of disable in at least two spellings: the spacing the tools accept (ruff
# 0.16.9, ty 0.0.84, coverage 7.18.0), and the spacing the pattern allows beyond that.
PLANTED = [
    "# noqa",
    "#NOQA",
    "# noqa: S110",
    "# The reason comes first.  # noqa:S110,E501",
    "# flake8: noqa",
    "# ruff: noqa",
    "# ruff:noqa: E501",
    "# ruff: ignore[S110]",
    "# ruff : ignore[S110]",
    "# ruff: disable[S110]",
    "# ruff:enable[S110]",
    "# ruff: file-ignore[S110]",
    "# ruff:file-ignore[S110]",
    "# isort: skip",
    "# isort:skip_file",
    "# isort: off",
    "# isort: on",
    "# ruff: isort: off",
    "# fmt: off",
    "# fmt:off",
    "# fmt:  on",
    "# fmt:on",
    "# fmt: skip",
    "# fmt:skip",
    "# yapf: disable",
    "# yapf:enable",
    "# ty: ignore[unresolved-attribute]",
    "# ty:ignore[unresolved-attribute]",
    "# ty : ignore",
    "# ty:  ignore",
    "# ty:\tignore",
    "# ty  :ignore",
    "# type: ignore",
    "# type:ignore[arg-type]",
    "# type : ignore",
    "# type:  ignore",
    "# mypy: ignore-errors",
    "# mypy  :disable-error-code=attr-defined",
    "# pyright: ignore[reportAttributeAccessIssue]",
    "# pyright:basic",
    "# pylint: disable=broad-except",
    "# pylint:skip-file",
    "# pragma: no cover",
    "# pragma:nocover",
    "# pragma:  no  cover",
    "# pragmanocover",
    "# pragma: no branch",
    "# PRAGMA NO BRANCH",
]

# Where a Python file can be: directly in src/ and tests/, and in a subfolder of each.
PLACES = [
    "src/planted.py",
    "src/heretic/sub/planted.py",
    "tests/test_planted.py",
    "tests/feature/test_planted.py",
]

# Text that looks like a disable, but is not a comment in a Python file under src/ or
# tests/.
NOT_PLANTED = [
    ("src/heretic/planted.py", 'text = "# noqa: S110"\n'),
    ("src/heretic/planted.py", '"""\nA docstring with # type: ignore in it.\n"""\n'),
    ("src/heretic/planted.py", 'text = f"{1}  # ty: ignore"\n'),
    ("src/heretic/planted.py", 'text = "# noqa"  # A comment that disables nothing.\n'),
    ("src/heretic/planted.py", "# If the line is empty: ignore it.\n"),
    ("other/planted.py", "x = 1  # noqa\n"),
    ("tests/feature/config.toml", "# noqa\n"),
]


class TestFindDisables(unittest.TestCase):
    def find(self, files: dict[str, str]) -> Counter[tuple[str, str]]:
        with tempfile.TemporaryDirectory() as directory:
            for name, source in files.items():
                path = Path(directory, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            return find_disables(Path(directory))

    def test_every_kind_found_in_src_and_tests(self) -> None:
        # Case doesn't matter to the ban, as it doesn't to ruff and coverage for theirs.
        comments = PLANTED + [comment.swapcase() for comment in PLANTED]
        source = "".join(f"x = 1  {comment}\n" for comment in comments)
        found = self.find(dict.fromkeys(PLACES, source))
        for comment in comments:
            with self.subTest(comment=comment):
                self.assertEqual(
                    {name: found[(name, comment)] for name in PLACES},
                    dict.fromkeys(PLACES, 1),
                    f"{comment!r} must be found as an inline disable in every Python "
                    "file under src/ and tests/",
                )

    def test_every_copy_counted(self) -> None:
        name = "src/heretic/planted.py"
        self.assertEqual(
            self.find({name: "x = 1  # noqa\ny = 2  # noqa\n"}),
            Counter({(name, "# noqa"): 2}),
            "a disable that is in a file twice must be counted twice",
        )

    def test_only_comments_under_src_and_tests_count(self) -> None:
        for name, source in NOT_PLANTED:
            with self.subTest(file=name, source=source):
                self.assertEqual(
                    self.find({name: source}),
                    Counter(),
                    "only disable comments in Python files under src/ and tests/ must "
                    "be found",
                )


A = ("src/heretic/a.py", "# noqa: S110")
A_IN_OTHER_FILE = ("tests/test_b.py", "# noqa: S110")
OTHER_IN_A = ("src/heretic/a.py", "# ty: ignore[unresolved-attribute]")


def new(entry: tuple[str, str]) -> str:
    return (
        f"{entry[0]}: new inline disable {entry[1]!r}. Inline lint and type disables "
        "are banned: change the code so that the tool has nothing to report."
    )


def gone(entry: tuple[str, str]) -> str:
    return (
        f"{entry[0]}: {entry[1]!r} is listed in ALLOWED but no longer in the code. "
        "Delete its entry: the list only shrinks."
    )


class TestDifferences(unittest.TestCase):
    def test_new_disable(self) -> None:
        self.assertEqual(
            differences(Counter([A]), Counter()),
            [new(A)],
            "a disable that is not listed must be reported",
        )

    def test_gone_disable(self) -> None:
        self.assertEqual(
            differences(Counter(), Counter([A])),
            [gone(A)],
            "a listed disable that is not in the code must be reported",
        )

    def test_every_extra_copy(self) -> None:
        self.assertEqual(
            differences(Counter([A, A, A]), Counter([A])),
            [new(A), new(A)],
            "every copy of a disable beyond the listed ones must be reported",
        )

    def test_every_missing_copy(self) -> None:
        self.assertEqual(
            differences(Counter([A]), Counter([A, A, A])),
            [gone(A), gone(A)],
            "every listed copy of a disable that is not in the code must be reported",
        )

    def test_disable_moved_to_another_file(self) -> None:
        self.assertEqual(
            differences(Counter([A_IN_OTHER_FILE]), Counter([A])),
            [new(A_IN_OTHER_FILE), gone(A)],
            "a disable must be listed for its own file, not for every file",
        )

    def test_disable_replaced_in_the_same_file(self) -> None:
        self.assertEqual(
            differences(Counter([OTHER_IN_A]), Counter([A])),
            [new(OTHER_IN_A), gone(A)],
            "a disable must be listed by its comment, not only by its file",
        )

    def test_problems_in_file_order(self) -> None:
        first, second = ("src/a.py", "# noqa"), ("src/b.py", "# noqa")
        third, fourth = ("tests/c.py", "# noqa"), ("tests/d.py", "# noqa")
        self.assertEqual(
            differences(Counter([second, first]), Counter([fourth, third])),
            [new(first), new(second), gone(third), gone(fourth)],
            "problems must be reported in file order, the same on every machine",
        )


if __name__ == "__main__":
    unittest.main()
