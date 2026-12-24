# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Inline lint and type disables (`# noqa`, `# ty: ignore` and the like) are banned: when a
tool reports something, the code changes.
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


class TestInlineDisables(unittest.TestCase):
    def test_no_inline_disables(self) -> None:
        # Without this, a wrong root would find nothing, and pass.
        self.assertTrue(
            (REPOSITORY / "src" / "heretic").is_dir(),
            f"{REPOSITORY} must be the root of the repository",
        )
        self.assertEqual(
            sorted(find_disables(REPOSITORY).elements()),
            [],
            "inline lint and type disables are banned: change the code so that the "
            "tool has nothing to report",
        )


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


if __name__ == "__main__":
    unittest.main()
