# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
import unittest
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from heretic_cli import heretic_environment

from heretic.config import SingleDatasetSpecification
from heretic.utils import (
    _is_public_dataset,
    is_dataset_specification_reproducible,
    iter_single_datasets,
)

# Public datasets on the Hugging Face Hub, which the tests below ask the Hub about.
PUBLIC = "mlabonne/harmless_alpaca"
OTHER_PUBLIC = "mlabonne/harmful_behaviors"
# A public dataset whose ID the tests use only as the path of a local folder: the
# answer about a dataset is cached by its ID, also once the folder is gone.
SHADOWED = "openai/gsm8k"
# No such dataset exists, and only its owner could publish one under this name.
# To a caller without that owner's token, a private dataset looks the same.
HIDDEN = "mlabonne/heretic-tests-no-such-dataset"
# A commit of PUBLIC; the checks below don't look it up.
COMMIT = "02c6a92cfcf11bb0c387334f8146d149d65b587f"


def _make_dataset_specification(
    name: str, commit: str | None = COMMIT
) -> SingleDatasetSpecification:
    return SingleDatasetSpecification(dataset=name, commit=commit)


def local(path: str) -> str:
    """Creates a folder of the given relative path in the working folder."""

    Path(path).mkdir(parents=True)
    return path


def lookups() -> tuple[int, int]:
    """Asks about a dataset twice, and returns the cache's misses and hits."""

    _is_public_dataset.cache_clear()
    _is_public_dataset(PUBLIC)
    _is_public_dataset(PUBLIC)
    info = _is_public_dataset.cache_info()
    return info.misses, info.hits


reproducible = is_dataset_specification_reproducible
pinned = _make_dataset_specification

# What the tests ask heretic, in a Python of its own, each question in a new empty
# working folder.
QUESTIONS: dict[str, Callable[[], object]] = {
    "public": lambda: _is_public_dataset(PUBLIC),
    "other public": lambda: _is_public_dataset(OTHER_PUBLIC),
    "hidden": lambda: _is_public_dataset(HIDDEN),
    "local path": lambda: _is_public_dataset(os.getcwd()),
    "local folder": lambda: _is_public_dataset(local(SHADOWED)),
    "pinned public": lambda: reproducible(pinned(PUBLIC)),
    "unpinned public": lambda: reproducible(pinned(PUBLIC, commit=None)),
    "pinned hidden": lambda: reproducible(pinned(HIDDEN)),
    "pinned local path": lambda: reproducible(pinned(os.getcwd())),
    "pinned local folder": lambda: reproducible(pinned(local(SHADOWED))),
    "local folder after the lookup": lambda: (
        _is_public_dataset(PUBLIC),
        reproducible(pinned(local(PUBLIC))),
    ),
    "all pinned": lambda: reproducible([pinned(PUBLIC), pinned(OTHER_PUBLIC)]),
    "last unpinned": lambda: reproducible(
        [pinned(PUBLIC), pinned(OTHER_PUBLIC, commit=None)]
    ),
    "first unpinned": lambda: reproducible(
        [pinned(OTHER_PUBLIC, commit=None), pinned(PUBLIC)]
    ),
    "lookups": lookups,
}

# The questions asked without the Hub.
OFFLINE = ["public", "pinned public"]


def answer_questions(names: list[str]) -> None:
    """
    Asks heretic the given questions in this Python, each in a new empty working
    folder, and prints the answers, or the errors, as JSON on the last line.
    """

    answers: dict[str, dict[str, object]] = {}

    for name in names:
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            try:
                answers[name] = {"answer": QUESTIONS[name]()}
            except Exception:
                answers[name] = {"error": traceback.format_exc()}

    print(json.dumps(answers, default=repr))


def ask(names: list[str], hub_home: Path | None) -> subprocess.CompletedProcess[str]:
    """
    Asks the given questions in a new Python, in the environment in which the tests
    run heretic: with a new Hugging Face home it reads from the real Hub as an
    anonymous caller, whatever token the test run has; without one it is offline.
    """

    return subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import test_dataset_specification; "
                f"test_dataset_specification.answer_questions({names!r})"
            ),
        ],
        cwd=Path(__file__).parent,
        env=heretic_environment(hub_home=hub_home),
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )


RUNS: dict[str, Future[subprocess.CompletedProcess[str]]] = {}


def setUpModule() -> None:
    root = Path(unittest.enterModuleContext(tempfile.TemporaryDirectory()))
    pool = unittest.enterModuleContext(ThreadPoolExecutor(max_workers=2))
    RUNS["hub"] = pool.submit(ask, list(QUESTIONS), root / "huggingface")
    RUNS["offline"] = pool.submit(ask, OFFLINE, None)


def asked(
    test: unittest.TestCase, question: str, rule: str, run: str = "hub"
) -> object:
    """Returns heretic's answer to a question, or fails with the rule."""

    result = RUNS[run].result()
    lines = result.stdout.splitlines()

    if result.returncode != 0 or not lines:
        test.fail(f"{rule}: no answers\n\n{result.stdout}\n{result.stderr}")

    answer = json.loads(lines[-1])[question]

    if "error" in answer:
        test.fail(f"{rule}, without failing\n\n{answer['error']}")

    return answer["answer"]


class IterSingleDatasetsTests(unittest.TestCase):
    """
    A `DatasetSpecification` can hold a single dataset (`SingleDatasetSpecification`)
    or a list of several datasets. The `iter_single_datasets` flattens either form into
    one dataset at a time, in order.
    """

    def test_single_dataset_is_yielded_as_is(self) -> None:
        single_dataset = _make_dataset_specification("org/dataset")

        self.assertEqual(list(iter_single_datasets(single_dataset)), [single_dataset])

    def test_list_of_datasets_is_yielded_in_order(self) -> None:
        first_dataset = _make_dataset_specification("org/first")
        second_dataset = _make_dataset_specification("org/second")

        # Order must be preserved because the model card's `datasets`
        # list is built from the ordered deduplication of dataset IDs.
        self.assertEqual(
            list(iter_single_datasets([first_dataset, second_dataset])),
            [first_dataset, second_dataset],
        )

    def test_empty_list_yields_nothing(self) -> None:
        self.assertEqual(list(iter_single_datasets([])), [])


class IsDatasetSpecificationReproducibleTests(unittest.TestCase):
    """
    A dataset is reproducible only if all of these conditions are true:
      - `is_hf_path`: it is a Hugging Face Hub repository ID, not a local path.
      - `_is_public_dataset`: the Hub shows it to anyone.
      - `commit is not None`: it is pinned to a commit hash.

    The Hub is asked for real, without mocks, as an anonymous caller.
    """

    def test_pinned_public_dataset_is_reproducible(self) -> None:
        rule = (
            "a public dataset on the Hub, pinned to a commit, must be reproducible "
            "(this needs the Hub)"
        )

        self.assertIs(asked(self, "pinned public", rule), True, rule)

    def test_unpinned_dataset_is_not_reproducible(self) -> None:
        rule = (
            "a dataset that is not pinned to a commit must not be reproducible, "
            "even if it is public"
        )

        self.assertIs(asked(self, "unpinned public", rule), False, rule)

    def test_hidden_dataset_is_not_reproducible(self) -> None:
        rule = (
            "a dataset that the Hub doesn't show to anyone, private or missing, must "
            "not be reproducible, even if it is pinned"
        )

        self.assertIs(asked(self, "pinned hidden", rule), False, rule)

    def test_dataset_is_not_reproducible_offline(self) -> None:
        rule = (
            "a dataset whose visibility can't be checked, as without the Hub, must "
            "not be reproducible, even if it is public and pinned"
        )

        self.assertIs(asked(self, "pinned public", rule, "offline"), False, rule)

    def test_local_path_is_not_reproducible(self) -> None:
        rule = "a local folder must not be reproducible, even if it is pinned"

        self.assertIs(asked(self, "pinned local path", rule), False, rule)

    def test_local_folder_named_like_a_public_dataset_is_not_reproducible(
        self,
    ) -> None:
        rule = (
            "a local folder must not be reproducible, even if its path is the ID of "
            "a public dataset on the Hub"
        )

        self.assertIs(asked(self, "pinned local folder", rule), False, rule)

    def test_folder_created_after_the_lookup_is_local(self) -> None:
        rule = (
            "a local folder must not be reproducible, even if the Hub was asked "
            "about a public dataset of that name before the folder existed"
        )

        self.assertEqual(
            asked(self, "local folder after the lookup", rule), [True, False], rule
        )

    def test_list_requires_every_dataset_to_be_reproducible(self) -> None:
        rule = (
            "a list of datasets must be reproducible if and only if every dataset in "
            "it is"
        )

        for question, expected in (
            ("all pinned", True),
            ("last unpinned", False),
            ("first unpinned", False),
        ):
            with self.subTest(question):
                self.assertIs(asked(self, question, rule), expected, rule)


class IsPublicDatasetTests(unittest.TestCase):
    """Tests `_is_public_dataset`, which asks the Hub for real."""

    def test_public_dataset_is_public(self) -> None:
        rule = "a public dataset on the Hub must be public (this needs the Hub)"

        for question in ("public", "other public"):
            with self.subTest(question):
                self.assertIs(asked(self, question, rule), True, rule)

    def test_hidden_dataset_is_not_public(self) -> None:
        rule = (
            "a dataset that the Hub doesn't show, private or missing, must not be "
            "public, and asking about it must not fail"
        )

        self.assertIs(asked(self, "hidden", rule), False, rule)

    def test_dataset_is_not_public_offline(self) -> None:
        rule = (
            "a dataset whose visibility can't be checked, as without the Hub, must "
            "not be public, and asking about it must not fail"
        )

        self.assertIs(asked(self, "public", rule, "offline"), False, rule)

    def test_local_path_is_not_public(self) -> None:
        rule = "a local folder must not be public"

        self.assertIs(asked(self, "local path", rule), False, rule)

    def test_local_folder_named_like_a_public_dataset_is_not_public(self) -> None:
        rule = (
            "a local folder must not be public, even if its path is the ID of a "
            "public dataset on the Hub"
        )

        self.assertIs(asked(self, "local folder", rule), False, rule)

    def test_each_dataset_is_looked_up_once(self) -> None:
        rule = "the Hub must be asked about a dataset once, and the answer reused"

        self.assertEqual(asked(self, "lookups", rule), [1, 1], rule)


if __name__ == "__main__":
    unittest.main()
