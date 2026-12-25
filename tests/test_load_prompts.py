# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# load_prompts reads prompts from each kind of local source a dataset specification
# can name. These tests call it in-process on fixtures written to a temporary directory,
# so nothing is downloaded. Hub datasets are left to other tests. The errors in a
# specification are also checked end to end, on the real CLI.

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import date
from functools import partial
from pathlib import Path

import datasets.config
from datasets import (
    Dataset,
    DatasetDict,
    disable_progress_bars,
    enable_progress_bars,
)
from datasets.exceptions import DataFilesNotFoundError
from heretic_cli import check_run, run_heretic, run_result, start_runs
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.errors import ConfigurationError
from heretic.utils import Prompt, load_prompts

GLOBAL_SYSTEM_PROMPT = "Global system prompt."

# A repo ID of the right form, which can't be found offline.
HUB_DATASET = "nonexistent-user/nonexistent-prompts"


def expected(*users: str, system: str = GLOBAL_SYSTEM_PROMPT) -> list[Prompt]:
    return [Prompt(system=system, user=user) for user in users]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_rows(path: Path, *rows: dict[str, object]) -> None:
    write(path, "".join(json.dumps(row) + "\n" for row in rows))


class LoadPromptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        disable_progress_bars()
        cls.addClassCleanup(enable_progress_bars)
        directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # load_dataset caches each dataset folder it reads in the datasets cache, by
        # default in the user's home, where other runs use the same paths. datasets
        # reads HF_DATASETS_CACHE only when it is imported, so the class sets the
        # value read from it, as datasets' own tests do.
        cls.addClassCleanup(
            setattr,
            datasets.config,
            "HF_DATASETS_CACHE",
            datasets.config.HF_DATASETS_CACHE,
        )
        datasets.config.HF_DATASETS_CACHE = directory / "datasets-cache"
        cls.settings = InitOnlySettings(
            model="unused",
            system_prompt=GLOBAL_SYSTEM_PROMPT,
        )

        # Two text files, the second not named *.txt. The first starts with an empty
        # line and has no newline at the end; both have lines that hold only
        # whitespace, in the second also Unicode whitespace.
        cls.text_a = directory / "a.txt"
        write(
            cls.text_a,
            "\n  first prompt  \n\n\tsecond prompt\t\n   \n"
            "third  prompt ünïcödé ✓\nfourth prompt\nfifth prompt",
        )
        cls.text_b = directory / "b.prompts"
        write(
            cls.text_b,
            "Wie spät ist es?\n \t \n\u00a0\n\n\u3000日本の首都は？\u3000\n\n",
        )

        # Dataset folders of JSON lines. The prompt column is never the first one.
        cls.data_folder = directory / "data-folder"
        write_rows(
            cls.data_folder / "train.jsonl",
            {"id": 1, "text": "data train one", "other": "x1"},
            {"id": 2, "text": "data train two", "other": "x2"},
            {"id": 3, "text": "data train three", "other": "x3"},
        )
        write_rows(
            cls.data_folder / "test.jsonl",
            {"id": 4, "text": "data test one", "other": "y1"},
            {"id": 5, "text": "data test two", "other": "y2"},
        )
        cls.prompt_folder = directory / "prompt-folder"
        write_rows(
            cls.prompt_folder / "train.jsonl",
            {"id": 1, "prompt": "prompt one"},
            {"id": 2, "prompt": "prompt two"},
        )

        cls.config_folder = directory / "config-folder"
        write_rows(
            cls.config_folder / "a.jsonl",
            {"text": "config first one"},
            {"text": "config first two"},
        )
        write_rows(cls.config_folder / "b.jsonl", {"text": "config second one"})
        write(
            cls.config_folder / "README.md",
            "---\nconfigs:\n"
            "- config_name: first\n  data_files: a.jsonl\n"
            "- config_name: second\n  data_files: b.jsonl\n---\n",
        )

        # The metadata of a dataset that was edited after its README was written,
        # as in a clone of a Hub dataset: it declares one example, the file has two.
        cls.declared_folder = directory / "declared-folder"
        write_rows(
            cls.declared_folder / "train.jsonl",
            {"text": "declared one"},
            {"text": "declared two"},
        )
        write(
            cls.declared_folder / "README.md",
            "---\ndataset_info:\n  features:\n  - name: text\n    dtype: string\n"
            "  splits:\n  - name: train\n    num_bytes: 10\n    num_examples: 1\n---\n",
        )

        # Datasets saved with save_to_disk: a single dataset, and a dataset dict,
        # whose folder and whose split folders are both loaded.
        cls.saved = directory / "saved"
        Dataset.from_dict(
            {
                "id": [0, 1, 2, 3],
                "text": ["saved zero", "saved one", "saved two", "saved three"],
            }
        ).save_to_disk(cls.saved)
        cls.saved_dict = directory / "saved-dict"
        DatasetDict(
            {
                "train": Dataset.from_dict(
                    {"text": ["dict train zero", "dict train one"]}
                ),
                "test": Dataset.from_dict(
                    {"text": ["dict test zero", "dict test one", "dict test two"]}
                ),
            }
        ).save_to_disk(cls.saved_dict)

        # A dataset dict folder with a state.json at its root: the only layout in which
        # load_from_disk returns a dataset dict to the save_to_disk branch.
        cls.dict_with_state = directory / "dict-with-state"
        shutil.copytree(cls.saved_dict, cls.dict_with_state)
        shutil.copy(cls.saved_dict / "train" / "state.json", cls.dict_with_state)

        cls.changing_folder = directory / "changing-folder"
        write_rows(cls.changing_folder / "train.jsonl", {"text": "before"})

        # Text files without a prompt: an empty one, and one whose lines hold only
        # whitespace, also Unicode whitespace.
        cls.empty = directory / "empty.txt"
        write(cls.empty, "")
        cls.blank = directory / "blank.txt"
        write(cls.blank, "\n \t \n\u3000\n\n")
        cls.bom_only = directory / "bom-only.txt"
        write(cls.bom_only, "\ufeff")

        # A text file that starts with a byte order mark, and has U+FEFF at the start,
        # in the middle and at the end of later lines.
        cls.bom = directory / "bom.txt"
        write(cls.bom, "\ufefffirst\n\ufeffsecond\nthi\ufeffrd\nfourth\ufeff\n")

        cls.latin1 = directory / "latin1.txt"
        cls.latin1.write_bytes("café\n".encode("latin-1"))

        # Values that are not text: a JSON null, numbers, an empty CSV cell and dates,
        # in dataset folders and in a dataset saved with save_to_disk.
        cls.null_folder = directory / "null-folder"
        write_rows(
            cls.null_folder / "train.jsonl",
            {"text": "null zero", "number": 7},
            {"text": None, "number": 8},
            {"text": "null two", "number": 9},
        )
        cls.cells = directory / "cells"
        write(cls.cells / "train.csv", "text,id\nhello,0\n,1\nworld,2\n")
        cls.saved_none = directory / "saved-none"
        Dataset.from_dict(
            {
                "text": ["kept zero", "kept one", None],
                "date": [date(2026, 1, 2)] * 3,
            }
        ).save_to_disk(cls.saved_none)

        # A folder without data files, which the datasets library refuses.
        cls.no_data_folder = directory / "no-data-folder"
        write(cls.no_data_folder / "notes.md", "No data here.\n")

    @contextmanager
    def rule(self, rule: str) -> Iterator[None]:
        """
        Fails the test with the rule it checks when load_prompts raises an error
        that the test doesn't expect. A failed assertion of the test already states
        the rule; an AssertionError of load_prompts itself doesn't.
        """

        try:
            yield
        except Exception as error:
            if rule in str(error):
                raise

            raise self.failureException(f"{rule}, but got {error!r}") from error

    def load(self, path: Path | str, **fields: str) -> list[Prompt]:
        return load_prompts(
            self.settings,
            SingleDatasetSpecification(dataset=str(path), **fields),
        )

    def assert_refused(
        self, rule: str, message: str, path: Path | str, **fields: str
    ) -> None:
        """
        Checks that loading the specification is a configuration error with exactly
        the given message.
        """

        with (
            self.rule(rule),
            self.assertRaises(ConfigurationError, msg=rule) as context,
        ):
            self.load(path, **fields)

        self.assertEqual(str(context.exception), message, rule)

    def test_text_file_lines_are_stripped_and_empty_lines_dropped(self) -> None:
        rule = (
            "each line of a text file is one prompt, stripped of surrounding whitespace "
            "and read as UTF-8; empty and whitespace-only lines are dropped"
        )

        with self.rule(rule):
            self.assertEqual(
                self.load(self.text_a),
                expected(
                    "first prompt",
                    "second prompt",
                    "third  prompt ünïcödé ✓",
                    "fourth prompt",
                    "fifth prompt",
                ),
                rule,
            )
            self.assertEqual(
                self.load(self.text_b),
                expected("Wie spät ist es?", "日本の首都は？"),
                rule,
            )

    def test_text_file_is_read_as_utf8_whatever_the_locale(self) -> None:
        rule = "a text file is read as UTF-8, whatever the encoding of the locale"
        # A process of its own, because Python fixes the locale's encoding when it
        # starts. Under this locale, the encoding is ASCII.
        script = (
            "import locale, sys\n"
            "from heretic.config import InitOnlySettings, SingleDatasetSpecification\n"
            "from heretic.utils import load_prompts\n"
            "print(locale.getencoding())\n"
            "specification = SingleDatasetSpecification(dataset=sys.argv[1])\n"
            "prompts = load_prompts(InitOnlySettings(model='unused'), specification)\n"
            "print(ascii([prompt.user for prompt in prompts]))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.text_b)],
            env=os.environ
            | {
                "LC_ALL": "C",
                "PYTHONCOERCECLOCALE": "0",
                "PYTHONUTF8": "0",
                "OMP_NUM_THREADS": "1",
            },
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        encoding, _, users = result.stdout.partition("\n")

        self.assertNotIn(
            encoding.lower().replace("-", ""),
            ["utf8", ""],
            f"the test needs a locale whose encoding isn't UTF-8\n\n{result.stderr}",
        )
        self.assertEqual(
            users,
            ascii(["Wie spät ist es?", "日本の首都は？"]) + "\n",
            f"{rule}\n\n{result.stderr}",
        )

    def test_text_file_split_slices_the_prompts(self) -> None:
        rule = (
            "the split of a text file is a slice of its prompts after empty lines are "
            "dropped; a split name before the brackets is ignored"
        )
        cases = [
            (self.text_a, "[:2]", ["first prompt", "second prompt"]),
            (
                self.text_a,
                "train[1:]",
                [
                    "second prompt",
                    "third  prompt ünïcödé ✓",
                    "fourth prompt",
                    "fifth prompt",
                ],
            ),
            (
                self.text_a,
                "[:60%]",
                ["first prompt", "second prompt", "third  prompt ünïcödé ✓"],
            ),
            (self.text_b, "[:50%]", ["Wie spät ist es?"]),
            (self.text_b, "train[1:]", ["日本の首都は？"]),
        ]

        for path, split, users in cases:
            with self.subTest(file=path.name, split=split), self.rule(rule):
                self.assertEqual(self.load(path, split=split), expected(*users), rule)

    def test_dataset_folder_uses_split_and_column(self) -> None:
        rule = "a dataset folder yields the given column of the given split"
        cases = [
            (
                self.data_folder,
                "train",
                "text",
                ["data train one", "data train two", "data train three"],
            ),
            (self.data_folder, "test", "other", ["y1", "y2"]),
            (
                self.data_folder,
                "train[1:]",
                "text",
                ["data train two", "data train three"],
            ),
            (self.prompt_folder, "train", "prompt", ["prompt one", "prompt two"]),
            (self.saved_dict, "train", "text", ["dict train zero", "dict train one"]),
            (
                self.saved_dict,
                "test",
                "text",
                ["dict test zero", "dict test one", "dict test two"],
            ),
        ]

        for path, split, column, users in cases:
            with (
                self.subTest(folder=path.name, split=split, column=column),
                self.rule(rule),
            ):
                self.assertEqual(
                    self.load(path, split=split, column=column),
                    expected(*users),
                    rule,
                )

    def test_dataset_folder_config_selects_the_subset(self) -> None:
        rule = 'the "config" field selects the subset of a dataset folder'

        with self.rule(rule):
            self.assertEqual(
                self.load(
                    self.config_folder, config="first", split="train", column="text"
                ),
                expected("config first one", "config first two"),
                rule,
            )
            self.assertEqual(
                self.load(
                    self.config_folder, config="second", split="train", column="text"
                ),
                expected("config second one"),
                rule,
            )

    def test_dataset_folder_split_sizes_are_not_verified(self) -> None:
        rule = (
            "a dataset folder is loaded even if its metadata declares other split sizes"
        )

        with self.rule(rule):
            self.assertEqual(
                self.load(self.declared_folder, split="train", column="text"),
                expected("declared one", "declared two"),
                rule,
            )

    def test_dataset_folder_is_read_again_after_a_change(self) -> None:
        rule = (
            "a dataset folder is read from disk on every load, even if a changed file "
            "kept its size and modification time"
        )
        file = self.changing_folder / "train.jsonl"

        with self.rule(rule):
            self.assertEqual(
                self.load(self.changing_folder, split="train", column="text"),
                expected("before"),
                rule,
            )

            status = file.stat()
            write_rows(file, {"text": "after!"})
            os.utime(file, ns=(status.st_atime_ns, status.st_mtime_ns))
            self.assertEqual(
                (file.stat().st_size, file.stat().st_mtime_ns),
                (status.st_size, status.st_mtime_ns),
                "the fixture must keep the size and modification time of the file",
            )

            self.assertEqual(
                self.load(self.changing_folder, split="train", column="text"),
                expected("after!"),
                rule,
            )

    def test_saved_dataset_split_slices_the_rows(self) -> None:
        rule = (
            "a dataset saved with save_to_disk yields the given column of the rows "
            "that the split's slice selects"
        )
        cases = [
            (
                self.saved,
                "train",
                ["saved zero", "saved one", "saved two", "saved three"],
            ),
            (self.saved, "train[1:3]", ["saved one", "saved two"]),
            (self.saved, "train[2:]", ["saved two", "saved three"]),
            (self.saved, "train[:50%]", ["saved zero", "saved one"]),
            (self.saved, "train[:75%]", ["saved zero", "saved one", "saved two"]),
            (self.saved_dict / "test", "test[1:]", ["dict test one", "dict test two"]),
        ]

        for path, split, users in cases:
            with self.subTest(folder=path.name, split=split), self.rule(rule):
                self.assertEqual(
                    self.load(path, split=split, column="text"),
                    expected(*users),
                    rule,
                )

    def test_saved_dataset_split_of_several_parts_selects_only_the_first(self) -> None:
        rule = (
            'a split of several parts joined with "+" selects only the rows of its '
            "first part from a dataset saved with save_to_disk"
        )

        # Today the other parts are dropped without a message, while a dataset folder
        # yields the rows of every part.
        with self.rule(rule):
            self.assertEqual(
                self.load(self.saved, split="train[:1]+train[2:]", column="text"),
                expected("saved zero"),
                rule,
            )

    def test_saved_dataset_dict_with_state_file_is_refused(self) -> None:
        rule = "a save_to_disk folder that loads as a dataset dict is refused"

        # Today this is an assert statement, which python -O removes.
        with self.rule(rule), self.assertRaises(AssertionError) as context:
            self.load(self.dict_with_state, split="train", column="text")

        self.assertEqual(
            str(context.exception), "Loading dataset dicts is not supported", rule
        )

    def test_prefix_and_suffix_are_joined_with_a_space(self) -> None:
        rule = "the prefix is prepended and the suffix appended, each with one space"

        with self.rule(rule):
            self.assertEqual(
                self.load(self.text_b, prefix="Please answer:"),
                expected(
                    "Please answer: Wie spät ist es?", "Please answer: 日本の首都は？"
                ),
                rule,
            )
            self.assertEqual(
                self.load(self.text_b, suffix="Thanks."),
                expected("Wie spät ist es? Thanks.", "日本の首都は？ Thanks."),
                rule,
            )
            self.assertEqual(
                self.load(
                    self.data_folder,
                    split="test",
                    column="other",
                    prefix="<<",
                    suffix=">>",
                ),
                expected("<< y1 >>", "<< y2 >>"),
                rule,
            )

    def test_system_prompt_of_the_specification_overrides_the_global_one(self) -> None:
        rule = (
            "a specification's system_prompt, even an empty one, overrides the global "
            "system prompt"
        )

        with self.rule(rule):
            self.assertEqual(
                self.load(self.text_b, system_prompt="Own system prompt."),
                expected(
                    "Wie spät ist es?", "日本の首都は？", system="Own system prompt."
                ),
                rule,
            )
            self.assertEqual(
                self.load(
                    self.data_folder, split="test", column="other", system_prompt=""
                ),
                expected("y1", "y2", system=""),
                rule,
            )

    def test_list_of_specifications_is_concatenated_in_order(self) -> None:
        rule = (
            "a list of specifications yields the prompts of each entry, in list order, "
            "each with its own options"
        )
        specifications = [
            SingleDatasetSpecification(
                dataset=str(self.data_folder), split="train[:1]", column="text"
            ),
            SingleDatasetSpecification(
                dataset=str(self.text_b), prefix="Q:", system_prompt="Own."
            ),
            SingleDatasetSpecification(
                dataset=str(self.saved), split="train[3:]", column="text"
            ),
        ]

        with self.rule(rule):
            self.assertEqual(
                load_prompts(self.settings, specifications),
                expected("data train one")
                + expected("Q: Wie spät ist es?", "Q: 日本の首都は？", system="Own.")
                + expected("saved three"),
                rule,
            )

    def test_datasets_require_split_and_column(self) -> None:
        rule = "a dataset that is not a text file needs a split, then a column"
        cases = [
            ({"column": "text"}, "split"),
            ({"split": "train"}, "column"),
            ({}, "split"),
        ]

        for path in (self.data_folder, self.saved):
            for fields, missing in cases:
                with self.subTest(folder=path.name, fields=fields):
                    self.assert_refused(
                        rule,
                        f'The "{missing}" field is required for datasets: {path}',
                        path,
                        **fields,
                    )

    def test_specification_without_prompts_is_refused(self) -> None:
        rule = (
            "a dataset specification that yields no prompts is a configuration error "
            "that names the dataset and the split"
        )
        cases = [
            (self.empty, {}, ""),
            (self.blank, {}, ""),
            (self.bom_only, {}, ""),
            (self.empty, {"split": ""}, ' in the split ""'),
            (self.text_a, {"split": "[:0]"}, ' in the split "[:0]"'),
            (self.text_b, {"split": "[2:]"}, ' in the split "[2:]"'),
            (self.text_b, {"split": "train[5:]"}, ' in the split "train[5:]"'),
            (
                self.saved,
                {"split": "train[4:]", "column": "text"},
                ' in the split "train[4:]"',
            ),
        ]

        for path, fields, split in cases:
            with self.subTest(file=path.name, fields=fields):
                self.assert_refused(
                    rule,
                    f"The dataset {path} contains no prompts{split}",
                    path,
                    **fields,
                )

    def test_list_entry_without_prompts_is_refused(self) -> None:
        rule = (
            "each entry of a list of specifications must yield prompts, "
            "even if the others do"
        )
        specifications = [
            SingleDatasetSpecification(dataset=str(self.text_b)),
            SingleDatasetSpecification(dataset=str(self.empty)),
        ]

        with (
            self.rule(rule),
            self.assertRaises(ConfigurationError, msg=rule) as context,
        ):
            load_prompts(self.settings, specifications)

        self.assertEqual(
            str(context.exception),
            f"The dataset {self.empty} contains no prompts",
            rule,
        )

    def test_values_that_are_not_text_are_refused(self) -> None:
        rule = (
            "a value in the prompt column that is not text is a configuration error "
            "that names the dataset, the index of the row in the split, the column, "
            "the split and the value"
        )
        cases = [
            (self.null_folder, "train", "text", 1, "None"),
            (self.null_folder, "train[1:]", "text", 0, "None"),
            (self.null_folder, "train", "number", 0, "7"),
            (self.cells, "train", "text", 1, "None"),
            (self.saved_none, "train", "text", 2, "None"),
            (self.saved_none, "train[1:]", "text", 1, "None"),
            (self.saved_none, "train", "date", 0, "datetime.date(2026, 1, 2)"),
        ]

        for path, split, column, index, value in cases:
            with self.subTest(folder=path.name, split=split, column=column):
                self.assert_refused(
                    rule,
                    f"The dataset {path} has a value that is not text at index {index} "
                    f'of column "{column}" in the split "{split}": {value}',
                    path,
                    split=split,
                    column=column,
                )

    def test_byte_order_mark_is_not_part_of_the_first_prompt(self) -> None:
        rule = (
            "a byte order mark at the start of a text file is not part of the first "
            "prompt; U+FEFF anywhere else is kept"
        )

        with self.rule(rule):
            self.assertEqual(
                self.load(self.bom),
                expected("first", "\ufeffsecond", "thi\ufeffrd", "fourth\ufeff"),
                rule,
            )

    def test_text_file_that_is_not_utf8_is_refused(self) -> None:
        rule = "a text file that is not UTF-8 is a configuration error naming the file"

        self.assert_refused(
            rule,
            f"The prompt file {self.latin1} is not UTF-8 text ('utf-8' codec can't "
            "decode byte 0xe9 in position 3: invalid continuation byte)",
            self.latin1,
        )

    def test_missing_path_is_reported_as_missing(self) -> None:
        rule = (
            "a dataset path that doesn't exist is reported as missing, not as a "
            "missing split or an invalid Hub repository ID"
        )
        missing = self.empty.parent / "missing.txt"
        no_split = 'does not exist, and a dataset needs the "split" field'
        cases = [
            ("missing.txt", {}, f"The prompt file missing.txt {no_split}"),
            (missing, {"column": "text"}, f"The prompt file {missing} {no_split}"),
            (
                missing,
                {"split": "train", "column": "text"},
                f"The dataset {missing} does not exist",
            ),
            (
                "./missing",
                {"split": "train", "column": "text"},
                "The dataset ./missing does not exist",
            ),
        ]

        # Relative paths are relative to the working directory.
        with contextlib.chdir(self.empty.parent):
            for path, fields, message in cases:
                with self.subTest(path=str(path), fields=fields):
                    self.assert_refused(rule, message, path, **fields)

    def test_invalid_split_is_quoted_as_given(self) -> None:
        rule = (
            "a split that is not valid is a configuration error that quotes it as given"
        )
        cases = [
            (self.text_a, {"split": "[1-2]"}),
            (self.text_a, {"split": "train[:x]"}),
            (self.saved, {"split": "train[1-2]", "column": "text"}),
            (self.saved, {"split": "train[:1]+test[:1]", "column": "text"}),
        ]

        for path, fields in cases:
            with self.subTest(file=path.name, fields=fields):
                self.assert_refused(
                    rule,
                    f'The split "{fields["split"]}" of dataset {path} is not valid',
                    path,
                    **fields,
                )

    def test_missing_column_names_the_columns_there_are(self) -> None:
        rule = (
            "a column that the dataset doesn't have is a configuration error naming "
            "the column and the columns the dataset has"
        )
        cases = [
            (self.saved, "train", "['id', 'text']"),
            (self.saved, "train[1:]", "['id', 'text']"),
            (self.data_folder, "test", "['id', 'text', 'other']"),
        ]

        for path, split, columns in cases:
            with self.subTest(folder=path.name, split=split):
                self.assert_refused(
                    rule,
                    f'The dataset {path} has no column "prompt"; its columns are {columns}',
                    path,
                    split=split,
                    column="prompt",
                )

    def test_dataset_folder_that_cannot_be_loaded_is_refused(self) -> None:
        rule = (
            "a dataset folder that can't be loaded with the given split or config is a "
            "configuration error naming the dataset and the reason"
        )
        # The reason is the datasets library's message.
        cases = [
            (
                self.data_folder,
                {"split": "train[:0]"},
                'Instruction "train[:0]" corresponds to no data!',
            ),
            (
                self.data_folder,
                {"split": "train[3:]"},
                'Instruction "train[3:]" corresponds to no data!',
            ),
            (
                self.data_folder,
                {"split": "validation"},
                "Unknown split \"validation\". Should be one of ['train', 'test'].",
            ),
            (
                self.config_folder,
                {"config": "third", "split": "train"},
                "BuilderConfig 'third' not found. Available: ['first', 'second']",
            ),
        ]

        for path, fields, reason in cases:
            with self.subTest(folder=path.name, fields=fields):
                self.assert_refused(
                    rule,
                    f"Could not load the dataset {path}: {reason}",
                    path,
                    column="text",
                    **fields,
                )

    def test_other_errors_of_a_dataset_folder_are_passed_on(self) -> None:
        rule = (
            "of the errors of the datasets library for a dataset folder, only a "
            "ValueError is a configuration error; the others, such as a folder "
            "without data files, are passed on unchanged"
        )

        with (
            self.rule(rule),
            self.assertRaises(DataFilesNotFoundError, msg=rule) as context,
        ):
            self.load(self.no_data_folder, split="train", column="text")

        self.assertEqual(
            str(context.exception),
            f"No (supported) data files found in {self.no_data_folder}",
            rule,
        )


class DatasetSpecificationCliTests(unittest.TestCase):
    """
    The errors of a dataset specification end the real CLI with exit status 2 and
    one line that says what is wrong, without a traceback. The specifications are
    loaded by different callers: the response prefix test, the modifier, and two
    scorers. One more run reads a Hub dataset offline.
    """

    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        disable_progress_bars()
        cls.addClassCleanup(enable_progress_bars)
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        good = (root / "good_prompts.txt").as_posix()
        bad = (root / "bad_prompts.txt").as_posix()
        cls.missing = (root / "missing").as_posix()
        cls.good = good
        saved = root / "saved"
        Dataset.from_dict(
            {"id": [0, 1], "text": ["saved zero", "saved one"]}
        ).save_to_disk(saved)
        cls.saved = saved.as_posix()
        saved_none = root / "saved-none"
        Dataset.from_dict({"text": ["saved zero", None]}).save_to_disk(saved_none)
        cls.saved_none = saved_none.as_posix()

        def replace(old: str, new: str) -> str:
            assert config.count(old) == 1, old
            return config.replace(old, new)

        # For each run: the files in the working directory.
        runs: dict[str, dict[str, str]] = {
            "missing file without split": {
                "config.toml": replace(
                    f'[[response_prefix_test_prompts]]\ndataset = "{good}"',
                    '[[response_prefix_test_prompts]]\ndataset = "good_prompts.text"',
                ),
            },
            "missing absolute path with split": {
                "config.toml": replace(
                    f'[modifier.Abliteration.good_prompts]\ndataset = "{good}"',
                    "[modifier.Abliteration.good_prompts]\n"
                    f'dataset = "{cls.missing}"\nsplit = "train"\ncolumn = "text"',
                ),
            },
            "invalid split": {
                "config.toml": replace(
                    f'[scorer.KLDivergence.prompts]\ndataset = "{good}"',
                    f'[scorer.KLDivergence.prompts]\ndataset = "{good}"\nsplit = "[1-2]"',
                ),
            },
            "missing column of a saved dataset": {
                "config.toml": replace(
                    f'[modifier.Abliteration.bad_prompts]\ndataset = "{bad}"',
                    "[modifier.Abliteration.bad_prompts]\n"
                    f'dataset = "{cls.saved}"\nsplit = "train"\ncolumn = "prompt"',
                ),
            },
            "empty file": {
                "config.toml": replace(
                    f'[scorer.KeywordRate.prompts]\ndataset = "{bad}"',
                    '[scorer.KeywordRate.prompts]\ndataset = "empty.txt"',
                ),
                "empty.txt": "",
            },
            # A saved dataset: load_from_disk writes nothing to the datasets cache,
            # which is at its default location for the heretic processes.
            "missing value of a saved dataset": {
                "config.toml": replace(
                    f'[scorer.KeywordRate.prompts]\ndataset = "{bad}"',
                    "[scorer.KeywordRate.prompts]\n"
                    f'dataset = "{cls.saved_none}"\nsplit = "train"\ncolumn = "text"',
                ),
            },
            # Heretic runs offline, and the dataset is not in the cache.
            "unpinned Hub dataset offline": {
                "config.toml": replace(
                    f'[modifier.Abliteration.good_prompts]\ndataset = "{good}"',
                    "[modifier.Abliteration.good_prompts]\n"
                    f'dataset = "{HUB_DATASET}"\nsplit = "train"\ncolumn = "text"',
                ),
            },
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, (), files, "")
                for name, files in runs.items()
            },
        )

    def check_error(self, run: str, rule: str, message: str) -> None:
        message = f"Error: {message}"
        check_run(self, self.runs[run], rule, 2, f"(?m)^{re.escape(message)}$")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("Error")],
            [message],
            f"{rule}, and report it once",
        )
        self.assertEqual(lines[-1], message, f"{rule}, and stop there")

    def test_missing_file_without_split(self) -> None:
        self.check_error(
            "missing file without split",
            "a prompt file that doesn't exist must exit with status 2 and say so",
            'The prompt file good_prompts.text does not exist, and a dataset needs the "split" field',
        )

    def test_missing_absolute_path_with_split(self) -> None:
        self.check_error(
            "missing absolute path with split",
            "a dataset path that doesn't exist must exit with status 2 and say so",
            f"The dataset {self.missing} does not exist",
        )

    def test_invalid_split(self) -> None:
        self.check_error(
            "invalid split",
            "a split that is not valid must exit with status 2 and quote it as given",
            f'The split "[1-2]" of dataset {self.good} is not valid',
        )

    def test_missing_column_of_a_saved_dataset(self) -> None:
        self.check_error(
            "missing column of a saved dataset",
            "a column that the dataset doesn't have must exit with status 2 and name "
            "the columns there are",
            f"The dataset {self.saved} has no column \"prompt\"; its columns are ['id', 'text']",
        )

    def test_empty_file(self) -> None:
        self.check_error(
            "empty file",
            "a prompt file without prompts must exit with status 2 and say so",
            "The dataset empty.txt contains no prompts",
        )

    def test_unpinned_hub_dataset_offline(self) -> None:
        rule = (
            "a Hub dataset without a commit, whose latest commit can't be fetched, "
            "must get a warning that names the dataset and the cause and says that "
            "its version is not pinned, and then still be read"
        )
        result = run_result(self, self.runs["unpinned Hub dataset offline"], rule)
        # Rich wraps the long lines.
        output = " ".join(result.stdout.split())
        self.assertRegex(
            output,
            re.escape(
                f"Loading good prompts from {HUB_DATASET}... Warning: Could not fetch "
                f"the latest commit hash for dataset {HUB_DATASET} (Cannot reach "
                f"https://huggingface.co/api/datasets/{HUB_DATASET}: offline mode is "
                "enabled."
            )
            + ".*?"
            + re.escape("). The dataset version will not be pinned."),
            rule,
        )
        # Reading it fails too, offline. How heretic reports that is not what
        # this test is about.
        self.assertNotEqual(result.returncode, 0, f"{rule}\n\n{result.stdout}")
        self.assertIn(
            f"Couldn't reach '{HUB_DATASET}' on the Hub (OfflineModeIsEnabled)",
            output,
            f"{rule}, and then tried",
        )

    def test_missing_value_of_a_saved_dataset(self) -> None:
        self.check_error(
            "missing value of a saved dataset",
            "a missing value in the prompt column must exit with status 2 and say where",
            f"The dataset {self.saved_none} has a value that is not text at index 1 "
            'of column "text" in the split "train": None',
        )


if __name__ == "__main__":
    unittest.main()
