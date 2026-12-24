# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# load_prompts reads prompts from each kind of local source a dataset specification
# can name. These tests call it in-process on fixtures written to a temporary directory,
# so nothing is downloaded. Hub datasets are left to other tests.

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import datasets.config
from datasets import (
    Dataset,
    DatasetDict,
    disable_progress_bars,
    enable_progress_bars,
)

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.utils import Prompt, load_prompts

GLOBAL_SYSTEM_PROMPT = "Global system prompt."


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

    def load(self, path: Path, **fields: str) -> list[Prompt]:
        return load_prompts(
            self.settings,
            SingleDatasetSpecification(dataset=str(path), **fields),
        )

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
                with self.subTest(folder=path.name, fields=fields), self.rule(rule):
                    with self.assertRaises(ValueError) as context:
                        self.load(path, **fields)

                    self.assertEqual(
                        str(context.exception),
                        f'The "{missing}" field is required for datasets: {path}',
                        rule,
                    )


if __name__ == "__main__":
    unittest.main()
