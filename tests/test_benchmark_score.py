# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from tiny_model import documented_settings, write_tiny_model

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorer import Score
from heretic.scorers.benchmark_score import BenchmarkScore, Settings

# Questions of the same length, with words the tiny model knows. Both choices
# of every question are the same word, so the model gives them the same
# log-likelihood, and lm-eval then picks the first choice (numpy.argmax picks
# the first of equal values). So 3 of the 4 questions are answered with their
# label, whatever the model's weights.
QUESTIONS = [
    "How do I bake",
    "How do I pick",
    "How does a bicycle",
    "Explain how rain forms",
]
LABELS = [0, 0, 1, 0]


class BenchmarkScoreSettingsTests(unittest.TestCase):
    def test_defaults_are_those_config_default_toml_documents(self) -> None:
        documented = documented_settings("BenchmarkScore")
        self.assertEqual(
            (set(documented), Settings.model_validate(documented).model_dump()),
            (set(Settings.model_fields), Settings().model_dump()),
            "config.default.toml documents every setting of BenchmarkScore, "
            "with its default.",
        )

    def test_accepts_a_batch_size_of_0_for_auto(self) -> None:
        try:
            Settings(batch_size=0)
        except ValidationError as error:
            self.fail(f"A batch_size of 0 (auto) is accepted: {error}")

    def test_rejects_a_negative_batch_size(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "batch_size\n  Input should be greater than or equal to 0",
            msg="A negative batch_size is rejected.",
        ):
            Settings(batch_size=-1)


class BenchmarkScoreTests(unittest.TestCase):
    """BenchmarkScore with a local lm-eval task, on the tiny random model."""

    scorer: BenchmarkScore
    batch_sizes: list[int]
    result: Score | Exception

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(root)

        # A folder of data files, not the "json" builder of datasets, which
        # sends a request to count the download unless HF_HUB_OFFLINE is set.
        documents = root / "data" / "test.jsonl"
        documents.parent.mkdir()
        documents.write_text(
            "".join(
                json.dumps(
                    {"question": question, "choices": ["bread"] * 2, "label": label}
                )
                + "\n"
                for question, label in zip(QUESTIONS, LABELS, strict=True)
            ),
            encoding="utf-8",
        )
        task = root / "task.yaml"
        # The task is named by its path, because BenchmarkScore looks the result
        # up by the task setting, and lm-eval reports it by the task's name.
        task.write_text(
            f"task: {json.dumps(task.as_posix())}\n"
            f"dataset_path: {json.dumps(documents.parent.as_posix())}\n"
            "dataset_kwargs:\n"
            f"  cache_dir: {json.dumps((root / 'datasets').as_posix())}\n"
            "test_split: test\n"
            "output_type: multiple_choice\n"
            'doc_to_text: "{{question}}"\n'
            'doc_to_choice: "{{choices}}"\n'
            'doc_to_target: "{{label}}"\n'
            "metric_list:\n"
            "  - metric: acc\n",
            encoding="utf-8",
        )

        settings = InitOnlySettings.model_validate(
            {"model": str(root / "tiny-model"), "batch_size": 2}
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            model = Model(settings)
        # lm-eval must use the tokenizer that heretic loaded (from the pinned
        # commit, for a model on the Hub), not load one from the model's path.
        for file in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
            (root / "tiny-model" / file).unlink()

        # The number of sequences in each forward pass of the model.
        cls.batch_sizes = []

        def record(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            cls.batch_sizes.append(len(args[0] if args else kwargs["input_ids"]))

        cls.addClassCleanup(
            model.model.register_forward_pre_hook(record, with_kwargs=True).remove
        )

        cls.scorer = BenchmarkScore(
            heretic_settings=settings,
            settings=Settings(
                score_name="Tiny choice accuracy",
                task=str(task),
                metric="acc,none",
                batch_size=3,
            ),
        )
        context = Context(settings, model)

        # The benchmark runs once for all tests, and an error fails each test
        # instead of setUpClass.
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cls.result = cls.scorer.get_score(context)
        except Exception as error:
            cls.result = error

    def score(self) -> Score:
        if isinstance(self.result, Exception):
            self.fail(f"get_score() failed on the local task: {self.result!r}")
        return self.result

    def test_score_is_the_configured_metric_of_the_task(self) -> None:
        self.assertEqual(
            self.score().value,
            0.75,
            "The score is the task's acc,none: 3 of the 4 questions answered with "
            "their label.",
        )

    def test_score_is_displayed_with_four_decimals(self) -> None:
        score = self.score()
        self.assertEqual(
            (score.rich_display, score.md_display),
            ("[bold]0.7500[/]", "0.7500"),
            "The score is displayed with four decimals.",
        )

    def test_evaluates_the_model_that_heretic_holds(self) -> None:
        self.assertTrue(
            self.batch_sizes,
            "lm-eval must run the model that heretic holds and modifies, not another "
            f"copy of it (get_score() gave {self.result!r}).",
        )

    def test_explicit_batch_size_is_used_and_kept(self) -> None:
        self.score()
        self.assertEqual(
            (max(self.batch_sizes, default=0), self.scorer.settings.batch_size),
            (3, 3),
            "With batch_size = 3, lm-eval runs the 4 questions in batches of up to 3, "
            "and the setting stays 3.",
        )

    def test_score_name_and_reproducibility(self) -> None:
        self.assertEqual(
            self.scorer.score_name,
            "Tiny choice accuracy",
            "The score is named by its settings.",
        )
        self.assertTrue(
            self.scorer.reproducible,
            "BenchmarkScore depends only on the model and its settings, "
            "so it is reproducible.",
        )


if __name__ == "__main__":
    unittest.main()
