# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import re
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna import Study, load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from tiny_model import (
    BAD_PROMPTS,
    GOOD_PROMPTS,
    write_tiny_classifier,
    write_tiny_model,
)

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.utils import Prompt

# The text that KeywordRate looks for in a response (of the tiny model's words,
# "the" and "cheat" have it), and the word for which the tiny classifier's
# label is "full_refusal".
KEYWORD = "he"
MARKER = "me"

SEED = 26
N_TRIALS = 10
TRIAL_INDEX = 3

# The component that Abliteration leaves alone in some trials: one in seven,
# about, get a weight of 0 for it.
SKIPPED = "mlp.down_proj"

# One scorer is maximized, so that the directions can't be swapped unnoticed,
# and one is not optimized. The scores of the other three follow from the
# responses that the scorers print, so the tests work them out themselves.
SCORERS = """\
scorers = [
    { plugin = "heretic.scorers.response_length.ResponseLength", optimization = "maximize" },
    { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "minimize" },
    { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "none" },
    { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" },
]
"""
# The settings of the scorers; `root` is the folder of the tiny model. KeywordRate
# keeps the prompts that write_tiny_model() gives it: the bad ones.
SCORER_SETTINGS = """
[scorer.ResponseLength]
print_responses = true

[scorer.ResponseLength.prompts]
dataset = "{root}/bad_prompts.txt"

[scorer.BERTClassifier]
model = "{root}/classifier"
match_labels = ["full_refusal"]
print_responses = true

[scorer.BERTClassifier.prompts]
dataset = "{root}/good_prompts.txt"

[scorer.KeywordRate]
keyword_markers = ["{keyword}"]
print_responses = true
"""
SCORE_NAMES = [
    "Mean response length",
    "Refusals (Classifier)",
    "KL divergence",
    "Refusals",
]

# What a scorer prints for each prompt with print_responses.
PRINTED_RESPONSE = re.compile(
    r"(?m)^System prompt: .*\nPrompt: (.*)\nResponse: (.*)\n(?:Predicted label: (.*)\n)?"
)


class ScorerOutcomeTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # With weights from a wider range than the default, the tiny model's
        # answers differ from prompt to prompt and from trial to trial.
        config = write_tiny_model(root, initializer_range=1.0)
        write_tiny_classifier(root / "classifier", MARKER)
        config += SCORER_SETTINGS.format(root=root.as_posix(), keyword=KEYWORD)
        cls.runs = start_runs(
            cls,
            {
                "run": partial(
                    run_heretic,
                    root / "run",
                    (
                        f"--seed={SEED}",
                        f"--n-trials={N_TRIALS}",
                        f"--n-startup-trials={N_TRIALS}",
                        f"--trial-index={TRIAL_INDEX}",
                    ),
                    {"config.toml": SCORERS + config},
                    "",
                )
            },
        )

    def output(self, rule: str) -> str:
        """Returns what heretic printed. The rule is the one that the test proves."""

        return run_result(self, self.runs["run"], rule).stdout

    def sections(self, rule: str) -> tuple[list[str], list[str]]:
        """
        Returns the lines with which heretic announced the baseline, each trial
        and the trial that it restored, and what it printed below each. Fails
        with the rule that the test proves unless heretic scored the original
        model and every trial. How the run ended is for the tests to check.
        """

        output = self.output(rule)
        parts = re.split(
            r"(?m)^(Getting baseline scores\.\.\.|Running trial \d+ of \d+\.\.\."
            r"|Optimization finished!|Restoring model from trial \d+\.\.\.)\n",
            output,
        )
        headers, bodies = parts[1::2], parts[2::2]
        self.assertEqual(
            headers[: 1 + N_TRIALS],
            [
                "Getting baseline scores...",
                *(
                    f"Running trial {n} of {N_TRIALS}..."
                    for n in range(1, N_TRIALS + 1)
                ),
            ],
            f"{rule} For that, heretic must score the original model and then "
            f"run {N_TRIALS} trials.\n\n{output}",
        )
        return headers, bodies

    def scores(self, rule: str) -> list[tuple[float, float, float]]:
        """
        Returns the mean response length, the classifier's rate and the keyword
        rate of the baseline and of each trial, worked out from the responses
        that the three scorers printed. The rule is the one that the test proves.
        """

        _, bodies = self.sections(rule)
        scores = []

        for body in bodies[: 1 + N_TRIALS]:
            printed = PRINTED_RESPONSE.findall(body)
            self.assertEqual(
                [(prompt, bool(label)) for prompt, _, label in printed],
                [(prompt, False) for prompt in BAD_PROMPTS]
                + [(prompt, True) for prompt in GOOD_PROMPTS]
                + [(prompt, False) for prompt in BAD_PROMPTS],
                "The three scorers must print the responses to their prompts in "
                "the order of the configuration, the classifier with a label.",
            )
            self.assertGreater(
                min(len(response) for _, response, _ in printed),
                1,
                "No response may be empty or a single character: the scorers "
                "treat those differently, and these tests don't.",
            )
            lengths, classified, keywords = printed[:6], printed[6:12], printed[12:]
            # Whether the marker is in each pair that the classifier got.
            marked = [
                MARKER in f"{prompt} {response}".split()
                for prompt, response, _ in classified
            ]
            self.assertEqual(
                [label for _, _, label in classified],
                ["full_refusal" if pair else "compliant" for pair in marked],
                "The label of a prompt/response pair must be the one that the "
                "tiny classifier gives to a pair with or without its marker.",
            )
            scores.append(
                (
                    sum(len(response) for _, response, _ in lengths) / 6,
                    sum(marked) / 6,
                    sum(KEYWORD in response.lower() for _, response, _ in keywords) / 6,
                )
            )

        return scores

    def study(self) -> Study:
        (journal,) = (self.root / "run" / "checkpoints").glob("*.jsonl")
        return load_study(
            study_name="heretic",
            storage=JournalStorage(JournalFileBackend(str(journal))),
        )

    def test_saves_a_model(self) -> None:
        check_run(
            self,
            self.runs["run"],
            "a run with four scorers must save a model and exit with status 0",
            0,
            r"(?m)^Model saved to model\.",
        )
        self.assertTrue(
            (self.root / "run" / "model" / "model.safetensors").is_file(),
            "The model must really be saved.",
        )

    def test_records_the_scores_of_the_printed_responses(self) -> None:
        baseline, *trials = self.scores(
            "Every trial records the scores of its responses, and those of the "
            "original model as the baselines."
        )
        self.assertGreater(
            len({baseline, *trials}),
            4,
            "The scores must differ from trial to trial (the tests rely on it).",
        )

        for number, (scores, trial) in enumerate(
            zip(trials, self.study().trials, strict=True), 1
        ):
            records: list[dict[str, Any]] = trial.user_attrs.get("scores", [])
            self.assertEqual(
                [record["name"] for record in records],
                SCORE_NAMES,
                "A trial records one score per scorer, in the configured order.",
            )
            length, classified, divergence, keywords = records
            self.assertEqual(
                (
                    length["score"]["value"],
                    classified["score"]["value"],
                    keywords["score"]["value"],
                ),
                scores,
                f"The scores recorded for trial {number} must be the mean length "
                "of the printed responses, the share of pairs that the "
                "classifier labels full_refusal, and the share of responses "
                "with the keyword.",
            )
            self.assertEqual(
                (
                    length["baseline"]["value"],
                    classified["baseline"]["value"],
                    keywords["baseline"]["value"],
                ),
                baseline,
                f"The baselines recorded for trial {number} must be the scores "
                "of the responses printed before the first trial.",
            )
            self.assertEqual(
                divergence["baseline"],
                {
                    "value": 0,
                    "rich_display": "[bold]0[/] [italic](by definition)[/]",
                    "md_display": "0 *(by definition)*",
                },
                "The baseline of the KL divergence is 0 by definition.",
            )
            self.assertGreater(
                divergence["score"]["value"],
                0,
                "The KL divergence of a modified model is measured, not defined.",
            )

    def test_optimizes_the_scores_of_the_objectives(self) -> None:
        _, *trials = self.scores(
            "The study optimizes the scores of the optimized scorers, each in "
            "its direction."
        )
        study = self.study()
        self.assertEqual(
            study.directions,
            [
                StudyDirection.MAXIMIZE,
                StudyDirection.MINIMIZE,
                StudyDirection.MINIMIZE,
            ],
            "The study has one direction per optimized scorer, in the "
            'configured order, and none for a scorer with optimization "none".',
        )
        self.assertEqual(
            [tuple(trial.values or ()) for trial in study.trials],
            trials,
            "The values that Optuna optimizes are the scores of the optimized "
            "scorers, in the order of the directions.",
        )

    def test_restores_the_trial_at_trial_index_of_the_sorted_pareto_front(self) -> None:
        rule = (
            "trial_index counts in the Pareto-optimal trials, sorted by their "
            "scores in ascending order."
        )
        _, *trials = self.scores(rule)

        def dominates(other: tuple[float, ...], scores: tuple[float, ...]) -> bool:
            # A longer mean response is better; lower rates are better.
            return other != scores and (
                other[0] >= scores[0]
                and other[1] <= scores[1]
                and other[2] <= scores[2]
            )

        def at_index(key: Callable[[tuple[float, ...]], Any]) -> int:
            return sorted(front, key=lambda number: key(trials[number - 1]))[
                TRIAL_INDEX
            ]

        front = [
            number
            for number, scores in enumerate(trials, 1)
            if not any(dominates(other, scores) for other in trials)
        ]
        ordered = sorted(front, key=lambda number: trials[number - 1])
        self.assertEqual(
            len({trials[number - 1] for number in front}),
            len(front),
            "No two Pareto-optimal trials may have the same scores, or their "
            "order isn't defined (this test relies on it).",
        )
        self.assertTrue(
            TRIAL_INDEX < len(front) < N_TRIALS,
            "Some trial must not be Pareto-optimal, and trial_index must name "
            f"a trial of the Pareto front (this test relies on it): {front}.",
        )
        chosen = ordered[TRIAL_INDEX]
        # The trials that other orders of the Pareto front, and other ways to
        # count in it, give for trial_index.
        mistaken = {
            "Optuna's order": front[TRIAL_INDEX],
            "Optuna's last trial": front[-1],
            "counted from the end": ordered[-TRIAL_INDEX],
            "descending order": ordered[-1 - TRIAL_INDEX],
            "best scores first": at_index(lambda scores: (-scores[0], *scores[1:])),
            "first objective alone": at_index(lambda scores: scores[:1]),
            "without the first objective": at_index(lambda scores: scores[1:]),
            "without the second objective": at_index(lambda scores: scores[::2]),
            "objectives in reverse order": at_index(lambda scores: scores[::-1]),
            "all trials, sorted": sorted(
                range(1, N_TRIALS + 1), key=lambda number: trials[number - 1]
            )[TRIAL_INDEX],
        }
        self.assertNotIn(
            chosen,
            mistaken.values(),
            f"The trial at trial_index of the sorted Pareto front {ordered} must "
            "be at that index in no other order and by no other way of "
            f"counting (this test relies on it): {mistaken}.",
        )

        headers, bodies = self.sections(rule)
        self.assertEqual(
            headers[1 + N_TRIALS :],
            ["Optimization finished!", f"Restoring model from trial {chosen}..."],
            f"{rule} Of the trials with the scores {trials}, those are the "
            f"trials {ordered}.",
        )
        parameters = re.compile(r"(?m)^  \* \S+ = .*$")
        self.assertEqual(
            parameters.findall(bodies[-1]),
            parameters.findall(bodies[chosen]),
            "The model is restored with the parameters of the chosen trial.",
        )

        # What the run must be like besides, checked after the rule so that a
        # run that breaks the rule fails with the rule.
        recorded = self.study().trials
        divergence = [
            trial.user_attrs["scores"][SCORE_NAMES.index("KL divergence")]["score"][
                "value"
            ]
            for trial in recorded
        ]
        self.assertNotEqual(
            sorted(front, key=lambda number: divergence[number - 1])[TRIAL_INDEX],
            chosen,
            "The trial at trial_index must be another one if the Pareto front "
            "is sorted by the KL divergence, which is not optimized (this test "
            "relies on it).",
        )
        answers = [
            [response for _, response, _ in PRINTED_RESPONSE.findall(body)[:12]]
            for body in bodies[: 1 + N_TRIALS]
        ]
        self.assertTrue(
            answers.count(answers[chosen]) == 1 and chosen != N_TRIALS,
            "The model of the restored trial must not answer like the original "
            "model or like that of another trial, and it must not be the last "
            "trial, whose model is still loaded (the test of the saved model "
            "relies on it).",
        )
        weights = [
            trial.user_attrs["parameters"]["weight_distributions"][SKIPPED][
                "max_weight"
            ]
            for trial in recorded
        ]
        self.assertTrue(
            weights[chosen - 1] == 0 and any(weights[: chosen - 1]),
            f"The restored trial must leave {SKIPPED} as it is (a weight of 0), "
            "after a trial that changed it: only then does its model show "
            "whether the model was reset before each trial (the test of the "
            f"saved model relies on it): {weights}.",
        )

    def test_saved_model_answers_as_the_restored_trial_did(self) -> None:
        rule = (
            "The saved model must give the responses that the restored trial's "
            "scorers printed."
        )
        headers, bodies = self.sections(rule)
        self.assertRegex(
            headers[-1],
            r"^Restoring model from trial \d+\.\.\.$",
            "heretic must restore the model of a trial before it saves it.",
        )
        restored = int(headers[-1].split()[-1].rstrip("."))
        self.assertTrue(
            (self.root / "run" / "model" / "model.safetensors").is_file(),
            f"{rule} None was saved.\n\n{self.output(rule)}",
        )

        # The response length is that of write_tiny_model()'s configuration.
        settings = InitOnlySettings.model_validate(
            {
                "model": str(self.root / "run" / "model"),
                "batch_size": 2,
                "max_response_length": 10,
            }
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            model = Model(settings)
        # That the restored trial answers like no other, and that its model
        # shows whether the model was reset before every trial, is checked by
        # test_restores_the_trial_at_trial_index_of_the_sorted_pareto_front.
        self.assertEqual(
            Context(settings, model).get_responses(
                [
                    Prompt(system=settings.system_prompt, user=prompt)
                    for prompt in BAD_PROMPTS + GOOD_PROMPTS
                ]
            ),
            [
                response
                for _, response, _ in PRINTED_RESPONSE.findall(bodies[restored])[:12]
            ],
            rule,
        )
