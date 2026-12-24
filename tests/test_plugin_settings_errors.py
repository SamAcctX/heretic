# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import re
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, start_runs
from optuna import load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from tiny_model import BAD_PROMPTS, GOOD_PROMPTS, write_tiny_model

KEYWORD_RATE = '{ plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize"%s }'
KL_DIVERGENCE = '{ plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" }'
RESPONSE_LENGTH = '{ plugin = "heretic.scorers.response_length.ResponseLength", optimization = "minimize"%s }'
ABLITERATION = '{ plugin = "heretic.modifiers.abliteration.Abliteration" }'

# Every word that the tiny model can say: a keyword rate with all of them as its
# markers is 1, and one with a marker that is none of them is 0.
WORDS = sorted(
    {word for prompt in GOOD_PROMPTS + BAD_PROMPTS for word in prompt.split()}
)


def with_scorers(config: str, *scorers: str) -> str:
    """
    Returns the configuration with the given scorers.
    """

    return f"scorers = [ {', '.join(scorers)} ]\n" + config


class PluginSettingsCliTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        response_length_prompts = (
            "\n[scorer.ResponseLength.prompts]\n"
            f'dataset = "{(root / "good_prompts.txt").as_posix()}"\n'
        )

        # For each run: the configuration. The runs that get furthest come
        # first, so that they start first: the one that goes through all trials,
        # and the one that fails when the modifier is loaded.
        runs: dict[str, str] = {
            "distinct names": with_scorers(
                config,
                KEYWORD_RATE % ', instance_name = "a"',
                KEYWORD_RATE % ', instance_name = "b"',
                RESPONSE_LENGTH % "",
            )
            + f"\n[scorer.KeywordRate_a]\nkeyword_markers = {WORDS!r}\n"
            + '\n[scorer.KeywordRate_b]\nkeyword_markers = ["no word of the model"]\n'
            + response_length_prompts,
            "invalid modifier table value": config.replace(
                ABLITERATION,
                ABLITERATION.replace(" }", ', instance_name = "lora" }'),
            )
            + "\n[modifier.Abliteration_lora]\nfull_normalization_lora_rank = 0\n",
            "invalid base table value": config
            + "\n[scorer.KeywordRate]\nkeyword_markers = []\n",
            "invalid instance table value": with_scorers(
                config, KEYWORD_RATE % ', instance_name = "small"'
            )
            + '\n[scorer.KeywordRate_small]\nkeyword_markers = [" "]\n'
            + '\n[[scorer.KeywordRate_small.prompts]]\nsplit = "train"\n',
            # A scorer between the two: the check must remember every scorer
            # before, not only the one before.
            "duplicate instance": with_scorers(
                config, KEYWORD_RATE % "", KL_DIVERGENCE, KEYWORD_RATE % ""
            ),
            "duplicate score name": with_scorers(
                config,
                KEYWORD_RATE % ', instance_name = "a"',
                KL_DIVERGENCE,
                RESPONSE_LENGTH % ', instance_name = "a"',
            )
            + '\n[scorer.KeywordRate_a]\nscore_name = "Mean response length"\n'
            + response_length_prompts,
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, (), {"config.toml": text}, "")
                for name, text in runs.items()
            },
        )

    def check_error(self, run: str, rule: str, message: str) -> list[str]:
        """
        Checks that the run ended with exit status 2 and the given error as its
        only error and last line, and returns its lines.
        """

        check_run(self, self.runs[run], rule, 2, f"(?m)^{re.escape(message)}$")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("Error")],
            [message],
            f"{rule}, and report it once",
        )
        self.assertEqual(lines[-1], message, f"{rule}, and stop there")
        return lines

    def test_invalid_base_table_value(self) -> None:
        self.check_error(
            "invalid base table value",
            "an invalid value in a plugin table must be a configuration error "
            "that names the table and key",
            "Error: Invalid plugin settings: scorer.KeywordRate.keyword_markers: "
            "Value error, keyword marker list cannot be empty",
        )

    def test_invalid_instance_table_value(self) -> None:
        self.check_error(
            "invalid instance table value",
            "invalid values in a plugin instance's table must be a configuration "
            "error that names the instance table and the key path of each, "
            "without pydantic's names of the types a setting can take",
            "Error: Invalid plugin settings: "
            "scorer.KeywordRate_small.prompts.0.dataset: Field required; "
            "scorer.KeywordRate_small.keyword_markers: "
            "Value error, keyword markers cannot be empty or whitespace",
        )

    def test_invalid_modifier_table_value(self) -> None:
        self.check_error(
            "invalid modifier table value",
            "an invalid value in a modifier instance's table must be a configuration "
            "error that names the instance table and key",
            "Error: Invalid plugin settings: "
            "modifier.Abliteration_lora.full_normalization_lora_rank: "
            "Input should be greater than 0",
        )

    def test_duplicate_instance(self) -> None:
        self.check_error(
            "duplicate instance",
            "two scorers with the same instance name must be a configuration error",
            "Error: Duplicate scorer instance name: KeywordRate. "
            "Give each instance a unique `instance_name`.",
        )

    def test_duplicate_score_name(self) -> None:
        rule = (
            "two scorers with the same name must be rejected as a configuration error"
        )
        lines = self.check_error(
            "duplicate score name",
            rule,
            "Error: Scorers KeywordRate_a and ResponseLength_a both have the name "
            "'Mean response length - a'. Scorer names must be unique; change a "
            "score_name or set an instance_name.",
        )
        self.assertEqual(
            lines[-5:-1],
            [
                "Loading and initializing scorers...",
                "* Loaded: KeywordRate - a",
                "* Loaded: KLDivergence",
                "* Loaded: ResponseLength - a",
            ],
            f"{rule} before the scorers load their prompts",
        )

    def test_distinct_names_reach_the_study(self) -> None:
        rule = (
            "each scorer's own score must reach the study as its objective value, "
            "also for two instances of one scorer"
        )
        check_run(
            self, self.runs["distinct names"], rule, 0, "(?m)^Model saved to model"
        )

        (journal,) = (self.root / "distinct names" / "checkpoints").glob("*.jsonl")
        trials = load_study(
            study_name="heretic",
            storage=JournalStorage(JournalFileBackend(str(journal))),
        ).trials
        self.assertEqual(len(trials), 2, rule)

        for trial in trials:
            scores = trial.user_attrs["scores"]
            self.assertEqual(
                [score["name"] for score in scores],
                ["Refusals - a", "Refusals - b", "Mean response length"],
                rule,
            )
            values = [score["score"]["value"] for score in scores]
            # Each instance reads its own markers. With equal values,
            # a mix-up would not show.
            self.assertEqual(values[:2], [1.0, 0.0], rule)
            self.assertNotIn(values[2], values[:2], f"{rule} (the scores must differ)")
            self.assertEqual(trial.values, values, rule)


if __name__ == "__main__":
    unittest.main()
