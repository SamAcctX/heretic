# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import subprocess
import tempfile
import tomllib
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna import create_study, load_study
from optuna.logging import WARNING, set_verbosity
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from tiny_model import BAD_PROMPTS, GOOD_PROMPTS, write_tiny_model

from heretic.config import InitOnlySettings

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


def stored_checkpoint(config: str, journal: Path) -> dict[str, str]:
    """
    Returns the files of a run that continues from a checkpoint without trials,
    whose stored settings are those of the configuration with one trial, and keys
    that name no setting: at the top level, in a scorer table and in a modifier
    table, as settings stored by another version of heretic could hold them.
    """

    settings = InitOnlySettings.model_validate(tomllib.loads(config))
    stored: dict[str, Any] = settings.model_dump(mode="json")
    stored |= {"n_trials": 1, "n_trails": 2}
    stored["scorer"]["KeywordRate"]["keyword_marker"] = ["sorry"]
    stored["modifier"]["Abliteration"]["row_normalisation"] = "full"

    set_verbosity(WARNING)
    study = create_study(
        storage=JournalStorage(JournalFileBackend(str(journal))),
        study_name="heretic",
        directions=["minimize", "minimize"],
    )
    study.set_user_attr("settings", json.dumps(stored))
    study.set_user_attr("finished", False)

    # The name that heretic gives the checkpoint of the model.
    name = "".join(c if c.isalnum() or c in "_-" else "--" for c in settings.model)
    return {
        "config.toml": config.replace(
            'checkpoint_action = "restart"', 'checkpoint_action = "continue"'
        ),
        f"checkpoints/{name}.jsonl": journal.read_text(encoding="utf-8"),
    }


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

        # For each run: the files. The runs that get furthest come first, so that
        # they start first: the one that goes through all trials, the one that
        # starts a trial, and the ones that fail when the modifier is loaded.
        runs: dict[str, dict[str, str] | str] = {
            "distinct names": with_scorers(
                config,
                KEYWORD_RATE % ', instance_name = "a"',
                KEYWORD_RATE % ', instance_name = "b"',
                RESPONSE_LENGTH % "",
            )
            + f"\n[scorer.KeywordRate_a]\nkeyword_markers = {WORDS!r}\n"
            + '\n[scorer.KeywordRate_b]\nkeyword_markers = ["no word of the model"]\n'
            + response_length_prompts,
            "stored unknown keys": stored_checkpoint(config, root / "stored.jsonl"),
            "invalid modifier table value": config.replace(
                ABLITERATION,
                ABLITERATION.replace(" }", ', instance_name = "lora" }'),
            )
            + "\n[modifier.Abliteration_lora]\nfull_normalization_lora_rank = 0\n",
            "unknown modifier table key": config
            + "\n[modifier.Abliteration]\nrow_normalisation = 'full'\n",
            "unknown scorer table key": config
            + "\n[scorer.KeywordRate]\nkeyword_marker = ['sorry']\n",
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
                name: partial(
                    run_heretic,
                    root / name,
                    (),
                    files if isinstance(files, dict) else {"config.toml": files},
                    "",
                    # Once its trial has started, the stored settings have been
                    # loaded and validated, the plugins' too.
                    stop=lambda output, name=name: (
                        name == "stored unknown keys"
                        and "Running trial 1 of 1" in output
                    ),
                )
                for name, files in runs.items()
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
            "Value error, keyword markers cannot be empty or only whitespace and '*'",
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

    def test_unknown_scorer_table_key(self) -> None:
        self.check_error(
            "unknown scorer table key",
            "a key in a scorer's table that names no setting of the scorer, such as "
            "a misspelt one, must be a configuration error that names the table "
            "and the key",
            "Error: Invalid plugin settings: scorer.KeywordRate.keyword_marker: "
            "Extra inputs are not permitted",
        )

    def test_unknown_modifier_table_key(self) -> None:
        self.check_error(
            "unknown modifier table key",
            "a key in a modifier's table that names no setting of the modifier must "
            "be a configuration error that names the table and the key",
            "Error: Invalid plugin settings: modifier.Abliteration.row_normalisation: "
            "Extra inputs are not permitted",
        )

    def test_stored_unknown_keys_are_tolerated(self) -> None:
        rule = (
            "a run that continues from a checkpoint must use its stored settings, "
            "also when they hold keys that name no setting, at the top level and in "
            "the plugin tables"
        )
        # The run is stopped when its only trial starts.
        result = run_result(self, self.runs["stored unknown keys"], rule)
        self.assertRegex(result.stdout, r"(?m)^Running trial 1 of 1\.\.\.$", rule)
        self.assertNotIn("Error", result.stdout, f"{rule}, without an error")
        self.assertNotIn("Traceback", result.stdout, f"{rule}, without crashing")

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
