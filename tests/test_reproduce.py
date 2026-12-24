# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import run_heretic, run_result, start_runs
from optuna import load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.utils import generate_reproduce_json


def loops(saves: int, output: str) -> bool:
    """
    Tells whether heretic restored the model a second time or saved it more
    often than expected, because it might never end then.
    """

    return (
        output.count("Restoring model from") > 1
        or output.count("Model saved to") > saves
    )


class PredefinedActionTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)

        def reproduce(
            name: str,
            model_action: str | None,
            keys: str,
            saves: int,
            original: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            journals = list((root / "original" / "checkpoints").glob("*.jsonl"))

            if len(journals) != 1:
                raise AssertionError(
                    f"heretic failed on the tiny model\n\n{original.stdout}"
                )

            # The reproduce.json that an upload would create, except that the action
            # is the given one, and that there are no hashes to compare with.
            study = load_study(
                study_name="heretic",
                storage=JournalStorage(JournalFileBackend(str(journals[0]))),
            )
            settings = InitOnlySettings.model_validate(
                json.loads(study.user_attrs["settings"])
            )
            return run_heretic(
                root / name,
                (
                    *("--reproduce", "reproduce.json"),
                    *("--save-directory", "out"),
                    *("--ignore-mismatches", "true"),
                ),
                {
                    "reproduce.json": generate_reproduce_json(
                        settings.model_copy(update={"model_action": model_action}),
                        study.trials[0],
                        timestamp="2026-01-01T00:00:00",
                        uploaded_model_hashes={},
                        include_system_information=False,
                    )
                },
                keys,
                partial(loops, saves),
            )

        # A run with a predefined action, but without a predefined trial. The keys
        # choose the first trial, then go up from the first entry of the menu
        # to the last one, "Exit program". The two reproductions of its first
        # trial run at the same time, to save time. The keys for the second one
        # choose "Save" twice, then "Exit program", which is the last entry of
        # the menu.
        cls.runs = start_runs(
            cls,
            {
                "original": partial(
                    run_heretic,
                    root / "original",
                    (),
                    {"config.toml": config.replace("trial_index = 0\n", "")},
                    "\r" + "\x1b[A" + "\r",
                    partial(loops, 1),
                )
            },
            then={
                "predefined": (
                    "original",
                    partial(reproduce, "predefined", "save", "", 1),
                ),
                "interactive": (
                    "original",
                    partial(
                        reproduce, "interactive", None, "\r" + "\r" + "\x1b[A" + "\r", 2
                    ),
                ),
            },
        )

    def test_predefined_action_leads_back_to_the_trial_menu(self) -> None:
        rule = (
            "after a predefined action, the menu must be shown again if the trial "
            "was chosen there, so that another trial can be chosen"
        )
        result = run_result(self, self.runs["original"], rule)
        output, status = result.stdout, result.returncode

        self.assertRegex(
            output,
            r"(?m)^Model saved to model\.[\s\S]*Which trial do you want to use",
            rule,
        )
        self.assertEqual(status, 0, f"{rule}\n\n{output}")

    def test_reproduction_runs_a_predefined_action_once(self) -> None:
        rule = (
            "reproducing a model with a predefined action must run the action once "
            "and then end, also without a predefined trial"
        )
        result = run_result(self, self.runs["predefined"], rule)
        output, status = result.stdout, result.returncode
        rule += f"\n\n{output}"

        self.assertEqual(output.count("Restoring model from"), 1, rule)
        self.assertEqual(output.count("Model saved to out."), 1, rule)
        self.assertEqual(status, 0, rule)
        self.assertTrue(
            (self.root / "predefined" / "out" / "model.safetensors").is_file(), rule
        )

    def test_reproduction_without_a_predefined_action_shows_the_menu_again(
        self,
    ) -> None:
        rule = (
            "reproducing a model without a predefined action must show the menu "
            "again after each action, until the user exits"
        )
        result = run_result(self, self.runs["interactive"], rule)
        output, status = result.stdout, result.returncode
        rule += f"\n\n{output}"

        self.assertEqual(output.count("Model saved to out."), 2, rule)
        self.assertEqual(output.count("Restoring model from"), 1, rule)
        self.assertEqual(status, 0, rule)


if __name__ == "__main__":
    unittest.main()
