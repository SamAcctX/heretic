# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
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
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.utils import generate_reproduce_json

NO_OBJECTIVE = (
    "scorers = ["
    ' { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "none" },'
    ' { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "none" } ]\n'
)


def create_reproduce_json(directory: Path, model_action: str | None) -> str:
    """
    Returns the reproduce.json that an upload of the first trial of the run in
    the given directory would create, except that it contains the given action
    and no predefined trial, and that there are no hashes to compare with.
    """

    (journal,) = (directory / "checkpoints").glob("*.jsonl")
    study = load_study(
        study_name="heretic",
        storage=JournalStorage(JournalFileBackend(str(journal))),
    )
    settings = InitOnlySettings.model_validate(json.loads(study.user_attrs["settings"]))

    return generate_reproduce_json(
        settings.model_copy(update={"trial_index": None, "model_action": model_action}),
        study.trials[0],
        timestamp="2026-01-01T00:00:00",
        uploaded_model_hashes={},
        include_system_information=False,
    )


class ExitStatusTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        # Saving fails with this, because the folder to save to is inside a file.
        failing_save = {
            "config.toml": config.replace(
                'save_directory = "model"', 'save_directory = "model/output"'
            ),
            "model": "not a directory",
        }
        # The keys choose the first entry of a menu, then go up from the first
        # entry of the next menu to its last one, and choose that.
        keys = "\r" + "\x1b[A" + "\r"

        # For each run: the arguments, the files in the working directory,
        # and the keys that are typed.
        runs: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            "success": ((), {"config.toml": config}, ""),
            "save to an existing folder": (
                (),
                {"config.toml": config, "model/notes.txt": ""},
                "",
            ),
            "unsupported reproduce file": (
                ("--reproduce", "old.json"),
                {"old.json": '{"version": "3"}'},
                "",
            ),
            "unknown action": (
                (),
                {
                    "config.toml": config.replace(
                        'model_action = "save"', 'model_action = "sve"'
                    )
                },
                "",
            ),
            "no objective": ((), {"config.toml": NO_OBJECTIVE + config}, ""),
            "failed save": ((), failing_save, ""),
            "save to a file": (
                (),
                {"config.toml": config, "model": "not a directory"},
                "",
            ),
            # Uploading fails, because the Hugging Face Hub can't be reached.
            "failed upload": (
                (),
                {
                    "config.toml": config.replace(
                        'model_action = "save"', 'model_action = "upload"'
                    )
                },
                "",
            ),
            # Without a predefined action, the action menu is shown: choose "Save",
            # which fails, then "Return to the trial selection menu".
            "failed interactive action": (
                (),
                failing_save
                | {
                    "config.toml": failing_save["config.toml"].replace(
                        'model_action = "save"\n', ""
                    )
                },
                keys,
            ),
            # Without a predefined trial, the trial selection menu is shown: choose
            # the first trial, whose predefined save fails, then "Exit program".
            "failed action of chosen trial": (
                (),
                failing_save
                | {
                    "config.toml": failing_save["config.toml"].replace(
                        "trial_index = 0\n", ""
                    )
                },
                keys,
            ),
        }

        def reproduce(
            name: str,
            model_action: str | None,
            keys: str,
            success: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            # The file to reproduce from is created from the successful run,
            # which has ended by now.
            return run_heretic(
                root / name,
                (
                    *("--reproduce", "reproduce.json"),
                    *("--save-directory", "model/output"),
                    *("--ignore-mismatches", "true"),
                ),
                {
                    "reproduce.json": create_reproduce_json(
                        root / "success", model_action
                    ),
                    "model": "not a directory",
                },
                keys,
            )

        # The runs don't depend on each other, except on the successful run for the
        # file to reproduce from, so four of them run at a time, to save time.
        # Each of them works in a directory of its own.
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, *run)
                for name, run in runs.items()
            },
            # Without a predefined action, the action menu is shown: choose "Save",
            # which fails, then "Exit program".
            then={
                name: ("success", partial(reproduce, name, model_action, typed))
                for name, model_action, typed in (
                    ("failed save when reproducing", "save", ""),
                    ("failed interactive action when reproducing", None, keys),
                )
            },
        )

    def check(self, run: str, rule: str, status: int, message: str) -> None:
        check_run(self, self.runs[run], rule, status, message)

    def check_saved(self, run: str, rule: str) -> None:
        self.check(run, rule, 0, r"(?m)^Model saved to model\.")
        self.assertTrue(
            (self.root / run / "model" / "model.safetensors").is_file(),
            f"{rule}, and the model must really be saved",
        )

    def test_successful_predefined_action(self) -> None:
        self.check_saved(
            "success",
            "a run whose predefined action succeeds must exit with status 0",
        )

    def test_predefined_save_to_an_existing_folder(self) -> None:
        self.check_saved(
            "save to an existing folder",
            "a predefined save to a folder that already exists must exit with status 0",
        )

    def test_unsupported_reproduce_file(self) -> None:
        self.check(
            "unsupported reproduce file",
            "--reproduce must work without a model, and an unsupported "
            "reproduce.json version must exit with status 1",
            1,
            "(?m)^Error: Unsupported file format version: 3",
        )

    def test_unknown_predefined_action(self) -> None:
        self.check(
            "unknown action",
            "an unknown predefined action must exit with status 2",
            2,
            "(?m)^model_action: Input should be 'save', 'upload', 'chat' or 'benchmark'",
        )

    def test_no_optimization_objective(self) -> None:
        self.check(
            "no objective",
            "a configuration without optimization objectives must exit with status 2",
            2,
            "(?m)^No optimization objectives configured",
        )

    def test_failed_predefined_save(self) -> None:
        self.check(
            "failed save",
            "a failed predefined save must exit with status 1",
            1,
            "(?m)^Error: .*'model/output'",
        )

    def test_predefined_save_to_a_file(self) -> None:
        self.check(
            "save to a file",
            "a predefined save to a path that is a file must exit with status 1",
            1,
            "(?m)^Error: .*File exists: 'model'",
        )

    def test_failed_predefined_save_when_reproducing(self) -> None:
        self.check(
            "failed save when reproducing",
            "a failed predefined save must exit with status 1 when reproducing a model, "
            "also without a predefined trial",
            1,
            "(?m)^Error: .*'model/output'",
        )

    def test_failed_predefined_upload(self) -> None:
        self.check(
            "failed upload",
            "a failed predefined upload must exit with status 1",
            1,
            "(?m)^Error: .*offline mode is enabled",
        )

    def test_failed_interactive_action(self) -> None:
        self.check(
            "failed interactive action",
            "a failed action that the user can retry from the menu must exit with status 0",
            0,
            r"(?m)^Error: .*'model/output'[\s\S]*What do you want to do with",
        )

    def test_failed_interactive_action_when_reproducing(self) -> None:
        self.check(
            "failed interactive action when reproducing",
            "a failed action that the user can retry from the menu must exit with "
            "status 0, also when reproducing a model",
            0,
            r"(?m)^Error: .*'model/output'[\s\S]*What do you want to do with",
        )

    def test_failed_predefined_action_of_interactively_chosen_trial(self) -> None:
        self.check(
            "failed action of chosen trial",
            "a failed predefined action must lead back to the trial selection menu "
            "if the trial was chosen there, and exiting from it must give status 0",
            0,
            r"(?m)^Error: .*'model/output'[\s\S]*Which trial do you want to use",
        )


if __name__ == "__main__":
    unittest.main()
