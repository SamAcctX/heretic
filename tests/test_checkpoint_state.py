# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from heretic_cli import check_run, run_heretic, run_result, start_runs
from optuna import Study, load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from test_main import create_reproduce_json
from tiny_model import write_tiny_model

from heretic.main import get_journal_problem

# The runs get the model as a relative path, so that the name of its checkpoint
# file, which heretic derives from that path, is the same wherever the tests run.
MODEL = ("--model", "../tiny-model")
JOURNAL = "------tiny-model.jsonl"

# The first entry that Optuna writes to the journal of a new study.
STUDY = '{"op_code":0,"worker_id":"1-2","study_name":"heretic","directions":[1,1]}\n'

# A line that is not JSON between two entries, and a block of zero bytes, as a
# crash of the machine can leave them in a file. The latter can't even be decoded.
JUNK = STUDY + "{not json\n" + STUDY
ZEROS = "\x00" * 5 + "\n"

# Two entries as Optuna writes them, the second one cut off, as when heretic is
# killed while it writes to the file.
CUT_OFF = STUDY + '{"op_code":2,"worker_id":"1-2","study_id":0,"user_attr":{"finis'

# What heretic adds to each refusal of a checkpoint file.
RESTART_HINT = (
    ' To delete the file and start from scratch, set checkpoint_action to "restart".'
)

# A scorer that disturbs the heretic process it runs in. While the trial
# numbered `ctrl_c` is evaluated, it presses Ctrl+C: it sends SIGINT, which
# Python turns into KeyboardInterrupt, as in a terminal, even if the process
# inherited SIGINT as ignored. In the trial numbered `nan`, its score is not a
# number, so that Optuna records that trial as failed. Trials are numbered here
# from 1, in the order in which the process evaluates them.
DISTURB = """\
import math
import signal

from heretic.scorer import Context, Score, Scorer


class Disturb(Scorer):
    trials = 0

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(0, "0", "0")

    def get_score(self, ctx: Context) -> Score:
        self.trials += 1

        if self.trials == {ctrl_c}:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.raise_signal(signal.SIGINT)

        return Score(math.nan if self.trials == {nan} else 0, "0", "0")
"""

# Without a predefined trial, so that the trial selection menu is shown, and
# with the scorer above, which is asked first.
INTERRUPTIBLE = (
    "scorers = ["
    ' { plugin = "disturb.py:Disturb", optimization = "minimize" },'
    ' { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" },'
    ' { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" } ]\n'
    "n_additional_trials = 1\n"
)

UP = "\x1b[A"


def open_study(directory: Path) -> Study:
    """Returns the study in the checkpoint of the run in the given directory."""

    return load_study(
        study_name="heretic",
        storage=JournalStorage(
            JournalFileBackend(str(directory / "checkpoints" / JOURNAL))
        ),
    )


class JournalProblemTests(unittest.TestCase):
    def test_journal_problems(self) -> None:
        cases = [
            ("", None, "an empty journal must be usable"),
            (STUDY * 2, None, "a journal of complete entries must be usable"),
            (
                STUDY + STUDY.removesuffix("\n"),
                "line 2, the last one, is cut off.",
                # The next entry would be appended to that line.
                "a last line without a newline must be reported as cut off, even if JSON",
            ),
            (
                CUT_OFF,
                "line 2, the last one, is cut off.",
                "a last line that ends inside an entry must be reported as cut off",
            ),
            (
                JUNK,
                "line 2 is not valid JSON.",
                "a line that is not JSON must be reported with its number, wherever it is",
            ),
            (
                STUDY + ZEROS + STUDY,
                "line 2 is not valid JSON.",
                "a line that can't be decoded must be reported as not valid JSON",
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal.jsonl"

            for content, problem, rule in cases:
                journal.write_text(content, encoding="utf-8")
                self.assertEqual(get_journal_problem(str(journal)), problem, rule)


class CheckpointStateTests(unittest.TestCase):
    root: Path
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # Two trials, checkpoint_action = "restart", and the first trial is saved.
        config = write_tiny_model(root)
        interruptible = INTERRUPTIBLE + config.replace("trial_index = 0\n", "")

        # For each run: the arguments, the files in the working directory,
        # and the keys that are typed. The runs that another run waits for
        # come first.
        runs: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            "restart": (
                MODEL,
                {"config.toml": config, f"checkpoints/{JOURNAL}": ZEROS},
                "",
            ),
            # Ctrl+C is pressed in the second trial, which is the last one. In the
            # trial selection menu that follows, the keys go up from its first
            # entry to its last one, "Exit program", and choose that.
            "interrupted": (
                MODEL,
                {
                    "config.toml": interruptible,
                    "disturb.py": DISTURB.format(ctrl_c=2, nan=0),
                },
                UP + "\r",
            ),
            # Ctrl+C is pressed in the first trial. No trial has been completed
            # then, so heretic shuts down.
            "interrupted first": (
                MODEL,
                {
                    "config.toml": interruptible,
                    "disturb.py": DISTURB.format(ctrl_c=1, nan=0),
                },
                "",
            ),
            # The checkpoint directory is a file, which would stop any other run.
            "evaluate": (
                MODEL,
                {
                    "config.toml": 'evaluate_model = "../tiny-model"\n'
                    'study_checkpoint_dir = "cpfile"\n' + config,
                    "cpfile": "not a directory",
                },
                "",
            ),
            # The directory names contain Rich markup, which must be printed as it is.
            "directory is a file": (
                MODEL,
                {
                    "config.toml": 'study_checkpoint_dir = "[bold]cpfile"\n' + config,
                    "[bold]cpfile": "not a directory",
                },
                "",
            ),
            "directory below a file": (
                MODEL,
                {
                    "config.toml": 'study_checkpoint_dir = "cpfile/sub"\n' + config,
                    "cpfile": "not a directory",
                },
                "",
            ),
            "junk": (
                MODEL,
                {
                    "config.toml": config.replace(
                        'checkpoint_action = "restart"\n', ""
                    ),
                    f"checkpoints/{JOURNAL}": JUNK,
                },
                "",
            ),
            "cut off": (
                MODEL,
                {
                    "config.toml": 'study_checkpoint_dir = "[red]checkpoints"\n'
                    + config.replace('"restart"', '"continue"'),
                    f"[red]checkpoints/{JOURNAL}": CUT_OFF,
                },
                "",
            ),
        }

        def reproduce(
            restart: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            # The file to reproduce from is created from the run that started from
            # scratch, which has ended by now. It contains that run's
            # checkpoint_action, "restart".
            return run_heretic(
                root / "reproduce",
                (
                    *("--reproduce", "reproduce.json"),
                    *("--save-directory", "model"),
                    *("--ignore-mismatches", "true"),
                ),
                {
                    "reproduce.json": create_reproduce_json(root / "restart", "save"),
                    f"checkpoints/{JOURNAL}": ZEROS,
                },
                "",
            )

        def rerun(
            interrupted: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            # Heretic is run again on the checkpoint of the interrupted run, which
            # has ended by now, and nobody presses Ctrl+C this time. The keys choose
            # the first entry of the checkpoint menu, "Continue the previous run".
            # In the trial selection menu they go up from the first entry to the
            # last but one, "Run additional trials", and choose it. When the menu
            # is shown again, they choose its last entry, "Exit program".
            return run_heretic(
                root / "rerun",
                MODEL,
                {
                    "config.toml": interruptible.replace(
                        'checkpoint_action = "restart"\n', ""
                    ),
                    "disturb.py": DISTURB.format(ctrl_c=0, nan=0),
                    f"checkpoints/{JOURNAL}": (
                        root / "interrupted" / "checkpoints" / JOURNAL
                    ).read_text(encoding="utf-8"),
                },
                "\r" + UP + UP + "\r" + UP + "\r",
            )

        def failed(
            interrupted_first: subprocess.CompletedProcess[str],
        ) -> subprocess.CompletedProcess[str]:
            # Heretic continues the checkpoint of the run that was interrupted in
            # its first trial, which has ended by now. The score of the first
            # trial is not a number this time. The keys choose "Continue the
            # previous run" in the checkpoint menu and "Exit program" in the
            # trial selection menu.
            return run_heretic(
                root / "failed",
                MODEL,
                {
                    "config.toml": interruptible.replace(
                        'checkpoint_action = "restart"\n', ""
                    ),
                    "disturb.py": DISTURB.format(ctrl_c=0, nan=1),
                    f"checkpoints/{JOURNAL}": (
                        root / "interrupted first" / "checkpoints" / JOURNAL
                    ).read_text(encoding="utf-8"),
                },
                "\r" + UP + "\r",
            )

        # Four runs at a time, each in a directory of its own. Only the three
        # runs below wait for another run.
        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, *run)
                for name, run in runs.items()
            },
            then={
                "reproduce": ("restart", reproduce),
                "rerun": ("interrupted", rerun),
                "failed": ("interrupted first", failed),
            },
        )

    def output(self, run: str, rule: str) -> str:
        return run_result(self, self.runs[run], rule).stdout

    def check_refused(self, run: str, rule: str, message: str) -> None:
        check_run(self, self.runs[run], rule, 1, "(?m)^" + re.escape(message))
        self.assertNotIn(
            "Loading model",
            self.output(run, rule),
            f"{rule}, before the model is loaded",
        )

    def check_trials(
        self, run: str, part: slice, expected: list[list[str]], rule: str
    ) -> None:
        """
        Checks which trials a run announced: those of the first optimization,
        then those after each "Optimization finished!".
        """

        output = self.output(run, rule)
        trials = [
            re.findall(r"Running trial (\d+ of \d+)\.\.\.", section)
            for section in output.split("Optimization finished!")
        ]
        self.assertEqual(trials[part], expected, f"{rule}\n\n{output}")

    def check_untouched(self, journal: Path, content: str, rule: str) -> None:
        self.assertEqual(journal.read_text(encoding="utf-8"), content, rule)

    def test_checkpoint_directory_that_is_a_file(self) -> None:
        rule = (
            "a study_checkpoint_dir that is a file must be reported with exit status 1"
        )
        self.check_refused(
            "directory is a file",
            rule,
            "Can't create the checkpoint directory [bold]cpfile: "
            "[Errno 17] File exists: '[bold]cpfile'",
        )
        self.check_untouched(
            self.root / "directory is a file" / "[bold]cpfile",
            "not a directory",
            f'{rule}, and checkpoint_action = "restart" must not delete that file',
        )

    def test_checkpoint_directory_below_a_file(self) -> None:
        self.check_refused(
            "directory below a file",
            "a study_checkpoint_dir that can't be created for another reason, here "
            "a file in the place of its parent, must be reported with exit status 1",
            "Can't create the checkpoint directory cpfile/sub: "
            "[Errno 20] Not a directory: 'cpfile/sub'",
        )

    def test_junk_checkpoint(self) -> None:
        rule = (
            "a checkpoint with a line that is not JSON must be refused with exit "
            "status 1 and the number of that line"
        )
        self.check_refused(
            "junk",
            rule,
            f"The checkpoint file checkpoints/{JOURNAL} can't be used: "
            "line 2 is not valid JSON." + RESTART_HINT,
        )
        self.check_untouched(
            self.root / "junk" / "checkpoints" / JOURNAL,
            JUNK,
            f"{rule}, and must not be changed",
        )

    def test_cut_off_checkpoint(self) -> None:
        rule = (
            "a checkpoint whose last line is cut off must be refused with exit "
            "status 1 and the number of the line to remove"
        )
        self.check_refused(
            "cut off",
            rule,
            f"The checkpoint file [red]checkpoints/{JOURNAL} can't be used: "
            "line 2, the last one, is cut off." + RESTART_HINT,
        )
        self.check_untouched(
            self.root / "cut off" / "[red]checkpoints" / JOURNAL,
            CUT_OFF,
            f"{rule}, and must not be written to",
        )

    def test_restart_replaces_an_unusable_checkpoint(self) -> None:
        rule = (
            'with checkpoint_action = "restart", a checkpoint that can\'t be '
            "read at all must be replaced by that of a new run"
        )
        check_run(self, self.runs["restart"], rule, 0, r"(?m)^Model saved to model\.")
        self.assertEqual(
            [trial.state for trial in open_study(self.root / "restart").trials],
            [TrialState.COMPLETE] * 2,
            rule,
        )

    def test_evaluating_a_model_leaves_the_checkpoint_alone(self) -> None:
        rule = (
            "evaluating a model doesn't use the checkpoint, so it must not create "
            "the checkpoint directory, nor fail or delete a file because a file is "
            'in its place, even with checkpoint_action = "restart"'
        )
        check_run(self, self.runs["evaluate"], rule, 0, r"(?m)^  \* KL divergence: ")
        self.check_untouched(self.root / "evaluate" / "cpfile", "not a directory", rule)

    def test_reproducing_a_model_leaves_the_checkpoint_alone(self) -> None:
        rule = (
            "reproducing a model doesn't use the checkpoint, so it must neither "
            "read one that Optuna can't replay nor delete it, even with "
            'checkpoint_action = "restart"'
        )
        check_run(
            self,
            self.runs["restart"],
            f"{rule} (the test reproduces the model of the run that starts from "
            "scratch, which must have succeeded)",
            0,
            r"(?m)^Model saved to model\.",
        )
        check_run(self, self.runs["reproduce"], rule, 0, r"(?m)^Model saved to model\.")
        self.check_untouched(
            self.root / "reproduce" / "checkpoints" / JOURNAL, ZEROS, rule
        )

    def test_interrupted_last_trial_does_not_finish_the_study(self) -> None:
        rule = (
            "a study whose last trial was interrupted with Ctrl+C must not be "
            "marked as finished"
        )
        check_run(
            self,
            self.runs["interrupted"],
            rule,
            0,
            r"Running trial 2 of 2\.\.\.[\s\S]*Which trial do you want to use",
        )
        study = open_study(self.root / "interrupted")
        self.assertEqual(
            [trial.state for trial in study.trials],
            [TrialState.COMPLETE, TrialState.PRUNED],
            f"{rule} (the test needs the second of two trials to be interrupted)",
        )
        self.assertIs(study.user_attrs["finished"], False, rule)

    def test_interrupted_run_can_be_continued(self) -> None:
        rule = (
            "after an interrupt in the last trial, the next run must offer to "
            "continue the previous run, and not say that it had finished"
        )
        check_run(
            self,
            self.runs["rerun"],
            rule,
            0,
            "(?m)^You have already processed this model, but the run was interrupted",
        )

    def test_interrupted_trial_is_run_again(self) -> None:
        rule = (
            "a continued run must run the interrupted trial again, under the same "
            "number, and no other trial"
        )
        self.check_trials("rerun", slice(1), [["2 of 2"]], rule)

    def test_additional_trials_are_added_to_the_completed_ones(self) -> None:
        rule = (
            "additional trials must be counted from the trials that ran to the end, "
            "and the study must be finished when that many have"
        )
        self.check_trials("rerun", slice(1, None), [["3 of 3"], []], rule)
        study = open_study(self.root / "rerun")
        self.assertEqual(
            [(trial.state, trial.user_attrs["index"]) for trial in study.trials],
            [
                (TrialState.COMPLETE, 1),
                (TrialState.PRUNED, 2),
                (TrialState.COMPLETE, 2),
                (TrialState.COMPLETE, 3),
            ],
            rule,
        )
        self.assertEqual(json.loads(study.user_attrs["settings"])["n_trials"], 3, rule)
        self.assertIs(study.user_attrs["finished"], True, rule)

    def check_interrupted_first(self, rule: str) -> None:
        check_run(
            self,
            self.runs["interrupted first"],
            f"{rule} (the test continues a run that was interrupted in its first "
            "trial and must have shut down)",
            0,
            r"Running trial 1 of 2\.\.\.[\s\S]*Shutting down\.\.\.",
        )

    def test_resuming_a_study_without_completed_trials(self) -> None:
        rule = (
            'continuing a checkpoint that holds trials must say "Resuming existing '
            'study.", also if none of them was completed'
        )
        self.check_interrupted_first(rule)
        check_run(
            self,
            self.runs["failed"],
            rule,
            0,
            r"(?m)^Resuming existing study\.\n",
        )

    def test_failed_trial_does_not_count(self) -> None:
        rule = (
            "a trial that failed, because a score was not a number, must not count "
            "as completed: the next trial must be run under its number, and the "
            "study must not be marked as finished"
        )
        self.check_interrupted_first(rule)
        check_run(self, self.runs["failed"], rule, 0, "Which trial do you want to use")
        self.check_trials("failed", slice(1), [["1 of 2", "1 of 2"]], rule)
        study = open_study(self.root / "failed")
        self.assertEqual(
            [trial.state for trial in study.trials],
            [TrialState.PRUNED, TrialState.FAIL, TrialState.COMPLETE],
            rule,
        )
        self.assertIs(study.user_attrs["finished"], False, rule)


if __name__ == "__main__":
    unittest.main()
