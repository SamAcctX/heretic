# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from heretic_cli import heretic_environment

from heretic.utils import format_duration

# patch_tqdm() replaces tqdm's class for the whole process, so it runs in a child
# Python, which writes what it saw to report.json. The bar is a TqdmShim made
# directly, so that what it shows doesn't depend on patch_tqdm(). It counts three
# items, and its description is changed before it does.
REPORT = """
import json

import tqdm
import tqdm.auto

from heretic.progress import TqdmShim, patch_tqdm

patch_tqdm()
report = {
    "tqdm.tqdm": tqdm.tqdm is TqdmShim,
    "tqdm.auto.tqdm": tqdm.auto.tqdm is TqdmShim,
}

bar = TqdmShim(range(3), desc="Counting", mininterval=0, miniters=1)
report["started"] = bar.rich_progress.live.is_started
bar.set_description("Counted")
report["items"] = list(bar)
task = bar.rich_progress.tasks[0]
report["description"] = task.description
report["total"] = task.total
report["completed"] = task.completed
report["stopped"] = not bar.rich_progress.live.is_started

with open("report.json", "w", encoding="utf-8") as file:
    json.dump(report, file)
"""


class TqdmShimTests(unittest.TestCase):
    report: dict[str, Any] | subprocess.CompletedProcess[str]

    @classmethod
    def setUpClass(cls) -> None:
        directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        child = subprocess.run(
            [sys.executable, "-c", REPORT],
            cwd=directory,
            env=heretic_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=600,
            check=False,
        )
        report = directory / "report.json"
        # An error fails each test with the child's output, not setUpClass.
        cls.report = (
            json.loads(report.read_text(encoding="utf-8"))
            if child.returncode == 0 and report.exists()
            else child
        )

    def seen(self, rule: str) -> dict[str, Any]:
        if isinstance(self.report, subprocess.CompletedProcess):
            self.fail(
                f"{rule}, but the child Python failed with exit status "
                f"{self.report.returncode}:\n{self.report.stdout}{self.report.stderr}"
            )
        return self.report

    def test_tqdm_is_replaced_in_both_modules(self) -> None:
        rule = "patch_tqdm() must replace the class of tqdm and of tqdm.auto"
        report = self.seen(rule)
        self.assertEqual(
            (report["tqdm.tqdm"], report["tqdm.auto.tqdm"]), (True, True), rule
        )

    def test_a_bar_starts_a_rich_progress(self) -> None:
        rule = "a bar must start a Rich progress display"
        self.assertTrue(self.seen(rule)["started"], rule)

    def test_the_rich_task_follows_the_bar(self) -> None:
        rule = (
            "the Rich task must show the bar's description, its total (counted by "
            "tqdm from the items) and how many items it has counted"
        )
        report = self.seen(rule)
        self.assertEqual(
            (report["description"], report["total"], report["completed"]),
            ("Counted: ", 3, 3),
            rule,
        )

    def test_the_bar_still_counts_the_items(self) -> None:
        rule = "a bar must still yield every item of what it counts"
        self.assertEqual(self.seen(rule)["items"], [0, 1, 2], rule)

    def test_closing_the_bar_stops_the_rich_progress(self) -> None:
        rule = "closing the bar (at the end of the items) must stop the Rich display"
        self.assertTrue(self.seen(rule)["stopped"], rule)


class DurationTests(unittest.TestCase):
    """
    How the elapsed and the estimated remaining time of a run are shown after
    each trial. A run can't be timed to the second, so the durations at the
    exact boundaries are given to format_duration directly, as the run loop
    gives them.
    """

    def test_durations_are_shown_in_their_two_largest_units(self) -> None:
        cases = [
            (0.4, "0s", "less than half a second is shown as 0s"),
            (59.4, "59s", "less than a minute is shown in seconds"),
            (59.6, "1m 0s", "seconds are rounded before the units are split"),
            (61, "1m 1s", "a minute or more is shown in minutes and seconds"),
            (3599.4, "59m 59s", "less than an hour is shown in minutes and seconds"),
            (3599.6, "1h 0m", "an hour is reached by rounding"),
            (3661, "1h 1m", "an hour or more is shown in hours and minutes"),
            (90061, "25h 1m", "hours are not split into days"),
        ]

        for seconds, shown, rule in cases:
            self.assertEqual(format_duration(seconds), shown, f"{rule} ({seconds})")


if __name__ == "__main__":
    unittest.main()
