# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# The check that the code that only a manual test suite can test has passed that
# suite since it last changed. It fails until someone runs the suite, so the CI
# runs it in a job of its own, and the other jobs run every test file but this one.
# See tests/manual_passes.py.

import unittest
from pathlib import Path

from manual_passes import check

ROOT = Path(__file__).resolve().parent.parent


class GuardedCodeTests(unittest.TestCase):
    # Every piece of code whose suite has to be run, not only the first.
    maxDiff = None

    def test_guarded_code_has_not_changed_since_its_last_manual_pass(self) -> None:
        self.assertEqual(
            check(ROOT),
            [],
            "code that only a manual test suite can test must be the code that "
            "last passed that suite: run the suite as its first lines say, and "
            "commit the signed proof of the pass that it writes to tests/manual/proofs",
        )


if __name__ == "__main__":
    unittest.main()
