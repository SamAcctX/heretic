# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import subprocess
import sys
import unittest

# Run in a new interpreter, so that the garbage collector's state is that of a
# heretic process right after its imports, and not that of the test process.
REPORT_AFTER_IMPORT = """
import gc
import json
import sys

import heretic.main

collected = {id(item) for item in gc.get_objects()}
print(json.dumps({
    "frozen": gc.get_freeze_count(),
    "collected": len(collected),
    "modules": len(sys.modules),
    "collected_modules": sorted(
        name for name, module in sys.modules.items() if id(module) in collected
    ),
}))
"""


class ImportHeapTests(unittest.TestCase):
    longMessage = False

    child: subprocess.CompletedProcess[str]

    @classmethod
    def setUpClass(cls) -> None:
        environment = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
        cls.child = subprocess.run(
            [sys.executable, "-c", REPORT_AFTER_IMPORT],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=600,
            check=False,
        )

    def test_import_time_heap_is_frozen(self) -> None:
        self.assertEqual(
            self.child.returncode,
            0,
            f"Importing heretic.main failed:\n{self.child.stderr}",
        )
        report = json.loads(self.child.stdout)
        modules = report["collected_modules"]
        packages = sorted(
            {name.partition(".")[0] for name in modules if not name.startswith("_")}
        )
        # A few modules are named; many are summed up by their packages.
        listed = (
            ", ".join(modules)
            if len(modules) <= 12
            else f"from {', '.join(packages[:12])}"
            + (" and more" if len(packages) > 12 else "")
        )
        self.assertEqual(
            modules,
            [],
            "gc.freeze() must run after the imports of heretic.main, so that the "
            "collections in empty_cache() skip what the imports created. "
            f"{len(modules)} of {report['modules']} modules are still collected "
            f"({listed}); "
            f"{report['frozen']} objects are frozen, {report['collected']} are not.",
        )
