# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Records the deprecation warnings that the Python processes of a CI job show, for
# the report of the run (ci_summary.py). Run as a script, it installs itself in the
# environment of the Python that runs it:
#
#     uv run python tests/record_deprecations.py
#
# It then runs at the start of every Python process of that environment, heretic's
# runs among them, through a .pth file. If RECORD_DEPRECATIONS names a folder, each
# process writes a JSON line for each DeprecationWarning and PendingDeprecationWarning
# that it shows to a file of its own there, and shows it as before. Python hides most
# of them: PYTHONWARNINGS=default::DeprecationWarning,default::PendingDeprecationWarning
# shows each once per place. Warnings that the code ignores itself, and those that a
# test catches, are not shown, so not recorded.

import json
import os
import shutil
import sysconfig
import warnings
from pathlib import Path
from typing import TextIO

folder = os.environ.get("RECORD_DEPRECATIONS")
show = warnings.showwarning


def record(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    if folder and issubclass(category, (DeprecationWarning, PendingDeprecationWarning)):
        warning = {
            "category": category.__name__,
            "file": filename,
            "line": lineno,
            "message": str(message),
        }

        with open(Path(folder, f"{os.getpid()}.jsonl"), "a", encoding="utf-8") as log:
            log.write(json.dumps(warning) + "\n")

    show(message, category, filename, lineno, file, line)


if folder:
    os.makedirs(folder, exist_ok=True)
    # The type checker rejects assigning another function to the name of a
    # function, so this goes through the module's namespace, as progress.py does.
    vars(warnings)["showwarning"] = record

if __name__ == "__main__":
    packages = Path(sysconfig.get_path("purelib"))
    shutil.copy(__file__, packages / "record_deprecations.py")
    (packages / "record_deprecations.pth").write_text(
        "import record_deprecations\n", encoding="utf-8"
    )
    print(f"Deprecation warnings are recorded in each Python of {packages}.")
