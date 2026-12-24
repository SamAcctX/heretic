# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# This module must stay importable before the heavyweight ML/runtime dependencies
# are loaded, so it imports nothing from Heretic and nothing that imports torch.

from typing import NoReturn

from rich.console import Console
from rich.text import Text


class HereticError(Exception):
    """
    A failure that Heretic expects. It is reported as a single line,
    without a traceback, and ends the program with `exit_status`.
    """

    exit_status = 1


class ConfigurationError(HereticError):
    """
    A mistake in the configuration, which the user can correct there.
    """

    exit_status = 2


def exit_with_error(error: HereticError) -> NoReturn:
    """
    Prints the message of the error and ends the program with its exit status.
    """
    # The message can contain text from the configuration, such as a path
    # with square brackets. As a Text, it is printed as it is, not as markup.
    # Not wrapped, so that it stays one line also when the output is not a terminal.
    Console().print(Text(f"Error: {error}", style="red"), soft_wrap=True)
    raise SystemExit(error.exit_status)
