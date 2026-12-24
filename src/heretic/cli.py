# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# The console script starts here. Everything up to a valid configuration happens
# before the heavyweight ML/runtime dependencies are imported, so that --help and
# a mistake in the configuration are answered at once. This module must therefore
# import nothing that imports torch, and neither must validating the default settings.
# A dtype or a max_memory value that is not a default is checked with torch, so the
# environment variables that torch reads when it is imported are set first.

import os
import sys

# Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Silence warning spam from PyTorch's C++ logging.
if "TORCH_CPP_LOG_LEVEL" not in os.environ:
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

from importlib.metadata import version

import rich.traceback
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape

from .config import Settings
from .errors import ConfigurationError, exit_with_error

# Ensure standard output/error use UTF-8 instead of system default charmap (e.g. cp1252 on Windows).
for stream in (sys.stdout, sys.stderr):
    if (
        hasattr(stream, "reconfigure")
        and (getattr(stream, "encoding", "") or "").lower() != "utf-8"
    ):
        stream.reconfigure(encoding="utf-8")  # type: ignore

print = Console(highlight=False).print


def _is_help_invocation() -> bool:
    args = sys.argv[1:]
    return "-h" in args or "--help" in args


# The options that take no value: the bool settings, as --name and --no-name.
FLAGS = {
    f"--{prefix}{name.replace('_', '-')}"
    for name, field in Settings.model_fields.items()
    if field.annotation is bool
    for prefix in ("", "no-")
}


def _insert_model_option() -> None:
    """
    Lets the model be given without --model: inserts --model before the one argument
    that is neither an option nor an option's value, wherever it is. The modes that
    need no model get an empty one instead.
    """

    options = set()
    # The positions of the arguments that are neither options nor their values.
    models = []
    # argv[0] is the program name.
    index = 1

    while index < len(sys.argv):
        option, equals, _ = sys.argv[index].partition("=")

        if option.startswith("-"):
            options.add(option)

            # Unless it follows "=", the value of an option is the next argument.
            if not equals and option not in FLAGS:
                index += 1
        else:
            models.append(index)

        index += 1

    # A model has been explicitly provided.
    if "--model" in options:
        return

    if "--collect-reproducibles" in options or "--reproduce" in options:
        # Work around the "model" argument being required
        # when Heretic is invoked in a non-processing mode.
        sys.argv.extend(["--model", ""])
    elif len(models) == 1:
        sys.argv.insert(models[0], "--model")


def load_settings() -> Settings:
    """
    Handles --help, prints the banner and returns the settings from the command line,
    the environment and the configuration file. If they are not valid, the errors
    are printed and the program ends with exit status 2.
    """

    # Parse and handle CLI help before printing the banner.
    if _is_help_invocation():
        Settings()

    # Modified "Pagga" font from https://budavariam.github.io/asciiart-text/
    print(f"[cyan]█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀[/]  v{version('heretic-llm')}")
    print(
        "[cyan]█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░[/]  [blue underline]https://heretic-project.org[/]"
    )
    print(
        "[cyan]▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀[/]  [blue underline]https://github.com/Vinay-Umrethe/heretic[/]"
    )
    print()

    _insert_model_option()

    try:
        # The required argument "model" must be provided by the user,
        # either on the command line or in the configuration file.
        settings = Settings()
    except ValidationError as error:
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for error_details in error.errors():
            location = ".".join(map(str, error_details["loc"]))
            # Both can hold text from the configuration, such as a key with square
            # brackets, which must be printed as it is, not as markup.
            print(
                f"[bold]{escape(location)}[/]: [yellow]{escape(error_details['msg'])}[/]"
            )

        print()
        print(
            "Run [bold]heretic --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        raise SystemExit(2) from None
    # A problem with the configuration file itself.
    except ConfigurationError as error:
        exit_with_error(error)

    return settings


def main():
    rich.traceback.install()

    settings = load_settings()

    # Only now that the configuration is valid, import the heavyweight dependencies.
    from .main import main as run_heretic

    run_heretic(settings)
