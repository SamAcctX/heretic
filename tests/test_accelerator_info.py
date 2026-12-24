# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import os
import platform
import unittest

import optuna
import torch

from heretic.config import InitOnlySettings
from heretic.reproduce import (
    MismatchSeverity,
    check_environment,
    get_accelerator_comparisons,
)
from heretic.system import (
    format_accelerator_info,
    get_accelerator_info,
    get_accelerator_info_dict,
)
from heretic.utils import format_accelerator_markdown, generate_reproduce_readme

# Synthetic data, in the shape get_accelerator_info_dict returns for two CUDA
# devices (made-up device names, driver version and VRAM figures), and what
# get_accelerator_info and the reproduce README show for it.
CUDA = {
    "type": "CUDA",
    "api_name": "CUDA Version",
    "api_version": "9.1",
    "driver_version": "123.45.67",
    "devices": [
        {"name": "Synthetic GPU S5", "vram_gb": 11.47},
        {"name": "Synthetic GPU S5", "vram_gb": 11.47},
    ],
}
CUDA_CONSOLE = (
    "Detected [bold]2[/] CUDA device(s) (22.94 GB total VRAM)\n"
    "CUDA Version: [bold]9.1[/]\n"
    "Driver Version: [bold]123.45.67[/]\n"
    "* CUDA 0: [bold]Synthetic GPU S5[/] (11.47 GB)\n"
    "* CUDA 1: [bold]Synthetic GPU S5[/] (11.47 GB)"
)
CUDA_MARKDOWN = (
    "- **CUDA:** Detected 2 device(s) (22.94 GB total VRAM)\n"
    "  - **CUDA Version:** 9.1\n"
    "  - **Driver Version:** 123.45.67\n"
    "- **Devices:**\n"
    "  - **CUDA 0:** Synthetic GPU S5 (11.47 GB)\n"
    "  - **CUDA 1:** Synthetic GPU S5 (11.47 GB)"
)

# The shapes that the other branches of get_accelerator_info_dict return,
# made from the dict above: without any accelerator; without devices (NPU);
# with an API name but no API version (NPU without a CANN version); without an
# API (XPU, MLU, SDAA, MUSA, MPS); without a driver version (MLU, SDAA, MUSA,
# or no vendor tool); with devices that have no VRAM figure (all but CUDA and ROCm);
# with two different devices, the S5 of the dict above after another made-up S9, so
# that neither the order nor the names are alphabetical.
NO_ACCELERATOR = {"type": None}
WITHOUT_DEVICES = {**CUDA, "devices": []}
WITHOUT_API_VERSION = {**CUDA, "api_version": None}
WITHOUT_API = {**CUDA, "api_name": None, "api_version": None}
WITHOUT_DRIVER = {**CUDA, "driver_version": None}
WITHOUT_VRAM = {**CUDA, "devices": [{"name": d["name"]} for d in CUDA["devices"]]}
MIXED = {
    **CUDA,
    "devices": [
        {"name": "Synthetic GPU S9", "vram_gb": 19.83},
        CUDA["devices"][0],
    ],
}


class ConsoleReportTests(unittest.TestCase):
    def test_cuda_devices_are_reported_as_on_the_real_machine(self) -> None:
        """The console report of two CUDA GPUs must be laid out as heretic prints it on a real machine."""

        self.assertEqual(format_accelerator_info(CUDA, True), CUDA_CONSOLE)

    def test_no_accelerator_is_reported_with_or_without_the_warning(self) -> None:
        """Without an accelerator, the report must say so, warning about speed only when asked to."""

        self.assertEqual(
            format_accelerator_info(NO_ACCELERATOR, True),
            "[bold yellow]No GPU or other accelerator detected. Operations will be slow.[/]",
        )
        self.assertEqual(
            format_accelerator_info(NO_ACCELERATOR, False),
            "[bold yellow]No GPU or other accelerator detected.[/]",
        )

    def test_an_accelerator_without_listed_devices_counts_as_one(self) -> None:
        """An accelerator that lists no devices must be reported as one device, without VRAM or device lines."""

        self.assertEqual(
            format_accelerator_info(WITHOUT_DEVICES, True),
            "Detected [bold]1[/] CUDA device(s)\n"
            "CUDA Version: [bold]9.1[/]\n"
            "Driver Version: [bold]123.45.67[/]",
        )

    def test_the_api_line_needs_a_name_and_a_version(self) -> None:
        """The API line must be left out when the API name or version is missing."""

        without_api_line = CUDA_CONSOLE.replace("CUDA Version: [bold]9.1[/]\n", "")
        self.assertEqual(
            format_accelerator_info(WITHOUT_API_VERSION, True), without_api_line
        )
        self.assertEqual(format_accelerator_info(WITHOUT_API, True), without_api_line)

    def test_a_missing_driver_version_is_reported_as_unknown(self) -> None:
        """A missing driver version must be reported as Unknown."""

        self.assertEqual(
            format_accelerator_info(WITHOUT_DRIVER, True),
            CUDA_CONSOLE.replace("123.45.67", "Unknown"),
        )

    def test_devices_without_a_vram_figure_are_listed_without_vram(self) -> None:
        """Devices without a VRAM figure must be listed without VRAM, and without a total."""

        self.assertEqual(
            format_accelerator_info(WITHOUT_VRAM, True),
            "Detected [bold]2[/] CUDA device(s)\n"
            "CUDA Version: [bold]9.1[/]\n"
            "Driver Version: [bold]123.45.67[/]\n"
            "* CUDA 0: [bold]Synthetic GPU S5[/]\n"
            "* CUDA 1: [bold]Synthetic GPU S5[/]",
        )

    def test_different_devices_are_listed_in_order(self) -> None:
        """Each device must be listed in its place, with its own name and VRAM."""

        self.assertEqual(
            format_accelerator_info(MIXED, True),
            "Detected [bold]2[/] CUDA device(s) (31.30 GB total VRAM)\n"
            "CUDA Version: [bold]9.1[/]\n"
            "Driver Version: [bold]123.45.67[/]\n"
            "* CUDA 0: [bold]Synthetic GPU S9[/] (19.83 GB)\n"
            "* CUDA 1: [bold]Synthetic GPU S5[/] (11.47 GB)",
        )

    def test_the_report_formats_this_machine_as_asked(self) -> None:
        """get_accelerator_info must format this machine's accelerators, with the warning unless asked not to."""

        info = get_accelerator_info_dict()
        self.assertEqual(get_accelerator_info(), format_accelerator_info(info, True))
        self.assertEqual(
            get_accelerator_info(False), format_accelerator_info(info, False)
        )


class MarkdownReportTests(unittest.TestCase):
    def test_cuda_devices_are_reported_as_on_the_real_machine(self) -> None:
        """The README section of two CUDA GPUs must be laid out as heretic writes it on a real machine."""

        self.assertEqual(format_accelerator_markdown(CUDA), CUDA_MARKDOWN)

    def test_no_accelerator_is_reported(self) -> None:
        """Without an accelerator, the README section must say so."""

        self.assertEqual(
            format_accelerator_markdown(NO_ACCELERATOR),
            "**No GPU or other accelerator detected.**",
        )

    def test_an_accelerator_without_listed_devices_is_counted_as_listed(self) -> None:
        """An accelerator that lists no devices must be counted as listed, without VRAM or device lines."""

        self.assertEqual(
            format_accelerator_markdown(WITHOUT_DEVICES),
            "- **CUDA:** Detected 0 device(s)\n"
            "  - **CUDA Version:** 9.1\n"
            "  - **Driver Version:** 123.45.67\n"
            "- **Devices:**",
        )

    def test_the_api_line_needs_a_name_and_a_version(self) -> None:
        """The API line must be left out when the API name or version is missing."""

        without_api_line = CUDA_MARKDOWN.replace("  - **CUDA Version:** 9.1\n", "")
        self.assertEqual(
            format_accelerator_markdown(WITHOUT_API_VERSION), without_api_line
        )
        self.assertEqual(format_accelerator_markdown(WITHOUT_API), without_api_line)

    def test_a_missing_driver_version_is_left_out(self) -> None:
        """A missing driver version must be left out."""

        self.assertEqual(
            format_accelerator_markdown(WITHOUT_DRIVER),
            CUDA_MARKDOWN.replace("  - **Driver Version:** 123.45.67\n", ""),
        )

    def test_devices_without_a_vram_figure_are_listed_without_vram(self) -> None:
        """Devices without a VRAM figure must be listed without VRAM, and without a total."""

        self.assertEqual(
            format_accelerator_markdown(WITHOUT_VRAM),
            "- **CUDA:** Detected 2 device(s)\n"
            "  - **CUDA Version:** 9.1\n"
            "  - **Driver Version:** 123.45.67\n"
            "- **Devices:**\n"
            "  - **CUDA 0:** Synthetic GPU S5\n"
            "  - **CUDA 1:** Synthetic GPU S5",
        )

    def test_different_devices_are_listed_in_order(self) -> None:
        """Each device must be listed in its place, with its own name and VRAM."""

        self.assertEqual(
            format_accelerator_markdown(MIXED),
            "- **CUDA:** Detected 2 device(s) (31.30 GB total VRAM)\n"
            "  - **CUDA Version:** 9.1\n"
            "  - **Driver Version:** 123.45.67\n"
            "- **Devices:**\n"
            "  - **CUDA 0:** Synthetic GPU S9 (19.83 GB)\n"
            "  - **CUDA 1:** Synthetic GPU S5 (11.47 GB)",
        )


TYPE = "Accelerator type"
DEVICES = "Synthetic GPU S5\nSynthetic GPU S5"
HIGH = MismatchSeverity.HIGH
MEDIUM = MismatchSeverity.MEDIUM


class ComparisonTests(unittest.TestCase):
    def test_the_same_type_compares_api_driver_and_devices(self) -> None:
        """With the same type, the API version, the driver and the devices must be compared too."""

        self.assertEqual(
            get_accelerator_comparisons(CUDA, CUDA),
            [
                (TYPE, "CUDA", "CUDA", HIGH),
                ("CUDA Version", "9.1", "9.1", MEDIUM),
                ("Driver version", "123.45.67", "123.45.67", MEDIUM),
                ("Devices", DEVICES, DEVICES, MEDIUM),
            ],
        )

    def test_each_comparison_pairs_this_system_with_the_original(self) -> None:
        """Each comparison must give this system's value first and the original's second."""

        cases = [
            ({**CUDA, "api_version": "9.0"}, 1, ("CUDA Version", "9.1", "9.0")),
            (
                {**CUDA, "driver_version": "122.10.01"},
                2,
                ("Driver version", "123.45.67", "122.10.01"),
            ),
            (
                {**CUDA, "devices": CUDA["devices"][:1]},
                3,
                ("Devices", DEVICES, "Synthetic GPU S5"),
            ),
        ]

        for original, index, expected in cases:
            comparisons = get_accelerator_comparisons(CUDA, original)
            self.assertEqual(len(comparisons), 4, expected[0])
            self.assertEqual(comparisons[index], (*expected, MEDIUM), expected[0])

    def test_the_devices_are_compared_in_order(self) -> None:
        """The same devices in another order must differ, each system's names in its own order."""

        reversed_devices = {**MIXED, "devices": MIXED["devices"][::-1]}
        s9_first = "Synthetic GPU S9\nSynthetic GPU S5"
        s5_first = "Synthetic GPU S5\nSynthetic GPU S9"

        for this, original, expected in [
            (MIXED, reversed_devices, (s9_first, s5_first)),
            (reversed_devices, MIXED, (s5_first, s9_first)),
        ]:
            self.assertEqual(
                get_accelerator_comparisons(this, original)[3],
                ("Devices", *expected, MEDIUM),
            )

    def test_another_type_compares_only_the_type(self) -> None:
        """With different types, only the type must be compared, as a high-severity mismatch."""

        for this, original in [
            (CUDA, {**CUDA, "type": "ROCm"}),
            (CUDA, NO_ACCELERATOR),
            (NO_ACCELERATOR, CUDA),
        ]:
            self.assertEqual(
                get_accelerator_comparisons(this, original),
                [(TYPE, this["type"], original["type"], HIGH)],
            )

    def test_no_accelerator_on_both_systems_compares_only_the_type(self) -> None:
        """Without an accelerator on either system, only the type must be compared."""

        self.assertEqual(
            get_accelerator_comparisons(NO_ACCELERATOR, NO_ACCELERATOR),
            [(TYPE, None, None, HIGH)],
        )


class CallerTests(unittest.TestCase):
    """The two callers that pass this machine's accelerators to the functions above."""

    def test_the_readme_reports_this_machines_accelerators(self) -> None:
        """The reproduce README must report this machine's accelerators in its Accelerators section."""

        readme = generate_reproduce_readme(
            InitOnlySettings(model="fixture/model"),
            [],
            "checkpoint.jsonl",
            optuna.trial.create_trial(value=0.0, user_attrs={"index": 1, "scores": []}),
            True,
        )

        self.assertIn(
            "### Accelerators\n\n"
            + format_accelerator_markdown(get_accelerator_info_dict())
            + "\n\n## Environment",
            readme,
        )

    def test_the_environment_check_compares_this_machine_with_the_original(
        self,
    ) -> None:
        """The environment check must list this machine's accelerator type, then the original system's."""

        reproduction_information = {
            "system": {
                "python": {"version": platform.python_version()},
                "os": {"platform": platform.platform()},
                "cpu": {"brand": "Fixture CPU"},
                # Another vendor's shape, with a type that no machine has.
                "accelerators": {
                    **WITHOUT_API,
                    "type": "FIXTURE",
                    "devices": [{"name": "Fixture device"}],
                },
            },
            "environment": {
                "requirements": {},
                "heretic": {"version": "2.1.0", "metadata": {"type": "pypi"}},
                "pytorch_version": torch.__version__,
            },
        }
        output = io.StringIO()
        # Wide enough for every table row to stay on one line, whatever the terminal.
        columns = os.environ.get("COLUMNS")
        os.environ["COLUMNS"] = "500"

        try:
            with contextlib.redirect_stdout(output):
                check_environment(
                    InitOnlySettings(model="fixture/model", ignore_mismatches=True),
                    reproduction_information,
                )
        finally:
            if columns is None:
                os.environ.pop("COLUMNS")
            else:
                os.environ["COLUMNS"] = columns

        rows = [
            [cell.strip() for cell in line.split("│")[1:-1]]
            for line in output.getvalue().splitlines()
            if "Accelerator type" in line
        ]
        this_type = get_accelerator_info_dict()["type"] or ""
        self.assertEqual(rows, [["Accelerator type", this_type, "FIXTURE", "high"]])


if __name__ == "__main__":
    unittest.main()
