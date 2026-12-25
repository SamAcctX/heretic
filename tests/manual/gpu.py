# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of the code that only runs on NVIDIA GPUs, which the automated tests
# can't run: they run on the CPU, with the CPU build of PyTorch that the project
# installs. Run them on a Linux machine with at least two NVIDIA GPUs whenever
# tests/test_manual_passes_recorded.py reports that the code they guard has
# changed.
# They need the CUDA build of PyTorch, in an environment of its own, so that
# the project's environment and uv.lock stay as they are:
#
#     UV_PROJECT_ENVIRONMENT=../heretic-cuda uv sync
#     uv pip install --python ../heretic-cuda/bin/python \
#         --index-url https://download.pytorch.org/whl/<build> \
#         --reinstall-package torch --reinstall-package torchvision torch torchvision
#     ../heretic-cuda/bin/python tests/manual/gpu.py
#
# <build> is the CUDA build of PyTorch that suits the driver of the machine,
# as https://pytorch.org/get-started/locally/ names it.
#
# They run Heretic on a tiny model with all GPUs and with the first GPU alone,
# check what it reports about the GPUs, and call the code whose effect its
# output doesn't show. If all tests pass, the pass is recorded in passes.toml,
# which is to be committed with the changed code.

import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import torch
from rich.text import Text

import heretic
from heretic.system import empty_cache
from heretic.utils import print_memory_usage

# The modules below are in the tests folder, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manual_passes import require_checkout, run_and_record
from tiny_model import write_tiny_model

ROOT = Path(__file__).resolve().parent.parent.parent

# The installed console script: these tests run the real CLI in a subprocess.
HERETIC = Path(sysconfig.get_path("scripts")) / "heretic"

GIB = 1024**3

# The CUDA_VISIBLE_DEVICES of each run: none of its own, so that it sees the
# GPUs that these tests see, and the first of them.
VISIBLE = {
    "all": None,
    "first": os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
}

# Writes the reproduce README that an upload would write, with its System section.
README = """\
import optuna
from heretic.config import InitOnlySettings
from heretic.utils import generate_reproduce_readme

print(
    generate_reproduce_readme(
        InitOnlySettings(model="tiny-model"),
        [],
        "checkpoint.jsonl",
        optuna.trial.create_trial(value=0.0, user_attrs={"index": 1, "scores": []}),
        True,
    ),
    end="",
)
"""


def run(arguments: list[str], directory: Path, visible: str | None) -> str:
    """
    Runs a command in a directory, with the given CUDA_VISIBLE_DEVICES
    if it isn't None, and returns its output.
    """

    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("HERETIC_")
    }

    if visible is not None:
        environment["CUDA_VISIBLE_DEVICES"] = visible

    # Keeps Rich from wrapping or coloring the messages checked below.
    environment["COLUMNS"] = "200"
    environment["TTY_COMPATIBLE"] = "0"
    environment["OMP_NUM_THREADS"] = "1"
    environment["HF_HUB_OFFLINE"] = "1"

    result = subprocess.run(
        arguments,
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        timeout=1800,
        check=False,
    )

    if result.returncode != 0:
        raise AssertionError(
            f'{arguments[0]} failed in the run "{directory.name}":\n\n{result.stdout}'
        )

    return result.stdout


def driver_version() -> str:
    """Returns the driver version from the full report of nvidia-smi."""

    report = subprocess.run(
        ["nvidia-smi", "-q"],
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout
    match = re.search(r"^Driver Version\s*: (\S+)\s*$", report, re.MULTILINE)

    if match is None:
        raise RuntimeError(f"nvidia-smi -q reports no driver version:\n\n{report}")

    return match[1]


class GpuTests(unittest.TestCase):
    # The name and the VRAM in GB of each GPU, as CUDA reports them.
    devices: list[tuple[str, float]]
    driver: str
    runs: dict[str, str]
    readmes: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        # A pass is recorded for the code of this checkout, so that code must be
        # what the console script runs, and not another installation of Heretic.
        require_checkout(ROOT, Path(heretic.__path__[0]))

        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError(
                "these tests need NVIDIA GPUs and the CUDA build of PyTorch: "
                "install it as the first lines of tests/manual/gpu.py say"
            )

        count = torch.cuda.device_count()

        if count < 2:
            raise RuntimeError(
                "these tests need at least two NVIDIA GPUs, to run Heretic "
                f"on several GPUs and on one, but CUDA sees {count}"
            )

        cls.devices = [
            (
                torch.cuda.get_device_name(index),
                round(torch.cuda.mem_get_info(index)[1] / GIB, 2),
            )
            for index in range(count)
        ]
        cls.driver = driver_version()

        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)

        def run_both(name: str) -> tuple[str, str]:
            directory = root / name
            directory.mkdir()
            (directory / "config.toml").write_text(config, encoding="utf-8")
            readme = [sys.executable, "-c", README]

            return (
                run([str(HERETIC)], directory, VISIBLE[name]),
                run(readme, directory, VISIBLE[name]),
            )

        with ThreadPoolExecutor() as pool:
            results = dict(zip(VISIBLE, pool.map(run_both, VISIBLE)))

        cls.runs = {name: result[0] for name, result in results.items()}
        cls.readmes = {name: result[1] for name, result in results.items()}

    def visible_devices(self, name: str) -> list[tuple[str, float]]:
        return self.devices if name == "all" else self.devices[:1]

    def test_heretic_reports_the_gpus_it_runs_on(self) -> None:
        for name, output in self.runs.items():
            devices = self.visible_devices(name)
            total = sum(vram for _, vram in devices)
            report = [
                f"Detected {len(devices)} CUDA device(s) ({total:.2f} GB total VRAM)",
                f"CUDA Version: {torch.version.cuda}",
                f"Driver Version: {self.driver}",
                *(
                    f"* CUDA {index}: {device} ({vram:.2f} GB)"
                    for index, (device, vram) in enumerate(devices)
                ),
            ]

            with self.subTest(gpus=name):
                self.assertIn(
                    "\n" + "\n".join(report) + "\n",
                    output,
                    "Heretic must report each GPU it can use with the VRAM that "
                    "CUDA reports, the CUDA version of PyTorch and the driver "
                    "version that nvidia-smi reports",
                )

    def test_heretic_reports_the_memory_used_on_the_gpus(self) -> None:
        for name, output in self.runs.items():
            with self.subTest(gpus=name):
                self.assertRegex(
                    output,
                    re.compile(
                        r"^Resident system RAM: \d+\.\d\d GB\n"
                        r"Allocated GPU VRAM: \d+\.\d\d GB\n"
                        r"Reserved GPU VRAM: \d+\.\d\d GB$",
                        re.MULTILINE,
                    ),
                    "Heretic must report the VRAM allocated and reserved on the "
                    "GPUs after the system RAM",
                )

    def test_the_reproduce_readme_describes_the_gpus(self) -> None:
        for name, readme in self.readmes.items():
            devices = self.visible_devices(name)
            total = sum(vram for _, vram in devices)
            section = [
                f"- **CUDA:** Detected {len(devices)} device(s) ({total:.2f} GB total VRAM)",
                f"  - **CUDA Version:** {torch.version.cuda}",
                f"  - **Driver Version:** {self.driver}",
                "- **Devices:**",
                *(
                    f"  - **CUDA {index}:** {device} ({vram:.2f} GB)"
                    for index, (device, vram) in enumerate(devices)
                ),
            ]

            with self.subTest(gpus=name):
                self.assertIn(
                    "### Accelerators\n\n" + "\n".join(section) + "\n\n",
                    readme,
                    "the System section of the reproduce README must describe "
                    "each GPU as CUDA and nvidia-smi report it",
                )
                self.assertEqual(
                    "> **Heterogeneous GPUs**" in readme,
                    len({device for device, _ in devices}) > 1,
                    "the reproduce README must warn of heterogeneous GPUs "
                    "if, and only if, the GPUs it was made with are not all alike",
                )

    def test_memory_usage_adds_up_every_gpu(self) -> None:
        count = len(self.devices)
        # A different amount on each GPU, and memory that is reserved but no
        # longer allocated, so that each GPU and each of the two figures counts.
        kept = [
            torch.empty((index + 1) * 2**28, dtype=torch.uint8, device=index)
            for index in range(count)
        ]
        freed = [
            torch.empty(2**28, dtype=torch.uint8, device=index)
            for index in range(count)
        ]
        del freed
        allocated = sum(torch.cuda.memory_allocated(index) for index in range(count))
        reserved = sum(torch.cuda.memory_reserved(index) for index in range(count))
        output = StringIO()

        with redirect_stdout(output):
            print_memory_usage()

        del kept

        # Without the colour codes that Heretic's console writes if the suite
        # was started in a terminal.
        self.assertEqual(
            Text.from_ansi(output.getvalue()).plain.splitlines()[1:],
            [
                f"Allocated GPU VRAM: {allocated / GIB:.2f} GB",
                f"Reserved GPU VRAM: {reserved / GIB:.2f} GB",
            ],
            "the VRAM allocated and reserved must be the sums over all GPUs",
        )

    def test_empty_cache_releases_the_memory_cached_on_every_gpu(self) -> None:
        count = len(self.devices)

        for index in range(count):
            # Allocated and freed again at once: PyTorch keeps it cached.
            torch.empty(2**28, dtype=torch.uint8, device=index)

        cached = [torch.cuda.memory_reserved(index) for index in range(count)]
        empty_cache()

        self.assertNotIn(0, cached, "every GPU must have cached memory first")
        self.assertEqual(
            [torch.cuda.memory_reserved(index) for index in range(count)],
            [0] * count,
            "empty_cache must release the memory that PyTorch caches on every GPU",
        )


if __name__ == "__main__":
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    passed = run_and_record(
        ROOT,
        Path(__file__).name,
        GpuTests,
        datetime.now(UTC).date().isoformat(),
        commit,
    )

    if passed:
        print("The pass was recorded in tests/manual/passes.toml. Commit that file.")

    sys.exit(0 if passed else 1)
