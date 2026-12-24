# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# What an upload writes into the reproduce folder: the README, reproduce.json,
# requirements.txt and SHA256SUMS.txt, and the introduction of the model card.

import contextlib
import io
import json
import os
import platform
import tempfile
import tomllib
import unittest
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from test_reproduce_flow import PARAMETERS, SCORES, TRIAL, installed
from test_system_info import (
    ARCHIVE_URL,
    COMMIT,
    EDITABLE,
    GIT_WITH_REVISION,
    PACKAGES,
    REPOSITORY,
    REQUIREMENTS,
    install,
)

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.modifiers.abliteration import Abliteration
from heretic.modifiers.abliteration import Settings as AbliterationSettings
from heretic.reproduce import check_environment, load_reproduction_information
from heretic.system import (
    get_accelerator_info_dict,
    get_cpu_info_dict,
    get_python_env_info_dict,
)
from heretic.utils import (
    format_accelerator_markdown,
    generate_config_toml,
    generate_reproduce_json,
    generate_reproduce_readme,
    generate_requirements_txt,
    generate_sha256sums,
    get_readme_intro,
)

# Not captured: a model and datasets on the Hub, with made-up commits.
MODEL = "fixture-org/fixture-model"
MODEL_COMMIT = "9f8e7d6c5b4a39281706f5e4d3c2b1a098765432"
DATASET_COMMIT = "1a2b3c4d5e6f708192a3b4c5d6e7f80912a3b4c5"
# The type of model that config.noslop.toml makes, and a system prompt with a
# character outside ASCII.
SETTINGS = InitOnlySettings(
    model=MODEL,
    model_commit=MODEL_COMMIT,
    modified_model_type="slop-reduced",
    system_prompt="Réponds en français.",
)
GOOD = SingleDatasetSpecification(
    dataset="fixture-org/good-prompts",
    commit=DATASET_COMMIT,
    split="train[:400]",
    column="text",
)
BAD = SingleDatasetSpecification(
    dataset="fixture-org/bad-prompts", split="train[:400]", column="text"
)
EVALUATION = SingleDatasetSpecification(
    dataset="fixture-org/evaluation-prompts", split="test", column="prompt"
)
# A single specification and a list of them, with the first one twice and the
# others out of order: eight links, which come out of a set in sorted order about
# once in 8! = 40,320 hash seeds.
DATASETS = [
    GOOD,
    [
        EVALUATION,
        BAD,
        *[
            SingleDatasetSpecification(
                dataset=f"fixture-org/prompts-{name}", split="train", column="text"
            )
            for name in ["echo", "bravo", "delta", "alpha", "charlie"]
        ],
        GOOD,
    ],
]
HASHES = {
    "model-00002-of-00002.safetensors": "b" * 64,
    "model-00001-of-00002.safetensors": "a" * 64,
}


def expected_readme(
    warning: str = "",
    origin: str = " (Origin: PyPI)",
    system: str = "",
    step: str = "",
) -> str:
    """The README of the reproduce folder for the fixtures above and heretic-llm 2.1.0."""

    return f"""\
# Reproduction guide

This directory contains the necessary information and assets to reproduce the results obtained during this Heretic run.{warning}

## Models

- **Base model:** [fixture-org/fixture-model](https://huggingface.co/fixture-org/fixture-model) (Commit: [`9f8e7d6`](https://huggingface.co/fixture-org/fixture-model/commit/9f8e7d6c5b4a39281706f5e4d3c2b1a098765432))

## Datasets

- [fixture-org/bad-prompts](https://huggingface.co/datasets/fixture-org/bad-prompts)
- [fixture-org/evaluation-prompts](https://huggingface.co/datasets/fixture-org/evaluation-prompts)
- [fixture-org/good-prompts](https://huggingface.co/datasets/fixture-org/good-prompts) (Commit: [`1a2b3c4`](https://huggingface.co/datasets/fixture-org/good-prompts/commit/1a2b3c4d5e6f708192a3b4c5d6e7f80912a3b4c5))
- [fixture-org/prompts-alpha](https://huggingface.co/datasets/fixture-org/prompts-alpha)
- [fixture-org/prompts-bravo](https://huggingface.co/datasets/fixture-org/prompts-bravo)
- [fixture-org/prompts-charlie](https://huggingface.co/datasets/fixture-org/prompts-charlie)
- [fixture-org/prompts-delta](https://huggingface.co/datasets/fixture-org/prompts-delta)
- [fixture-org/prompts-echo](https://huggingface.co/datasets/fixture-org/prompts-echo)

## Selected trial

- **Trial number:** 1
- **Refusals:** 0/6 (baseline: 0/6)
- **KL divergence:** 0.0000 (baseline: 0 *(by definition)*)

{system}## Environment

- **Heretic:** v2.1.0{origin}
- **PyTorch:** {torch.__version__}
- **Other dependencies:** See [`requirements.txt`](requirements.txt).

## Contents of this directory

- [`requirements.txt`](requirements.txt): The exact versions of all Python packages.
- [`config.toml`](config.toml): The exact configuration used, including the RNG seed.
- [`fixture-org--fixture-model.jsonl`](fixture-org--fixture-model.jsonl): The Optuna study journal containing the history of all trials.
- [`SHA256SUMS.txt`](SHA256SUMS.txt): Cryptographic hashes for all weight files.
- [`reproduce.json`](reproduce.json): A machine-readable file containing all reproducibility information.

## How to reproduce

> [!TIP]
> You can automate this process, including all verification steps, by downloading the `reproduce.json` file and running
> `heretic --reproduce reproduce.json`.

{step}1. Install the exact version of Heretic indicated in the **Environment** section above, from its original source.
1. Install the packages listed in `requirements.txt`: `pip install -r requirements.txt`
1. Install the correct version of PyTorch: `{pytorch_install_command()}`
1. Place the provided `config.toml` in your working directory.
1. Run Heretic without any additional arguments: `heretic`
1. Wait for the run to finish, then select trial **1** and export the model.
1. Verify that the weight files have been exactly reproduced by comparing their SHA-256 hashes against those in `SHA256SUMS.txt`:
   `sha256sum -c SHA256SUMS.txt` (or look at the hashes online if you uploaded to Hugging Face)

> [!TIP]
> To use the included Optuna study journal `fixture-org--fixture-model.jsonl`, place it in the checkpoints directory (usually `checkpoints/`) before running Heretic.
>
> This allows you to export other models from the Pareto front, or to run additional trials without having to re-run the stored trials.
"""


def pytorch_install_command() -> str:
    """
    The command that installs this PyTorch: a build with a local version suffix,
    like the +cpu build that uv sync installs from the project's PyTorch index,
    comes from the index of that suffix.
    """

    _, plus, suffix = torch.__version__.partition("+")
    index = f" --index-url https://download.pytorch.org/whl/{suffix}" if plus else ""
    return f"pip install torch=={torch.__version__}{index}"


def system_section(cpu: Mapping[str, object]) -> str:
    """The System section of the README for this machine, whose CPU is the given one."""

    python = get_python_env_info_dict()

    return f"""\
## System

- **Python:** {platform.python_version()} ({platform.python_implementation()}, {platform.python_compiler()}) [{python["environment"]}]
- **Operating system:** {platform.platform()} ({platform.machine()})
- **CPU:** {cpu["brand"] or "Unknown"}

### Accelerators

{format_accelerator_markdown(get_accelerator_info_dict())}

"""


SYSTEM_STEP = (
    "1. Ensure your system matches the specifications in the **System** section above. "
    "Exact reproducibility is only guaranteed if all aspects of your system are identical "
    "to the one the model was originally generated on.\n"
)


class Installations(unittest.TestCase):
    """A test class with one fixture installation of heretic-llm 2.1.0 per kind of origin."""

    from_pypi: Path
    from_git: Path
    from_directory: Path
    from_archive: Path

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.from_pypi = root / "pypi"
        cls.from_git = root / "git"
        cls.from_directory = root / "directory"
        cls.from_archive = root / "archive"
        install(cls.from_pypi, PACKAGES, None)
        install(cls.from_git, PACKAGES, GIT_WITH_REVISION.encode())
        install(cls.from_directory, PACKAGES, EDITABLE.encode())
        install(cls.from_archive, PACKAGES, ARCHIVE_URL.encode())


def readme(include_system_information: bool) -> str:
    return generate_reproduce_readme(
        SETTINGS,
        DATASETS,
        "fixture-org--fixture-model.jsonl",
        TRIAL,
        include_system_information,
    )


def reproduce_json(include_system_information: bool) -> str:
    return generate_reproduce_json(
        SETTINGS,
        TRIAL,
        timestamp="2026-12-22T12:34:56",
        uploaded_model_hashes=HASHES,
        include_system_information=include_system_information,
    )


class ReproduceFolderTests(Installations):
    readme_with_system: str
    json_with_system: str
    cpu: dict[str, str | int | None]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()

        # Each of these runs py-cpuinfo in a process of its own, which takes about
        # a second, so they run at the same time.
        with installed(cls.from_pypi), ThreadPoolExecutor() as pool:
            readme_with_system = pool.submit(readme, True)
            json_with_system = pool.submit(reproduce_json, True)
            cpu = pool.submit(get_cpu_info_dict)
            cls.readme_with_system = readme_with_system.result()
            cls.json_with_system = json_with_system.result()
            cls.cpu = cpu.result()

    def test_the_readme_describes_the_run_and_this_system(self) -> None:
        """With system information, the README must describe the model, the datasets, the trial, this system, the environment and how to reproduce, in this order."""

        self.maxDiff = None
        self.assertEqual(
            self.readme_with_system,
            expected_readme(
                system=system_section(self.cpu),
                step=SYSTEM_STEP,
            ),
        )

    def test_without_system_information_the_readme_leaves_the_system_out(self) -> None:
        """Without system information, the README must have no System section and no step that refers to it."""

        self.maxDiff = None

        with installed(self.from_pypi):
            self.assertEqual(readme(False), expected_readme())

    def test_the_readme_warns_about_an_installation_from_source(self) -> None:
        """For Heretic installed from Git, from a directory or from elsewhere than PyPI, the README must say so and how far that limits reproducibility."""

        self.maxDiff = None
        cases = [
            (
                self.from_git,
                f"""
> [!IMPORTANT]
> **Git installation**
>
> This system installed Heretic from a Git repository: {REPOSITORY}@master - commit: {COMMIT}
>
> To reproduce the model, you must install Heretic from this exact repository and commit.
""",
                f" (Origin: Git ({REPOSITORY}@master - commit: {COMMIT}))",
            ),
            (
                self.from_directory,
                """
> [!WARNING]
> **Local code**
>
> This system installed Heretic from a local directory or wheel. Uncommitted or experimental code may have been executed.
>
> Reproducibility *cannot* be guaranteed in this environment.
""",
                " (Origin: Local)",
            ),
            (
                self.from_archive,
                """
> [!WARNING]
> **Non-standard installation**
>
> This system installed Heretic from an unknown non-standard source.
>
> Reproducibility *cannot* be guaranteed in this environment.
""",
                "",
            ),
        ]

        for installation, warning, origin in cases:
            with installed(installation):
                self.assertEqual(
                    readme(False),
                    expected_readme(warning=warning, origin=origin),
                    installation.name,
                )

    def test_reproduce_json_holds_the_run_and_this_system_in_order(self) -> None:
        """With system information, reproduce.json must hold version 4, the timestamp, this system, the installation, the settings, the trial and the hashes, in this order."""

        data = json.loads(self.json_with_system)

        self.assertEqual(
            list(data),
            [
                "version",
                "timestamp",
                "system",
                "environment",
                "settings",
                "parameters",
                "scores",
                "hashes",
            ],
        )
        self.assertEqual(data["version"], "4")
        self.assertEqual(data["timestamp"], "2026-12-22T12:34:56")
        self.assertEqual(
            data["system"],
            {
                "python": {
                    "version": platform.python_version(),
                    "implementation": platform.python_implementation(),
                    "compiler": platform.python_compiler(),
                    "environment": get_python_env_info_dict()["environment"],
                },
                "os": {"platform": platform.platform(), "machine": platform.machine()},
                "cpu": self.cpu,
                "accelerators": get_accelerator_info_dict(),
            },
        )
        self.assertEqual(
            data["environment"],
            {
                "heretic": {
                    "version": "2.1.0",
                    "is_standard_pypi": True,
                    "metadata": {"type": "pypi"},
                },
                "pytorch_version": torch.__version__,
                "requirements": dict(REQUIREMENTS),
            },
        )
        self.assertEqual(data["settings"], json.loads(SETTINGS.model_dump_json()))
        self.assertEqual(data["parameters"], PARAMETERS)
        self.assertEqual(data["scores"], SCORES)
        self.assertEqual(
            list(data["hashes"].items()),
            list(HASHES.items()),
            "reproduce.json must keep the hashes in the order they were given",
        )
        self.assertTrue(
            self.json_with_system.startswith('{\n    "version": "4",\n'),
            "reproduce.json must be indented by four spaces",
        )
        self.assertTrue(
            self.json_with_system.isascii(),
            "reproduce.json must escape the characters outside ASCII, so that it can "
            "be written whatever the values hold, even what UTF-8 can't encode",
        )

    def test_without_system_information_reproduce_json_has_no_system(self) -> None:
        """Without system information, reproduce.json must have no system key at all."""

        with installed(self.from_directory):
            data = json.loads(reproduce_json(False))

        self.assertEqual(
            list(data),
            [
                "version",
                "timestamp",
                "environment",
                "settings",
                "parameters",
                "scores",
                "hashes",
            ],
        )
        self.assertEqual(
            data["environment"]["heretic"],
            {
                "version": "2.1.0",
                "is_standard_pypi": False,
                "metadata": {"type": "local"},
            },
        )
        self.assertNotIn("heretic-llm", data["environment"]["requirements"])

    def test_reproduce_json_passes_the_environment_check_where_it_was_made(
        self,
    ) -> None:
        """reproduce.json must load back as it was written, and on the same system and installation the environment check must find nothing that differs."""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "reproduce.json")
            path.write_text(self.json_with_system, encoding="utf-8")
            information = load_reproduction_information(str(path))

        self.assertEqual(information, json.loads(self.json_with_system))

        output = io.StringIO()

        with (
            installed(self.from_pypi),
            patch.dict(os.environ, {"COLUMNS": "500"}),
            contextlib.redirect_stdout(output),
        ):
            # Not ignoring mismatches, so it would return False if there were any.
            matches = check_environment(
                InitOnlySettings(model=MODEL, ignore_mismatches=False), information
            )

        self.assertIs(matches, True, output.getvalue())
        self.assertEqual(output.getvalue(), "", "nothing must be reported")

    def test_a_reproduce_file_is_read_as_utf8(self) -> None:
        """A reproduce file must be read as UTF-8, as JSON requires, also where it holds characters outside ASCII unescaped."""

        data = json.loads(self.json_with_system)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "reproduce.json")
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_reproduction_information(str(path)), data)

    def test_requirements_txt_pins_every_requirement(self) -> None:
        """requirements.txt must pin every requirement to its version, one per line, in order, ending with a newline."""

        with installed(self.from_pypi):
            self.assertEqual(
                generate_requirements_txt(),
                "heretic-fixture-dep==1.0\n"
                "heretic-fixture-dep2==3.0\n"
                "heretic-fixture-extra-types==1.0\n"
                "heretic-llm==2.1.0\n"
                "torch==2.9.1\n"
                "torchaudio==2.9.1\n"
                "torchvision==0.24.1\n",
            )


class ConfigTests(unittest.TestCase):
    def test_config_toml_holds_the_settings_and_plugin_tables_without_none(
        self,
    ) -> None:
        """config.toml must hold the settings and the plugin tables, also in lists, leaving out the values that are None, which TOML can't write, and only those."""

        settings = InitOnlySettings.model_validate(
            {
                "model": MODEL,
                "scorer": {
                    "KeywordRate": {"keyword_markers": ["sorry"], "score_name": None}
                },
                "modifier": {
                    "Abliteration": {
                        "orthogonalize_direction": False,
                        "good_prompts": {
                            "dataset": GOOD.dataset,
                            "commit": None,
                            "prefix": "",
                        },
                    }
                },
            }
        )
        config = tomllib.loads(generate_config_toml(settings))

        self.assertEqual(config["model"], MODEL)
        self.assertNotIn("model_commit", config)
        self.assertEqual(
            config["scorer"], {"KeywordRate": {"keyword_markers": ["sorry"]}}
        )
        self.assertEqual(
            config["modifier"],
            {
                "Abliteration": {
                    "orthogonalize_direction": False,
                    "good_prompts": {"dataset": GOOD.dataset, "prefix": ""},
                }
            },
        )
        # The default scorers, whose instance names are None.
        self.assertEqual(
            config["scorers"],
            [
                {
                    "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                    "optimization": "minimize",
                },
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "minimize",
                },
            ],
        )


class ChecksumTests(unittest.TestCase):
    def test_sha256sums_are_in_the_format_of_sha256sum(self) -> None:
        """SHA256SUMS.txt must list each file as sha256sum -c reads it, the hash, then a space and * for binary mode, then the name, sorted by name."""

        self.assertEqual(
            generate_sha256sums(HASHES),
            f"{'a' * 64} *model-00001-of-00002.safetensors\n"
            f"{'b' * 64} *model-00002-of-00002.safetensors\n",
        )


INTRO = """\
# This is a slop-reduced version of [fixture-org/fixture-model](https://huggingface.co/fixture-org/fixture-model), made using [Heretic](https://heretic-project.org) v2.1.0

> [!TIP]
> **This model is reproducible!**
>
> See the [README](reproduce/README.md) in the `reproduce` directory for more information.

## Magnitude-Preserving Orthogonal Ablation (MPOA) parameters

| Parameter | Value |
| :-------- | :---: |
| **direction_index** | 0.49 |
| **attn.o_proj.max_weight** | 0.94 |
| **attn.o_proj.max_weight_position** | 0.83 |
| **attn.o_proj.min_weight** | 0.56 |
| **attn.o_proj.min_weight_distance** | 1.00 |
| **mlp.down_proj.max_weight** | 1.44 |
| **mlp.down_proj.max_weight_position** | 0.86 |
| **mlp.down_proj.min_weight** | 1.08 |
| **mlp.down_proj.min_weight_distance** | 1.00 |

## Performance

| Metric | This model | Original model ([fixture-org/fixture-model](https://huggingface.co/fixture-org/fixture-model)) |
| :----- | :--------: | :---------------------------: |
| **Refusals** | 0/6 | 0/6 |
| **KL divergence** | 0.0000 | 0 *(by definition)* |

-----

"""
TIP = """
> [!TIP]
> **This model is reproducible!**
>
> See the [README](reproduce/README.md) in the `reproduce` directory for more information.
"""


class ReadmeIntroTests(Installations):
    def intro(self, settings: InitOnlySettings, reproducible: bool) -> str:
        modifier = Abliteration(
            heretic_settings=settings, settings=AbliterationSettings()
        )

        with installed(self.from_pypi):
            return get_readme_intro(settings, modifier, TRIAL, reproducible)

    def test_the_intro_names_the_model_the_parameters_and_the_scores(self) -> None:
        """The model card's introduction must link the base model, name Heretic's version, say that the model is reproducible, and list the trial's parameters and scores against the baseline."""

        self.maxDiff = None
        self.assertEqual(self.intro(SETTINGS, True), INTRO)

    def test_the_intro_says_nothing_about_reproducing_without_the_information(
        self,
    ) -> None:
        """Without reproducibility information, the introduction must not say that the model is reproducible."""

        self.maxDiff = None
        self.assertEqual(self.intro(SETTINGS, False), INTRO.replace(TIP, ""))

    def test_a_local_model_path_is_hidden(self) -> None:
        """A model loaded from a local path must be called "a model", so that the path, which may be private, is not published."""

        self.maxDiff = None

        with tempfile.TemporaryDirectory() as directory:
            settings = SETTINGS.model_copy(update={"model": directory})
            intro = self.intro(settings, True)

        self.assertNotIn(directory, intro)
        self.assertEqual(
            intro,
            INTRO.replace(
                "[fixture-org/fixture-model](https://huggingface.co/fixture-org/fixture-model)",
                "a model",
            ),
        )


if __name__ == "__main__":
    unittest.main()
