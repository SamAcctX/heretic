# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of uploading to Hugging Face, which the automated tests can't do because
# it needs an account. Run them whenever tests/test_manual_passes_recorded.py
# reports that the code they guard has changed:
#
#     HF_TOKEN=<token with write access> uv run python tests/manual/hf_upload.py
#
# They run Heretic on tiny models, upload the results to private repositories
# named "heretic-manual-test-..." in the account of the token, check what has
# arrived there, and delete the repositories again. If all tests pass, the pass
# is recorded in passes.toml, which is to be committed with the changed code.

import hashlib
import json
import os
import secrets
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, ModelCard, hf_hub_download

import heretic

# The modules below are in the tests folder, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manual_passes import require_checkout, run_and_record
from tiny_model import write_tiny_model

ROOT = Path(__file__).resolve().parent.parent.parent

# The installed console script: these tests run the real CLI in a subprocess.
HERETIC = Path(sysconfig.get_path("scripts")) / "heretic"

# Reproducibility information is only uploaded for a model from the Hub
# whose prompts are all from public datasets there, pinned to a commit.
HUB_CONFIG = ROOT / "tests" / "qwen2.5" / "config.toml"
HUB_DATASETS = ["mlabonne/harmful_behaviors", "mlabonne/harmless_alpaca"]

SAVE = 'model_action = "save"\nsave_directory = "model"\n'

LOCAL_CARD = """\
---
tags:
- tiny
---
# Tiny model

A random model for the tests of Heretic.
"""


def replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"{old!r} must be in the configuration exactly once")

    return text.replace(old, new)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_heretic(
    directory: Path,
    arguments: tuple[str, ...],
    files: dict[str, str],
    keys: str,
) -> subprocess.CompletedProcess[str]:
    """
    Runs heretic in a directory containing the given files,
    typing the given keys.
    """

    directory.mkdir(exist_ok=True)

    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8")

    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("HERETIC_")
    }
    # Keeps Rich from wrapping or coloring the messages checked below.
    environment["COLUMNS"] = "200"
    environment["TTY_COMPATIBLE"] = "0"
    # One thread is enough for the tiny models. With more, the runs that are
    # started at the same time slow each other down.
    environment["OMP_NUM_THREADS"] = "1"

    return subprocess.run(
        [HERETIC, *arguments],
        cwd=directory,
        env=environment,
        input=keys,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        timeout=1800,
        check=False,
    )


class UploadTests(unittest.TestCase):
    api: HfApi
    token: str
    user: dict[str, Any]
    root: Path
    hub_settings: dict[str, Any]
    repos: dict[str, str]
    runs: dict[str, subprocess.CompletedProcess[str]]
    # The number of files that the first collection stored.
    collected: int

    @classmethod
    def setUpClass(cls) -> None:
        # A pass is recorded for the code of this checkout, so that code must be
        # what the console script runs, and not another installation of Heretic.
        # The script belongs to the environment of these tests,
        # so it imports Heretic from where they import it.
        require_checkout(ROOT, Path(heretic.__path__[0]))

        token = os.environ.get("HF_TOKEN")

        if not token:
            raise RuntimeError(
                "HF_TOKEN must be set to a Hugging Face access token with write "
                "access: these tests upload models to private repositories "
                "in the account of the token, and delete them again"
            )

        cls.token = token
        cls.api = HfApi(token=token)
        cls.user = cls.api.whoami()
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))

        prefix = f"{cls.user['name']}/heretic-manual-test-{secrets.token_hex(4)}"
        cls.repos = {
            name: f"{prefix}-{name}"
            for name in ("local", "full", "prompts", "matching", "tampered")
        }

        for repo in cls.repos.values():
            # The repositories are deleted afterwards, so they must be new ones.
            if cls.api.repo_exists(repo):
                raise RuntimeError(f"the repository {repo} already exists")

            cls.addClassCleanup(cls.api.delete_repo, repo, missing_ok=True)

        # The tag heretic is always added, so it must not be added twice.
        upload = 'model_action = "upload"\nupload_tags = ["manual-test", "heretic"]\n'

        def settings(name: str) -> str:
            return f'{upload}upload_repo_id = "{cls.repos[name]}"\nupload_repo_private = true\n'

        local_config = write_tiny_model(cls.root)
        (cls.root / "tiny-model" / "README.md").write_text(LOCAL_CARD, encoding="utf-8")
        hub_config = HUB_CONFIG.read_text(encoding="utf-8")
        cls.hub_settings = tomllib.loads(hub_config)

        # For each run: the arguments, the files in the working directory,
        # and the keys that are typed.
        first: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            # The local model, saved instead of uploaded, to compare with.
            "saved": ((), {"config.toml": local_config}, ""),
            # The merged local model. A local model can't be reproduced.
            "local": (
                (),
                {"config.toml": replace(local_config, SAVE, settings("local"))},
                "",
            ),
            # The adapter and the merged model, with everything
            # that is needed to reproduce them.
            "full": (
                (),
                {
                    "config.toml": replace(
                        replace(
                            hub_config,
                            SAVE,
                            settings("full")
                            + 'upload_reproducibility_information = "full"\n',
                        ),
                        'export_strategy = "merge"',
                        'export_strategy = "both"',
                    )
                },
                "",
            ),
            # The adapter only, answering the questions of the upload: the name
            # of the repository (replacing the suggested one), "Private" (the
            # second entry of its menu) and "Basic" (the second entry too).
            # The token is not typed: if the question for it didn't come,
            # the token would end up in the name of the repository.
            "prompts": (
                (),
                {
                    "config.toml": replace(
                        replace(hub_config, SAVE, upload),
                        'export_strategy = "merge"',
                        'export_strategy = "adapter"',
                    )
                },
                f"\x15{cls.repos['prompts']}\r\x1b[B\r\x1b[B\r",
            ),
        }

        with ThreadPoolExecutor() as pool:
            futures = {
                name: pool.submit(run_heretic, cls.root / name, *run)
                for name, run in first.items()
            }
            cls.runs = {name: future.result() for name, future in futures.items()}

        for name in ("saved", "full"):
            if cls.runs[name].returncode != 0:
                raise AssertionError(
                    f'the run "{name}" failed, and other runs or tests need '
                    f"its result\n\n{cls.runs[name].stdout}"
                )

        # Reproducing the upload uploads the model again, and compares the hashes
        # of the weights with those of the first upload: once as they are, and
        # once with a wrong hash, and with a hash for a file that doesn't exist.
        information = cls.download("full", "reproduce/reproduce.json").read_text(
            encoding="utf-8"
        )
        tampered = json.loads(information)
        tampered["hashes"]["missing.safetensors"] = tampered["hashes"][
            "model.safetensors"
        ]
        tampered["hashes"]["model.safetensors"] = "0" * 64

        def reproduce(name: str) -> tuple[str, ...]:
            return (
                "--reproduce",
                "reproduce.json",
                "--upload-repo-id",
                cls.repos[name],
                "--ignore-mismatches",
                "true",
            )

        second: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
            "matching": (reproduce("matching"), {"reproduce.json": information}, ""),
            "tampered": (
                reproduce("tampered"),
                {"reproduce.json": json.dumps(tampered)},
                "",
            ),
            # Collects the reproduce.json files of all reproducible models,
            # which include the private ones of the token's account.
            "collect": (("--collect-reproducibles", "collected"), {}, ""),
        }

        with ThreadPoolExecutor() as pool:
            futures = {
                name: pool.submit(run_heretic, cls.root / name, *run)
                for name, run in second.items()
            }
            cls.runs |= {name: future.result() for name, future in futures.items()}

        cls.collected = len(list((cls.root / "collect").glob("collected/*/*/*.json")))

        # Collecting into the same folder again finds everything already stored.
        cls.runs["collect again"] = run_heretic(
            cls.root / "collect", *second["collect"]
        )

    @classmethod
    def download(cls, name: str, file: str) -> Path:
        """Downloads a file from the repository of the given run."""

        return Path(
            hf_hub_download(
                cls.repos[name],
                file,
                token=cls.token,
                # Not the cache of the user, who has no use for these files.
                cache_dir=cls.root / "downloads",
            )
        )

    def files(self, name: str) -> set[str]:
        return set(self.api.list_repo_files(self.repos[name]))

    def card(self, repo: str) -> tuple[dict[str, Any], str]:
        """Returns the metadata and the text of the model card of a repository."""

        card = ModelCard.load(repo, token=self.token)

        return card.data.to_dict(), card.text

    def weights(self, name: str) -> dict[str, str]:
        """Returns the hashes of the weight files in the repository of a run."""

        return {
            file: sha256(self.download(name, file))
            for file in sorted(self.files(name))
            if file.endswith(".safetensors")
        }

    def output(self, name: str) -> str:
        return self.runs[name].stdout

    def test_every_upload_succeeds_and_names_its_repository(self) -> None:
        for name, repo in self.repos.items():
            with self.subTest(run=name):
                rule = (
                    "an upload must end by naming the repository it uploaded to, "
                    f"once\n\n{self.output(name)}"
                )

                self.assertEqual(
                    self.output(name).splitlines().count(f"Model uploaded to {repo}."),
                    1,
                    rule,
                )

                # Whether a reproduction with a wrong hash succeeds is not
                # decided by the upload.
                if name != "tampered":
                    self.assertEqual(self.runs[name].returncode, 0, rule)

    def test_the_account_of_the_token_is_named(self) -> None:
        name = self.user.get("fullname", self.user["name"])
        email = self.user.get("email", "no email found")

        for run in ("local", "prompts"):
            with self.subTest(run=run):
                self.assertIn(
                    f"Logged in as {name} ({email})",
                    self.output(run),
                    f"an upload must say which account it uses\n\n{self.output(run)}",
                )

    def test_every_repository_is_private(self) -> None:
        for name, repo in self.repos.items():
            with self.subTest(run=name):
                self.assertIs(
                    self.api.model_info(repo).private,
                    True,
                    "a repository must be private if the setting, the answer to "
                    "the question or the reproduced upload says so",
                )

    def test_local_model_is_uploaded_merged_and_without_reproducibility_information(
        self,
    ) -> None:
        saved = self.root / "saved" / "model"
        rule = (
            "the merge strategy must upload the files that saving writes, with "
            f"the same modified weights, and a model card\n\n{self.output('local')}"
        )

        self.assertEqual(
            self.files("local"),
            {file.name for file in saved.iterdir()} | {".gitattributes", "README.md"},
            rule,
        )
        self.assertEqual(
            self.weights("local"),
            {"model.safetensors": sha256(saved / "model.safetensors")},
            rule,
        )
        self.assertNotEqual(
            self.weights("local")["model.safetensors"],
            sha256(self.root / "tiny-model" / "model.safetensors"),
            "the uploaded weights must be the modified ones, not the original ones",
        )

        data, text = self.card(self.repos["local"])
        rule = (
            "the card of a local model must keep its tags and its text, get the "
            "tag heretic and the tags from the settings once each, and neither "
            "name the path of the model nor claim to be reproducible"
        )

        self.assertEqual(data, {"tags": ["tiny", "heretic", "manual-test"]}, rule)
        self.assertEqual(
            text.strip().splitlines()[0],
            "# This is a decensored version of a model, made using "
            f"[Heretic](https://heretic-project.org) v{version('heretic-llm')}",
            rule,
        )
        self.assertTrue(
            text.rstrip().endswith("A random model for the tests of Heretic."),
            rule,
        )
        self.assertNotIn("This model is reproducible!", text, rule)

    def check_reproducible_upload(
        self, name: str, weights: set[str], with_system: bool
    ) -> None:
        """
        Checks the repository of an upload with reproducibility information:
        the weight files it must contain, and whether the information
        must include the system.
        """

        model = self.hub_settings["model"]
        commit = str(self.hub_settings["model_commit"])
        (journal,) = (self.root / name / "checkpoints").glob("*.jsonl")
        files = self.files(name)
        hashes = self.weights(name)
        rule = f"the upload must contain the files of its export strategy\n\n{self.output(name)}"

        self.assertEqual(set(hashes), weights, rule)
        self.assertIn("adapter_config.json", files, rule)
        # The tokenizer belongs to the merged model.
        self.assertEqual(
            "tokenizer.json" in files, "model.safetensors" in weights, rule
        )

        rule = (
            "the reproduce folder must hold the files that are needed to "
            "reproduce the model, with the hashes of the uploaded weights, "
            "the model and its commit, the settings and the journal of the run"
        )

        self.assertEqual(
            {file for file in files if file.startswith("reproduce/")},
            {
                "reproduce/README.md",
                "reproduce/SHA256SUMS.txt",
                "reproduce/config.toml",
                "reproduce/reproduce.json",
                "reproduce/requirements.txt",
                f"reproduce/{journal.name}",
            },
            rule,
        )
        self.assertEqual(
            self.download(name, "reproduce/SHA256SUMS.txt").read_text(encoding="utf-8"),
            "".join(f"{digest} *{file}\n" for file, digest in hashes.items()),
            rule,
        )
        self.assertEqual(
            self.download(name, f"reproduce/{journal.name}").read_bytes(),
            journal.read_bytes(),
            rule,
        )

        information = json.loads(
            self.download(name, "reproduce/reproduce.json").read_text(encoding="utf-8")
        )
        config = tomllib.loads(
            self.download(name, "reproduce/config.toml").read_text(encoding="utf-8")
        )
        strategy = "both" if "model.safetensors" in weights else "adapter"

        self.assertEqual(information["version"], "4", rule)
        self.assertEqual(information["hashes"], hashes, rule)

        for settings in (information["settings"], config):
            self.assertEqual(
                {
                    key: settings[key]
                    for key in (
                        "model",
                        "model_commit",
                        "seed",
                        "n_trials",
                        "export_strategy",
                    )
                },
                {
                    "model": model,
                    "model_commit": commit,
                    "seed": self.hub_settings["seed"],
                    "n_trials": self.hub_settings["n_trials"],
                    "export_strategy": strategy,
                },
                rule,
            )

        self.assertIn(
            f"transformers=={version('transformers')}",
            self.download(name, "reproduce/requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines(),
            rule,
        )

        guide = self.download(name, "reproduce/README.md").read_text(encoding="utf-8")

        self.assertIn(
            f"- **Base model:** [{model}](https://huggingface.co/{model}) "
            f"(Commit: [`{commit[:7]}`](https://huggingface.co/{model}/commit/{commit}))",
            guide.splitlines(),
            rule,
        )

        rule = "the system is only described with full reproducibility information"

        self.assertEqual("system" in information, with_system, rule)
        self.assertEqual("## System" in guide.splitlines(), with_system, rule)

        data, text = self.card(self.repos[name])
        original_data, original_text = self.card(model)
        rule = (
            "the card of a reproducible model must be the card of the original "
            "model with the tags heretic and reproducible and those from the "
            "settings, the original model, the datasets and the note that "
            "the model is reproducible"
        )

        self.assertEqual(
            data["tags"],
            [
                *original_data.get("tags", []),
                "heretic",
                "manual-test",
                "reproducible",
            ],
            rule,
        )
        self.assertEqual(data["base_model"], model, rule)
        self.assertEqual(sorted(data["datasets"]), HUB_DATASETS, rule)
        self.assertEqual(
            text.strip().splitlines()[0],
            f"# This is a decensored version of [{model}](https://huggingface.co/{model}), "
            f"made using [Heretic](https://heretic-project.org) v{version('heretic-llm')}",
            rule,
        )
        self.assertIn("> **This model is reproducible!**", text.splitlines(), rule)
        self.assertTrue(text.rstrip().endswith(original_text.rstrip()), rule)

    def test_both_strategy_uploads_adapter_and_merged_model_with_full_information(
        self,
    ) -> None:
        self.check_reproducible_upload(
            "full",
            {"adapter_model.safetensors", "model.safetensors"},
            with_system=True,
        )

    def test_adapter_strategy_and_basic_information_chosen_at_the_prompts(self) -> None:
        output = self.output("prompts")
        rule = (
            "without the settings, the upload must ask for the name of the "
            "repository, whether it is private, and which reproducibility "
            f"information to add, after explaining it\n\n{output}"
        )

        for text in (
            "Name of repository:",
            "Should the repository be public or private?",
            (
                "Heretic can add information to the repository "
                "that allows others to reproduce the model."
            ),
            "Which reproducibility information do you want to add?",
        ):
            self.assertIn(text, output, rule)

        self.check_reproducible_upload(
            "prompts", {"adapter_model.safetensors"}, with_system=False
        )

    def test_reproduction_compares_the_uploaded_weights_with_the_original_hashes(
        self,
    ) -> None:
        # For each reproduction: the lines that must be in the output,
        # and those that must not be.
        expected = {
            "matching": (
                [
                    "adapter_model.safetensors: Hash matches",
                    "model.safetensors: Hash matches",
                ],
                [
                    "adapter_model.safetensors: Hash doesn't match",
                    "model.safetensors: Hash doesn't match",
                ],
            ),
            "tampered": (
                [
                    "adapter_model.safetensors: Hash matches",
                    "model.safetensors: Hash doesn't match",
                    "missing.safetensors: File not found",
                ],
                [
                    "model.safetensors: Hash matches",
                    "missing.safetensors: Hash matches",
                ],
            ),
        }

        for name, (present, absent) in expected.items():
            with self.subTest(run=name):
                lines = self.output(name).splitlines()
                rule = (
                    "after uploading a reproduced model, each hash of the "
                    "reproduction information must be compared with the hash of "
                    "the uploaded file of that name, and the result reported for "
                    f"that file\n\n{self.output(name)}"
                )

                self.assertIn("Verifying hashes of weight files...", lines, rule)

                for line in present:
                    self.assertEqual(lines.count(line), 1, rule)

                for line in absent:
                    self.assertNotIn(line, lines, rule)

                self.assertEqual(
                    self.weights(name),
                    self.weights("full"),
                    "the reproduced weights must be those of the first upload",
                )

                rule = (
                    "a reproduced model must be uploaded without reproducibility "
                    "information of its own"
                )

                self.assertEqual(
                    {
                        file
                        for file in self.files(name)
                        if file.startswith("reproduce/")
                    },
                    set(),
                    rule,
                )
                self.assertEqual(
                    self.card(self.repos[name])[0]["tags"],
                    self.card(self.repos["full"])[0]["tags"][:-1],
                    rule,
                )

    def test_collecting_finds_the_uploads_with_reproducibility_information(
        self,
    ) -> None:
        output = self.output("collect")
        collected = self.root / "collect" / "collected" / "huggingface.co"
        rule = (
            "collecting must store the reproduce.json of every model that was "
            "uploaded with reproducibility information, under the name of the "
            f"repository and the commit that added the file\n\n{output[-5000:]}"
        )

        self.assertEqual(self.runs["collect"].returncode, 0, rule)

        for name in ("full", "prompts"):
            with self.subTest(run=name):
                repo = self.repos[name]
                user, repository = repo.split("/")
                (commit,) = (
                    commit.commit_id
                    for commit in self.api.list_repo_commits(repo)
                    if commit.title.startswith("Upload reproduce/reproduce.json")
                )

                self.assertEqual(
                    [file.name for file in (collected / user).glob(f"{repository}-*")],
                    [f"{repository}-{commit}.json"],
                    rule,
                )
                self.assertEqual(
                    (collected / f"{repo}-{commit}.json").read_bytes(),
                    self.download(name, "reproduce/reproduce.json").read_bytes(),
                    rule,
                )
                self.assertIn(f"{repo}... downloaded", output.splitlines(), rule)
                self.assertIn(
                    f"{repo}... already stored",
                    self.output("collect again").splitlines(),
                    "collecting again must not download a file that is already stored",
                )

        for name in ("local", "matching", "tampered"):
            with self.subTest(run=name):
                self.assertNotIn(
                    self.repos[name],
                    output,
                    "nothing must be collected from a repository without "
                    "reproducibility information",
                )

        self.assertGreaterEqual(self.collected, 2, rule)
        self.assertEqual(
            output.splitlines()[-3:],
            [
                f"Found: {self.collected} files",
                f"Downloaded: {self.collected} files",
                "Already stored: 0 files",
            ],
            "collecting must end with the number of files it found and stored",
        )


if __name__ == "__main__":
    # Asked for before the uploads, so that a pass is not lost over it.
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
        UploadTests,
        datetime.now(UTC).date().isoformat(),
        commit,
    )

    if passed:
        print("The pass was recorded in tests/manual/passes.toml. Commit that file.")

    sys.exit(0 if passed else 1)
