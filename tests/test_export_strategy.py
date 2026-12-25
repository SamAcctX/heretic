# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from heretic_cli import run_heretic, run_result, start_runs
from pydantic import ValidationError
from safetensors.torch import load_file
from tiny_model import QUANTIZABLE_SIZES, write_tiny_model
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils import logging

from heretic.config import ExportStrategy, Settings
from heretic.utils import generate_config_toml

# The values of the export_strategy setting, as users write them in config.toml.
STRATEGIES = {
    "both": ExportStrategy.BOTH,
    "merge": ExportStrategy.MERGE,
    "adapter": ExportStrategy.ADAPTER,
}


def make_settings(**values: Any) -> Settings:
    # Ensure no config.toml or HERETIC_* environment variables
    # from the surrounding environment leak into the test.
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        previous_directory = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                return Settings(model="dummy", **values)
        finally:
            os.chdir(previous_directory)


class ExportStrategySettingsTests(unittest.TestCase):
    def test_accepts_every_strategy(self) -> None:
        rule = "every export strategy must be accepted by the name users write"

        for value, strategy in STRATEGIES.items():
            with self.subTest(strategy=value):
                try:
                    settings = make_settings(export_strategy=value)
                except ValidationError as error:
                    self.fail(f"{rule}\n\n{error}")
                else:
                    self.assertIs(settings.export_strategy, strategy, rule)

    def test_rejects_unknown_strategy(self) -> None:
        with self.assertRaises(
            ValidationError, msg="an unknown export strategy must be rejected"
        ):
            make_settings(export_strategy="dummy_strategy")

    def test_every_strategy_is_written_to_config_toml(self) -> None:
        for value, strategy in STRATEGIES.items():
            with self.subTest(strategy=value):
                settings = make_settings(export_strategy=strategy)

                self.assertEqual(
                    tomllib.loads(generate_config_toml(settings)).get(
                        "export_strategy"
                    ),
                    value,
                    "the export strategy must be written to config.toml as a "
                    "top-level setting",
                )

    def test_every_strategy_survives_reproduction_loading(self) -> None:
        for value, strategy in STRATEGIES.items():
            with self.subTest(strategy=value):
                settings = make_settings(export_strategy=strategy)

                # This is how settings are stored in reproduce.json and read
                # back when reproducing a model.
                restored = Settings.model_validate_init_only(
                    json.loads(settings.model_dump_json()), settings
                )

                self.assertIs(
                    restored.export_strategy,
                    strategy,
                    "the export strategy must survive the round trip through "
                    "reproduce.json",
                )


# The keys that answer the menus: the export strategy menu offers "both",
# "merge" and "adapter", in this order, and "Return to the trial selection
# menu" is the last entry of the action menu, one up from the first.
ENTER = "\r"
DOWN = "\x1b[B"
UP = "\x1b[A"
CTRL_C = "\x03"
CHOOSE = {
    "both": ENTER,
    "merge": DOWN + ENTER,
    "adapter": DOWN + DOWN + ENTER,
    "cancel": CTRL_C,
}
RETURN = UP + ENTER


def save(folder: str, strategy: str) -> str:
    """
    Returns the keys that choose "Save" in the action menu, type the folder
    and answer the export strategy menu.
    """

    return ENTER + folder + ENTER + CHOOSE[strategy]


QUESTION = "How do you want to export the model?"
TITLES = {
    "both": "Export both the LoRA adapter and the merged model",
    "merge": "Merge the LoRA adapter and export the full model only",
    "adapter": "Export the LoRA adapter only (can be merged later)",
}
RAM = " (requires sufficient RAM)"

WARNING = (
    "\n\nThe model was loaded with quantization. Merging requires reloading the base model.\n"
    "WARNING: CPU merging requires dequantizing the entire model to system RAM.\n"
    "This can lead to system freezes if you run out of memory.\n"
)
# What the warning says instead of the estimate when there is none.
RULE_OF_THUMB = (
    "Rule of thumb: You need approximately 3x the parameter count in GB RAM.\n"
    "Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.\n"
)

ADAPTER_FILES = {"README.md", "adapter_config.json", "adapter_model.safetensors"}
MODEL_FILES = {
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
}
INDEX = "model.safetensors.index.json"

MODIFYING = "* Modifying model using Magnitude-Preserving Orthogonal Ablation (MPOA)..."
SAVING_ADAPTER = ["Saving LoRA adapter..."]
# What saving the merged model reports, then rebuilding the trial model.
MERGING = {
    "none": [
        "Saving merged model...",
        "* Merging LoRA adapters into base model...",
        "* Resetting model...",
        MODIFYING,
    ],
    "bnb_4bit": [
        "Saving merged model...",
        "* Loading base model on CPU (this may take a while)...",
        "* Applying LoRA adapters...",
        "* Merging LoRA adapters into base model...",
        "* Resetting model...",
        MODIFYING,
    ],
}


def unwrap(output: str) -> str:
    """
    Returns the output with the lines of the menus joined again: on a pipe,
    the menus are 80 columns wide, and the cursor movements that break a longer
    line end up as a line break, 79 spaces, the 80th character, a line break.
    """

    return re.sub(r"\n {79}(.)\n", r"\1", output)


def saves(output: str) -> dict[str, str]:
    """
    Returns the output of each save from the menu by the folder typed for it,
    from the answer to the folder question up to the next action menu.
    """

    return dict(
        re.findall(
            r"(?ms)^\? Path to the folder: (\S+)(.*?)^\? What do you want to do with",
            unwrap(output),
        )
    )


def answers(output: str) -> set[str]:
    """Returns the answers to the export strategy menu in the output."""

    return {
        answer
        for answer in re.findall(
            rf"(?m)\? {re.escape(QUESTION)} (.+?)(?: {{2}}|$)", output
        )
        if answer != "(Use arrow keys)"
    }


def transcript(output: str) -> list[str]:
    """Returns the lines of the output that report the steps of a save."""

    return re.findall(
        r"(?m)^(?:Saving .*|\* .*|Model saved to .*|Error: .*|Cancelled by user)$",
        output,
    )


def restored(output: str) -> str:
    """Returns the output after the trial model was built for the actions."""

    return output.partition("Restoring model from trial")[2].partition(MODIFYING)[2]


def load_weights(folder: Path) -> dict[str, torch.Tensor]:
    """Returns the weights of the model saved in the folder, sharded or not."""

    index = folder / INDEX

    if not index.exists():
        return load_file(folder / "model.safetensors")

    weights: dict[str, torch.Tensor] = {}
    for shard in set(
        json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
    ):
        weights |= load_file(folder / shard)
    return weights


def asked(config: str) -> str:
    """Returns the config.toml without the predefined strategy, action and folder."""

    return (
        config.replace('export_strategy = "merge"\n', "")
        .replace('model_action = "save"\n', "")
        .replace('save_directory = "model"\n', "")
    )


class ExportStrategyTests(unittest.TestCase):
    root: Path
    models: dict[str, Path]
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root, **QUANTIZABLE_SIZES)
        # The RAM estimate is printed in GB with two decimals: the tiny model's
        # shows as 0.00, a model with a large vocabulary as more.
        (root / "wide").mkdir()
        wide = write_tiny_model(root / "wide", vocab_size=150_000, **QUANTIZABLE_SIZES)
        # The tiny model saved quantized to 4 bits. Transformers loads it on the
        # CPU, but not on the "meta" device, on which heretic estimates the RAM.
        prequantized = root / "prequantized"
        logging.disable_progress_bar()
        AutoModelForCausalLM.from_pretrained(
            root / "tiny-model",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            device_map="cpu",
        ).save_pretrained(prequantized)
        logging.enable_progress_bar()
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
            shutil.copy(root / "tiny-model" / name, prequantized)
        cls.models = {
            "none": root / "tiny-model",
            "bnb_4bit": root / "wide" / "tiny-model",
            "bnb_4bit predefined": root / "tiny-model",
            "bnb_4bit prequantized": prequantized,
        }

        # For each session: the files in the working directory and the keys typed.
        # The sessions without a predefined strategy save the trial model from the
        # menu, each time to another folder, in this order: the adapter, then the
        # merged model, so that the saves after it need the trial model rebuilt.
        sessions: dict[str, tuple[dict[str, str], str]] = {
            # Saving the merged model to "failed" fails, because its config.json
            # would go where there is a directory, created after the folder.
            # Saving to "file" fails, because it is a file.
            "none": (
                {
                    "config.toml": 'max_shard_size = "10KB"\n' + asked(config),
                    "failed/notes.txt": "",
                    "failed/config.json/notes.txt": "",
                    "file": "",
                },
                save("adapter", "adapter")
                + save("merge", "merge")
                + save("failed", "both")
                + save("both", "both")
                + save("file", "merge")
                + save("cancelled", "cancel")
                + RETURN,
            ),
            "bnb_4bit": (
                {"config.toml": 'quantization = "bnb_4bit"\n' + asked(wide)},
                save("adapter", "adapter")
                + save("merge", "merge")
                + save("both", "both")
                + RETURN,
            ),
            "bnb_4bit prequantized": (
                {
                    "config.toml": 'quantization = "bnb_4bit"\n'
                    + asked(config).replace(
                        cls.models["none"].as_posix(), prequantized.as_posix()
                    )
                },
                save("adapter", "adapter") + RETURN,
            ),
            # The predefined strategy, action and folder: no question is asked.
            "bnb_4bit predefined": (
                {
                    "config.toml": 'quantization = "bnb_4bit"\n'
                    + config.replace(
                        'export_strategy = "merge"', 'export_strategy = "both"'
                    )
                },
                "",
            ),
        }

        cls.runs = start_runs(
            cls,
            {
                name: partial(run_heretic, root / name, (), files, keys)
                for name, (files, keys) in sessions.items()
            },
        )

    def output(self, session: str, rule: str) -> str:
        """Returns the output of a session that ended normally."""

        result = run_result(self, self.runs[session], rule)
        self.assertEqual(
            result.returncode,
            0,
            f"{rule}, and the {session} session must end normally\n\n{result.stdout}",
        )
        self.assertNotIn(
            "Traceback",
            result.stdout,
            f"{rule}, and the {session} session must not crash",
        )
        return result.stdout

    def saved_files(self, session: str, folder: str, rule: str) -> set[str]:
        """
        Returns the names of the files saved to the folder, with the shards of the
        weights checked against their index and replaced by its name.
        """

        path = self.root / session / folder
        self.assertTrue(path.is_dir(), f"{rule}: nothing saved to {folder} ({session})")
        files = {file.name for file in path.iterdir()}

        if INDEX in files:
            shards = set(
                json.loads((path / INDEX).read_text(encoding="utf-8"))[
                    "weight_map"
                ].values()
            )
            self.assertLessEqual(
                shards,
                files,
                f"{rule}: every shard in the index must be saved ({session}, {folder})",
            )
            files -= shards

        return files

    def load(self, path: Path, rule: str) -> dict[str, torch.Tensor]:
        """Returns the tensors saved in the file, which must exist."""

        self.assertTrue(
            path.is_file(), f"{rule}: {path.name} not saved to {path.parent}"
        )
        return load_file(path)

    def assert_close(
        self, actual: torch.Tensor, expected: torch.Tensor, rule: str
    ) -> None:
        torch.testing.assert_close(
            actual, expected, msg=lambda message: f"{rule}\n\n{message}"
        )

    def test_menu_offers_the_strategies(self) -> None:
        rule = (
            "the export strategy menu must offer both, merge and adapter in this "
            "order, and mark the two that merge as requiring sufficient RAM "
            "only when the model is quantized"
        )

        for session, ram in (("none", ""), ("bnb_4bit", RAM)):
            output = saves(self.output(session, rule))
            expected = {
                "adapter": {TITLES["adapter"]},
                "merge": {TITLES["merge"] + ram},
                "both": {TITLES["both"] + ram},
            }
            if session == "none":
                expected |= {
                    "failed": {TITLES["both"]},
                    "file": {TITLES["merge"]},
                    "cancelled": set(),
                }

            for folder, titles in expected.items():
                with self.subTest(session=session, folder=folder):
                    self.assertIn(folder, output, f"{rule}: no save to {folder}")
                    self.assertEqual(answers(output[folder]), titles, rule)

    def test_each_strategy_saves_its_files(self) -> None:
        rule = (
            "each export strategy must save exactly its files: the adapter, the "
            "merged model with its tokenizer, or both"
        )

        expected = {
            ("none", "adapter"): ADAPTER_FILES,
            ("none", "merge"): MODEL_FILES | {INDEX},
            ("none", "both"): ADAPTER_FILES | MODEL_FILES | {INDEX},
            ("bnb_4bit", "adapter"): ADAPTER_FILES,
            ("bnb_4bit", "merge"): MODEL_FILES | {"model.safetensors"},
            ("bnb_4bit", "both"): ADAPTER_FILES | MODEL_FILES | {"model.safetensors"},
            ("bnb_4bit predefined", "model"): ADAPTER_FILES
            | MODEL_FILES
            | {"model.safetensors"},
        }

        for (session, folder), files in expected.items():
            with self.subTest(session=session, folder=folder):
                self.output(session, rule)
                saved = self.saved_files(session, folder, rule)
                if INDEX in files:
                    self.assertIn(
                        INDEX,
                        saved,
                        f"{rule}: a max_shard_size smaller than the model must "
                        f"split its weights into shards ({session}, {folder})",
                    )
                self.assertEqual(saved, files, f"{rule} ({session}, {folder})")

    def test_each_save_reports_its_steps(self) -> None:
        rule = (
            "each save must report what it saves, in the order it saves it, and "
            "that the trial model is rebuilt after a merge"
        )

        for session in ("none", "bnb_4bit"):
            output = saves(self.output(session, rule))
            merging = MERGING[session]
            expected = {
                "adapter": [*SAVING_ADAPTER, "Model saved to adapter."],
                "merge": [*merging, "Model saved to merge."],
                "both": [*SAVING_ADAPTER, *merging, "Model saved to both."],
            }
            if session == "none":
                expected |= {
                    "failed": [
                        *SAVING_ADAPTER,
                        *merging,
                        "Error: [Errno 21] Is a directory: 'failed/config.json'",
                    ],
                    "cancelled": ["Cancelled by user"],
                }

            for folder, steps in expected.items():
                with self.subTest(session=session, folder=folder):
                    self.assertIn(folder, output, f"{rule}: no save to {folder}")
                    self.assertEqual(transcript(output[folder]), steps, rule)

        session = "bnb_4bit predefined"
        with self.subTest(session=session):
            output = self.output(session, rule)
            self.assertEqual(
                transcript(restored(output)),
                [*SAVING_ADAPTER, *MERGING["bnb_4bit"], "Model saved to model."],
                rule,
            )

    def test_quantization_warning(self) -> None:
        rule = (
            "the warning that merging a quantized model needs RAM, with the "
            "estimate of the size of its weights in bfloat16, must come before "
            "every export strategy menu of a quantized model, and only then"
        )

        # Two bytes for each parameter of the base model, in GB.
        weights = load_file(self.models["bnb_4bit"] / "model.safetensors")
        size = f"{sum(weight.numel() for weight in weights.values()) * 2 / 1024**3:.2f}"
        self.assertNotEqual(
            size, "0.00", f"{rule}: the model must be large enough for its estimate"
        )
        estimate = (
            f"\nEstimated RAM required (excluding overhead): ~{size} GB\n\n? {QUESTION}"
        )

        output = saves(self.output("bnb_4bit", rule))
        for folder in ("adapter", "merge", "both"):
            with self.subTest(session="bnb_4bit", folder=folder):
                self.assertIn(folder, output, f"{rule}: no save to {folder}")
                self.assertEqual(output[folder].count(WARNING), 1, rule)
                self.assertEqual(output[folder].count(estimate), 1, rule)
                self.assertNotIn("Rule of thumb", output[folder], rule)

        for session in ("none", "bnb_4bit predefined"):
            with self.subTest(session=session):
                output = self.output(session, rule)
                self.assertNotIn("The model was loaded with quantization", output, rule)
                self.assertNotIn("WARNING: CPU merging", output, rule)
                self.assertNotIn("Estimated RAM required", output, rule)

    def test_quantization_warning_without_an_estimate(self) -> None:
        rule = (
            "when the RAM needed to merge a quantized model can't be estimated, "
            "the warning must give the rule of thumb instead of the estimate, "
            "before the export strategy menu, which must still save the model"
        )

        session = "bnb_4bit prequantized"
        output = saves(self.output(session, rule))
        self.assertIn("adapter", output, f"{rule}: no save to adapter")
        self.assertEqual(output["adapter"].count(WARNING), 1, rule)
        self.assertEqual(
            output["adapter"].count(f"\n{RULE_OF_THUMB}\n? {QUESTION}"), 1, rule
        )
        self.assertNotIn(
            "Estimated RAM required",
            output["adapter"],
            f"{rule} (the test's own data: the model saved quantized must not load "
            'on the "meta" device)',
        )
        self.assertEqual(
            self.saved_files(session, "adapter", rule), ADAPTER_FILES, rule
        )

    def test_predefined_strategy_is_not_asked_for(self) -> None:
        rule = "a predefined export strategy must be used without asking"

        output = self.output("bnb_4bit predefined", rule)
        self.assertNotIn(QUESTION, output, rule)
        self.assertRegex(output, r"(?m)^Model saved to model\.$", rule)

    def test_cancelled_strategy_menu_saves_nothing(self) -> None:
        rule = (
            "cancelling the export strategy menu must save nothing and return "
            "to the action menu"
        )

        output = saves(self.output("none", rule))
        self.assertIn("cancelled", output, f"{rule}: no save to cancelled")
        self.assertFalse((self.root / "none" / "cancelled").exists(), rule)

    def test_save_to_a_file_fails(self) -> None:
        rule = (
            "a save to a path that is a file must fail before saving anything, "
            "and leave the file"
        )

        output = saves(self.output("none", rule))
        self.assertIn("file", output, f"{rule}: no save to file")
        self.assertEqual(
            transcript(output["file"]), ["Error: [Errno 17] File exists: 'file'"], rule
        )
        self.assertTrue((self.root / "none" / "file").is_file(), rule)

    def test_merged_weights_are_the_base_plus_the_adapter(self) -> None:
        rule = (
            "the merged model must have the weights of the base model plus "
            "the product B·A of the saved adapter, scaled by lora_alpha / r"
        )

        # The merged model, and the folder of the adapter of the same trial.
        for session, folder, adapter_folder in (
            ("none", "merge", "adapter"),
            ("none", "both", "both"),
            ("bnb_4bit", "merge", "adapter"),
            ("bnb_4bit", "both", "both"),
            ("bnb_4bit predefined", "model", "model"),
        ):
            with self.subTest(session=session, folder=folder):
                self.output(session, rule)
                base = load_file(self.models[session] / "model.safetensors")
                adapter_path = self.root / session / adapter_folder
                adapter = self.load(adapter_path / "adapter_model.safetensors", rule)
                adapter_config = json.loads(
                    (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
                )
                scaling = adapter_config["lora_alpha"] / adapter_config["r"]

                expected = dict(base)
                for name, lora_a in adapter.items():
                    if name.endswith(".lora_A.weight"):
                        module = name.removeprefix("base_model.model.").removesuffix(
                            ".lora_A.weight"
                        )
                        lora_b = adapter[name.replace(".lora_A.", ".lora_B.")]
                        delta = scaling * (lora_b @ lora_a)
                        self.assertGreater(
                            delta.abs().max().item(),
                            0,
                            f"{rule}: the adapter must change {module}, or the "
                            "comparison proves nothing",
                        )
                        expected[f"{module}.weight"] = base[f"{module}.weight"] + delta

                path = self.root / session / folder
                self.assertTrue(
                    (path / "model.safetensors").is_file() or (path / INDEX).is_file(),
                    f"{rule}: no merged model saved to {path}",
                )
                merged = load_weights(path)
                self.assertEqual(merged.keys(), expected.keys(), rule)
                for name, weight in expected.items():
                    self.assert_close(merged[name], weight, f"{rule}: {name}")

    def test_saves_after_a_merge_use_the_rebuilt_trial_model(self) -> None:
        rule = (
            "the trial model must be rebuilt after a merge, also after a merge "
            "whose save failed, so that later saves export the same adapter"
        )

        # The adapters saved after a merge, compared with the first one: in the
        # unquantized session, "failed" comes after the merge saved to "merge",
        # and "both" after the merge whose save to "failed" failed.
        for session, folders in (
            ("none", ("failed", "both")),
            ("bnb_4bit", ("both",)),
        ):
            self.output(session, rule)
            first = self.load(
                self.root / session / "adapter" / "adapter_model.safetensors", rule
            )

            for folder in folders:
                with self.subTest(session=session, folder=folder):
                    adapter = self.load(
                        self.root / session / folder / "adapter_model.safetensors", rule
                    )
                    self.assertEqual(adapter.keys(), first.keys(), rule)
                    for name, weight in first.items():
                        self.assertTrue(
                            torch.equal(adapter[name], weight), f"{rule}: {name}"
                        )


if __name__ == "__main__":
    unittest.main()
