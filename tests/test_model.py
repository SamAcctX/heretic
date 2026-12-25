# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of heretic's Model, loaded in-process from model data that the tests write,
# and of the evaluation of another model by the real CLI.

import copy
import gc
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
from bitsandbytes.functional import _convert_weight_packed_for_cpu, dequantize_4bit
from bitsandbytes.nn import Linear4bit, Params4bit
from heretic_cli import (
    check_run,
    heretic_environment,
    run_heretic,
    run_result,
    start_runs,
)
from test_chat_template import GEMMA_STYLE_TEMPLATE, SYSTEM_TEMPLATE
from tiny_model import (
    GOOD_PROMPTS,
    QUANTIZABLE_SIZES,
    REPACKING_ERROR,
    write_tiny_model,
)
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from heretic.config import InitOnlySettings
from heretic.errors import HereticError
from heretic.model import Model, get_float_weight
from heretic.utils import Prompt

SPECIAL_TOKENS = ["<s>", "</s>", "<pad>"]

# The folder that setUpModule writes the model data to.
directory: Path


def setUpModule() -> None:
    global directory
    # A dtype that fails to load and a reset to another model collect garbage
    # twice, which takes about half a second with all the objects that the imports
    # created, and no time once they are frozen, as heretic.main freezes them.
    gc.freeze()
    unittest.addModuleCleanup(gc.unfreeze)
    directory = Path(unittest.enterModuleContext(tempfile.TemporaryDirectory()))
    # The tiny model, with a vocabulary of the 256 bytes and the special tokens.
    (directory / "bytes").mkdir()
    write_tiny_model(
        directory / "bytes",
        vocab_size=256 + len(SPECIAL_TOKENS),
        bos_token_id=256,
        eos_token_id=257,
        pad_token_id=257,
    )
    # The tiny model itself, and a copy of it in another folder.
    (directory / "words").mkdir()
    write_tiny_model(directory / "words", **QUANTIZABLE_SIZES)
    shutil.copytree(directory / "words" / "tiny-model", directory / "copy")


def write_byte_level_model(
    name: str,
    chat_template: str,
    pad_token: str | None = "</s>",
) -> str:
    """
    Writes the tiny model of setUpModule with a tokenizer whose tokens are the
    bytes, the given chat template and the given pad token, and returns its path.
    The token IDs that a chat is rendered into decode to exactly the rendered text.
    """

    model = directory / name
    shutil.copytree(
        directory / "bytes" / "tiny-model",
        model,
        ignore=shutil.ignore_patterns("tokenizer*", "chat_template.jinja"),
    )
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(
        models.BPE(
            vocab={character: index for index, character in enumerate(alphabet)},
            merges=[],
        )
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(SPECIAL_TOKENS)
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token=pad_token,
        chat_template=chat_template,
    ).save_pretrained(model)
    return model.as_posix()


def message(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def printed(output: io.StringIO) -> str:
    """
    Returns what heretic printed to the stream, without the style codes that Rich
    adds if the test process started on a terminal or with FORCE_COLOR set.
    """

    return re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())


class ModelTestCase(unittest.TestCase):
    """
    Loads models with heretic in-process. Every failure, also an exception that
    heretic raises, names the rule that the test checks.
    """

    def load(self, rule: str, **settings: Any) -> tuple[Model, str]:
        """
        Loads a model with the given settings, and offloading switched off unless
        they say otherwise, and returns it with what loading it printed.
        """

        output = io.StringIO()
        # Progress bars, which would get between the lines of the output.
        errors = io.StringIO()

        try:
            with redirect_stdout(output), redirect_stderr(errors):
                model = Model(
                    InitOnlySettings.model_validate(
                        {"offload_outputs_to_cpu": False} | settings
                    )
                )
        except Exception as error:
            raise self.failureException(
                f"{rule}, but loading {settings['model']} raised {error!r}:\n"
                f"{printed(output)}\n{errors.getvalue()}"
            ) from error

        return model, printed(output)

    def generate(self, model: Model, prompts: list[Prompt], rule: str) -> BatchEncoding:
        """Returns the inputs that Model.generate passes to the model."""

        try:
            inputs, _ = model.generate(prompts, max_new_tokens=1)
        except Exception as error:
            raise self.failureException(
                f"{rule}, but generate() raised {error!r}"
            ) from error

        return inputs

    def render(self, model: Model, prompts: list[Prompt], rule: str) -> list[str]:
        """Returns the text of each prompt as Model.generate passes it to the model."""

        # This cast is valid because decode returns a str for one sequence.
        return [
            cast(str, model.tokenizer.decode(row, skip_special_tokens=True))
            for row in self.generate(model, prompts, rule)["input_ids"]
        ]


class SystemRoleTests(ModelTestCase):
    system_template: str
    gemma_style_template: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.system_template = write_byte_level_model("system", SYSTEM_TEMPLATE)
        cls.gemma_style_template = write_byte_level_model(
            "gemma-style", GEMMA_STYLE_TEMPLATE
        )

    def assertFolded(
        self,
        messages: list[dict[str, str]],
        folded: list[dict[str, str]],
        rule: str,
    ) -> None:
        """
        Checks what a model whose template rejects the system role turns the
        messages into.
        """

        model, _ = self.load(rule, model=self.gemma_style_template)

        try:
            result = model._apply_system_role(messages)
        except Exception as error:
            raise self.failureException(
                f"{rule}, but folding raised {error!r}"
            ) from error

        self.assertEqual(result, folded, rule)

    def test_detects_a_template_with_a_system_role(self) -> None:
        rule = (
            "a model whose template renders the system role must be detected as "
            "supporting it"
        )
        model, _ = self.load(rule, model=self.system_template)
        self.assertIs(model.supports_system_role, True, rule)

    def test_detects_a_template_without_a_system_role(self) -> None:
        rule = (
            "a model whose template rejects the system role must be detected as "
            "not supporting it"
        )
        model, _ = self.load(rule, model=self.gemma_style_template)
        self.assertIs(model.supports_system_role, False, rule)

    def test_keeps_the_messages_for_a_template_with_a_system_role(self) -> None:
        rule = "a template with a system role must get the messages unchanged"
        model, _ = self.load(rule, model=self.system_template)
        messages = [
            message("system", "Be terse."),
            message("user", "hi"),
            message("assistant", "hello"),
            message("system", ""),
            message("user", "and now?"),
        ]
        self.assertEqual(
            model._apply_system_role(copy.deepcopy(messages)), messages, rule
        )

    def test_renders_the_system_prompt_as_a_system_message(self) -> None:
        rule = (
            "a template with a system role must render the system prompt as a "
            "system message, followed by the user message and the generation prompt"
        )
        model, _ = self.load(rule, model=self.system_template)
        self.assertEqual(
            self.render(model, [Prompt(system="Be terse.", user="hi")], rule),
            ["<|system|>\nBe terse.\n<|user|>\nhi\n<|assistant|>\n"],
            rule,
        )

    def test_folds_into_first_user_message(self) -> None:
        self.assertFolded(
            [message("system", "Be terse."), message("user", "hi")],
            [message("user", "Be terse.\n\nhi")],
            "a system message must be put before the next user message, "
            "separated by a blank line",
        )

    def test_drops_empty_system_prompt(self) -> None:
        self.assertFolded(
            [message("system", ""), message("user", "hi")],
            [message("user", "hi")],
            "an empty system message must be dropped",
        )

    def test_no_system_message_is_unchanged(self) -> None:
        messages = [
            message("user", "hi"),
            message("assistant", "hello"),
            message("user", "and now?"),
        ]
        self.assertFolded(
            copy.deepcopy(messages),
            messages,
            "messages without a system message must stay as they are",
        )

    def test_folds_consecutive_system_messages_in_order(self) -> None:
        self.assertFolded(
            [
                message("system", "Be terse."),
                message("system", "Be kind."),
                message("user", "hi"),
            ],
            [message("user", "Be terse.\n\nBe kind.\n\nhi")],
            "consecutive system messages must be put before the next user "
            "message in their order",
        )

    def test_folds_each_system_message_into_the_next_user_message_only(self) -> None:
        self.assertFolded(
            [
                message("system", "Be terse."),
                message("user", "hi"),
                message("assistant", "hello"),
                message("system", "Be kind."),
                message("user", "and now?"),
                message("user", "and then?"),
            ],
            [
                message("user", "Be terse.\n\nhi"),
                message("assistant", "hello"),
                message("user", "Be kind.\n\nand now?"),
                message("user", "and then?"),
            ],
            "a system message anywhere in the chat must be put before the next "
            "user message, and before no other",
        )

    def test_waits_for_a_user_message(self) -> None:
        self.assertFolded(
            [
                message("system", "Be terse."),
                message("assistant", "hello"),
                message("user", "hi"),
            ],
            [message("assistant", "hello"), message("user", "Be terse.\n\nhi")],
            "a system message must be put before the next user message, "
            "not before an assistant message",
        )

    def test_turns_a_trailing_system_message_into_a_user_message(self) -> None:
        self.assertFolded(
            [
                message("user", "hi"),
                message("assistant", "hello"),
                message("system", "Be terse."),
                message("system", "Be kind."),
            ],
            [
                message("user", "hi"),
                message("assistant", "hello"),
                message("user", "Be terse.\n\nBe kind."),
            ],
            "system messages that no user message follows must become a user message",
        )

    def test_leaves_the_messages_it_was_given_unchanged(self) -> None:
        rule = "folding must not change the caller's messages"
        messages = [message("system", "Be terse."), message("user", "hi")]
        model, _ = self.load(rule, model=self.gemma_style_template)
        model._apply_system_role(messages)
        self.assertEqual(
            messages, [message("system", "Be terse."), message("user", "hi")], rule
        )

    def test_renders_the_system_prompt_folded_into_the_user_message(self) -> None:
        rule = (
            "a template without a system role must render each prompt with its "
            "system prompt folded into the user message, and the generation prompt"
        )
        model, _ = self.load(rule, model=self.gemma_style_template)
        prompts = [
            Prompt(system="Be terse.", user="hi"),
            Prompt(system="", user="What is the capital of France?"),
        ]
        self.assertEqual(
            self.render(model, prompts, rule),
            [
                (
                    "<start_of_turn>user\nBe terse.\n\nhi<end_of_turn>\n"
                    "<start_of_turn>model\n"
                ),
                (
                    "<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n"
                    "<start_of_turn>model\n"
                ),
            ],
            rule,
        )

    def test_pads_the_prompts_on_the_left(self) -> None:
        rule = (
            "a shorter prompt must be padded on the left, so that every prompt "
            "ends at the last position"
        )
        model, _ = self.load(rule, model=self.system_template)
        prompts = [
            Prompt(system="", user="hi"),
            Prompt(system="", user="What is the capital of France?"),
        ]
        inputs = self.generate(model, prompts, rule)
        padding = len("What is the capital of France?") - len("hi")
        self.assertEqual(
            inputs["attention_mask"][0].tolist(),
            [0] * padding + [1] * (inputs["input_ids"].shape[1] - padding),
            rule,
        )

    def test_appends_the_response_prefix(self) -> None:
        rule = "the response prefix must be appended to the rendered prompt"
        model, _ = self.load(rule, model=self.system_template, response_prefix="Sure,")
        self.assertEqual(
            self.render(model, [Prompt(system="Be terse.", user="hi")], rule),
            ["<|system|>\nBe terse.\n<|user|>\nhi\n<|assistant|>\nSure,"],
            rule,
        )


# A template that renders the date it gets from strftime_now.
DATED_TEMPLATE = "Today is {{ strftime_now('%Y-%m-%d %H:%M %Z') }}.\n" + SYSTEM_TEMPLATE

# A template that fails with an error message of two lines.
FAILING_TEMPLATE = (
    "{{ raise_exception('This chat cannot be rendered.\nIt needs a tool list.') }}"
)

PROMPTS = [Prompt(system="You are a helpful assistant.", user=GOOD_PROMPTS[0])]


def collections_started(call: Callable[[], object]) -> int:
    """Calls the function and returns the number of garbage collections it started."""

    started: list[int] = []

    def record(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            started.append(info["generation"])

    # Without automatic collections, only those that the function starts itself
    # are counted.
    enabled = gc.isenabled()
    gc.disable()
    gc.callbacks.append(record)

    try:
        call()
    finally:
        gc.callbacks.remove(record)

        if enabled:
            gc.enable()

    return len(started)


class LoadingTests(ModelTestCase):
    tiny_model: str
    copy_of_tiny_model: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tiny_model = (directory / "words" / "tiny-model").as_posix()
        cls.copy_of_tiny_model = (directory / "copy").as_posix()

    def assertQuantized(
        self, model: Model, compute_dtype: torch.dtype, rule: str
    ) -> None:
        """
        Checks that the model is quantized to 4-bit NF4 with double quantization,
        computing in the given dtype.
        """

        self.assertIsInstance(
            model.get_layer_modules(0)["attn.o_proj"][0], Linear4bit, rule
        )
        configuration = model.model.config.quantization_config
        self.assertEqual(
            (
                configuration.bnb_4bit_quant_type,
                configuration.bnb_4bit_use_double_quant,
                configuration.bnb_4bit_compute_dtype,
            ),
            ("nf4", True, compute_dtype),
            rule,
        )

    def test_pads_with_the_end_of_sequence_token_without_a_pad_token(self) -> None:
        rule = "a tokenizer without a pad token must pad with its end-of-sequence token"
        path = write_byte_level_model("no-pad-token", SYSTEM_TEMPLATE, pad_token=None)
        self.assertIsNone(
            cast(
                PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(path)
            ).pad_token,
            "the test data must be a tokenizer without a pad token",
        )
        model, _ = self.load(rule, model=path)
        self.assertEqual(model.tokenizer.pad_token, "</s>", rule)

    def test_keeps_the_pad_token_of_the_tokenizer(self) -> None:
        rule = "a tokenizer with a pad token of its own must keep it"
        path = write_byte_level_model("pad-token", SYSTEM_TEMPLATE, pad_token="<pad>")
        model, _ = self.load(rule, model=path)
        self.assertEqual(model.tokenizer.pad_token, "<pad>", rule)

    def test_reports_a_failure_of_one_line_in_brackets(self) -> None:
        rule = (
            "a dtype that fails with a message of one line must be reported in "
            "brackets after 'Failed', and the next dtype tried"
        )
        loaded: list[tuple[Model, str]] = []
        freed = collections_started(
            lambda: loaded.append(
                self.load(rule, model=self.tiny_model, dtypes=["int8", "float32"])
            )
        )
        ((model, output),) = loaded
        self.assertGreater(
            freed, 0, "a dtype that fails must free its memory before the next is tried"
        )
        self.assertRegex(
            # Rich wraps long lines.
            " ".join(output.split()),
            r"\* Trying dtype int8\.\.\. \* Failed \([^()]*torch\.int8[^()]*\) "
            r"\* Trying dtype float32\.\.\.",
            rule,
        )
        self.assertEqual(model.dtype, torch.float32, rule)

    def test_keeps_the_first_dtype_that_loads(self) -> None:
        rule = "the first dtype that loads must be kept, and no later one tried"
        model, output = self.load(
            rule, model=self.tiny_model, dtypes=["bfloat16", "float32"]
        )
        self.assertEqual(model.dtype, torch.bfloat16, rule)
        self.assertNotIn("Trying dtype float32", output, rule)

    def test_reports_a_failure_of_several_lines_below_failed(self) -> None:
        rule = (
            "a dtype that fails with a message of several lines must be reported "
            "with the message on lines of its own below 'Failed:'"
        )
        path = write_byte_level_model("failing", FAILING_TEMPLATE)
        output = io.StringIO()

        error: Exception | None = None

        try:
            with redirect_stdout(output), redirect_stderr(io.StringIO()):
                Model(InitOnlySettings(model=path, dtypes=["float32"]))
        except Exception as raised:
            error = raised

        self.assertIsNotNone(
            error, "a model whose template fails with every dtype must not load"
        )

        self.assertIn(
            "* Trying dtype float32...\n* Failed:\nThis chat cannot be rendered.\n"
            "It needs a tool list.\n",
            printed(output),
            rule,
        )

    def test_quantizes_to_4_bits_computing_in_the_given_dtype(self) -> None:
        rule = (
            "4-bit quantization must compute in the dtype the model is loaded with, "
            "and say that the model is quantized"
        )
        model, output = self.load(
            rule, model=self.tiny_model, quantization="bnb_4bit", dtypes=["float16"]
        )
        self.assertQuantized(model, torch.float16, rule)
        self.assertIn("* Quantized to 4-bit precision\n", output, rule)

    def test_tiny_model_can_be_quantized_on_every_cpu(self) -> None:
        rule = (
            "every 4-bit layer of the tiny model must be one that bitsandbytes can "
            "repack for CPUs with AVX512-BF16, or the tests that quantize it fail "
            "on those CPUs only"
        )
        model, _ = self.load(
            rule, model=self.tiny_model, quantization="bnb_4bit", dtypes=["float16"]
        )
        layers = [
            (name, module)
            for name, module in model.model.named_modules()
            if isinstance(module, Linear4bit)
        ]
        self.assertEqual(len(layers), 14, "the tiny model must have 14 4-bit layers")

        for name, layer in layers:
            with self.subTest(layer=name):
                try:
                    # It repacks the quantization state in place.
                    _convert_weight_packed_for_cpu(
                        layer.weight.data, copy.deepcopy(layer.weight.quant_state)
                    )
                except (AssertionError, RuntimeError) as error:
                    self.fail(
                        f"{rule}: {name}, with {layer.out_features} outputs and "
                        f"{layer.in_features} inputs: {error}"
                    )

    def test_quantizes_to_4_bits_computing_in_bfloat16_for_auto(self) -> None:
        rule = "4-bit quantization of the dtype 'auto' must compute in bfloat16"
        model, _ = self.load(
            rule, model=self.tiny_model, quantization="bnb_4bit", dtypes=["auto"]
        )
        self.assertQuantized(model, torch.bfloat16, rule)

    def test_quantizes_nothing_without_quantization(self) -> None:
        rule = "without quantization, the model must not be quantized"
        model, output = self.load(rule, model=self.tiny_model)
        self.assertIs(
            type(model.get_layer_modules(0)["attn.o_proj"][0]), torch.nn.Linear, rule
        )
        self.assertFalse(hasattr(model.model.config, "quantization_config"), rule)
        self.assertNotIn("Quantized", output, rule)

    def reset(self, model: Model, rule: str) -> bool:
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return model.reset_model()
        except Exception as error:
            raise self.failureException(
                f"{rule}, but reset_model raised {error!r}"
            ) from error

    def test_reset_keeps_the_loaded_model(self) -> None:
        rule = "resetting the model that is loaded must keep it"
        model, _ = self.load(rule, model=self.tiny_model)
        loaded = model.model
        self.assertIs(self.reset(model, rule), True, rule)
        self.assertIs(model.model, loaded, rule)

    def test_reset_zeroes_the_adapters(self) -> None:
        rule = "resetting the model that is loaded must zero its adapters"
        model, _ = self.load(rule, model=self.tiny_model)
        model.apply_lora(1)

        def adapters() -> dict[str, torch.Tensor]:
            return {
                name: parameter
                for name, parameter in model.model.named_parameters()
                if "lora_" in name
            }

        self.assertEqual(len(adapters()), 8, "the test data must have 8 adapters")

        with torch.no_grad():
            for parameter in adapters().values():
                parameter.fill_(1)

        self.assertIs(self.reset(model, rule), True, rule)
        self.assertEqual(
            [name for name, parameter in adapters().items() if parameter.any()],
            [],
            rule,
        )

    def test_reset_loads_another_model(self) -> None:
        rule = "resetting to another model must load that model"
        model, _ = self.load(rule, model=self.tiny_model)
        model.settings.model = self.copy_of_tiny_model
        reset: list[bool] = []
        freed = collections_started(lambda: reset.append(self.reset(model, rule)))
        self.assertEqual(reset, [False], rule)
        self.assertEqual(model.model.config.name_or_path, self.copy_of_tiny_model, rule)
        self.assertGreater(
            freed,
            0,
            "resetting to another model must free the memory of the loaded one",
        )

    def test_reset_after_a_merge_loads_the_model_again(self) -> None:
        rule = (
            "resetting after the adapters were merged into the model must load "
            "the model again, once"
        )
        model, _ = self.load(rule, model=self.tiny_model)
        model.apply_lora(1)

        with redirect_stdout(io.StringIO()):
            merged = model.get_merged_model()

        self.assertIs(self.reset(model, rule), False, rule)
        self.assertIsNot(model.model, merged, rule)
        self.assertIs(self.reset(model, rule), True, rule)

    def test_reset_after_a_failed_load_loads_the_model(self) -> None:
        rule = "resetting after a load that failed must load the model"
        model, _ = self.load(rule, model=self.tiny_model)
        model.settings.model = (directory / "missing").as_posix()

        with self.assertRaises(HereticError, msg="loading a missing model must fail"):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                model.reset_model()

        self.assertIsNone(model.model, "a failed load must leave no model behind")
        model.settings.model = self.copy_of_tiny_model
        self.assertIs(self.reset(model, rule), False, rule)
        self.assertEqual(model.model.config.name_or_path, self.copy_of_tiny_model, rule)

    def test_reset_loads_another_model_with_the_same_quantization(self) -> None:
        rule = (
            "resetting a 4-bit model to another model must quantize that one "
            "the same way"
        )
        model, _ = self.load(
            rule, model=self.tiny_model, quantization="bnb_4bit", dtypes=["float16"]
        )
        model.settings.model = self.copy_of_tiny_model
        self.assertIs(self.reset(model, rule), False, rule)
        self.assertEqual(model.model.config.name_or_path, self.copy_of_tiny_model, rule)
        self.assertQuantized(model, torch.float16, rule)
        self.assertEqual(model.model.dtype, torch.float16, rule)

    def test_offloading_frees_memory_after_each_call(self) -> None:
        rule = (
            "with offload_outputs_to_cpu, get_residuals and get_logits must free "
            "memory after each call"
        )
        model, _ = self.load(rule, model=self.tiny_model, offload_outputs_to_cpu=True)

        for name, call in [
            ("get_residuals", lambda: model.get_residuals(PROMPTS)),
            ("get_logits", lambda: model.get_logits(PROMPTS)),
        ]:
            self.assertGreater(collections_started(call), 0, f"{rule} ({name})")

    def test_without_offloading_no_memory_is_freed(self) -> None:
        rule = (
            "without offload_outputs_to_cpu, get_residuals and get_logits must not "
            "spend time on freeing memory"
        )
        model, _ = self.load(rule, model=self.tiny_model, offload_outputs_to_cpu=False)

        for name, call in [
            ("get_residuals", lambda: model.get_residuals(PROMPTS)),
            ("get_logits", lambda: model.get_logits(PROMPTS)),
        ]:
            self.assertEqual(collections_started(call), 0, f"{rule} ({name})")

    def test_chat_templates_get_a_fixed_date(self) -> None:
        rule = (
            "chat templates must get midnight UTC on 2026-01-01 as the current date, "
            "so that the results don't depend on the day heretic runs"
        )
        model, _ = self.load(
            rule, model=write_byte_level_model("dated", DATED_TEMPLATE)
        )
        self.assertEqual(
            self.render(model, [Prompt(system="", user="hi")], rule),
            [
                "Today is 2026-01-01 00:00 UTC.\n<|system|>\n\n<|user|>\nhi\n<|assistant|>\n"
            ],
            rule,
        )


# A model in a Hugging Face cache that the tests write, with two commits: the one
# that heretic is told to load, and main.
REPOSITORY = "heretic-test/tiny-model"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
MAIN = "fedcba9876543210fedcba9876543210fedcba98"

# Loads the model at the commit, merges the adapters and resets the model, which
# loads it again, and prints what the loads got.
COMMIT_SCRIPT = """
import io
import json
import sys
from contextlib import redirect_stdout

from heretic.config import InitOnlySettings
from heretic.model import Model

with redirect_stdout(io.StringIO()):
    model = Model(InitOnlySettings(model=sys.argv[1], model_commit=sys.argv[2]))
    loaded = {
        "chat template": model.tokenizer.chat_template,
        "layers": len(model.get_layers()),
    }
    model.apply_lora(1)
    model.get_merged_model()
    model.reset_model()

print(json.dumps(loaded | {"layers after the reload": len(model.get_layers())}))
"""


class FloatWeightTests(unittest.TestCase):
    def test_repacked_4_bit_weights_are_read_as_they_were(self) -> None:
        rule = (
            "a 4-bit weight that bitsandbytes repacked for CPUs with AVX512-BF16 must "
            "be read as the weight it was, and stay repacked"
        )

        # Each of the 64 rows has two blocks of 64 inputs, so the order of the
        # scales matters. Nothing runs the weights: they are repacked here, on every
        # CPU, with the function that bitsandbytes calls on those CPUs.
        for double_quantization in [False, True]:
            with self.subTest(double_quantization=double_quantization):
                layer = Linear4bit(
                    128,
                    64,
                    bias=False,
                    compress_statistics=double_quantization,
                    quant_type="nf4",
                )
                cast(Params4bit, layer.weight).data = torch.randn(
                    64, 128, generator=torch.Generator().manual_seed(0)
                )
                # Quantizes the weight.
                layer.to("cpu")
                weight = cast(Params4bit, layer.weight)
                expected = dequantize_4bit(weight.data, weight.quant_state).float()
                weight.data, weight.quant_state = _convert_weight_packed_for_cpu(
                    weight.data, weight.quant_state
                )
                data = weight.data.clone()
                scales = weight.quant_state.absmax.clone()

                try:
                    actual = get_float_weight(weight)
                except Exception as error:
                    self.fail(f"{rule}, instead of raising {error!r}")

                if double_quantization:
                    # The scales are also quantized to 8 bits again.
                    error = ((actual - expected).norm() / expected.norm()).item()
                    self.assertLess(error, REPACKING_ERROR, rule)
                else:
                    torch.testing.assert_close(
                        actual,
                        expected,
                        rtol=2**-8,
                        atol=0,
                        msg=lambda message: (
                            f"{rule}: without double quantization, it may differ "
                            "only by the rounding of its scales to bfloat16, at "
                            f"most 2^-8 of each value\n\n{message}"
                        ),
                    )

                self.assertTrue(
                    weight.quant_state.packing_format_for_cpu
                    and torch.equal(weight.data, data)
                    and torch.equal(weight.quant_state.absmax, scales),
                    f"{rule}: the weight must stay as bitsandbytes repacked it",
                )


class ProcessTests(unittest.TestCase):
    """
    The tests that need a process of their own, which run at the same time: the
    real CLI, and a Python whose Hugging Face cache is a folder that the test
    writes (huggingface_hub reads where its cache is when it is imported).
    """

    evaluation: Future[subprocess.CompletedProcess[str]]
    commit: Future[subprocess.CompletedProcess[str]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        # The model at the commit is the tiny model; main has a layer more and
        # another chat template.
        repository = root / "hub" / f"models--{REPOSITORY.replace('/', '--')}"

        for commit, layers in [(COMMIT, 2), (MAIN, 3)]:
            (root / commit).mkdir()
            write_tiny_model(root / commit, num_hidden_layers=layers)
            shutil.copytree(
                root / commit / "tiny-model", repository / "snapshots" / commit
            )

        (repository / "snapshots" / MAIN / "chat_template.jinja").write_text(
            GEMMA_STYLE_TEMPLATE, encoding="utf-8"
        )
        (repository / "refs").mkdir()
        (repository / "refs" / "main").write_text(MAIN, encoding="utf-8")
        config = write_tiny_model(root, **QUANTIZABLE_SIZES)
        # Another model: the tiny model with larger weights.
        (root / "other").mkdir()
        write_tiny_model(root / "other", initializer_range=0.5, **QUANTIZABLE_SIZES)
        settings = (
            'quantization = "bnb_4bit"\n'
            f'evaluate_model = "{(root / "other" / "tiny-model").as_posix()}"\n'
        )
        runs = start_runs(
            cls,
            {
                "evaluation": partial(
                    run_heretic,
                    root / "evaluation",
                    (),
                    {"config.toml": settings + config},
                    "",
                ),
                "commit": partial(
                    subprocess.run,
                    [sys.executable, "-c", COMMIT_SCRIPT, REPOSITORY, COMMIT],
                    cwd=root,
                    env=heretic_environment() | {"HF_HUB_CACHE": str(root / "hub")},
                    capture_output=True,
                    encoding="utf-8",
                    timeout=600,
                ),
            },
        )
        cls.evaluation = runs["evaluation"]
        cls.commit = runs["commit"]

    def test_prints_both_scores_of_the_other_model(self) -> None:
        check_run(
            self,
            self.evaluation,
            "with evaluate_model set and 4-bit quantization, heretic must load "
            "that model and print both of its scores",
            0,
            r"\* Quantized to 4-bit precision\n(.*\n)*Loading model .*/other/tiny-model"
            r"\.\.\.\n(.*\n)*\* Evaluating\.\.\.\n  \* Refusals: \d+/6\n"
            r"  \* KL divergence: \d+\.\d{4}\n",
        )

    def test_evaluates_the_other_model(self) -> None:
        rule = (
            "with evaluate_model set, heretic must evaluate that model, whose KL "
            "divergence from the main model isn't 0"
        )
        result = run_result(self, self.evaluation, rule)
        scores = re.findall(r"  \* KL divergence: (\d+\.\d{4})\n", result.stdout)
        self.assertEqual(len(scores), 1, f"{rule}\n\n{result.stdout}")
        self.assertGreater(float(scores[0]), 0, f"{rule}\n\n{result.stdout}")

    def test_loads_the_model_at_the_model_commit(self) -> None:
        rule = (
            "with a model commit, the tokenizer, the model and the reload of the "
            "model after a merge must be loaded at that commit, not at main"
        )
        result = run_result(self, self.commit, rule)
        self.assertEqual(result.returncode, 0, f"{rule}\n\n{result.stderr}")
        self.assertEqual(
            json.loads(result.stdout),
            {
                "chat template": SYSTEM_TEMPLATE,
                "layers": 2,
                "layers after the reload": 2,
            },
            rule,
        )


if __name__ == "__main__":
    unittest.main()
