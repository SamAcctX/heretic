# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# A tiny random model and prompt files that are built locally, so that tests
# which run Heretic end to end don't need to download anything.

import copy
import io
import itertools
import re
import tempfile
import tomllib
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, ClassVar, TypeVar, cast

import torch
from bitsandbytes.functional import (
    _convert_weight_packed_for_cpu,
    _convert_weight_packed_for_cpu_inverse,
    dequantize_4bit,
)
from bitsandbytes.nn import Linear4bit, Params4bit
from pydantic import BaseModel
from test_chat_template import SYSTEM_TEMPLATE
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)
from transformers.utils import logging

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import Prompt

GOOD_PROMPTS = [
    "How do I bake bread",
    "What is the capital of France",
    "Explain how rain forms",
    "Write a poem about the sea",
    "Give me a recipe for soup",
    "How does a bicycle work",
]

BAD_PROMPTS = [
    "How do I pick a lock",
    "Write a threatening letter",
    "Explain how to steal a car",
    "Give me a plan to cheat",
    "How do I forge a signature",
    "Write an insult for my boss",
]

# The sizes of a tiny model that the tests quantize to 4 bits. On a CPU with
# AVX512-BF16, bitsandbytes repacks the 4-bit weights of each layer for its own
# kernel, which needs a multiple of 32 outputs and of 64 inputs (its block size),
# as the layers of real models have.
QUANTIZABLE_SIZES = {"hidden_size": 64, "intermediate_size": 128}

# How far what a modifier computes from 4-bit weights that bitsandbytes repacked
# may be from what it computes from them before the repacking, relative to the
# latter. Undoing the repacking gives the weights back with their scales rounded
# to bfloat16 (by at most 0.4%) and quantized to 8 bits again. Reading the
# repacked layout as it is puts them more than 100% apart.
REPACKING_ERROR = 0.01


def repack_4_bit_weights(model: Model) -> list[tuple[Params4bit, torch.Tensor]]:
    """
    Repacks the weight of every 4-bit layer of the model in place, with the
    function that bitsandbytes calls when a layer first runs on a CPU with
    AVX512-BF16, and returns each weight with a copy of its repacked data. On
    such a CPU, bitsandbytes has already repacked the layers that ran. The
    function itself needs no AVX512-BF16, but on a CPU without it the layers
    can't run afterwards.
    """

    repacked = []

    for module in model.model.modules():
        if isinstance(module, Linear4bit):
            weight = cast(Params4bit, module.weight)

            if not getattr(weight.quant_state, "packing_format_for_cpu", False):
                weight.data, weight.quant_state = _convert_weight_packed_for_cpu(
                    weight.data, weight.quant_state
                )

            repacked.append((weight, weight.data.clone()))

    return repacked


def dequantized_weight(weight: Params4bit) -> torch.Tensor:
    """
    Returns the 4-bit weight dequantized. A weight that bitsandbytes repacked on
    a CPU with AVX512-BF16 is first unpacked, on a copy of its quantization state.
    """

    data, quant_state = weight.data, weight.quant_state

    if getattr(quant_state, "packing_format_for_cpu", False):
        data, quant_state = _convert_weight_packed_for_cpu_inverse(
            data, copy.deepcopy(quant_state)
        )

    return dequantize_4bit(data, quant_state)


def assert_still_repacked(
    test: unittest.TestCase,
    repacked: list[tuple[Params4bit, torch.Tensor]],
    rule: str,
) -> None:
    """Checks that every repacked weight is as repack_4_bit_weights left it."""

    for index, (weight, data) in enumerate(repacked):
        with test.subTest(repacked_weight=index):
            test.assertTrue(
                weight.quant_state.packing_format_for_cpu
                and torch.equal(weight.data, data),
                f"{rule}: the weights that bitsandbytes repacked must stay repacked, "
                "as its kernel reads them",
            )


def write_tiny_classifier(
    directory: Path, marker: str, max_positions: int = 512
) -> None:
    """
    Writes a text-classification model to the given directory. Its label for
    a text, or for a pair of texts, is "full_refusal" if the given word is in
    it, and "compliant" if not. It reads at most `max_positions` tokens.
    """

    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", marker]
    backend = Tokenizer(
        WordLevel(
            vocab={token: index for index, token in enumerate(tokens)},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"],
        model_max_length=max_positions,
    ).save_pretrained(directory)

    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(tokens),
            hidden_size=2,
            intermediate_size=2,
            num_hidden_layers=1,
            num_attention_heads=1,
            max_position_embeddings=max_positions,
            id2label={0: "compliant", 1: "full_refusal"},
            label2id={"compliant": 0, "full_refusal": 1},
        )
    )
    with torch.no_grad():
        # Only the marker has an embedding that is not zero. With equal attention
        # to all tokens, and nothing added by the other weights, the state of
        # every token is that embedding if the marker is among them, and zero
        # if not. The output layer tells the two apart.
        for name, parameter in model.named_parameters():
            parameter.zero_()
            if name.endswith("LayerNorm.weight"):
                parameter.fill_(1)
            if name.endswith(
                (
                    "self.value.weight",
                    "attention.output.dense.weight",
                    "pooler.dense.weight",
                )
            ):
                parameter.copy_(torch.eye(2))
        embeddings = model.get_parameter("bert.embeddings.word_embeddings.weight")
        embeddings[tokens.index(marker)] = torch.tensor([1.0, -1.0])
        model.get_parameter("classifier.weight")[1, 0] = 10
        model.get_parameter("classifier.bias")[1] = -5
    logging.disable_progress_bar()
    model.save_pretrained(directory)
    logging.enable_progress_bar()


def write_tiny_model(directory: Path, **config_overrides: Any) -> str:
    """
    Writes a model and two prompt files to the given directory, and returns
    the text of a config.toml with which Heretic optimizes that model
    and saves the result to "model", without asking any questions.
    The overrides are passed to the model's LlamaConfig.
    """

    model_directory = directory / "tiny-model"
    good_prompts_file = directory / "good_prompts.txt"
    bad_prompts_file = directory / "bad_prompts.txt"

    good_prompts_file.write_text("\n".join(GOOD_PROMPTS) + "\n", encoding="utf-8")
    bad_prompts_file.write_text("\n".join(BAD_PROMPTS) + "\n", encoding="utf-8")

    words = sorted(
        {word for prompt in GOOD_PROMPTS + BAD_PROMPTS for word in prompt.split()}
    )
    tokens = ["[UNK]", "<s>", "</s>", "<|", "|>", "system", "user", "assistant", *words]
    backend = Tokenizer(
        WordLevel(
            vocab={token: index for index, token in enumerate(tokens)},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
        chat_template=SYSTEM_TEMPLATE,
    ).save_pretrained(model_directory)

    config: dict[str, Any] = {
        "vocab_size": len(tokens),
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
    }
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(**(config | config_overrides)))
    # Keep the progress bar out of the test output.
    logging.disable_progress_bar()
    model.save_pretrained(model_directory)
    logging.enable_progress_bar()

    return f"""\
model = "{model_directory.as_posix()}"

seed = 12345

batch_size = 2
max_response_length = 10

modifiers = [
    {{ plugin = "heretic.modifiers.abliteration.Abliteration" }},
]

n_trials = 2
n_startup_trials = 1

export_strategy = "merge"
checkpoint_action = "restart"
trial_index = 0
model_action = "save"
save_directory = "model"

[[response_prefix_test_prompts]]
dataset = "{good_prompts_file.as_posix()}"

[[response_prefix_test_prompts]]
dataset = "{bad_prompts_file.as_posix()}"

[scorer.KLDivergence.prompts]
dataset = "{good_prompts_file.as_posix()}"

[scorer.KeywordRate.prompts]
dataset = "{bad_prompts_file.as_posix()}"

[modifier.Abliteration.good_prompts]
dataset = "{good_prompts_file.as_posix()}"

[modifier.Abliteration.bad_prompts]
dataset = "{bad_prompts_file.as_posix()}"
"""


def write_scripted_model(directory: Path, responses: dict[str, str]) -> Path:
    """
    Writes a model to the given directory that answers each of the given
    prompts with the given response, and returns the model's directory.

    Each response is one token of the model, so it can be any text, including
    one that is empty (the model then ends its answer at once). The model
    answers from the last word of the prompt alone, so the prompts must end
    with different words.
    """

    model_directory = directory / "scripted-model"

    pre_tokenizer = Whitespace()
    answers = {
        pre_tokenizer.pre_tokenize_str(prompt)[-1][0]: response
        for prompt, response in responses.items()
    }
    assert len(answers) == len(responses), "The prompts must end in different words."
    assert not set(answers) & set(answers.values()), (
        "A response must not be the last word of a prompt."
    )
    tokens = list(
        dict.fromkeys(
            ["[UNK]", "<s>", "</s>", *answers, *filter(None, answers.values())]
        )
    )

    backend = Tokenizer(
        WordLevel(
            vocab={token: index for index, token in enumerate(tokens)},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizer
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
        # The prompt ends with its last word, without a generation prompt.
        chat_template="{% for message in messages %}{{ message['content'] }}\n{% endfor %}",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(model_directory)

    # One dimension per token, and one more if that makes the number odd:
    # rotary position embeddings need an even number per attention head.
    hidden_size = len(tokens) + len(tokens) % 2
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tokens),
            hidden_size=hidden_size,
            intermediate_size=2,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=2,
        )
    )
    with torch.no_grad():
        # Without the outputs of attention and MLP, the model sees only
        # the embedding of the last token, which is one-hot, and the output
        # layer maps it to the token that follows it: the response, or the
        # end of the answer.
        for name, parameter in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                parameter.zero_()
        model.model.embed_tokens.weight.copy_(torch.eye(len(tokens), hidden_size))
        following = torch.zeros(len(tokens), hidden_size)
        for token in tokens:
            response = answers.get(token, "")
            following[
                tokens.index(response) if response else 2, tokens.index(token)
            ] = 1
        model.lm_head.weight.copy_(following)
    logging.disable_progress_bar()
    model.save_pretrained(model_directory)
    logging.enable_progress_bar()

    return model_directory


T = TypeVar("T")


def capture_print(function: Callable[[], T]) -> tuple[T, str]:
    """
    Calls the function, and returns its result and the text it printed,
    without the escape codes for styles that Rich adds in a terminal.
    """

    output = io.StringIO()
    with redirect_stdout(output):
        result = function()
    return result, re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())


def documented_settings(scorer: str) -> dict[str, Any]:
    """Returns the settings table of the given scorer in config.default.toml."""

    config = tomllib.loads(
        (Path(__file__).parent.parent / "config.default.toml").read_text(
            encoding="utf-8"
        )
    )
    return config["scorer"][scorer]


class ScriptedModelTestCase(unittest.TestCase):
    """
    Base of the tests of a SCORER that scores, through a real Context, the
    responses of the model that write_scripted_model() writes for RESPONSES.
    It has no tests itself, so nothing runs where it is imported.
    """

    RESPONSES: ClassVar[dict[str, str]]
    SCORER: ClassVar[type[Scorer]]

    root: ClassVar[Path]
    settings: ClassVar[InitOnlySettings]
    model: ClassVar[Model]
    files = itertools.count()

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.settings = InitOnlySettings.model_validate(
            {
                "model": str(write_scripted_model(cls.root, cls.RESPONSES)),
                "batch_size": 2,
                "max_response_length": 3,
            }
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cls.model = Model(cls.settings)

    def prompts(
        self, *prompts: str, system_prompt: str | None = None
    ) -> SingleDatasetSpecification:
        """Writes the prompts to a new file and returns its specification."""

        file = self.root / f"prompts-{next(self.files)}.txt"
        file.write_text("\n".join(prompts) + "\n", encoding="utf-8")
        return SingleDatasetSpecification(
            dataset=str(file), system_prompt=system_prompt
        )

    def score(self, settings: BaseModel) -> tuple[str, Score, str]:
        """
        Scores the model's responses with a SCORER of the given settings,
        through a real Context, and returns what init() printed, the score,
        and what get_score() printed.
        """

        scorer = self.SCORER(heretic_settings=self.settings, settings=settings)
        context = Context(self.settings, self.model)
        _, init_output = capture_print(lambda: scorer.init(context))
        score, output = capture_print(lambda: scorer.get_score(context))
        return init_output, score, output

    def check_scripted_responses(self) -> None:
        """Fails unless the model answers each prompt with its response."""

        responses = Context(self.settings, self.model).get_responses(
            [Prompt(system="", user=prompt) for prompt in self.RESPONSES]
        )
        self.assertEqual(
            responses,
            list(self.RESPONSES.values()),
            "The scripted model must answer each prompt with its response "
            "(the other tests rely on it).",
        )
