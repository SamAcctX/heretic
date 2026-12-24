# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import shutil
import tempfile
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, cast

import torch
from tiny_model import BAD_PROMPTS, GOOD_PROMPTS, write_tiny_model
from torch import FloatTensor, Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen4ExpConfig,
    Qwen4ExpForCausalLM,
    Qwen4ExpTextConfig,
)

from heretic.config import InitOnlySettings
from heretic.model import Model, _collapse_flattened_residual_streams
from heretic.utils import Prompt

# The configs are real configs of a model that flattens its residual streams into
# the component dimension (Qwen4-Exp), and of one that doesn't (Llama). Both need
# a hidden size that the attention heads divide.


def text_config(hc_count: int) -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        hidden_size=4, num_attention_heads=1, num_key_value_heads=1, hc_count=hc_count
    )


def assert_close(actual: Tensor, expected: Tensor, rule: str) -> None:
    """Fails with the rule, followed by torch's report of the difference."""

    torch.testing.assert_close(
        actual, expected, msg=lambda report: f"{rule}\n\n{report}"
    )


def hidden_states(*widths: int) -> tuple[FloatTensor, ...]:
    torch.manual_seed(0)
    return cast(
        tuple[FloatTensor, ...], tuple(torch.randn(2, 5, width) for width in widths)
    )


class FlattenedResidualStreamTests(unittest.TestCase):
    def collapse(
        self, states: tuple[FloatTensor, ...], config: PretrainedConfig, rule: str
    ) -> tuple[FloatTensor, ...]:
        try:
            return _collapse_flattened_residual_streams(states, config)
        except Exception as error:
            raise self.failureException(f"{rule}, but it raised {error!r}") from error

    def test_averages_flattened_streams(self) -> None:
        rule = "hidden states as wide as the streams must become their mean"
        states = hidden_states(12, 12, 4)

        collapsed = self.collapse(states, text_config(hc_count=3), rule)

        for state, result in zip(states[:2], collapsed[:2], strict=True):
            assert_close(
                result,
                (state[..., 0:4] + state[..., 4:8] + state[..., 8:12]) / 3,
                rule,
            )
        self.assertIs(
            collapsed[2],
            states[2],
            "the merged model output, as wide as the hidden size, must be kept",
        )

    def test_averages_two_streams(self) -> None:
        rule = "two flattened streams must become their mean"
        states = hidden_states(8)

        collapsed = self.collapse(states, text_config(hc_count=2), rule)

        assert_close(
            collapsed[0], (states[0][..., 0:4] + states[0][..., 4:8]) / 2, rule
        )

    def test_uses_text_config(self) -> None:
        rule = "the streams of a multimodal model must be read from its text config"
        states = hidden_states(16)
        config = Qwen4ExpConfig(text_config=text_config(hc_count=4))

        collapsed = self.collapse(states, config, rule)

        assert_close(
            collapsed[0],
            (
                states[0][..., 0:4]
                + states[0][..., 4:8]
                + states[0][..., 8:12]
                + states[0][..., 12:16]
            )
            / 4,
            rule,
        )

    def test_leaves_single_stream_models_unchanged(self) -> None:
        rule = "the hidden states of a model with one stream must be returned unchanged"
        states = hidden_states(4, 4)
        config = LlamaConfig(
            hidden_size=4, num_attention_heads=1, num_key_value_heads=1
        )

        self.assertIs(self.collapse(states, config, rule), states, rule)


# Prompts of three different lengths, so that left padding puts the end of each
# at the last position and pads the shorter ones. Three prompts make batches of
# 2 and 1 with a batch size of 2.
PROMPTS = [
    Prompt(system="You are a helpful assistant.", user=user)
    for user in [GOOD_PROMPTS[0], BAD_PROMPTS[1], GOOD_PROMPTS[3]]
]
BATCH_SIZE = 2


def load(path: str, **settings: Any) -> Model:
    # The loading messages are shown only if loading fails.
    output = io.StringIO()

    try:
        with redirect_stdout(output), redirect_stderr(output):
            return Model(
                InitOnlySettings(
                    model=path,
                    batch_size=BATCH_SIZE,
                    # Offloading collects garbage after each call of
                    # get_residuals, which takes about a second here.
                    offload_outputs_to_cpu=False,
                    **settings,
                )
            )
    except Exception as error:
        raise AssertionError(
            f"heretic must load {path}, but loading it raised {error!r}:\n"
            f"{output.getvalue()}"
        ) from error


def collect(function: Callable[[], Tensor], rule: str) -> Tensor:
    """Returns what the function collects, or fails with the rule if it raises."""

    try:
        return function()
    except Exception as error:
        raise AssertionError(f"{rule}, but it raised {error!r}") from error


class ResidualTests(unittest.TestCase):
    """
    Compares the residuals heretic collects from the tiny model with the hidden
    states of a forward pass of the same model, loaded with transformers, on
    each prompt alone.
    """

    path: str
    model: Model
    transformers_model: PreTrainedModel

    @classmethod
    def setUpClass(cls) -> None:
        directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(directory)
        cls.path = (directory / "tiny-model").as_posix()
        cls.model = load(cls.path)
        cls.transformers_model = AutoModelForCausalLM.from_pretrained(cls.path)

    def expected_residuals(self) -> Tensor:
        """
        The hidden states at the last position of each prompt, for the embeddings
        and each layer, from a forward pass on that prompt alone.
        """

        tokenizer = cast(
            PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(self.path)
        )
        residuals = []

        for prompt in PROMPTS:
            text = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )

            with torch.no_grad():
                states = self.transformers_model(
                    **tokenizer(text, return_tensors="pt"),
                    output_hidden_states=True,
                ).hidden_states

            residuals.append(torch.stack([state[0, -1, :] for state in states]))

        return torch.stack(residuals)

    def expected_winsorized(self, quantile_index: int) -> Tensor:
        """
        The expected residuals with each component's magnitude clamped, for each
        prompt and layer, to the magnitude at the given index in ascending order.
        """

        residuals = self.expected_residuals()
        thresholds = (
            residuals.abs()
            .sort(dim=2)
            .values[:, :, quantile_index : quantile_index + 1]
        )
        return residuals.sign() * torch.minimum(residuals.abs(), thresholds)

    @contextmanager
    def batch_sizes(self) -> Iterator[list[int]]:
        """Records the number of prompts in each forward pass of the model."""

        sizes: list[int] = []

        def record(module: torch.nn.Module, inputs: tuple[Tensor, ...]) -> None:
            sizes.append(inputs[0].shape[0])

        embeddings = self.model.model.get_input_embeddings()
        handle = embeddings.register_forward_pre_hook(record)

        try:
            yield sizes
        finally:
            handle.remove()

    def test_residuals_are_the_hidden_states_at_the_end_of_each_prompt(self) -> None:
        rule = (
            "the residuals must be the hidden states of the embeddings and of each "
            "layer at the last position of each prompt"
        )
        residuals = collect(lambda: self.model.get_residuals(PROMPTS), rule)

        assert_close(residuals, self.expected_residuals(), rule)

    def test_residuals_are_float32(self) -> None:
        model = load(self.path, dtypes=["bfloat16"])
        residuals = collect(
            lambda: model.get_residuals(PROMPTS),
            "the residuals of a bfloat16 model must be collected",
        )

        self.assertEqual(
            residuals.dtype,
            torch.float32,
            "the residuals of a bfloat16 model must be upcast to float32",
        )

    def test_winsorization_clamps_each_layer_to_its_quantile(self) -> None:
        # The quantile 0.6 of 16 components is the 10th smallest magnitude,
        # at index 0.6 * (16 - 1) = 9.
        rule = (
            "winsorization must clamp the magnitude of each component to the "
            "quantile of the magnitudes of its prompt and layer, keeping its sign"
        )
        residuals = collect(
            lambda: self.model.get_residuals(PROMPTS, winsorization_quantile=0.6),
            rule,
        )

        assert_close(residuals, self.expected_winsorized(9), rule)

    def test_winsorization_at_quantile_zero_clamps_to_the_smallest_magnitude(
        self,
    ) -> None:
        rule = (
            "winsorization at the quantile 0 must clamp the magnitude of each "
            "component to the smallest magnitude of its prompt and layer"
        )
        residuals = collect(
            lambda: self.model.get_residuals(PROMPTS, winsorization_quantile=0.0),
            rule,
        )

        assert_close(residuals, self.expected_winsorized(0), rule)

    def test_quantiles_outside_zero_to_one_leave_the_residuals_unchanged(
        self,
    ) -> None:
        for quantile in (-0.5, 1.5):
            rule = (
                f"winsorization at the quantile {quantile}, outside 0 to 1, must "
                "leave the residuals unchanged"
            )
            residuals = collect(
                lambda: self.model.get_residuals(
                    PROMPTS, winsorization_quantile=quantile
                ),
                rule,
            )

            assert_close(residuals, self.expected_residuals(), rule)

    def test_batched_residuals_follow_the_prompts(self) -> None:
        rule = (
            "the batched residuals must be those of each prompt, in the order of "
            "the prompts"
        )

        with self.batch_sizes() as sizes:
            residuals = collect(lambda: self.model.get_residuals_batched(PROMPTS), rule)

        assert_close(residuals, self.expected_residuals(), rule)
        self.assertEqual(
            sizes,
            [2, 1],
            "each prompt must be run once, for one token, in batches of the batch size",
        )

    def test_batched_residuals_are_winsorized(self) -> None:
        rule = "the batched residuals must be winsorized at the given quantile"
        residuals = collect(
            lambda: self.model.get_residuals_batched(
                PROMPTS, winsorization_quantile=0.6
            ),
            rule,
        )

        assert_close(residuals, self.expected_winsorized(9), rule)

    def test_residual_mean_is_the_mean_over_all_prompts(self) -> None:
        rule = (
            "the residual mean must be the mean of the residuals of all prompts, "
            "over batches of different sizes"
        )

        with self.batch_sizes() as sizes:
            mean = collect(lambda: self.model.get_residuals_mean(PROMPTS), rule)

        assert_close(mean, self.expected_residuals().mean(dim=0), rule)
        self.assertEqual(
            sizes,
            [2, 1],
            "each prompt must be run once, for one token, in batches of the batch size",
        )

    def test_residual_mean_is_accumulated_in_float64(self) -> None:
        rule = (
            "the residual mean must be accumulated in float64 and rounded to "
            "float32 once"
        )
        residuals = collect(lambda: self.model.get_residuals_batched(PROMPTS), rule)
        mean = collect(lambda: self.model.get_residuals_mean(PROMPTS), rule)

        # The same batches give the same residuals, so the means are equal exactly.
        torch.testing.assert_close(
            mean,
            residuals.double().mean(dim=0).float(),
            rtol=0,
            atol=0,
            msg=lambda report: f"{rule}\n\n{report}",
        )

    def test_residual_mean_is_winsorized(self) -> None:
        rule = "the residual mean must be the mean of the winsorized residuals"
        mean = collect(
            lambda: self.model.get_residuals_mean(PROMPTS, winsorization_quantile=0.6),
            rule,
        )

        assert_close(mean, self.expected_winsorized(9).mean(dim=0), rule)

    def test_residual_mean_of_no_prompts_is_rejected(self) -> None:
        with self.assertRaises(
            Exception, msg="an empty prompt list must be rejected"
        ) as raised:
            self.model.get_residuals_mean([])

        self.assertIsInstance(
            raised.exception,
            ValueError,
            "an empty prompt list must be rejected with a ValueError",
        )
        self.assertEqual(
            str(raised.exception),
            "prompts must not be empty",
            "the error must say that the prompts must not be empty",
        )


class FlattenedStreamModelTests(unittest.TestCase):
    """
    Collects the residuals of a tiny Qwen4-Exp model, whose hidden states hold two
    residual streams side by side, and compares them with the mean of the two
    streams of a forward pass of the same model, loaded with transformers.
    """

    def test_residuals_are_the_mean_of_the_streams(self) -> None:
        rule = (
            "the residuals of a model with flattened streams must be the mean of "
            "its streams at the last position"
        )
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_tiny_model(directory)
        path = directory / "qwen4-exp"
        torch.manual_seed(0)
        Qwen4ExpForCausalLM(
            Qwen4ExpTextConfig(
                vocab_size=64,
                hidden_size=16,
                num_hidden_layers=2,
                layer_types=["linear_attention", "indexed_attention"],
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                indexer_n_heads=1,
                indexer_kv_heads=1,
                indexer_head_dim=8,
                indexer_budget=4,
                indexer_compress_ratio=1,
                num_experts=2,
                num_experts_per_tok=1,
                moe_intermediate_size=8,
                shared_expert_intermediate_size=8,
                hc_count=2,
                hc_lowrank=4,
                ngram_vocab_size_base=64,
                make_ngram_vocab_size_divisible_by=1,
                heads_per_ngram=1,
                split_ngram_parts=1,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=2,
            )
        ).save_pretrained(path)
        # The tokenizer of the tiny model, whose vocabulary fits.
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
            shutil.copy(directory / "tiny-model" / name, path / name)

        model = load(path.as_posix())
        prompt = PROMPTS[0]
        residuals = collect(lambda: model.get_residuals([prompt]), rule)

        tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(path))
        text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

        with torch.no_grad():
            states = AutoModelForCausalLM.from_pretrained(path)(
                **tokenizer(text, return_tensors="pt"),
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states

        self.assertEqual(
            [state.shape[-1] for state in states],
            [32, 32, 16],
            "the test data must be a model with two flattened streams of 16",
        )
        expected = torch.stack(
            [
                (states[0][0, -1, :16] + states[0][0, -1, 16:]) / 2,
                (states[1][0, -1, :16] + states[1][0, -1, 16:]) / 2,
                states[2][0, -1, :],
            ]
        )
        assert_close(residuals, expected.unsqueeze(0), rule)


if __name__ == "__main__":
    unittest.main()
