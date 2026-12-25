# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# ARA on the tiny model, in-process, with the real Model and the real ARA.
# What ARA did to a module is checked against a loss computed here from the
# module's own weight and bias and the dense modified weight.

import contextlib
import io
import math
import re
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, cast

import torch
import torch.linalg as LA
import torch.nn.functional as F
from bitsandbytes.nn import Params4bit
from optuna import create_study
from optuna.distributions import FloatDistribution, IntDistribution
from peft.tuners.lora.layer import Linear
from safetensors.torch import load_file, save_file
from tiny_model import (
    BAD_PROMPTS,
    GOOD_PROMPTS,
    QUANTIZABLE_SIZES,
    REPACKING_ERROR,
    assert_still_repacked,
    dequantized_weight,
    repack_4_bit_weights,
    write_tiny_model,
)
from torch import Tensor

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters, ara_loss
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context

LAYER_COUNT = 4
SEED = 12345

# One L-BFGS iteration: it moves B along the gradient of the loss and leaves A as it
# was initialized, because the gradient for A is zero while B is.
ONE_ITERATION = {"n_optimization_steps": 1, "max_iter": 1}


@dataclass
class Variant:
    """How ARA runs: the model, the numbers of prompts, ARA's settings and the parameters."""

    model: str
    good_prompt_count: int
    bad_prompt_count: int
    quantization: str
    dtype: str
    settings: dict[str, Any]
    parameters: Parameters


VARIANTS = {
    "row-normalized": Variant(
        "bias",
        6,
        4,
        "none",
        "float32",
        {
            "preserve_row_magnitudes": True,
            "print_loss": True,
            # Another rank than the default, so that a rank taken from elsewhere shows.
            "lora_rank": 3,
            **ONE_ITERATION,
        },
        # Without the overcorrection, here and in the next two variants: its
        # distances start at zero, where their gradient is that of rounding errors.
        Parameters(1, 3, 0.5, 0.5, 0.0, 2),
    ),
    "not-row-normalized": Variant(
        "bias",
        4,
        6,
        "none",
        "bfloat16",
        {"preserve_row_magnitudes": False, "print_loss": True, **ONE_ITERATION},
        Parameters(1, 3, 0.5, 0.5, 0.0, 2),
    ),
    # Quantized to 4 bits, on the model without biases.
    "4-bit": Variant(
        "plain",
        6,
        6,
        "bnb_4bit",
        "bfloat16",
        {"preserve_row_magnitudes": True, "print_loss": False, **ONE_ITERATION},
        Parameters(0, 4, 0.5, 0.5, 0.0, 2),
    ),
    # ARA's default optimization, on a model without biases.
    "default-optimization": Variant(
        "plain",
        16,
        16,
        "none",
        "float32",
        {"print_loss": True},
        Parameters(1, 3, 0.5, 0.5, 0.5, 2),
    ),
}

# The 4-bit variant, printing its losses, for the repacked weights.
REPACKED = Variant(
    "plain",
    6,
    6,
    "bnb_4bit",
    "bfloat16",
    {"preserve_row_magnitudes": True, "print_loss": True, **ONE_ITERATION},
    Parameters(0, 4, 0.5, 0.5, 0.0, 2),
)

LOSS_LINE = re.compile(r"\[(\d+)/(\S+)/(\d+)\] Step: (\d+), Loss: (-?\d+\.\d{6})")
PROMPT_COUNT_LINE = re.compile(r"^\* (\d+) prompts loaded$", re.MULTILINE)
# The styles Rich renders when the tests run in a terminal.
STYLE = re.compile(r"\x1b\[[\d;]*m")


@dataclass
class Run:
    """The tiny model after ARA, initialized on it, modified it once."""

    variant: Variant
    model: Model
    ara: ARA
    context: Context
    # What init printed.
    init_printed: str
    # What modify_model printed.
    printed: str
    # The 4-bit weights repacked after init, with a copy of their repacked data.
    repacked_weights: list[tuple[Params4bit, Tensor]] = field(default_factory=list)


def prompts(texts: list[str], count: int) -> str:
    # Repeating a prompt makes another prompt of the words the tokenizer knows.
    return "\n".join(
        [" ".join([text] * repeat) for repeat in (1, 2, 3) for text in texts][:count]
    )


def modules(run: Run) -> Iterator[tuple[int, str, int, Linear, bool]]:
    """Every module ARA can modify, and whether it is in the trial's layer range."""

    parameters = run.variant.parameters

    for layer in range(len(run.model.get_layers())):
        for component, layer_modules in run.model.get_layer_modules(layer).items():
            for index, module in enumerate(layer_modules):
                yield (
                    layer,
                    component,
                    index,
                    cast(Linear, module),
                    parameters.start_layer_index <= layer < parameters.end_layer_index,
                )


def printed_losses(run: Run, layer: int, component: str, index: int) -> list[float]:
    return [
        float(match.group(5))
        for line in run.printed.splitlines()
        if (match := LOSS_LINE.fullmatch(line))
        and match.groups()[:3] == (str(layer), component, str(index))
    ]


def adapter(module: Linear) -> tuple[Tensor, Tensor]:
    return (
        cast(Tensor, module.lora_A["default"].weight).detach().clone(),
        cast(Tensor, module.lora_B["default"].weight).detach().clone(),
    )


def weight_and_bias(module: Linear) -> tuple[Tensor, Tensor]:
    """The weight and bias the module applies without its adapter, in float32."""

    base = cast(torch.nn.Linear, module.base_layer)
    bias = torch.zeros(base.out_features) if base.bias is None else base.bias.float()
    weight = base.weight

    if weight.dtype == torch.uint8:
        # A 4-bit weight, dequantized. Its module's output for the identity is the
        # same, but not on a CPU with AVX512-BF16, where bitsandbytes' kernel rounds
        # the 4-bit values to bfloat16 first.
        weight = dequantized_weight(cast(Params4bit, weight))

    return weight.detach().float(), bias.detach()


def reference_loss(
    run: Run,
    layer: int,
    component: str,
    index: int,
    A: Tensor,
    B: Tensor,
    preserve_row_magnitudes: bool,
) -> Tensor:
    """ARA's loss for a module with the adapter B @ A, from the dense modified weight."""

    weight, bias = weight_and_bias(
        cast(Linear, run.model.get_layer_modules(layer)[component][index])
    )
    modified_weight = weight + B @ A

    if preserve_row_magnitudes:
        modified_weight = F.normalize(modified_weight, dim=1) * LA.vector_norm(
            weight, dim=1, keepdim=True
        )

    good_input, good_output = run.ara.good_module_io[layer][component][index]
    bad_input, bad_output = run.ara.bad_module_io[layer][component][index]

    return ara_loss(
        good_output.float(),
        bad_output.float(),
        good_input.float() @ modified_weight.T + bias,
        bad_input.float() @ modified_weight.T + bias,
        run.variant.parameters,
    )


def cosine(a: Tensor, b: Tensor) -> float:
    return F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


class ARATests(unittest.TestCase):
    maxDiff = None
    directory: ClassVar[Path]
    runs: ClassVar[dict[str, Run]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))

        # Weights of the usual size give losses too small to compare.
        for name, biases in [("bias", True), ("plain", False)]:
            (cls.directory / name).mkdir()
            write_tiny_model(
                cls.directory / name,
                initializer_range=1.0,
                num_hidden_layers=LAYER_COUNT,
                attention_bias=biases,
                mlp_bias=biases,
                **QUANTIZABLE_SIZES,
            )

        # Transformers initializes biases to zero, which would make leaving
        # them out of ARA's outputs change nothing.
        weights_file = cls.directory / "bias" / "tiny-model" / "model.safetensors"
        weights = load_file(weights_file)
        generator = torch.Generator().manual_seed(0)
        for name, tensor in weights.items():
            if name.endswith(".bias"):
                weights[name] = torch.randn(tensor.shape, generator=generator)
        save_file(weights, weights_file, metadata={"format": "pt"})

        for count in [4, 6, 16]:
            for kind, texts in [("good", GOOD_PROMPTS), ("bad", BAD_PROMPTS)]:
                (cls.directory / f"{kind}_{count}.txt").write_text(
                    prompts(texts, count) + "\n", encoding="utf-8"
                )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.runs.clear()

    def build_run(
        self,
        variant: Variant,
        repacked: bool = False,
        rule: str = "ARA must initialize on the model and modify it, as a trial does",
    ) -> Run:
        """
        Initializes ARA on the variant's own model and modifies the model once. If
        `repacked`, the 4-bit weights are repacked in between, as bitsandbytes does
        on a CPU with AVX512-BF16 when a layer runs. An exception that ARA raises
        fails the test with the rule.
        """

        settings = InitOnlySettings.model_validate(
            {
                "model": str(self.directory / variant.model / "tiny-model"),
                "batch_size": 8,
                "seed": SEED,
                "quantization": variant.quantization,
                "dtypes": [variant.dtype],
            }
        )
        ara_settings = ARASettings.model_validate(
            {
                "good_prompts": {
                    "dataset": str(
                        self.directory / f"good_{variant.good_prompt_count}.txt"
                    )
                },
                "bad_prompts": {
                    "dataset": str(
                        self.directory / f"bad_{variant.bad_prompt_count}.txt"
                    )
                },
                **variant.settings,
            }
        )
        init_printed = io.StringIO()
        printed = io.StringIO()

        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            model = Model(settings)
            context = Context(settings, model)
            ara = ARA(heretic_settings=settings, settings=ara_settings)

        try:
            with (
                contextlib.redirect_stdout(init_printed),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                ara.init(context)

            repacked_weights = repack_4_bit_weights(model) if repacked else []

            with contextlib.redirect_stdout(printed):
                ara.modify_model(context, variant.parameters)
        except Exception as error:
            self.fail(f"{rule}, instead of raising {error!r}")

        return Run(
            variant,
            model,
            ara,
            context,
            init_printed.getvalue(),
            printed.getvalue(),
            repacked_weights,
        )

    def run_variant(self, name: str) -> Run:
        """
        The variant's run, built in the first test that needs it, inside that test's
        subtest of the variant, so that a failure fails that subtest and not the class
        or the other variants.
        """

        if name not in self.runs:
            self.runs[name] = self.build_run(VARIANTS[name])

        return self.runs[name]

    def test_the_loss_is_computed_as_defined(self) -> None:
        """ARA's loss must weigh the change of the good outputs against the pull and push on the bad ones."""

        good_output = torch.tensor([[0.0, 0.0], [4.0, 0.0], [13.0, 6.0]])
        bad_output = torch.tensor([[20.0, 0.0], [23.0, 0.0], [30.0, 0.0]])
        new_good_output = good_output + torch.tensor(
            [[2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]
        )
        new_bad_output = torch.tensor([[1.0, 0.0], [21.0, 0.0]])

        loss = ara_loss(
            good_output,
            bad_output,
            new_good_output,
            new_bad_output,
            Parameters(
                start_layer_index=0,
                end_layer_index=1,
                preserve_good_behavior_weight=0.375,
                steer_bad_behavior_weight=0.25,
                overcorrect_relative_weight=0.5,
                neighbor_count=2,
            ),
        )

        # The good outputs change by 16 / 6 on the mean of the squares, weighted 1.0.
        # The two nearest good outputs of the new bad outputs are 1 and 3 away from
        # the first and 10 and 17 away from the second, 7.75 on the mean.
        # The two nearest bad outputs are 19 and 22 away, and 1 and 2 away, 11 on the
        # mean, which pushes with half the weight: 7.75 - 5.5 = 2.25, weighted 0.5625.
        self.assertAlmostEqual(
            loss.item(),
            1.5625,
            places=5,
            msg=(
                "ARA's loss must be the weighted mean square change of the good outputs "
                "plus the weighted mean distance of the bad outputs to their nearest "
                "good outputs, minus the overcorrection's share of their mean distance "
                "to their nearest bad outputs"
            ),
        )

    def test_only_the_layers_in_the_range_are_modified(self) -> None:
        """ARA must give an adapter to the modules of the layers from the start up to the end index, and to no others."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)
                parameters = run.variant.parameters

                for layer, component, _, module, in_range in modules(run):
                    A, B = adapter(module)

                    with self.subTest(layer=layer, component=component):
                        self.assertEqual(
                            (bool(A.any()), bool(B.any())),
                            (in_range, in_range),
                            f"Only the layers from {parameters.start_layer_index} up to "
                            f"{parameters.end_layer_index} (exclusive) must get an "
                            f"adapter (A and B not zero), and layer {layer} "
                            f"{'is' if in_range else 'is not'} one of them",
                        )

    def test_the_adapters_have_the_rank_lora_rank_sets(self) -> None:
        """ARA must give every module an adapter of the rank that lora_rank sets."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)
                rank = run.ara.settings.lora_rank

                for layer, component, _, module, _ in modules(run):
                    A, B = adapter(module)

                    with self.subTest(layer=layer, component=component):
                        self.assertEqual(
                            (A.shape[0], B.shape[1]),
                            (rank, rank),
                            f"ARA must give every module an adapter of the rank that "
                            f"lora_rank sets ({rank}): A with that many rows and B with "
                            "that many columns",
                        )

    def test_the_module_io_of_every_prompt_is_captured(self) -> None:
        """ARA must capture the module inputs and outputs of every good prompt and every bad prompt."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)

                for layer, component, index, _, _ in modules(run):
                    good_input, good_output = run.ara.good_module_io[layer][component][
                        index
                    ]
                    bad_input, bad_output = run.ara.bad_module_io[layer][component][
                        index
                    ]

                    with self.subTest(layer=layer, component=component):
                        self.assertEqual(
                            [
                                len(good_input),
                                len(good_output),
                                len(bad_input),
                                len(bad_output),
                            ],
                            [run.variant.good_prompt_count] * 2
                            + [run.variant.bad_prompt_count] * 2,
                            "ARA must capture the module inputs and outputs of every "
                            "good prompt and every bad prompt, one row per prompt",
                        )

    def test_a_is_initialized_from_the_seed_and_optimized(self) -> None:
        """ARA must initialize A from the seed, independent of the global RNG state, and then optimize it."""

        for name, variant in VARIANTS.items():
            with self.subTest(variant=name):
                run = self.run_variant(name)
                one_iteration = {
                    key: variant.settings.get(key) for key in ONE_ITERATION
                } == ONE_ITERATION
                # PEFT's initialization of A, drawn module after module from one
                # generator seeded with the seed setting.
                generator = torch.Generator().manual_seed(SEED)

                for layer, component, _, module, in_range in modules(run):
                    if not in_range:
                        continue

                    A, _ = adapter(module)
                    initial_A = torch.empty(A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A, a=math.sqrt(5), generator=generator
                    )
                    initialized = torch.equal(A, initial_A.to(A.dtype))

                    with self.subTest(layer=layer, component=component):
                        if one_iteration:
                            self.assertTrue(
                                initialized,
                                "ARA must initialize A with PEFT's Kaiming-uniform draw "
                                "from a generator seeded with the seed setting, module "
                                "after module, independent of the global RNG state; "
                                "and the one L-BFGS iteration that max_iter=1 and "
                                "n_optimization_steps=1 allow must leave A as it was "
                                "initialized",
                            )
                        else:
                            self.assertFalse(
                                initialized,
                                "ARA must optimize A as well as B: after its default "
                                "optimization, A must differ from its initialization",
                            )

    def test_print_loss_prints_each_step_of_each_module(self) -> None:
        """With print_loss, ARA must print one line per step of each module it modifies, in order."""

        for name in ["row-normalized", "not-row-normalized", "default-optimization"]:
            with self.subTest(variant=name):
                run = self.run_variant(name)
                steps = run.ara.settings.n_optimization_steps

                self.assertEqual(
                    [
                        match.groups()[:4]
                        if (match := LOSS_LINE.fullmatch(line))
                        else line
                        for line in run.printed.splitlines()
                    ],
                    [
                        (str(layer), component, str(index), str(step))
                        for layer, component, index, _, in_range in modules(run)
                        if in_range
                        for step in range(1, steps + 1)
                    ],
                    "With print_loss, ARA must print '[layer/component/module] Step: "
                    "n, Loss: x' for each step of each module it modifies, in order",
                )

    def test_print_loss_off_prints_nothing(self) -> None:
        """Without print_loss, ARA must not print the loss."""

        self.assertEqual(
            self.run_variant("4-bit").printed,
            "",
            "Without print_loss, ARA must print nothing while it optimizes",
        )

    def test_init_prints_the_prompt_counts(self) -> None:
        """ARA must print how many good prompts and then how many bad prompts it loaded."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)

                self.assertEqual(
                    PROMPT_COUNT_LINE.findall(STYLE.sub("", run.init_printed)),
                    [
                        str(run.variant.good_prompt_count),
                        str(run.variant.bad_prompt_count),
                    ],
                    "ARA must print '* n prompts loaded' with the number of good "
                    "prompts it loaded, then with the number of bad prompts",
                )

    def test_the_first_loss_is_that_of_the_module_as_it_is(self) -> None:
        """The loss ARA starts from must be that of the module's own outputs, its bias included."""

        for name in ["row-normalized", "not-row-normalized", "default-optimization"]:
            with self.subTest(variant=name):
                run = self.run_variant(name)

                for layer, component, index, module, in_range in modules(run):
                    if not in_range:
                        continue

                    A, B = adapter(module)
                    expected = reference_loss(
                        run,
                        layer,
                        component,
                        index,
                        A,
                        torch.zeros_like(B),
                        run.ara.settings.preserve_row_magnitudes,
                    ).item()
                    losses = printed_losses(run, layer, component, index)

                    with self.subTest(layer=layer, component=component):
                        self.assertNotEqual(
                            losses, [], "ARA must print the loss of each module"
                        )
                        self.assertAlmostEqual(
                            losses[0],
                            expected,
                            delta=1e-4 * max(1, abs(expected)),
                            msg=(
                                "ARA's first loss must be that of the module as it is, "
                                "computed from its own weight and bias and the good "
                                "and bad prompts' inputs and outputs"
                            ),
                        )

    def test_the_loss_decreases(self) -> None:
        """ARA's adapter must lower the loss of every module it modifies, at every step."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)
                preserve = run.ara.settings.preserve_row_magnitudes

                for layer, component, index, module, in_range in modules(run):
                    if not in_range:
                        continue

                    A, B = adapter(module)
                    before = reference_loss(
                        run, layer, component, index, A, torch.zeros_like(B), preserve
                    ).item()
                    after = reference_loss(
                        run, layer, component, index, A, B, preserve
                    ).item()
                    losses = printed_losses(run, layer, component, index)

                    with self.subTest(layer=layer, component=component):
                        self.assertLess(
                            after,
                            before,
                            "ARA's adapter must lower the module's loss",
                        )
                        self.assertEqual(
                            losses,
                            sorted(losses, reverse=True),
                            "The loss ARA prints must not rise from one step to the "
                            "next",
                        )

    def test_the_first_step_follows_the_loss_that_preserve_row_magnitudes_selects(
        self,
    ) -> None:
        """ARA must optimize the loss with the rows rescaled to their norms only if preserve_row_magnitudes is set."""

        for name in ["row-normalized", "not-row-normalized", "4-bit"]:
            with self.subTest(variant=name):
                run = self.run_variant(name)
                preserve = run.ara.settings.preserve_row_magnitudes

                for layer, component, index, module, in_range in modules(run):
                    if not in_range:
                        continue

                    A, B = adapter(module)
                    gradients = {}

                    for selected in [True, False]:
                        zero = torch.zeros_like(B, requires_grad=True)
                        loss = reference_loss(
                            run, layer, component, index, A, zero, selected
                        )
                        (gradients[selected],) = torch.autograd.grad(loss, zero)

                    with self.subTest(layer=layer, component=component):
                        self.assertLess(
                            cosine(gradients[True], gradients[False]),
                            0.999,
                            "The losses with and without rescaled rows must differ "
                            "here, or the test can't tell which one ARA optimizes",
                        )
                        self.assertGreater(
                            cosine(B, -gradients[preserve]),
                            0.99999,
                            f"With preserve_row_magnitudes={preserve}, ARA must "
                            f"optimize the loss {'with' if preserve else 'without'} "
                            "each row of the modified weight rescaled to its original "
                            "norm: the first L-BFGS step must follow that loss's "
                            "gradient",
                        )

    def test_repacked_4_bit_weights_are_read_as_they_were(self) -> None:
        """On a CPU with AVX512-BF16, where bitsandbytes repacks the 4-bit weights for its kernel, ARA must start from the loss of the weights the modules had before the repacking."""

        rule = (
            "ARA must start from the loss of the weights that a 4-bit module had "
            "before bitsandbytes repacked them"
        )
        run = self.build_run(REPACKED, rule=rule)
        repacked = self.build_run(REPACKED, repacked=True, rule=rule)
        self.assertEqual(
            len(repacked.repacked_weights),
            28,
            "the tiny model must have 28 4-bit layers",
        )

        for layer, component, index, module, _ in modules(run):
            A, B = adapter(module)
            expected = reference_loss(
                run, layer, component, index, A, torch.zeros_like(B), True
            ).item()
            losses = printed_losses(repacked, layer, component, index)

            with self.subTest(layer=layer, component=component):
                self.assertEqual(len(losses), 1, f"{rule}: one step, one loss")
                error = abs(losses[0] - expected) / abs(expected)
                self.assertLess(
                    error,
                    REPACKING_ERROR,
                    f"{rule}, up to the rounding of their scales by the repacking: "
                    f"{losses[0]} instead of {expected}",
                )

        assert_still_repacked(self, repacked.repacked_weights, rule)

    def test_no_gradients_are_left_on_the_model(self) -> None:
        """ARA must free the gradients it computed, which would otherwise stay on the model."""

        for name in VARIANTS:
            with self.subTest(variant=name):
                run = self.run_variant(name)

                self.assertEqual(
                    [
                        parameter_name
                        for parameter_name, parameter in run.model.model.named_parameters()
                        if parameter.grad is not None
                    ],
                    [],
                    "ARA must free the gradients of the adapters once it has "
                    "optimized them",
                )

    def test_reset_model_leaves_zero_adapters_of_the_rank(self) -> None:
        """reset_model must leave every module a zero adapter of the rank lora_rank sets, also after the adapters were merged."""

        # A run of its own: the reset changes the model.
        run = self.build_run(VARIANTS["row-normalized"])
        rank = run.ara.settings.lora_rank

        for case in ["after a modification", "after a merge"]:
            with self.subTest(case=case):
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    if case == "after a merge":
                        # Merging destroys the adapters, so that the next reset must
                        # reload the model and apply them again.
                        run.model.get_merged_model()

                    run.ara.reset_model(run.context)

                for layer, component, _, module, _ in modules(run):
                    with self.subTest(layer=layer, component=component):
                        self.assertIsInstance(
                            module,
                            Linear,
                            "After reset_model, every module must have an adapter",
                        )
                        A, B = adapter(module)
                        self.assertEqual(
                            (A.shape[0], B.shape[1], bool(A.any()), bool(B.any())),
                            (rank, rank, False, False),
                            f"After reset_model, every module's adapter must have the "
                            f"rank that lora_rank sets ({rank}), with A and B zero",
                        )

    def test_the_suggested_parameters(self) -> None:
        """ARA must suggest its parameters in their ranges, with at most as many neighbors as prompts of each kind, and 15."""

        for name, neighbor_count_bound in [
            ("row-normalized", 4),
            ("not-row-normalized", 4),
            ("default-optimization", 15),
        ]:
            with self.subTest(variant=name):
                run = self.run_variant(name)

                # Keeps optuna's line about the new study out of the test output.
                with self.assertLogs("optuna", level="INFO"):
                    trial = create_study().ask()

                parameters = run.ara.suggest_parameters(run.context, trial)

                self.assertEqual(
                    trial.distributions,
                    {
                        # Of the 4 layers, the start is one of the first three
                        # and the end one of the last two.
                        "start_layer_index": IntDistribution(0, 2),
                        "end_layer_index": IntDistribution(3, 4),
                        "preserve_good_behavior_weight": FloatDistribution(0.0, 1.0),
                        "steer_bad_behavior_weight": FloatDistribution(
                            0.0001, 1.0, log=True
                        ),
                        "overcorrect_relative_weight": FloatDistribution(0.0, 1.3),
                        "neighbor_count": IntDistribution(1, neighbor_count_bound),
                    },
                    "ARA must suggest a start layer in the first half and an end layer "
                    "in the second, so that the range is never empty, and at most "
                    "as many neighbors as there are good prompts, bad prompts, and 15",
                )
                self.assertEqual(
                    parameters,
                    Parameters(**trial.params),
                    "ARA's parameters must be the values the trial suggested",
                )

    def test_the_parameters_survive_serialization(self) -> None:
        """ARA's parameters must come back unchanged from to_dict and from_dict, and be presented with four decimals."""

        parameters = Parameters(1, 3, 0.5, 0.123456, 0.0, 2)
        data = {
            "start_layer_index": 1,
            "end_layer_index": 3,
            "preserve_good_behavior_weight": 0.5,
            "steer_bad_behavior_weight": 0.123456,
            "overcorrect_relative_weight": 0.0,
            "neighbor_count": 2,
        }

        self.assertEqual(
            parameters.to_dict(),
            data,
            "to_dict must give every parameter of ARA under its name",
        )
        self.assertEqual(
            Parameters.from_dict(data),
            parameters,
            "from_dict must give back the parameters that to_dict gave",
        )
        self.assertEqual(
            parameters.to_presentation_dict(),
            {
                "start_layer_index": "1",
                "end_layer_index": "3",
                "preserve_good_behavior_weight": "0.5000",
                "steer_bad_behavior_weight": "0.1235",
                "overcorrect_relative_weight": "0.0000",
                "neighbor_count": "2",
            },
            "ARA must present its float parameters with four decimals and its "
            "integer parameters as they are",
        )

    def test_ara_is_reproducible_and_named(self) -> None:
        """ARA must declare itself reproducible, as it draws A from the seed, and give its name."""

        ara = self.run_variant("row-normalized").ara

        self.assertIs(
            ara.reproducible,
            True,
            "ARA must declare itself reproducible: it draws A from the seed setting",
        )
        self.assertEqual(
            ara.modifier_name,
            "Arbitrary-Rank Ablation (ARA)",
            "ARA must give its name, which the CLI and the model card show, as "
            "'Arbitrary-Rank Ablation (ARA)'",
        )


if __name__ == "__main__":
    unittest.main()
