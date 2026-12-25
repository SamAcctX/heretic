# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Abliteration of the tiny model, in-process, with the real Model and the real
# Abliteration. What each adapter adds to the weight of its module is checked
# against the definition of the settings, with the residual directions computed
# here from the test's own prompts.

import contextlib
import io
import sys
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, cast

import bitsandbytes.functional as bnb_functional
import torch
from bitsandbytes.nn import Params4bit
from optuna import create_study
from optuna.samplers import TPESampler
from peft.tuners.lora.layer import Linear
from tiny_model import (
    BAD_PROMPTS,
    GOOD_PROMPTS,
    QUANTIZABLE_SIZES,
    REPACKING_ERROR,
    assert_still_repacked,
    repack_4_bit_weights,
    write_tiny_model,
)
from torch import Tensor

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifiers.abliteration import (
    Abliteration,
    Parameters,
    RowNormalization,
    WeightDistribution,
)
from heretic.modifiers.abliteration import Settings as AbliterationSettings
from heretic.plugin import Context
from heretic.utils import Prompt

# For attn.o_proj, layer 0 is at max_weight_position, layer 1 halfway to
# min_weight_distance, layer 2 at min_weight_distance and layer 3 past it.
# For mlp.down_proj, layer 3 is at max_weight_position, layer 2 at
# min_weight_distance and layers 1 and 0 past it.
PROFILE = Parameters(
    direction_index=None,
    weight_distributions={
        "attn.o_proj": WeightDistribution(
            max_weight=1.0,
            max_weight_position=0.0,
            min_weight=0.25,
            min_weight_distance=2.0,
        ),
        "mlp.down_proj": WeightDistribution(
            max_weight=0.8,
            max_weight_position=3.0,
            min_weight=0.4,
            min_weight_distance=1.0,
        ),
    },
)
PROFILE_WEIGHTS = {
    "attn.o_proj": [1.0, 0.625, 0.25, 0.0],
    "mlp.down_proj": [0.0, 0.0, 0.4, 0.8],
}

# As PROFILE, but mlp.down_proj has a weight of 0 on every layer, the way
# suggest_parameters disables it.
MLP_DISABLED = Parameters(
    direction_index=None,
    weight_distributions={
        "attn.o_proj": PROFILE.weight_distributions["attn.o_proj"],
        "mlp.down_proj": WeightDistribution(
            max_weight=0.0,
            max_weight_position=1.5,
            min_weight=0.0,
            min_weight_distance=3.0,
        ),
    },
)
MLP_DISABLED_WEIGHTS = {
    "attn.o_proj": PROFILE_WEIGHTS["attn.o_proj"],
    "mlp.down_proj": [0.0, 0.0, 0.0, 0.0],
}


@contextlib.contextmanager
def quietly() -> Iterator[None]:
    """
    Keeps what heretic and the libraries print out of the test output,
    unless the code inside fails.
    """

    output = io.StringIO()

    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            yield
    except BaseException:
        sys.stdout.write(output.getvalue())
        raise


def unit(vectors: Tensor) -> Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True)


@dataclass
class Variant:
    """The tiny model in a folder, with an Abliteration initialized on it."""

    model: Model
    abliteration: Abliteration
    context: Context
    # In the per-layer scope, layer i is ablated along directions[i]. Computed
    # from the residuals of GOOD_PROMPTS and BAD_PROMPTS, with the
    # orthogonalization and winsorization that the test expects.
    directions: Tensor


def load(
    directory: Path,
    settings: dict[str, Any],
    orthogonalized: bool,
    quantile: float,
    dtype: str = "auto",
    quantization: str = "none",
) -> Variant:
    """
    Loads the model with the given dtype and quantization and initializes an
    Abliteration with the given settings on it. The directions are computed with
    the residuals winsorized at the given quantile, and orthogonalized if
    `orthogonalized`.
    """

    heretic_settings = InitOnlySettings.model_validate(
        {
            "model": str(directory / "tiny-model"),
            "batch_size": 2,
            "seed": 12345,
            "dtypes": [dtype],
            "quantization": quantization,
            # The default moves every residual to the CPU, where they already are,
            # and collects the garbage each time, which takes half a second here.
            "offload_outputs_to_cpu": False,
        }
    )
    abliteration_settings = AbliterationSettings.model_validate(
        {
            "good_prompts": {"dataset": str(directory / "good_prompts.txt")},
            "bad_prompts": {"dataset": str(directory / "bad_prompts.txt")},
            **settings,
        }
    )

    with quietly():
        model = Model(heretic_settings)
        good, bad = (
            model.get_residuals_mean(
                [
                    Prompt(system=heretic_settings.system_prompt, user=prompt)
                    for prompt in prompts
                ],
                winsorization_quantile=quantile,
            )
            for prompts in (GOOD_PROMPTS, BAD_PROMPTS)
        )
        abliteration = Abliteration(
            heretic_settings=heretic_settings,
            settings=abliteration_settings,
        )
        context = Context(settings=heretic_settings, model=model)
        abliteration.init(context)

    difference = bad - good

    if orthogonalized:
        # Only the part that is orthogonal to the mean of the good residuals.
        good_direction = unit(good)
        projection = (difference * good_direction).sum(dim=1, keepdim=True)
        difference = difference - projection * good_direction

    # The first residual is that of the embeddings, which have no layer.
    return Variant(model, abliteration, context, unit(difference)[1:])


def ablate(
    test: unittest.TestCase,
    variant: Variant,
    parameters: Parameters,
    rule: str,
) -> None:
    """Resets the model and modifies it with the given parameters, as a trial does."""

    try:
        variant.abliteration.reset_model(variant.context)
        variant.abliteration.modify_model(variant.context, parameters)
    except Exception as error:
        test.fail(f"{rule}, instead of raising {error!r}")


class Adapter(NamedTuple):
    layer: int
    component: str
    module: Linear
    # The weight of the module, dequantized if it is quantized.
    weight: Tensor
    quantized: bool
    lora_a: Tensor
    lora_b: Tensor


def adapters(variant: Variant) -> Iterator[Adapter]:
    """Yields the adapter of every module that the model's adapters modify."""

    for layer in range(len(variant.model.get_layers())):
        for component, modules in variant.model.get_layer_modules(layer).items():
            for module in modules:
                lora = cast(Linear, module)
                weight = cast(Tensor, lora.base_layer.weight)
                quant_state = getattr(weight, "quant_state", None)

                if quant_state is not None:
                    weight = bnb_functional.dequantize_4bit(weight.data, quant_state)

                yield Adapter(
                    layer,
                    component,
                    lora,
                    weight.detach().float(),
                    quant_state is not None,
                    # Copies, because resetting the model zeroes the adapters in place.
                    cast(Tensor, lora.lora_A["default"].weight).detach().clone(),
                    cast(Tensor, lora.lora_B["default"].weight).detach().clone(),
                )


def delta(test: unittest.TestCase, adapter: Adapter, rank: int, where: str) -> Tensor:
    """
    Returns what the adapter adds to the weight, after checking that lora_A is
    rank by in-features and lora_B out-features by rank.
    """

    out_features, in_features = adapter.weight.shape
    test.assertEqual(
        tuple(adapter.lora_a.shape),
        (rank, in_features),
        f"{where} has a rank-{rank} adapter: lora_A is {rank} by {in_features}",
    )
    test.assertEqual(
        tuple(adapter.lora_b.shape),
        (out_features, rank),
        f"{where} has a rank-{rank} adapter: lora_B is {out_features} by {rank}",
    )
    return adapter.module.get_delta_weight("default").detach()


def check_rank_one(
    test: unittest.TestCase,
    variant: Variant,
    weights: dict[str, list[float]],
    directions: Tensor,
    rule: str,
    pre_normalized: bool = False,
) -> None:
    """
    Checks that layer i's component c is ablated by weights[c][i] along directions[i]
    with a rank-1 adapter: the weight W changes by -weight·v·vᵀ·W. With pre_normalized,
    by the same of the row-normalized W, with its rows scaled back to the norms
    of W's rows. A weight of 0 leaves the module unchanged.
    """

    test.assertEqual(variant.model.peft_config.r, 1, f"{rule}, with rank-1 adapters")

    for adapter in adapters(variant):
        weight = weights[adapter.component][adapter.layer]
        where = f"{rule}: layer {adapter.layer}, {adapter.component}"
        change = delta(test, adapter, 1, where)

        if weight == 0:
            test.assertTrue(
                torch.equal(change, torch.zeros_like(adapter.weight)),
                f"{where} must be left unchanged",
            )
            continue

        v = directions[adapter.layer]
        W = adapter.weight

        if pre_normalized:
            norms = W.norm(dim=1, keepdim=True)
            W = W / norms
            change = change / norms

        torch.testing.assert_close(
            change,
            torch.outer(v, v @ change),
            atol=1e-6,
            rtol=1e-4,
            msg=lambda message: f"{where} must change along v only\n\n{message}",
        )
        torch.testing.assert_close(
            v @ change,
            -weight * (v @ W),
            atol=1e-6,
            rtol=1e-4,
            msg=lambda message: (
                f"{where} must have vᵀ·W scaled by 1 - {weight}\n\n{message}"
            ),
        )


def check_full_normalization(
    test: unittest.TestCase,
    variant: Variant,
    weights: dict[str, list[float]],
    rank: int,
    rule: str,
) -> None:
    """
    Checks that with row_normalization = "full" and full_normalization_lora_rank
    `rank`, the adapter of layer i's component c is the best rank-`rank`
    approximation of what changes the weight W to the row-normalized W ablated
    along variant.directions[i] by weights[c][i], with its rows scaled back to the
    norms of W's rows. A weight of 0 leaves the module unchanged.
    """

    test.assertEqual(
        variant.model.peft_config.r, rank, f"{rule}, with rank-{rank} adapters"
    )

    for adapter in adapters(variant):
        weight = weights[adapter.component][adapter.layer]
        where = f"{rule}: layer {adapter.layer}, {adapter.component}"
        change = delta(test, adapter, rank, where)

        if weight == 0:
            test.assertTrue(
                torch.equal(change, torch.zeros_like(adapter.weight)),
                f"{where} must be left unchanged",
            )
            continue

        v = variant.directions[adapter.layer]
        W = adapter.weight
        norms = W.norm(dim=1, keepdim=True)
        normalized = W / norms
        ablated = normalized - weight * torch.outer(v, v @ normalized)
        U, S, Vh = torch.linalg.svd(unit(ablated) * norms - W)

        torch.testing.assert_close(
            change,
            U[:, :rank] @ torch.diag(S[:rank]) @ Vh[:rank],
            atol=1e-6,
            rtol=1e-4,
            msg=lambda message: (
                f"{where} must change W by the best rank-{rank} approximation of "
                f"what ablates its row-normalized weights by {weight} along v and "
                f"restores its row norms\n\n{message}"
            ),
        )
        torch.testing.assert_close(
            adapter.lora_b.norm(dim=0),
            adapter.lora_a.norm(dim=1),
            atol=1e-6,
            rtol=1e-4,
            msg=lambda message: (
                f"{where} must split the singular values evenly between "
                f"lora_A and lora_B\n\n{message}"
            ),
        )


class SingleLayerTests(unittest.TestCase):
    variant: Variant

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(root, num_hidden_layers=1)
        # The default settings.
        cls.variant = load(root, {}, orthogonalized=True, quantile=1.0)

    def test_single_layer_is_abliterated_along_its_direction(self) -> None:
        rule = (
            "On a model with a single layer, abliteration in the global scope "
            "ablates the layer along its direction"
        )

        # The ranges of the parameters are those of a one-layer model, where
        # direction_index can only be 0. The weights are fixed, so that both
        # components are ablated. Raising the level of optuna's logger keeps the
        # line that announces the study out of the test output.
        with self.assertNoLogs("optuna", "WARNING"):
            study = create_study(sampler=TPESampler(seed=12345))
        study.enqueue_trial(
            {
                "direction_scope": "global",
                "attn.o_proj.max_weight": 1.0,
                "mlp.down_proj.max_weight": 1.0,
            }
        )
        context = self.variant.context
        parameters = self.variant.abliteration.suggest_parameters(context, study.ask())
        self.assertEqual(
            parameters.direction_index,
            0.0,
            f"{rule}: the global scope's direction_index must be 0.0",
        )

        ablate(self, self.variant, parameters, rule)
        check_full_normalization(
            self,
            self.variant,
            {"attn.o_proj": [1.0], "mlp.down_proj": [1.0]},
            3,
            rule,
        )


class FourLayerTests(unittest.TestCase):
    plain: Variant
    orthogonalized: Variant
    winsorized: Variant
    pre_normalized: Variant
    default: Variant
    reloaded: Variant
    half_precision: Variant
    quantized: Variant
    repacked: Variant
    repacked_weights: list[tuple[Params4bit, Tensor]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(root, num_hidden_layers=4, **QUANTIZABLE_SIZES)
        plain: dict[str, Any] = {
            "orthogonalize_direction": False,
            "row_normalization": "none",
        }
        cls.plain = load(root, plain, orthogonalized=False, quantile=1.0)
        cls.orthogonalized = load(
            root,
            plain | {"orthogonalize_direction": True},
            orthogonalized=True,
            quantile=1.0,
        )
        cls.winsorized = load(
            root,
            plain | {"winsorization_quantile": 0.5},
            orthogonalized=False,
            quantile=0.5,
        )
        cls.pre_normalized = load(
            root,
            plain | {"row_normalization": "pre"},
            orthogonalized=False,
            quantile=1.0,
        )
        # The defaults: orthogonalized directions, no winsorization and full
        # row normalization with rank-3 adapters.
        cls.default = load(root, {}, orthogonalized=True, quantile=1.0)
        # The defaults, but with rank-2 adapters.
        cls.reloaded = load(
            root,
            {"full_normalization_lora_rank": 2},
            orthogonalized=True,
            quantile=1.0,
        )
        cls.half_precision = load(
            root,
            plain,
            orthogonalized=False,
            quantile=1.0,
            dtype="bfloat16",
        )
        # Quantized from bfloat16, so the weights are dequantized to bfloat16.
        cls.quantized = load(
            root,
            plain,
            orthogonalized=False,
            quantile=1.0,
            dtype="bfloat16",
            quantization="bnb_4bit",
        )
        # The same, with the 4-bit weights repacked after the residuals were
        # computed, as bitsandbytes does on a CPU with AVX512-BF16.
        cls.repacked = load(
            root,
            plain,
            orthogonalized=False,
            quantile=1.0,
            dtype="bfloat16",
            quantization="bnb_4bit",
        )
        cls.repacked_weights = repack_4_bit_weights(cls.repacked.model)

    def test_global_direction_interpolates_between_layers(self) -> None:
        directions = self.plain.directions
        # The same weight for every layer.
        parameters = Parameters(
            direction_index=None,
            weight_distributions={
                component: WeightDistribution(
                    max_weight=1.0,
                    max_weight_position=1.5,
                    min_weight=1.0,
                    min_weight_distance=2.0,
                )
                for component in ("attn.o_proj", "mlp.down_proj")
            },
        )

        # The last layer has no layer above it, so 3.0 gives its direction as is.
        for direction_index, lower, upper, fraction in [
            (0.25, 0, 1, 0.25),
            (1.5, 1, 2, 0.5),
            (2.75, 2, 3, 0.75),
            (3.0, 3, 3, 0.0),
        ]:
            with self.subTest(direction_index=direction_index):
                rule = (
                    f"In the global scope, direction_index {direction_index} ablates "
                    f"every layer along the normalized interpolation {fraction} of the "
                    f"way from layer {lower}'s direction to layer {upper}'s"
                )
                parameters.direction_index = direction_index
                v = unit(
                    (1 - fraction) * directions[lower] + fraction * directions[upper]
                )

                ablate(self, self.plain, parameters, rule)
                check_rank_one(
                    self,
                    self.plain,
                    {
                        component: [1.0] * 4
                        for component in parameters.weight_distributions
                    },
                    v.expand(4, -1),
                    rule,
                )

    def test_per_layer_scope_ablates_each_layer_along_its_own_direction(self) -> None:
        rule = (
            "In the per-layer scope, each layer is ablated along its own direction "
            "(the difference of the residual means of the bad and the good prompts), "
            "by the weight that its distance from max_weight_position gives, and not "
            "at all past min_weight_distance"
        )

        ablate(self, self.plain, PROFILE, rule)
        check_rank_one(self, self.plain, PROFILE_WEIGHTS, self.plain.directions, rule)

    def test_orthogonalized_direction(self) -> None:
        rule = (
            "With orthogonalize_direction, each layer is ablated along the part of "
            "its direction that is orthogonal to the residual mean of the good prompts"
        )
        self.assertFalse(
            torch.allclose(self.orthogonalized.directions, self.plain.directions),
            "The orthogonalization must change the directions of the tiny model",
        )

        ablate(self, self.orthogonalized, PROFILE, rule)
        check_rank_one(
            self,
            self.orthogonalized,
            PROFILE_WEIGHTS,
            self.orthogonalized.directions,
            rule,
        )

    def test_winsorized_direction(self) -> None:
        rule = (
            "With winsorization_quantile 0.5, the directions are computed from the "
            "residuals with their components clamped to the median of their magnitudes"
        )
        self.assertFalse(
            torch.allclose(self.winsorized.directions, self.plain.directions),
            "The winsorization must change the directions of the tiny model",
        )

        ablate(self, self.winsorized, PROFILE, rule)
        check_rank_one(
            self,
            self.winsorized,
            PROFILE_WEIGHTS,
            self.winsorized.directions,
            rule,
        )

    def test_pre_normalization(self) -> None:
        rule = (
            'With row_normalization = "pre", the row-normalized weights are ablated '
            "and their rows scaled back to the original norms"
        )

        ablate(self, self.pre_normalized, PROFILE, rule)
        check_rank_one(
            self,
            self.pre_normalized,
            PROFILE_WEIGHTS,
            self.pre_normalized.directions,
            rule,
            pre_normalized=True,
        )

    def test_full_normalization(self) -> None:
        for name, parameters, weights in [
            ("PROFILE", PROFILE, PROFILE_WEIGHTS),
            ("MLP_DISABLED", MLP_DISABLED, MLP_DISABLED_WEIGHTS),
        ]:
            with self.subTest(parameters=name):
                rule = (
                    "With the default settings (orthogonalized directions, "
                    'row_normalization = "full" with rank 3), each module is changed '
                    "by the best rank-3 approximation of the ablation that keeps the "
                    f"row norms, and with the parameters {name}, a module with a "
                    "weight of 0 is left unchanged"
                )

                ablate(self, self.default, parameters, rule)
                check_full_normalization(self, self.default, weights, 3, rule)

    def test_full_normalization_does_not_depend_on_the_random_state(self) -> None:
        rule = (
            'With row_normalization = "full", the adapters of a trial are the same '
            "whatever state the random number generator was in"
        )
        runs = []

        with torch.random.fork_rng():
            for seed in (1, 2):
                torch.manual_seed(seed)
                ablate(self, self.default, PROFILE, rule)
                runs.append(list(adapters(self.default)))

        for first, second in zip(*runs, strict=True):
            where = f"{rule}: layer {first.layer}, {first.component}"
            self.assertTrue(torch.equal(first.lora_a, second.lora_a), where)
            self.assertTrue(torch.equal(first.lora_b, second.lora_b), where)

    def test_lora_rank_and_reset_after_a_merge(self) -> None:
        rule = (
            'With row_normalization = "full" and full_normalization_lora_rank 2, '
            "each module is changed by the best rank-2 approximation of the "
            "ablation that keeps the row norms, also after the merged model was "
            "made, which removes the adapters: the next trial reloads the model and "
            "creates rank-2 adapters again"
        )

        with quietly():
            self.reloaded.model.get_merged_model()
            ablate(self, self.reloaded, PROFILE, rule)

        check_full_normalization(self, self.reloaded, PROFILE_WEIGHTS, 2, rule)

    def test_half_precision_weights_are_ablated_in_float32(self) -> None:
        rule = (
            "On a bfloat16 model, each layer is ablated relative to its weights "
            "converted to float32"
        )
        self.assertEqual(self.half_precision.model.dtype, torch.bfloat16, rule)

        ablate(self, self.half_precision, PROFILE, rule)
        check_rank_one(
            self,
            self.half_precision,
            PROFILE_WEIGHTS,
            self.half_precision.directions,
            rule,
        )

    def test_quantized_weights_are_ablated_dequantized(self) -> None:
        rule = (
            "On a 4-bit model, each layer is ablated relative to its weights "
            "dequantized and converted to float32"
        )
        self.assertTrue(
            all(adapter.quantized for adapter in adapters(self.quantized)),
            "Every module of the tiny model must be quantized to 4 bits",
        )

        ablate(self, self.quantized, PROFILE, rule)
        check_rank_one(
            self,
            self.quantized,
            PROFILE_WEIGHTS,
            self.quantized.directions,
            rule,
        )

    def test_repacked_quantized_weights_are_ablated_as_they_were(self) -> None:
        rule = (
            "On a CPU with AVX512-BF16, where bitsandbytes repacks the 4-bit weights "
            "for its kernel, each layer is ablated relative to the weights it had "
            "before the repacking"
        )
        self.assertEqual(
            len(self.repacked_weights), 28, "the tiny model must have 28 4-bit layers"
        )

        ablate(self, self.quantized, PROFILE, rule)
        ablate(self, self.repacked, PROFILE, rule)

        for expected, actual in zip(
            adapters(self.quantized), adapters(self.repacked), strict=True
        ):
            where = f"{rule}: layer {actual.layer}, {actual.component}"

            with self.subTest(layer=actual.layer, component=actual.component):
                self.assertTrue(torch.equal(actual.lora_b, expected.lora_b), where)

                if not expected.lora_a.any():
                    self.assertTrue(torch.equal(actual.lora_a, expected.lora_a), where)
                    continue

                error = (
                    actual.lora_a - expected.lora_a
                ).norm() / expected.lora_a.norm()
                self.assertLess(
                    error.item(),
                    REPACKING_ERROR,
                    f"{where}: lora_A must be vᵀ·W, up to the rounding of the "
                    "weights' scales by the repacking",
                )

        assert_still_repacked(self, self.repacked_weights, rule)


class ModifierNameTests(unittest.TestCase):
    def test_modifier_name(self) -> None:
        heretic_settings = InitOnlySettings.model_validate({"model": "unused"})

        for orthogonalize, normalization, name in [
            (
                True,
                RowNormalization.FULL,
                "Magnitude-Preserving Orthogonal Ablation (MPOA)",
            ),
            (True, RowNormalization.PRE, "Projected Abliteration"),
            (True, RowNormalization.NONE, "Projected Abliteration"),
            (False, RowNormalization.FULL, "Abliteration"),
            (False, RowNormalization.PRE, "Abliteration"),
            (False, RowNormalization.NONE, "Abliteration"),
        ]:
            with self.subTest(orthogonalize=orthogonalize, normalization=normalization):
                settings = AbliterationSettings(
                    orthogonalize_direction=orthogonalize,
                    row_normalization=normalization,
                )
                abliteration = Abliteration(
                    heretic_settings=heretic_settings,
                    settings=settings,
                )
                self.assertEqual(
                    abliteration.modifier_name,
                    name,
                    f"With orthogonalize_direction = {orthogonalize} and "
                    f'row_normalization = "{normalization.value}", the modifier is '
                    f'called "{name}"',
                )


if __name__ == "__main__":
    unittest.main()
