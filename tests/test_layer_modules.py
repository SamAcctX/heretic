# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, wait
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import transformers
from heretic_cli import (
    check_run,
    isolated_settings_sources,
    run_heretic,
    run_result,
    start_runs,
)
from tiny_model import write_tiny_model
from torch.nn import Linear, Module, ModuleList, Parameter
from transformers.utils import logging

from heretic.config import Settings
from heretic.errors import HereticError
from heretic.model import Model, get_attribute

# The values that every tiny model below shares with the one of write_tiny_model.
COMMON = {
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

MOE = {"moe_intermediate_size": 8, "num_experts": 4, "num_experts_per_tok": 2}

# For each architecture: its config class, its model class, and what its config
# adds to COMMON.
# Each has two layers; the hybrid ones have one layer of each kind.
ARCHITECTURES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
    "qwen3-moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", MOE | {"head_dim": 8}),
    "qwen2-moe": (
        "Qwen2MoeConfig",
        "Qwen2MoeForCausalLM",
        MOE | {"shared_expert_intermediate_size": 8},
    ),
    "qwen3.5-moe": (
        "Qwen3_5MoeTextConfig",
        "Qwen3_5MoeForCausalLM",
        MOE
        | {
            "shared_expert_intermediate_size": 8,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"],
        },
    ),
    "deepseek-v4": (
        "DeepseekV4Config",
        "DeepseekV4ForCausalLM",
        {"n_routed_experts": 4},
    ),
    "lfm2": (
        "Lfm2Config",
        "Lfm2ForCausalLM",
        {"layer_types": ["conv", "full_attention"]},
    ),
    "lfm2-moe": (
        "Lfm2MoeConfig",
        "Lfm2MoeForCausalLM",
        MOE | {"num_dense_layers": 1, "layer_types": ["conv", "full_attention"]},
    ),
    "granite-moe-hybrid": (
        "GraniteMoeHybridConfig",
        "GraniteMoeHybridForCausalLM",
        {
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "shared_intermediate_size": 8,
            "layer_types": ["mamba", "attention"],
            "mamba_d_state": 8,
            "mamba_n_heads": 2,
            "mamba_d_head": 16,
            "mamba_n_groups": 1,
        },
    ),
    "gpt2": (
        "GPT2Config",
        "GPT2LMHeadModel",
        {"n_embd": 16, "n_layer": 2, "n_head": 2, "n_positions": 128},
    ),
    "phi": ("PhiConfig", "PhiForCausalLM", {}),
}

# The modules that get_layer_modules looks up, in the order of its lookups and of
# its error message: for each, its component and a layer of the models above that
# has it.
LOOKUPS = (
    ("self_attn.o_proj", "attn.o_proj", "llama", 0),
    ("linear_attn.out_proj", "attn.o_proj", "qwen3.5-moe", 0),
    ("self_attn.o_b_proj", "attn.o_proj", "deepseek-v4", 0),
    ("mlp.down_proj", "mlp.down_proj", "llama", 0),
    ("mlp.shared_experts.down_proj", "mlp.down_proj", "deepseek-v4", 0),
    ("mlp.shared_expert.down_proj", "mlp.down_proj", "qwen3.5-moe", 0),
    ("conv.out_proj", "attn.o_proj", "lfm2", 0),
    ("feed_forward.w2", "mlp.down_proj", "lfm2", 0),
    ("self_attn.out_proj", "attn.o_proj", "lfm2", 1),
    ("shared_mlp.output_linear", "mlp.down_proj", "granite-moe-hybrid", 0),
)

# Where get_layer_modules looks for experts that are separate modules (none of the
# models above has them), and the name of each expert's down projection.
EXPERT_LOOPS = (
    ("mlp", "down_proj"),
    ("block_sparse_moe", "w2"),
    ("feed_forward", "w2"),
    ("moe", "output_linear"),
)


def write_model(root: Path, name: str) -> Path:
    """
    Writes a tiny random model of the named architecture to root / name,
    with the tokenizer of write_tiny_model, which must be in root.
    """

    directory = root / name
    shutil.copytree(root / "tiny-model", directory)
    (directory / "model.safetensors").unlink()
    (directory / "config.json").unlink()
    tokenizer = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_size = len(tokenizer["model"]["vocab"])
    config_class, model_class, values = ARCHITECTURES[name]
    config = getattr(transformers, config_class)(
        **(COMMON | values | {"vocab_size": vocab_size})
    )
    torch.manual_seed(0)
    logging.disable_progress_bar()
    getattr(transformers, model_class)(config).save_pretrained(directory)
    logging.enable_progress_bar()
    return directory


def load(directory: Path) -> tuple[Model, str]:
    """Loads the model through the real Model, and returns it with its output."""

    with isolated_settings_sources():
        settings = Settings(model=directory.as_posix())
    output = io.StringIO()
    # Without the progress bars and the notices about missing optional kernels.
    verbosity = logging.get_verbosity()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    with contextlib.redirect_stdout(output):
        model = Model(settings)
    logging.enable_progress_bar()
    logging.set_verbosity(verbosity)
    return model, output.getvalue()


def at(parent: Any, path: str) -> Any:
    """Returns the attribute at the given dotted path of an object."""

    for attribute in path.split(".") if path else []:
        parent = getattr(parent, attribute)
    return parent


@contextlib.contextmanager
def replaced(parent: Any, attribute: str, replacement: Any) -> Iterator[None]:
    """
    Puts the replacement at the attribute of parent, and puts back what was there, if
    anything, afterwards.
    """

    original = getattr(parent, attribute, None)
    if original is not None:
        delattr(parent, attribute)
    setattr(parent, attribute, replacement)
    try:
        yield
    finally:
        delattr(parent, attribute)
        if original is not None:
            setattr(parent, attribute, original)


def layers(model: Model) -> list[Module]:
    # Read independently of Model.get_layers: the layers of a causal LM.
    return list(at(model.model, "model.layers"))


class GatedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = Linear(16, 16, bias=False)
        self.linear = Linear(16, 16, bias=False)


class NestedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.linear = GatedOutputProjection()


def holding(**children: Module | Parameter) -> Module:
    """Returns a module with the given children."""

    module = Module()
    for name, child in children.items():
        setattr(module, name, child)
    return module


def experts(attribute: str, *weights: Module | Parameter) -> Module:
    """
    Returns a module whose experts are separate modules, one for each weight,
    which is the expert's down projection, at the given attribute.
    """

    return holding(
        experts=ModuleList(holding(**{attribute: weight}) for weight in weights)
    )


class LayerModulesTests(unittest.TestCase):
    directories: dict[str, Path]
    loaded: dict[str, tuple[Model, str]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(root)
        cls.directories = {
            name: write_model(root, name)
            for name in ARCHITECTURES
            if name not in {"gpt2", "phi"}
        }
        cls.loaded = {}

    def load(self, name: str) -> tuple[Model, str]:
        # Loaded when a test first needs it, so that a model that fails to load
        # fails the tests that use it, not all tests of the class.
        if name not in self.loaded:
            try:
                self.loaded[name] = load(self.directories[name])
            except Exception as error:
                self.fail(
                    f"the tiny {name} model must load through the real Model: "
                    f"{type(error).__name__}: {error}"
                )
        return self.loaded[name]

    def layer(self, name: str, index: int) -> Module:
        return layers(self.load(name)[0])[index]

    @contextlib.contextmanager
    def swapped(
        self, name: str, index: int, path: str, replacement: Any
    ) -> Iterator[None]:
        """
        Puts the replacement at the attribute path of a layer of the named model,
        and puts back what was there, if anything, afterwards.
        """

        parent_path, _, attribute = path.rpartition(".")
        with replaced(at(self.layer(name, index), parent_path), attribute, replacement):
            yield

    def outcome(
        self, name: str, index: int, rule: str
    ) -> Future[dict[str, list[Module]]]:
        """
        Runs get_layer_modules of a layer of the named model in a thread of its own,
        so that a loop that doesn't end fails the test with its rule, and returns
        what it returned or raised.
        """

        model = self.load(name)[0]
        outcome: Future[dict[str, list[Module]]] = Future()

        def run() -> None:
            try:
                outcome.set_result(model.get_layer_modules(index))
            except Exception as error:
                outcome.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        wait([outcome], timeout=10)
        self.assertTrue(
            outcome.done(), f"{rule}: get_layer_modules did not end in 10 seconds"
        )
        return outcome

    def layer_modules(
        self, name: str, index: int, rule: str
    ) -> dict[str, list[Module]]:
        """
        Returns get_layer_modules of a layer of the named model. An error fails the
        test with its rule.
        """

        outcome = self.outcome(name, index, rule)
        error = outcome.exception()
        if error is not None:
            self.fail(f"{rule}: {type(error).__name__}: {error}")
        return outcome.result()

    def assert_modules(
        self, name: str, rule: str, expected: list[dict[str, list[str]]]
    ) -> None:
        """
        Checks that get_layer_modules returns, for each layer of the named model,
        exactly the modules at the given attribute paths of the layer.
        """

        model_layers = layers(self.load(name)[0])
        self.assertEqual(len(model_layers), len(expected), "the test's own model")

        for index, (layer, components) in enumerate(zip(model_layers, expected)):
            message = f"{rule} (layer {index} of {name})"
            self.assertEqual(
                self.layer_modules(name, index, message),
                {
                    component: [at(layer, path) for path in paths]
                    for component, paths in components.items()
                },
                message,
            )

    def test_dense_model(self) -> None:
        dense = {
            "attn.o_proj": ["self_attn.o_proj"],
            "mlp.down_proj": ["mlp.down_proj"],
        }
        self.assert_modules(
            "llama",
            "a dense model's attention and MLP output projections are modified",
            [dense, dense],
        )

    def test_fused_experts_are_left_out(self) -> None:
        attention = {"attn.o_proj": ["self_attn.o_proj"]}
        self.assert_modules(
            "qwen3-moe",
            "the fused routed experts of an MoE model are not modules to modify, "
            "and are left out without an error",
            [attention, attention],
        )

    def test_shared_expert(self) -> None:
        layer = {
            "attn.o_proj": ["self_attn.o_proj"],
            "mlp.down_proj": ["mlp.shared_expert.down_proj"],
        }
        self.assert_modules(
            "qwen2-moe",
            "the down projection of an MoE model's shared expert is modified",
            [layer, layer],
        )

    def test_linear_attention(self) -> None:
        shared_expert = {"mlp.down_proj": ["mlp.shared_expert.down_proj"]}
        self.assert_modules(
            "qwen3.5-moe",
            "the out projection of linear attention layers is modified",
            [
                {"attn.o_proj": ["linear_attn.out_proj"]} | shared_expert,
                {"attn.o_proj": ["self_attn.o_proj"]} | shared_expert,
            ],
        )

    def test_shared_experts(self) -> None:
        layer = {
            "attn.o_proj": ["self_attn.o_b_proj"],
            "mlp.down_proj": ["mlp.shared_experts.down_proj"],
        }
        self.assert_modules(
            "deepseek-v4",
            "DeepSeek V4's o_b_proj and its shared experts' down projection "
            "are modified",
            [layer, layer],
        )

    def test_lfm2_blocks(self) -> None:
        self.assert_modules(
            "lfm2",
            "the out projections of LFM2's convolution and attention blocks and "
            "its feed forward w2 are modified",
            [
                {
                    "attn.o_proj": ["conv.out_proj"],
                    "mlp.down_proj": ["feed_forward.w2"],
                },
                {
                    "attn.o_proj": ["self_attn.out_proj"],
                    "mlp.down_proj": ["feed_forward.w2"],
                },
            ],
        )

    def test_lfm2_moe_blocks(self) -> None:
        self.assert_modules(
            "lfm2-moe",
            "LFM2-MoE's dense layer is modified like LFM2's, and its MoE layer "
            "only in the attention",
            [
                {
                    "attn.o_proj": ["conv.out_proj"],
                    "mlp.down_proj": ["feed_forward.w2"],
                },
                {"attn.o_proj": ["self_attn.out_proj"]},
            ],
        )

    def test_granite_shared_mlp(self) -> None:
        shared_mlp = {"mlp.down_proj": ["shared_mlp.output_linear"]}
        self.assert_modules(
            "granite-moe-hybrid",
            "Granite MoE Hybrid's shared MLP is modified in every layer",
            [shared_mlp, {"attn.o_proj": ["self_attn.o_proj"]} | shared_mlp],
        )

    def test_modifiable_components_of_all_layers(self) -> None:
        # Granite MoE Hybrid's first layer has fewer components, LFM2-MoE's last.
        for name in "granite-moe-hybrid", "lfm2-moe":
            with self.subTest(name):
                self.assertEqual(
                    self.load(name)[0].get_modifiable_components(),
                    ["attn.o_proj", "mlp.down_proj"],
                    "the modifiable components are those of all layers, also when "
                    "the first or the last layer has fewer",
                )

    def test_fused_experts_are_named(self) -> None:
        for name, experts in {
            "qwen3-moe": "mlp.experts",
            "qwen2-moe": "mlp.experts",
            "qwen3.5-moe": "mlp.experts",
            "deepseek-v4": "mlp.experts",
            "lfm2-moe": "feed_forward.experts",
            "granite-moe-hybrid": "block_sparse_moe.experts",
            "llama": None,
            "lfm2": None,
        }.items():
            with self.subTest(name):
                lines = [
                    line
                    for line in self.load(name)[1].splitlines()
                    if "Not modifiable" in line
                ]
                self.assertEqual(
                    lines,
                    [f"* Not modifiable: the routed experts in {experts}"]
                    if experts
                    else [],
                    "the routed experts fused into tensors, and only they, must be "
                    f"named as not modifiable when the model is loaded\n\n"
                    f"{self.load(name)[1]}",
                )

    def test_unmodifiable_experts_are_named(self) -> None:
        moe = layers(self.load("qwen3-moe")[0])
        # Real fused experts at two places of the first layer, found in the order
        # that is not the sorted one, and separate experts, which are modified.
        with (
            self.swapped("llama", 0, "mlp.experts", at(moe[0], "mlp.experts")),
            self.swapped(
                "llama",
                0,
                "block_sparse_moe",
                holding(experts=at(moe[1], "mlp.experts")),
            ),
            self.swapped("llama", 0, "moe", experts("output_linear", Linear(32, 16))),
            self.swapped("llama", 1, "moe", experts("output_linear", Linear(32, 16))),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.load("llama")[0].print_unmodifiable_experts()

        self.assertEqual(
            " ".join(output.getvalue().split()),
            "* Not modifiable: the routed experts in block_sparse_moe.experts, "
            "mlp.experts",
            "the experts of which no module is modified, in any layer, must be "
            "named sorted and separated by commas, and experts that are modified "
            "must not be named",
        )

    def test_two_modules_of_one_component(self) -> None:
        rule = (
            "all modules of a component in a layer are modified, in the order "
            "they are found"
        )
        shared_expert = holding(down_proj=Linear(32, 16))

        with self.swapped("llama", 0, "mlp.shared_expert", shared_expert):
            modules = self.layer_modules("llama", 0, rule).get("mlp.down_proj")

        self.assertEqual(
            modules,
            [at(self.layer("llama", 0), "mlp.down_proj"), shared_expert.down_proj],
            rule,
        )

    def test_experts_that_are_separate_modules(self) -> None:
        rule = (
            "each of the experts that are separate modules is modified at its down "
            "projection, in order, wherever experts are looked for"
        )
        layer = self.layer("llama", 0)
        o_proj, down_proj = at(layer, "self_attn.o_proj"), at(layer, "mlp.down_proj")

        for parent, attribute in EXPERT_LOOPS:
            with self.subTest(parent):
                weights = [Linear(32, 16), Linear(32, 16)]
                # In place of the Llama's MLP, or next to it.
                dense = [] if parent == "mlp" else [down_proj]

                with self.swapped("llama", 0, parent, experts(attribute, *weights)):
                    modules = self.layer_modules("llama", 0, f"{rule} ({parent})")

                self.assertEqual(
                    modules,
                    {"attn.o_proj": [o_proj], "mlp.down_proj": dense + weights},
                    f"{rule} ({parent}.experts)",
                )

    def test_fused_experts_wherever_experts_are_looked_for(self) -> None:
        rule = (
            "experts fused into one module are left out without an error, wherever "
            "experts are looked for"
        )
        layer = self.layer("llama", 0)
        o_proj, down_proj = at(layer, "self_attn.o_proj"), at(layer, "mlp.down_proj")
        fused = at(self.layer("qwen3-moe", 0), "mlp.experts")

        for parent, _ in EXPERT_LOOPS:
            with self.subTest(parent):
                with self.swapped("llama", 0, parent, holding(experts=fused)):
                    modules = self.layer_modules("llama", 0, f"{rule} ({parent})")

                self.assertEqual(
                    modules,
                    {"attn.o_proj": [o_proj]}
                    | ({} if parent == "mlp" else {"mlp.down_proj": [down_proj]}),
                    f"{rule} ({parent}.experts)",
                )

    def o_proj_modules(self, projection: Module, rule: str) -> list[Module] | None:
        with self.swapped("llama", 0, "self_attn.o_proj", projection):
            return self.layer_modules("llama", 0, rule).get("attn.o_proj")

    def test_gated_output_projection(self) -> None:
        rule = "an o_proj that wraps its Linear in .linear is modified at that Linear"
        projection = GatedOutputProjection()
        self.assertEqual(
            self.o_proj_modules(projection, rule), [projection.linear], rule
        )

    def test_nested_output_projection(self) -> None:
        rule = "an o_proj is unwrapped through .linear until a Linear is reached"
        projection = NestedOutputProjection()
        self.assertEqual(
            self.o_proj_modules(projection, rule), [projection.linear.linear], rule
        )

    def test_custom_output_projection_without_linear(self) -> None:
        rule = "an o_proj without a Linear in .linear is kept as it is"
        projection = Module()
        self.assertEqual(self.o_proj_modules(projection, rule), [projection], rule)

    def test_custom_output_projection_with_a_tensor_at_linear(self) -> None:
        rule = "an o_proj whose .linear is not a module, such as a tensor, is kept as it is"
        projection = holding(linear=Parameter(torch.zeros(16, 16)))
        self.assertEqual(self.o_proj_modules(projection, rule), [projection], rule)

    def test_tensor_in_place_of_a_module(self) -> None:
        rule = (
            "a tensor where a module to modify is expected must be a HereticError "
            "(exit status 1) naming the component and the layer class, not be left "
            "out silently"
        )
        tensor = Parameter(torch.zeros(16, 16))
        cases = [
            (path, component, name, index, tensor)
            for path, component, name, index in LOOKUPS
        ] + [
            (
                parent,
                "mlp.down_proj",
                "llama",
                0,
                experts(attribute, Linear(16, 16), tensor),
            )
            for parent, attribute in EXPERT_LOOPS
        ]

        for path, component, name, index, replacement in cases:
            with self.subTest(path):
                message = f"{rule} ({path} of {name})"
                with self.swapped(name, index, path, replacement):
                    error = self.outcome(name, index, message).exception()

                self.assertIs(type(error), HereticError, f"{message}: {error!r}")
                self.assertEqual(
                    str(error),
                    f"Unexpected Tensor in {component} of "
                    f"{type(self.layer(name, index)).__name__} - expected nn.Module",
                    message,
                )

    def test_none_in_place_of_a_module(self) -> None:
        rule = "a lookup that finds neither a module nor a tensor, such as None, is left out without an error"
        o_proj = at(self.layer("llama", 0), "self_attn.o_proj")

        with self.swapped("llama", 0, "mlp.down_proj", None):
            modules = self.layer_modules("llama", 0, rule)

        self.assertEqual(modules, {"attn.o_proj": [o_proj]}, rule)

    def test_layers_where_multimodal_models_have_them_come_first(self) -> None:
        rule = (
            "the layers at model.language_model.layers, where most multimodal models "
            "have them, must be found before those at model.layers"
        )
        model = self.load("llama")[0]
        there = ModuleList(layers(model))

        with replaced(
            at(model.model, "model"), "language_model", SimpleNamespace(layers=there)
        ):
            self.assertIs(model.get_layers(), there, rule)

    def test_layers_that_are_not_a_module_list_are_passed_over(self) -> None:
        rule = "layers that are not a ModuleList must be passed over"
        model = self.load("llama")[0]
        # A plain list of the layers, where most multimodal models have theirs.
        language_model = SimpleNamespace(layers=layers(model))

        with replaced(at(model.model, "model"), "language_model", language_model):
            self.assertIs(model.get_layers(), at(model.model, "model.layers"), rule)

    def test_layers_that_are_not_a_module_list_are_not_supported(self) -> None:
        rule = "layers that are not a ModuleList must be reported as not supported"
        model = self.load("llama")[0]

        # A plain list of the same layers.
        with (
            replaced(at(model.model, "model"), "layers", layers(model)),
            self.assertRaisesRegex(
                HereticError,
                r"^LlamaForCausalLM is not supported: its layers are neither at ",
                msg=rule,
            ),
        ):
            model.get_layers()


class GetAttributeTests(unittest.TestCase):
    def get(self, obj: object, path: str, rule: str) -> Any:
        try:
            return get_attribute(obj, path)
        except AttributeError as error:
            self.fail(f"{rule}, instead of raising {error!r}")

    def test_the_path_is_followed_from_its_first_name(self) -> None:
        rule = "get_attribute(layer, 'mlp.down_proj') must return layer.mlp.down_proj"
        down_proj, other = Linear(2, 2), Linear(2, 2)
        # Both mlp.down_proj and down_proj.mlp exist, with different modules.
        layer = holding(mlp=holding(down_proj=down_proj), down_proj=holding(mlp=other))

        self.assertIs(self.get(layer, "mlp.down_proj", rule), down_proj, rule)

    def test_what_is_at_the_path_is_returned_as_it_is(self) -> None:
        rule = (
            "a tensor at the path must be returned, so that get_layer_modules can "
            "report it"
        )
        weight = Parameter(torch.zeros(2))
        layer = holding(mlp=holding(down_proj=weight))

        self.assertIs(self.get(layer, "mlp.down_proj", rule), weight, rule)

    def test_a_missing_name_raises_attribute_error(self) -> None:
        layer = holding(mlp=holding(down_proj=Linear(2, 2)))

        for path, missing in [("self_attn.o_proj", "self_attn"), ("mlp.w2", "w2")]:
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(
                    AttributeError,
                    f"has no attribute '{missing}'",
                    msg="a name that is missing on the way must raise AttributeError "
                    "naming it, which the lookups of get_layer_modules skip",
                ),
            ):
                get_attribute(layer, path)


class LayerDiscoveryCliTests(unittest.TestCase):
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(root)
        tiny_model = f'model = "{(root / "tiny-model").as_posix()}"'

        models = {
            name: write_model(root, name) for name in ("qwen3-moe", "gpt2", "phi")
        }

        def run(name: str, environment: Mapping[str, str] = {}, **options: Any):
            model = f'model = "{models[name].as_posix()}"'
            return partial(
                run_heretic,
                root / f"run-{name}-{len(environment)}",
                (),
                {"config.toml": config.replace(tiny_model, model)},
                "",
                environment=environment,
                **options,
            )

        optimized = {"PYTHONOPTIMIZE": "1"}
        cls.runs = start_runs(
            cls,
            {
                # Stopped once the model is loaded: what follows is the ordinary run.
                "qwen3-moe": run(
                    "qwen3-moe", stop=lambda output: "Resident system RAM" in output
                ),
                "gpt2": run("gpt2"),
                "phi": run("phi"),
                "gpt2 optimized": run("gpt2", optimized),
                "phi optimized": run("phi", optimized),
            },
        )

    def test_fused_experts_are_named(self) -> None:
        rule = (
            "the routed experts that are fused into tensors must be named as not "
            "modifiable, below the modifiable components"
        )
        result = run_result(self, self.runs["qwen3-moe"], rule)
        self.assertRegex(
            result.stdout,
            r"Modifiable components:\n  \* attn\.o_proj: 2 modules total\n"
            r"\* Not modifiable: the routed experts in mlp\.experts\n",
            f"{rule}\n\n{result.stdout}",
        )
        self.assertNotIn("Traceback", result.stdout, "without crashing")

    def check_unsupported(self, run: str, rule: str, message: str) -> None:
        check_run(self, self.runs[run], rule, 1, message)

    def test_model_without_layers(self) -> None:
        for run in "gpt2", "gpt2 optimized":
            with self.subTest(run):
                self.check_unsupported(
                    run,
                    "a model whose layers are not where Heretic looks for them "
                    "must be reported as not supported",
                    r"\nError: GPT2LMHeadModel is not supported: its layers are neither "
                    r"at model\.language_model\.layers nor at model\.layers\n",
                )

    def test_layer_without_modules(self) -> None:
        *paths, last = (path for path, *_ in LOOKUPS)
        message = (
            "PhiDecoderLayer is not supported: none of its modules is at "
            f"{', '.join(paths)} or {last}"
        )
        for run in "phi", "phi optimized":
            with self.subTest(run):
                self.check_unsupported(
                    run,
                    "a model whose layers have none of the modules Heretic modifies "
                    "must be reported as not supported, naming every place it looks, "
                    "also under python -O",
                    rf"\nError: {re.escape(message)}\n",
                )


if __name__ == "__main__":
    unittest.main()
