# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
The tiny model loaded with heretic for the module I/O tests, and the test data
they swap into it.
"""

import io
import tempfile
import unittest
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import cast

import torch
from tiny_model import BAD_PROMPTS, GOOD_PROMPTS, write_tiny_model
from torch import Tensor
from torch.nn import Linear, Module, ModuleDict, ModuleList
from transformers import LlamaForCausalLM
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaMLP,
    LlamaModel,
)

from heretic.config import InitOnlySettings
from heretic.model import Model, ModuleIO
from heretic.utils import Prompt

# Prompts of different lengths, so that left padding puts the final token of each
# at position -1 and pads the shorter ones. There are three, so that the prompt
# count differs from the tiny model's two layers and from the batch size of 2.
PROMPTS = [
    Prompt(system="", user=user)
    for user in [GOOD_PROMPTS[1], GOOD_PROMPTS[2], GOOD_PROMPTS[5]]
]
# Five prompts give batches of 2, 2 and 1 prompts.
BATCHED_PROMPTS = PROMPTS + [
    Prompt(system="", user=user) for user in [BAD_PROMPTS[0], BAD_PROMPTS[1]]
]
BATCH_SIZE = 2

# The input and output of each invocation of a module, in invocation order.
Calls = dict[Module, list[tuple[Tensor, Tensor]]]
# For each layer, the modules that heretic must capture, by component and module index.
Layout = list[dict[str, dict[int, Module]]]


class TinyModelTestCase(unittest.TestCase):
    """
    Writes the tiny model once, and loads it with heretic for each test, so that
    the modules a test swaps in don't outlive it.
    """

    directory: Path
    model: Model

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(cls.directory)

    def setUp(self) -> None:
        # The loading messages are shown only if loading fails.
        output = io.StringIO()
        try:
            with redirect_stdout(output), redirect_stderr(output):
                self.model = Model(
                    InitOnlySettings(
                        model=(self.directory / "tiny-model").as_posix(),
                        batch_size=BATCH_SIZE,
                        # Offloading collects garbage after each call of
                        # get_residuals, which takes about a second here.
                        offload_outputs_to_cpu=False,
                    )
                )
        except Exception as error:
            raise self.failureException(
                f"heretic failed to load the tiny model:\n{output.getvalue()}"
            ) from error

    def decoder(self) -> LlamaModel:
        assert isinstance(self.model.model, LlamaForCausalLM)
        return self.model.model.model

    def layers(self) -> list[LlamaDecoderLayer]:
        # This cast is valid because the tiny model is a Llama model.
        return cast(list[LlamaDecoderLayer], list(self.decoder().layers))

    def layout(self) -> Layout:
        # The modules of a Llama layer that heretic modifies.
        return [
            {
                "attn.o_proj": {0: layer.self_attn.o_proj},
                "mlp.down_proj": {0: layer.mlp.down_proj},
            }
            for layer in self.layers()
        ]

    def capture(self, prompts: list[Prompt], batched: bool = False) -> ModuleIO:
        try:
            if batched:
                return self.model.get_module_io_batched(prompts)
            return self.model.get_module_io(prompts)
        except Exception as error:
            raise self.failureException(
                "capturing the module I/O of a real model must not raise, "
                f"but it raised {error!r}"
            ) from error

    def swap_mlp(
        self, layer_index: int, route: Callable[["RoutedMLP", Tensor], Tensor]
    ) -> "RoutedMLP":
        layer = self.layers()[layer_index]
        mlp = RoutedMLP(layer.mlp, route)
        layer.register_module("mlp", mlp)
        return mlp

    def rejection(self, rule: str) -> str:
        """
        Runs get_module_io, which must raise ValueError and remove its hooks,
        and returns the error message.
        """

        modules = modules_of(self.layout()) + [
            expert
            for layer in self.layers()
            if isinstance(layer.mlp, RoutedMLP)
            for expert in layer.mlp.routed
        ]

        with self.assertRaises(Exception, msg=rule) as raised:
            self.model.get_module_io(PROMPTS)

        self.assertIsInstance(raised.exception, ValueError, rule)
        self.assertHooksRemoved(modules)
        return str(raised.exception)

    def check(self, layout: Layout, prompts: list[Prompt], batched: bool) -> Calls:
        embed_tokens = self.decoder().embed_tokens
        with recording([embed_tokens, *modules_of(layout)]) as calls:
            module_io = self.capture(prompts, batched)

        self.assertRanInBatches(
            calls[embed_tokens], prompts, BATCH_SIZE if batched else len(prompts)
        )
        self.assertCaptured(module_io, layout, calls, len(prompts))
        self.assertHooksRemoved(modules_of(layout))
        return calls

    def assertRanInBatches(
        self,
        calls: list[tuple[Tensor, Tensor]],
        prompts: list[Prompt],
        batch_size: int,
    ) -> None:
        # The token IDs of each forward pass, in the order the passes ran.
        texts = [
            text
            for input_ids, _ in calls
            for text in self.model.tokenizer.batch_decode(input_ids)
        ]
        rule = (
            "the model must run on each prompt once, for one new token, in the "
            "order of the prompts"
        )
        self.assertEqual(len(texts), len(prompts), rule)
        for text, prompt in zip(texts, prompts):
            self.assertIn(prompt.user, text, rule)

        self.assertEqual(
            [len(input_ids) for input_ids, _ in calls],
            [
                len(prompts[start : start + batch_size])
                for start in range(0, len(prompts), batch_size)
            ],
            "the prompts must run in batches of the batch size when batched, "
            "and in one batch otherwise",
        )

    def shape(self, mlp: "RoutedMLP", message: str) -> tuple[int, ...]:
        # The shape of the first input of the MLP's down projection.
        if not mlp.shapes:
            self.fail(
                "the error must come from the module with the bad I/O, but "
                f"get_module_io failed before that module ran: {message}"
            )
        return mlp.shapes[0]

    def assertCaptured(
        self,
        module_io: ModuleIO,
        layout: Layout,
        calls: Calls,
        prompt_count: int,
    ) -> None:
        self.assertEqual(
            [
                {name: sorted(modules) for name, modules in layer.items()}
                for layer in module_io
            ],
            [
                {name: sorted(modules) for name, modules in layer.items()}
                for layer in layout
            ],
            "every module that ran must be captured under its layer, component "
            "and module index, and nothing else",
        )

        for layer_index, layer in enumerate(layout):
            for component, modules in layer.items():
                for module_index, module in modules.items():
                    captured = module_io[layer_index][component][module_index]
                    for name, actual, invocations in zip(
                        ["input", "output"], captured, zip(*calls[module]), strict=True
                    ):
                        expected = torch.cat(
                            [
                                final_tokens(tensor, prompt_count)
                                for tensor in invocations
                            ]
                        )
                        where = (
                            f"layer {layer_index}, {component}, module {module_index}"
                        )
                        self.assertEqual(
                            actual.device.type,
                            "cpu",
                            f"{where}: the captured {name} must be on the CPU",
                        )
                        self.assertTrue(
                            torch.equal(actual, expected),
                            f"{where}: the captured {name} must be the module's {name} "
                            "at the final token of each prompt, from every invocation in "
                            f"order (shape {tuple(actual.shape)}, expected "
                            f"{tuple(expected.shape)})",
                        )

    def assertHooksRemoved(self, modules: Iterable[Module]) -> None:
        for module in modules:
            self.assertEqual(
                len(module._forward_hooks),
                0,
                "get_module_io must remove the hooks it registered, also when it fails",
            )


def modules_of(layout: Layout) -> list[Module]:
    return [
        module
        for layer in layout
        for modules in layer.values()
        for module in modules.values()
    ]


@contextmanager
def recording(modules: Iterable[Module]) -> Iterator[Calls]:
    """
    Records the input and output of every invocation of the given modules,
    with forward hooks of the test's own.
    """

    calls: Calls = {module: [] for module in modules}

    def hook(module: Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        calls[module].append(
            (inputs[0].detach().clone().cpu(), output.detach().clone().cpu())
        )

    handles = [module.register_forward_hook(hook) for module in calls]
    try:
        yield calls
    finally:
        for handle in handles:
            handle.remove()


def final_tokens(tensor: Tensor, prompt_count: int) -> Tensor:
    # The rows of the 2D tensors the test modules produce are the positions of
    # one prompt after another.
    if tensor.dim() == 2:
        tensor = tensor.reshape(prompt_count, -1, tensor.shape[-1])
    return tensor[:, -1]


class RoutedMLP(Module):
    """
    The MLP of a layer of the tiny model, as the shared expert of an MoE block
    with two routed experts. `route` calls the down projections the way the MoE
    blocks of some models do. Records the shape of each down projection input.
    """

    def __init__(self, mlp: LlamaMLP, route: Callable[["RoutedMLP", Tensor], Tensor]):
        super().__init__()
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.down_proj: Module = mlp.down_proj
        self.act_fn = mlp.act_fn
        self.routed = [
            Linear(mlp.down_proj.in_features, mlp.down_proj.out_features)
            for _ in range(2)
        ]
        # Where heretic finds the routed experts of MoE models such as Qwen3.
        self.experts = ModuleList(
            ModuleDict({"down_proj": expert}) for expert in self.routed
        )
        self.route = route
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, hidden_states: Tensor) -> Tensor:
        rows = self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        self.shapes.append(tuple(rows.shape))
        return self.route(self, rows)


def flattened(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    # As the shared expert of Qwen3.5 MoE: (prompt * position, component).
    return mlp.down_proj(rows.flatten(0, 1)).unflatten(0, rows.shape[:2])


def first_rows(count: int) -> Callable[[RoutedMLP, Tensor], Tensor]:
    def route(mlp: RoutedMLP, rows: Tensor) -> Tensor:
        # Like a routed expert, which gets only some of the tokens.
        flat = rows.flatten(0, 1)
        output = mlp.down_proj(flat[:count])
        rest = output.new_zeros(flat.shape[0] - count, output.shape[1])
        return torch.cat([output, rest]).unflatten(0, rows.shape[:2])

    return route
