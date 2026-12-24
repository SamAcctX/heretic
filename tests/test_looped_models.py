# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from copy import deepcopy
from math import ceil
from typing import overload

import torch
from module_io_case import (
    BATCH_SIZE,
    BATCHED_PROMPTS,
    PROMPTS,
    RoutedMLP,
    TinyModelTestCase,
    first_rows,
    flattened,
    recording,
)
from torch import Tensor
from torch.nn import Module, ModuleList

from heretic.utils import Prompt


class _LoopedLayers(ModuleList):
    """
    The decoder layers of a model that invokes some of them more than once, as
    Dory does: each layer is listed once, but the forward pass of the model,
    which slices the list, gets the layers in the loop order.
    """

    def __init__(self, layers: list[Module], order: list[int]):
        super().__init__(layers)
        self.order = order

    @overload
    def __getitem__(self, idx: slice) -> ModuleList: ...

    @overload
    def __getitem__(self, idx: int) -> Module: ...

    def __getitem__(self, idx: int | slice) -> Module | ModuleList:
        if isinstance(idx, slice):
            layers = list(self)
            return ModuleList(layers[layer_index] for layer_index in self.order)
        return super().__getitem__(idx)


class LoopedModelTestCase(TinyModelTestCase):
    def loop(self, layer_count: int, order: list[int]) -> None:
        # Copies of the tiny model's two layers: the first, the second, the first...
        layers = list(self.decoder().layers)
        self.decoder().layers = _LoopedLayers(
            [deepcopy(layers[index % len(layers)]) for index in range(layer_count)],
            order,
        )


class ModuleIOTests(LoopedModelTestCase):
    def check_loop(
        self,
        layer_count: int,
        order: list[int],
        prompts: list[Prompt] = PROMPTS,
        batched: bool = False,
    ) -> None:
        self.loop(layer_count, order)

        # Every invocation must be captured, in invocation order.
        calls = self.check(self.layout(), prompts, batched)

        batches = ceil(len(prompts) / BATCH_SIZE) if batched else 1
        self.assertEqual(
            [len(calls[layer.mlp.down_proj]) for layer in self.layers()],
            [order.count(index) * batches for index in range(layer_count)],
            "the model must run each layer as often as the loop order says, "
            "once for each batch of the batch size",
        )

    def test_sequential_layers(self) -> None:
        self.check_loop(4, [0, 1, 2, 3])

    def test_looped_layers(self) -> None:
        # The layout used by Dory: input layers, looped layers, output layers.
        self.check_loop(4, [0, 1, 2, 1, 2, 3])

    def test_three_loops(self) -> None:
        self.check_loop(3, [0, 1, 1, 1, 2])

    def test_looped_first_and_last_layers(self) -> None:
        self.check_loop(2, [0, 1, 0, 1])

    def test_batched_looped_layers(self) -> None:
        # 5 prompts with batch size 2 give batches of 2, 2, and 1 prompts.
        self.check_loop(4, [0, 1, 2, 1, 2, 3], BATCHED_PROMPTS, batched=True)

    def test_rejects_2d_module_io_with_fewer_rows_on_a_later_pass(self) -> None:
        def route(mlp: RoutedMLP, rows: Tensor) -> Tensor:
            # A routed expert that gets every token on the first pass of the looped
            # layer, but only some of them on the second.
            if len(mlp.shapes) == 1:
                return flattened(mlp, rows)
            return first_rows(6)(mlp, rows)

        self.loop(2, [0, 1, 0, 1])
        mlp = self.swap_mlp(0, route)
        rule = "a 2D module I/O tensor must have one row per token on every pass"

        message = self.rejection(rule)

        prompts, positions, _ = self.shape(mlp, message)
        grid = prompts * positions
        self.assertIn(
            f"Unexpected 2D module I/O row counts {[6, grid]} for layer 0, component "
            f"mlp.down_proj, module 0. Expected {grid} from the tokenized batch.",
            message,
            rule,
        )


class ResidualTests(LoopedModelTestCase):
    def test_sequential_layers(self) -> None:
        layers = self.layers()
        norm = self.decoder().norm

        with recording([*layers, norm]) as calls:
            try:
                residuals = self.model.get_residuals(PROMPTS)
            except Exception as error:
                self.fail(
                    "get_residuals must not raise for a model that invokes each "
                    f"layer once, but it raised {error!r}"
                )

        # The hidden states are the input of the first layer, the output of every
        # layer but the last, and the normalized output of the last.
        hidden_states = [
            calls[layers[0]][0][0],
            *[calls[layer][0][1] for layer in layers[:-1]],
            calls[norm][0][1],
        ]
        expected = torch.stack([states[:, -1] for states in hidden_states], dim=1)
        self.assertTrue(
            torch.equal(residuals, expected),
            "the residuals must be the hidden states at the final token of each "
            "prompt, for the embeddings and for each layer",
        )

    def assertRejected(self, message: str) -> None:
        rule = (
            "a model that doesn't return one hidden state per listed layer, plus "
            "one, must be rejected with an error that says so"
        )
        with self.assertRaises(Exception, msg=rule) as raised:
            self.model.get_residuals(PROMPTS)

        self.assertIsInstance(raised.exception, NotImplementedError, rule)
        self.assertIn(message, str(raised.exception), rule)

    def test_looped_layers_are_rejected(self) -> None:
        # A looped model returns one hidden state per layer invocation. Using them
        # as if there were one per layer would silently misalign layers and residuals.
        self.loop(4, [0, 1, 2, 1, 2, 3])

        self.assertRejected("returned 7 hidden states, but 5 were expected")

    def test_skipped_layers_are_rejected(self) -> None:
        # So would a forward pass that skips a listed layer.
        self.loop(3, [0, 1])

        self.assertRejected("returned 3 hidden states, but 4 were expected")


if __name__ == "__main__":
    unittest.main()
