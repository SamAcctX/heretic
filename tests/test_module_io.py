# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch
from module_io_case import (
    BATCHED_PROMPTS,
    PROMPTS,
    RoutedMLP,
    TinyModelTestCase,
    first_rows,
    flattened,
)
from torch import Tensor
from torch.nn import Flatten, Module, Sequential, Unflatten


def in_place(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    output = mlp.down_proj(rows)
    # Like fused kernels, which reuse their buffers once the projection has run.
    rows.zero_()
    return output.mul_(2)


def by_batch_size(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    # The router picks the first routed expert for a batch of several prompts,
    # and the second for a batch of one, so neither runs in every batch.
    expert = mlp.routed[0] if rows.shape[0] > 1 else mlp.routed[1]
    return mlp.down_proj(rows) + expert(rows)


def alone(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    # Like a block that mixture-of-depths routing skips: none of its projections
    # run, except for a batch of one prompt.
    if rows.shape[0] > 1:
        return rows.new_zeros(*rows.shape[:2], mlp.routed[0].out_features)
    return mlp.down_proj(rows)


def routed_subset(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    # As Qwen3.5 MoE: the shared expert gets every token, flattened, and the
    # router sends only the first 6 tokens to the second routed expert.
    flat = rows.flatten(0, 1)
    output = mlp.down_proj(flat)
    routed = mlp.routed[1](flat[:6])
    rest = routed.new_zeros(flat.shape[0] - 6, routed.shape[1])
    return (output + torch.cat([routed, rest])).unflatten(0, rows.shape[:2])


def first_half(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    flat = rows.flatten(0, 1)
    return mlp.down_proj(flat)[: len(flat)].unflatten(0, rows.shape[:2])


def flat_input(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    return mlp.down_proj(rows.flatten(0, 1))


def unflattened(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    return mlp.down_proj(rows).unflatten(0, rows.shape[:2])


def four_dimensional(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    return mlp.down_proj(rows.unsqueeze(2)).squeeze(2)


def one_dimensional(mlp: RoutedMLP, rows: Tensor) -> Tensor:
    return mlp.down_proj(rows[0, -1]).expand(*rows.shape[:2], -1)


class Repeated(Module):
    # Returns its input twice, one copy after the other.
    def forward(self, rows: Tensor) -> Tensor:
        return torch.cat([rows, rows])


class ModuleIOTests(TinyModelTestCase):
    def test_captures_final_token_io_of_every_module(self) -> None:
        self.check(self.layout(), PROMPTS, batched=False)

    def test_captures_flattened_2d_module_io(self) -> None:
        self.swap_mlp(0, flattened)

        self.check(self.layout(), PROMPTS, batched=False)

    def test_captured_io_is_unaffected_by_later_in_place_changes(self) -> None:
        self.swap_mlp(1, in_place)

        self.check(self.layout(), PROMPTS, batched=False)

    def test_batched_capture_merges_modules_missing_from_some_batches(self) -> None:
        self.swap_mlp(0, alone)
        mlp = self.swap_mlp(1, by_batch_size)
        layout = self.layout()
        layout[1]["mlp.down_proj"] |= {1: mlp.routed[0], 2: mlp.routed[1]}

        self.check(layout, BATCHED_PROMPTS, batched=True)

    def test_rejects_2d_module_io_with_fewer_rows_than_the_tokenized_grid(self) -> None:
        # The shared expert, module 0, is valid 2D I/O, so that the check can't
        # stop at the first module. The routed expert, module 2, gets 6 rows,
        # which are divisible by the 3 prompts, but the padded batch has more tokens.
        mlp = self.swap_mlp(1, routed_subset)
        rule = "a 2D module I/O tensor must have one row per token of the padded batch"

        message = self.rejection(rule)

        prompts, positions, _ = self.shape(mlp, message)
        self.assertIn(
            "Unexpected 2D module I/O row counts [6] for layer 1, component "
            f"mlp.down_proj, module 2. Expected {prompts * positions} from the "
            "tokenized batch.",
            message,
            rule,
        )

    def test_rejects_2d_output_with_more_rows_than_its_2d_input(self) -> None:
        mlp = self.swap_mlp(1, first_half)
        mlp.down_proj = Sequential(mlp.down_proj, Repeated())
        rule = (
            "the input and the output of a 2D module must each have one row per "
            "token of the padded batch"
        )

        message = self.rejection(rule)

        prompts, positions, _ = self.shape(mlp, message)
        grid = prompts * positions
        self.assertIn(
            f"Unexpected 2D module I/O row counts {[grid, 2 * grid]} for layer 1, "
            f"component mlp.down_proj, module 0. Expected {grid} from the "
            "tokenized batch.",
            message,
            rule,
        )

    def test_rejects_2d_module_io_not_divisible_by_the_prompt_count(self) -> None:
        self.swap_mlp(1, first_rows(4))
        rule = "a 2D module I/O tensor whose rows can't be split by prompt is rejected"

        message = self.rejection(rule)

        self.assertIn(
            "2D module I/O has 4 rows which is not divisible by 3 prompts",
            message,
            rule,
        )

    def test_rejects_2d_output_of_a_3d_input(self) -> None:
        mlp = self.swap_mlp(1, unflattened)
        mlp.down_proj = Sequential(mlp.down_proj, Flatten(0, 1))
        rule = "module input and output must both be 2D or both be 3D"

        message = self.rejection(rule)

        prompts, positions, components = self.shape(mlp, message)
        hidden_size = self.decoder().config.hidden_size
        self.assertIn(
            "Expected module input and output to have matching dimensions (both "
            "2D or both 3D) for layer 1, component mlp.down_proj, module 0, got 3D "
            f"input with shape {(prompts, positions, components)} and 2D output "
            f"with shape {(prompts * positions, hidden_size)}",
            message,
            rule,
        )

    def test_rejects_3d_output_of_a_2d_input(self) -> None:
        mlp = self.swap_mlp(1, flat_input)
        mlp.down_proj = Sequential(mlp.down_proj, Unflatten(0, (len(PROMPTS), -1)))
        rule = "module input and output must both be 2D or both be 3D"

        message = self.rejection(rule)

        prompts, positions, components = self.shape(mlp, message)
        hidden_size = self.decoder().config.hidden_size
        self.assertIn(
            "Expected module input and output to have matching dimensions (both "
            "2D or both 3D) for layer 1, component mlp.down_proj, module 0, got 2D "
            f"input with shape {(prompts * positions, components)} and 3D output "
            f"with shape {(prompts, positions, hidden_size)}",
            message,
            rule,
        )

    def test_rejects_1d_module_io(self) -> None:
        mlp = self.swap_mlp(1, one_dimensional)
        rule = "module I/O tensors other than 2D and 3D must be rejected"

        message = self.rejection(rule)

        components = self.shape(mlp, message)[2]
        self.assertIn(
            f"Expected 2D or 3D module I/O tensor, got 1D with shape {(components,)}",
            message,
            rule,
        )

    def test_rejects_4d_module_io(self) -> None:
        mlp = self.swap_mlp(1, four_dimensional)
        rule = "module I/O tensors other than 2D and 3D must be rejected"

        message = self.rejection(rule)

        prompts, positions, components = self.shape(mlp, message)
        self.assertIn(
            "Expected 2D or 3D module I/O tensor, got 4D with shape "
            f"{(prompts, positions, 1, components)}",
            message,
            rule,
        )


if __name__ == "__main__":
    unittest.main()
