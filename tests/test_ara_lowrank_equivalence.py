# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch
import torch.linalg as LA

from heretic.modifiers.ara import modified_outputs


def _dense_output(input, W_base, bias, A, B, W_row_norms, preserve):
    # Reference: build the dense effective weight, multiply, then add the bias.
    W_eff = W_base + (B @ A)
    if preserve:
        W_eff = torch.nn.functional.normalize(W_eff, p=2, dim=1) * W_row_norms
    out = input @ W_eff.T
    return out if bias is None else out + bias


class LowRankEquivalenceTests(unittest.TestCase):
    def _check(self, rule: str, preserve: bool, with_bias: bool = False) -> None:
        # The square weight is where an A or B transposed by mistake
        # gives wrong outputs instead of failing on the shapes.
        for d_out, d_in in [(128, 320), (96, 96)]:
            with self.subTest(d_out=d_out, d_in=d_in):
                torch.manual_seed(0)
                r, n = 8, 40
                W_base = torch.randn(d_out, d_in, dtype=torch.float64)
                A = torch.randn(r, d_in, dtype=torch.float64) * 0.01
                B = torch.randn(d_out, r, dtype=torch.float64) * 0.01
                good_input = torch.randn(n, d_in, dtype=torch.float64)
                bad_input = torch.randn(n, d_in, dtype=torch.float64)
                bias = torch.randn(d_out, dtype=torch.float64) if with_bias else None
                W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

                outputs = modified_outputs(
                    good_input,
                    good_input @ W_base.T,
                    bad_input,
                    bad_input @ W_base.T,
                    W_base,
                    W_row_norms,
                    bias,
                    A,
                    B,
                    preserve,
                )

                for name, input, lowrank in zip(
                    ["good", "bad"], [good_input, bad_input], outputs
                ):
                    dense = _dense_output(
                        input, W_base, bias, A, B, W_row_norms, preserve
                    )
                    self.assertTrue(
                        torch.allclose(dense, lowrank, rtol=1e-9, atol=1e-9),
                        msg=(
                            f"{rule}, for the {name} inputs "
                            f"(max abs diff = {(dense - lowrank).abs().max().item():.2e})"
                        ),
                    )

    def test_equivalent_without_row_normalization(self) -> None:
        """ARA's outputs must be the inputs times the weight plus the adapter, B @ A."""
        self._check(
            "ARA's outputs must be the inputs times the weight plus the adapter",
            preserve=False,
        )

    def test_equivalent_with_row_normalization(self) -> None:
        """With preserve_row_magnitudes, each row of the weight plus the adapter must keep its original norm."""
        self._check(
            "With preserve_row_magnitudes, ARA's outputs must be the inputs times "
            "the weight plus the adapter, each row scaled back to its original norm",
            preserve=True,
        )

    def test_equivalent_with_bias(self) -> None:
        """ARA's outputs must include the module's bias."""
        self._check(
            "ARA's outputs must be the inputs times the weight plus the adapter, "
            "plus the bias",
            preserve=False,
            with_bias=True,
        )

    def test_equivalent_with_bias_and_row_normalization(self) -> None:
        """With preserve_row_magnitudes, the bias must be added after the rows are rescaled."""
        self._check(
            "With preserve_row_magnitudes, ARA's outputs must be the inputs times "
            "the rescaled weight plus the adapter, plus the bias, which is not rescaled",
            preserve=True,
            with_bias=True,
        )


if __name__ == "__main__":
    unittest.main()
