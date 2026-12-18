"""FLA and KDA launch decisions with a data-dependent token count.

Under torch.compile with an unbacked token count, a Python comparison on a
size raises "Could not guard on data-dependent expression". Each launch
decision must instead pick a choice that is valid for any size.
"""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla import fused_norm_gate
from sglang.kernels.ops.attention.fla.chunk_delta_h import _chunk_count_bucket
from sglang.kernels.ops.attention.fla.fused_norm_gate import (
    _is_statically_noncontiguous,
    _uses_eight_row_tile,
)
from sglang.kernels.ops.attention.fla.kda import _is_small_kda_grid
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    _tree_token_tile,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _compile(fn):
    return torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)


def _unbacked(num_rows: int) -> torch.Tensor:
    rows = torch.zeros(num_rows)
    torch._dynamo.decorators.mark_unbacked(rows, 0)
    return rows


class TestFLALaunchDecisionsUnderCompile(CustomTestCase):
    def setUp(self):
        torch._dynamo.reset()

    def test_chunk_count_bucket_takes_the_largest_bucket_when_symbolic(self):
        self.assertEqual(_chunk_count_bucket(32), 0)
        self.assertEqual(_chunk_count_bucket(33), 1)
        self.assertEqual(_chunk_count_bucket(128), 1)
        self.assertEqual(_chunk_count_bucket(129), 2)

        compiled = _compile(
            lambda chunks: chunks + _chunk_count_bucket(chunks.shape[0])
        )
        torch.testing.assert_close(compiled(_unbacked(4)), torch.full((4,), 2.0))

    def test_kda_grid_takes_the_large_grid_path_when_symbolic(self):
        self.assertTrue(_is_small_kda_grid(256))
        self.assertFalse(_is_small_kda_grid(257))

        compiled = _compile(
            lambda chunks: chunks + int(_is_small_kda_grid(96 * chunks.shape[0]))
        )
        torch.testing.assert_close(compiled(_unbacked(2)), torch.zeros(2))

    def test_norm_gate_tile_keeps_32_rows_for_an_unresolved_row_count(self):
        """A row count of six local heads times an unbacked token count
        selects the 32-row tile."""
        for activation in ("sigmoid", "swish"):
            with self.subTest(activation=activation):
                torch._dynamo.reset()

                def choose_tile(tokens, activation=activation):
                    use_bt8 = _uses_eight_row_tile(
                        tokens.shape[0] * 6, is_rms_norm=True, activation=activation
                    )
                    return torch.full((1,), 8 if use_bt8 else 32)

                self.assertEqual(_compile(choose_tile)(_unbacked(5)).item(), 32)

    def test_norm_gate_without_pdl_skips_the_eight_row_tile_checks(self):
        """Without PDL the tile stays at 32 rows before any architecture or
        row-count check runs."""
        x = torch.zeros(64, 128, dtype=torch.bfloat16)
        launches = []
        kernel = mock.MagicMock()
        kernel.__getitem__.side_effect = lambda grid: (
            lambda **kwargs: launches.append((grid, kwargs["BT"]))
        )
        arch = mock.MagicMock()
        with (
            mock.patch.object(
                fused_norm_gate, "is_arch_support_pdl", return_value=False
            ),
            mock.patch.object(fused_norm_gate, "current_arch", arch),
            mock.patch.object(fused_norm_gate, "_uses_eight_row_tile") as tile,
            mock.patch.object(fused_norm_gate, "layer_norm_gated_fwd_kernel", kernel),
        ):
            fused_norm_gate.layer_norm_gated_fwd(
                x, x, None, None, activation="sigmoid", is_rms_norm=True
            )
        arch.assert_not_called()
        tile.assert_not_called()
        self.assertEqual(launches, [((2,), 32)])

    def test_norm_gate_tile_boundaries(self):
        for rows, is_rms_norm, activation, expected in (
            (7, True, "sigmoid", False),
            (8, True, "sigmoid", True),
            (256, True, "sigmoid", True),
            (257, True, "sigmoid", False),
            (64, True, "swish", True),
            (65, True, "swish", False),
            (64, False, "sigmoid", True),
            (8, False, "sigmoid", False),
        ):
            with self.subTest(
                rows=rows, is_rms_norm=is_rms_norm, activation=activation
            ):
                self.assertEqual(
                    _uses_eight_row_tile(
                        rows, is_rms_norm=is_rms_norm, activation=activation
                    ),
                    expected,
                )

    def test_norm_gate_copies_a_gate_whose_contiguity_is_symbolic(self):
        self.assertFalse(_is_statically_noncontiguous(torch.zeros(1, 3, 8)))
        self.assertTrue(_is_statically_noncontiguous(torch.zeros(2, 2, 3, 8)[:, 0]))

        def normalize_gate(
            storage: torch.Tensor, logical_size: torch.Tensor
        ) -> torch.Tensor:
            num_tokens = int(logical_size[0])
            torch._check_is_size(num_tokens)
            gate = storage[:num_tokens, 0]
            if _is_statically_noncontiguous(gate):
                return gate + 1
            # As LayerNormGatedFunction.forward copies a gate it cannot pass strided.
            return gate.reshape(-1, gate.shape[-1]).contiguous()

        storage = torch.arange(384, dtype=torch.float32).reshape(4, 2, 6, 8)
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            actual = _compile(normalize_gate)(storage, torch.tensor([2]))
        torch.testing.assert_close(actual, storage[:2, 0].reshape(-1, 8))

    def test_kda_decode_tree_tile_is_constant_without_a_tree_mask(self):
        """Without a tree mask the decode tile is constant, so an unbacked
        token count is never specialized."""

        def allocate_tile(logical_size: torch.Tensor) -> torch.Tensor:
            num_tokens = int(logical_size[0])
            torch._check_is_size(num_tokens)
            return torch.ones(_tree_token_tile(num_tokens, has_tree_mask=False))

        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            actual = _compile(allocate_tile)(torch.tensor([5]))
        self.assertEqual(actual.shape, (1,))
        self.assertEqual(_tree_token_tile(5, has_tree_mask=True), 8)
        self.assertEqual(_tree_token_tile(8, has_tree_mask=True), 8)


if __name__ == "__main__":
    unittest.main()
