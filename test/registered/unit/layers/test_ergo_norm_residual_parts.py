"""ergo_norm_residual_norm over the sequence exchange's four reduce-scatter blocks
equals it over their rank-order sum, bit for bit, and writes the next input into a
given block of a larger buffer (a gather slot) with the same bits."""

import unittest

import torch

from sglang.kernels.ops.communication.ergo_seq_exchange import _rank_order_sum
from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm

HIDDEN = 8192
EPS = 1e-12
ROWS = (1, 7, 513, 1023, 1024)


def _bits(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestErgoNormResidualParts(unittest.TestCase):
    def _inputs(self, rows):
        g = torch.Generator(device="cuda").manual_seed(rows)
        rand = lambda *shape: torch.randn(*shape, device="cuda", generator=g)
        blocks = [(rand(rows, HIDDEN) * 4).to(torch.bfloat16) for _ in range(4)]
        residual = rand(rows, HIDDEN) * 4
        weights = dict(
            branch_norm_weight=1 + 0.1 * rand(HIDDEN),
            branch_coefficient=0.5 + 0.1 * rand(HIDDEN),
            residual_coefficient=1 + 0.1 * rand(HIDDEN),
            next_norm_weight=1 + 0.1 * rand(HIDDEN),
            eps=EPS,
        )
        return blocks, residual, weights

    def test_four_blocks_match_their_sum(self):
        for rows in ROWS:
            blocks, residual, weights = self._inputs(rows)
            want = ergo_norm_residual_norm(_rank_order_sum(blocks), residual, **weights)
            got = ergo_norm_residual_norm(blocks, residual, **weights)
            for g, w in zip(got, want):
                self.assertTrue(torch.equal(_bits(g), _bits(w)))

    def test_next_input_into_a_slot_block(self):
        for rows in ROWS:
            blocks, residual, weights = self._inputs(rows)
            want_residual, want_next = ergo_norm_residual_norm(
                blocks[0], residual, **weights
            )
            slot = torch.zeros(4 * rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
            block = slot[2 * rows : 3 * rows]
            got_residual, got_next = ergo_norm_residual_norm(
                blocks[0], residual, next_input=block, **weights
            )
            self.assertEqual(got_next.data_ptr(), block.data_ptr())
            self.assertTrue(torch.equal(_bits(got_next), _bits(want_next)))
            self.assertTrue(torch.equal(_bits(got_residual), _bits(want_residual)))
            self.assertEqual(int(slot[: 2 * rows].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
