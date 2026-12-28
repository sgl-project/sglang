# SPDX-License-Identifier: Apache-2.0
"""SM90-specific invariants for SubBlock sparse attention."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_sm90 = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "requires SM90 (Hopper)",
)


def _sm90_fwd_tile(head_dim, sparse_block_size_q, sparse_block_size_kv):
    """The SM90 forward tile for explicit sparse blocks, as select_initial_fwd_tile picks it."""
    from sglang.kernels.ops.attention.flash_attn.cute.config import (
        fit_tile_to_block_sparsity,
        select_sm90_tile,
    )

    tile_m, tile_n, _, _ = select_sm90_tile(
        head_dim, head_dim, False, False, sparse_block_size_q
    )
    return fit_tile_to_block_sparsity(
        tile_m, tile_n, sparse_block_size_q, sparse_block_size_kv
    )


@requires_sm90
class TestSubBlockSparseSM90(CustomTestCase):
    def test_64x64_routing_mask_uses_matching_compute_tile(self):
        """A tile spanning routing rows would apply one row's mask to another row."""
        self.assertEqual(_sm90_fwd_tile(128, 64, 64), (64, 64))

    def test_64x64_routing_mask_fits_every_head_dim(self):
        """The tile fits 64x64 sparse blocks for every head dim, head_dim 96 included."""
        self.assertEqual(_sm90_fwd_tile(96, 64, 64), (64, 64))
        self.assertEqual(_sm90_fwd_tile(64, 64, 64), (64, 64))
        self.assertEqual(_sm90_fwd_tile(128, 128, 128), (128, 128))


if __name__ == "__main__":
    unittest.main(verbosity=3)
