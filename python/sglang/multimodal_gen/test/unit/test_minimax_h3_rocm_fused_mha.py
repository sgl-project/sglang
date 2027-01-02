# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators import sdma_a2a
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    packed_sequence,
)


class TestMiniMaxH3RocmFusedMha(unittest.TestCase):
    """Unit tests for MiniMax-H3 ROCm packed alignment and SDMA fused-MHA plan resolution."""

    def test_rocm_packed_alignment_promotes_within_128_row_cap(self):
        with (
            mock.patch.object(torch.version, "hip", "7.2"),
            mock.patch(
                "sglang.multimodal_gen.runtime.server_args.get_global_server_args",
                return_value=SimpleNamespace(sp_degree=8),
            ),
        ):
            # 37800 -> 88 pad rows to 37888 (<=128): promotes to 1024
            self.assertEqual(packed_sequence._rocm_packed_alignment(37800), 1024)
            # 37900 -> 1012 pad rows to 38912 (>128): stays at base alignment
            self.assertEqual(
                packed_sequence._rocm_packed_alignment(37900),
                packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
            )

        with (
            mock.patch.object(torch.version, "hip", "7.2"),
            mock.patch(
                "sglang.multimodal_gen.runtime.server_args.get_global_server_args",
                return_value=SimpleNamespace(sp_degree=2),
            ),
        ):
            # 37800 -> 88 pad rows to 37888 (<=128): promotes to 512 on SP=2
            self.assertEqual(packed_sequence._rocm_packed_alignment(37800), 512)
            # 37900 -> 500 pad rows (>128): stays at base alignment
            self.assertEqual(
                packed_sequence._rocm_packed_alignment(37900),
                packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
            )

    def test_resolve_fused_mha_plan_gfx950_head_groups(self):
        for world, s_local, expected in (
            (8, 37888 // 8, (4, 3)),
            (4, 37888 // 4, (7, 7)),
            (2, 37888 // 2, (7, 7, 7, 7)),
        ):
            state = sdma_a2a.SdmaA2AState()
            state.world = world
            state._device_cus = lambda: 256
            plan = state.resolve_fused_mha_plan(
                s_local=s_local, num_heads=56, head_dim=128, groups=-1
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.part_group_sizes(0), expected)


if __name__ == "__main__":
    unittest.main()
