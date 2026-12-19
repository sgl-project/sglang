# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for Ascend Kimi-K3 KDA TP group boundaries and PD state import."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.mamba_utils import KimiLinearStateShape, Mamba2StateDType
from sglang.srt.layers.communication import kda_tp
from sglang.srt.layers.communication.kda_tp.forward import KdaTp
from sglang.srt.layers.communication.kda_tp.staging import KdaTpStaging
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKdaTp(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.group = Mock(world_size=2)
        self.parallel = SimpleNamespace(
            tp_size=4, kda_tp_size=2, attn_dp_rank=2, kda_tp_group=self.group
        )
        for p in (
            patch.object(kda_tp, "enabled", return_value=True),
            patch.object(kda_tp, "get_parallel", return_value=self.parallel),
            patch(
                "sglang.srt.layers.communication.kda_tp.forward.get_parallel",
                return_value=self.parallel,
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_slots_are_disjoint_within_each_group(self):
        for rank in range(4):
            self.parallel.attn_dp_rank = rank
            first, size = kda_tp.slot_partition(6)
            slots = MambaSlotAllocator(size, "cpu", first_slot=first)
            expected = [1, 2, 3] if rank % 2 == 0 else [4, 5, 6]
            self.assertEqual(slots.alloc(3).tolist(), expected)
            self.assertIsNone(slots.alloc(1))
            slots.clear()
            self.assertEqual(slots.alloc(1).item(), expected[0])

    @patch("sglang.srt.layers.dp_attention.get_dp_global_num_tokens")
    def test_idle_peer_uses_group_rows_and_restores_metadata(self, counts):
        counts.return_value = [8, 7, 0, 2]
        backend = SimpleNamespace(forward_metadata=None)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE, dp_kda_tp_state_imports=None
        )
        x = torch.empty(0, 1)

        def gather(out, local):
            if local.ndim == 1:
                self.assertEqual(local.tolist(), [-1, -1])
                out.copy_(torch.tensor([-1, -1, 4, 5]))
            else:
                out.copy_(torch.tensor([[0.0], [0.0], [3.0], [4.0]]))

        def layer(hidden_states, forward_batch, **kwargs):
            self.assertEqual(forward_batch.forward_mode, ForwardMode.DECODE)
            self.assertEqual(
                backend.forward_metadata.mamba_cache_indices.tolist(), [-1, -1, 4, 5]
            )
            self.assertEqual(hidden_states[:, 0].tolist(), [0, 0, 3, 4])
            return hidden_states

        self.group.all_gather_into_tensor.side_effect = gather
        tp = KdaTp()
        tp.begin_forward(batch, backend, x)
        self.assertEqual(tp.forward(layer, x, None, None).shape, x.shape)
        self.assertIsNone(backend.forward_metadata)
        self.group.reduce_scatter_tensor.assert_called_once()

        counts.return_value = [8, 7, 0, 0]
        self.group.reset_mock()
        tp.begin_forward(batch, backend, x)
        self.assertIs(tp.forward(layer, x, None, None), x)
        self.group.all_gather_into_tensor.assert_not_called()
        self.group.reduce_scatter_tensor.assert_not_called()

    def test_staging_layout_and_cancellation(self):
        params = SimpleNamespace(
            shape=KimiLinearStateShape.create(
                tp_world_size=2, num_heads=2, head_dim=1, conv_kernel_size=2
            ),
            dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32),
        )
        pool = SimpleNamespace(mamba_layer_ids=[1], state_allocation_region=nullcontext)
        staging = KdaTpStaging(pool, params, 1, "cpu")
        # Split Q, K and V independently, then concatenate this rank's channels.
        conv = torch.arange(6).view_as(staging.conv[0])
        self.assertEqual(
            staging._rank_major(conv, "conv").view(2, 3).tolist(),
            [[0, 2, 4], [1, 3, 5]],
        )
        req = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=torch.tensor(2)))
        staging.reserve_for(req)
        staging.queue_imports([req])
        self.assertFalse(staging.has_room())
        staging.release_request(req)
        self.assertTrue(staging.has_room())
        self.assertEqual(staging.take_pending(), [])
        staging.reserve_for(req)
        staging.queue_imports([req])
        self.assertEqual(staging.take_pending(), [(0, 2)])
        staging.release_request(req)
        self.assertFalse(staging.has_room())


if __name__ == "__main__":
    unittest.main()
