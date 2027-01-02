import unittest
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.srt.mem_cache.dsa_layer_broadcast import build_layer_broadcast_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSALayerShardUtils(CustomTestCase):
    def test_balanced_layer_ranges_cover_all_layers_once(self):
        ranges = [get_layer_shard_range(rank, 4, 10) for rank in range(4)]
        self.assertEqual(ranges, [(0, 3), (3, 6), (6, 8), (8, 10)])

        covered = [layer_id for start, end in ranges for layer_id in range(start, end)]
        self.assertEqual(covered, list(range(10)))

    def test_owner_matches_uneven_layer_ranges(self):
        self.assertEqual(
            [get_layer_owner(i, 4, 10) for i in range(10)],
            [0, 0, 0, 1, 1, 1, 2, 2, 3, 3],
        )

    @staticmethod
    def _prefetch_stand_in(events, layer_broadcast_comm):
        # A lightweight stand-in for the real pool so prefetch_kv_buffer can be
        # exercised on CPU; it records the HiCache load wait and the broadcast.
        pool = SimpleNamespace(
            _refresh_broadcast_plan=lambda: None,
            remote_kv_layer_id=None,
            pending_remote_kv_broadcast=False,
            pending_remote_kv_layer_id=None,
            layer_broadcast_comm=layer_broadcast_comm,
            layer_transfer_counter=SimpleNamespace(
                wait_until=lambda idx: events.append(("wait", idx))
            ),
            remote_kv_buffer=object(),
            kv_buffer=[object(), object(), object()],
            start_layer=10,
            _local_layer_idx=lambda layer_id: layer_id - 10,
            _is_layer_owned=lambda _: True,
            kv_broadcast_stream=SimpleNamespace(wait_stream=lambda _stream: None),
            device_module=SimpleNamespace(
                current_stream=lambda: object(),
                stream=lambda _stream: nullcontext(),
            ),
        )

        def broadcast(tensor, layer_id, *, src_tensor, use_layer_broadcast_comm):
            events.append(("broadcast", layer_id))

        pool._broadcast_tensor_from_owner = broadcast
        return pool

    def test_prefetch_sync_fallback_waits_for_layer_load(self):
        # Without the dedicated NCCL comm the broadcast runs on the caller's
        # stream; it must still wait for HiCache to load the prefetched layer.
        events = []
        pool = self._prefetch_stand_in(events, layer_broadcast_comm=None)
        LayerSplitDSATokenToKVPool.prefetch_kv_buffer(pool, layer_id=12)

        self.assertEqual(events, [("wait", 2), ("broadcast", 12)])
        self.assertEqual(pool.remote_kv_layer_id, 12)

    def test_prefetch_async_waits_for_layer_load(self):
        # The prefetch is issued one layer ahead, when the caller has only waited
        # for the layers it has read, so the broadcast must wait for this layer.
        events = []
        pool = self._prefetch_stand_in(events, layer_broadcast_comm=object())
        LayerSplitDSATokenToKVPool.prefetch_kv_buffer(pool, layer_id=11)

        self.assertEqual(events, [("wait", 1), ("broadcast", 11)])
        self.assertTrue(pool.pending_remote_kv_broadcast)
        self.assertEqual(pool.pending_remote_kv_layer_id, 11)

    def test_finalize_pending_broadcast_promotes_layer_id(self):
        # After an async prefetch, finalizing must promote pending -> remote so a
        # subsequent read of the same layer reuses the broadcast result.
        pool = SimpleNamespace(
            pending_remote_kv_broadcast=True,
            pending_remote_kv_layer_id=7,
            remote_kv_layer_id=None,
            device_module=SimpleNamespace(
                current_stream=lambda: SimpleNamespace(wait_stream=lambda _stream: None)
            ),
            kv_broadcast_stream=object(),
        )
        LayerSplitDSATokenToKVPool._finalize_pending_kv_broadcast(
            pool, set_remote_layer_id=True
        )
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertEqual(pool.remote_kv_layer_id, 7)
        self.assertIsNone(pool.pending_remote_kv_layer_id)

    def test_get_broadcastable_kv_buffer_returns_owner_contents(self):
        # A non-owner read must return the *owner's* KV bytes, copied into the
        # remote scratch buffer by the broadcast. This checks prefetch_kv_buffer
        # + _get_broadcastable_kv_buffer surface the correct contents.
        layer_num = 4
        shard_size = 2
        owner_kv = {
            layer_id: torch.full((3, 1, 8), float(layer_id + 1))
            for layer_id in range(layer_num)
        }
        remote = torch.zeros((3, 1, 8))

        pool = SimpleNamespace(
            _refresh_broadcast_plan=lambda: None,
            layer_num=layer_num,
            layer_shard_size=shard_size,
            start_layer=0,
            remote_kv_layer_id=None,
            pending_remote_kv_broadcast=False,
            pending_remote_kv_layer_id=None,
            remote_kv_buffer=remote,
        )
        pool._local_layer_idx = lambda layer_id: layer_id - pool.start_layer
        pool._is_layer_owned = lambda layer_id: True
        # kv_buffer holds this rank's owned layers; broadcast copies owner->remote.
        pool.kv_buffer = [owner_kv[i] for i in range(layer_num)]

        def broadcast(tensor, layer_id, *, src_tensor, use_layer_broadcast_comm=False):
            # Simulate the owner writing its layer into the remote scratch buffer.
            tensor.copy_(owner_kv[layer_id])

        pool._broadcast_tensor_from_owner = broadcast

        for layer_id in range(layer_num):
            buf = LayerSplitDSATokenToKVPool._get_broadcastable_kv_buffer(
                pool, layer_id
            )
            self.assertTrue(torch.equal(buf, owner_kv[layer_id]))
            self.assertEqual(pool.remote_kv_layer_id, layer_id)

    def test_batch_change_invalidates_both_scratch_buffers(self):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        first = build_layer_broadcast_plan(torch.tensor([[4, 5]]), [2], 2)
        second = build_layer_broadcast_plan(torch.tensor([[8, 9]]), [2], 2)
        waits = []
        pool = SimpleNamespace()
        pool._refresh_broadcast_plan = MethodType(
            LayerSplitDSATokenToKVPool._refresh_broadcast_plan, pool
        )
        pool._finalize_pending_kv_broadcast = MethodType(
            LayerSplitDSATokenToKVPool._finalize_pending_kv_broadcast, pool
        )
        pool._layer_broadcast_plan = first
        pool.remote_kv_layer_id = 1
        pool.index_key_cache = SimpleNamespace(remote_layer_id=1)
        pool.pending_remote_kv_broadcast = True
        pool.pending_remote_kv_layer_id = 2
        pool.kv_broadcast_stream = object()
        pool.device_module = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(wait_stream=waits.append)
        )
        full_backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(layer_broadcast_plan=second)
        )
        with forward_context(
            ForwardContext(attn_backend=SimpleNamespace(full_attn_backend=full_backend))
        ):
            pool._refresh_broadcast_plan()
            self.assertIs(pool._layer_broadcast_plan, second)
            self.assertIsNone(pool.remote_kv_layer_id)
            self.assertIsNone(pool.index_key_cache.remote_layer_id)
            self.assertFalse(pool.pending_remote_kv_broadcast)
            self.assertEqual(waits, [pool.kv_broadcast_stream])
            # Further reads in this batch reuse the same scratch bytes.
            pool.remote_kv_layer_id = 3
            pool._refresh_broadcast_plan()
            self.assertEqual(pool.remote_kv_layer_id, 3)
        pool._refresh_broadcast_plan()
        self.assertIsNone(pool._layer_broadcast_plan)
        self.assertIsNone(pool.remote_kv_layer_id)

    def test_live_page_broadcast_preserves_unreferenced_scratch(self):
        """Whole-layer broadcasts waste bandwidth on unused physical pages."""
        from sglang.srt.mem_cache import dsa_cache_layer_split as module

        plan = build_layer_broadcast_plan(torch.tensor([[4, 5, 12]]), [3], 2)
        source = torch.arange(32, dtype=torch.bfloat16).view(16, 1, 2)
        wire = []
        for rank in (0, 1):
            pool = SimpleNamespace(_get_layer_owner_rank=lambda _: 0)
            pool.layer_shard_rank = rank
            pool.layer_shard_size = 2
            pool.layer_num = 2
            pool.start_layer = 0
            pool.page_size = 2
            pool._layer_broadcast_plan = plan
            target = torch.full_like(source, -1)
            chunks = iter(wire)

            def transport(payload, src):
                self.assertEqual(src, 0)
                if rank == 0:
                    wire.append(payload.clone())
                else:
                    payload.copy_(next(chunks))

            comm = SimpleNamespace(
                change_state=lambda **kwargs: nullcontext(), broadcast=transport
            )
            with patch.object(
                module,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_cp_group=SimpleNamespace(
                        pynccl_comm=comm, get_available_pynccl_comm=lambda: comm
                    )
                ),
            ):
                LayerSplitDSATokenToKVPool._broadcast_tensor_from_owner(
                    pool, target, 0, source if rank == 0 else None
                )
            expected = torch.full_like(source, -1)
            expected[4:6] = source[4:6]
            expected[12:14] = source[12:14]
            torch.testing.assert_close(target, expected)
        self.assertEqual(sum(p.nbytes for p in wire), source.nbytes // 4)


if __name__ == "__main__":
    unittest.main()
