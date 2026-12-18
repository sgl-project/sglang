import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.mem_cache.mla_host_dedup import (
    MLAHostDedupBroadcaster,
    MLAHostDedupContext,
)
from sglang.srt.mem_cache.mla_host_dedup_p2p import (
    POOL_KIND_DRAFT_IDX,
    POOL_KIND_DRAFT_KV,
    POOL_KIND_TARGET_IDX,
    POOL_KIND_TARGET_KV,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.waited_streams = []
        self.waited_events = []

    def wait_stream(self, other):
        self.waited_streams.append(other)

    def wait_event(self, ev):
        self.waited_events.append(ev)

    def synchronize(self):
        pass


class _FakeEvent:
    def __init__(self):
        self.recorded_on = []

    def record(self, stream=None):
        self.recorded_on.append(stream)

    def wait(self, stream=None):
        pass


class _FakeDeviceModule:
    def __init__(self):
        self._cur = _FakeStream("default")

    def Stream(self):
        return _FakeStream("stream")

    def Event(self, enable_timing=False):
        return _FakeEvent()

    def current_stream(self):
        return self._cur

    def stream(self, s):
        mod = self

        class _Ctx:
            def __enter__(self_ctx):
                self_ctx.prev = mod._cur
                mod._cur = s

            def __exit__(self_ctx, *exc):
                mod._cur = self_ctx.prev

        return _Ctx()


def _make_dsa_pool(layer_num: int, skip_topk_layers=None):
    pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
    pool.layer_num = layer_num
    pool.page_size = 2
    pool.device = torch.device("cpu")
    pool.kv_cache_dim = 4
    pool.kv_buffer = [
        torch.zeros((8, 4), dtype=torch.uint8) for _ in range(layer_num)
    ]
    if skip_topk_layers is None:
        pool.skip_topk_layers = None
        idx_bufs = [
            torch.zeros((4, 3), dtype=torch.uint8) for _ in range(layer_num)
        ]
    else:
        pool.skip_topk_layers = list(skip_topk_layers)
        idx_bufs = [
            torch.empty((0, 3), dtype=torch.uint8)
            if skip
            else torch.zeros((4, 3), dtype=torch.uint8)
            for skip in skip_topk_layers
        ]
    pool.index_key_cache = SimpleNamespace(buffer=idx_bufs)
    return pool


class TestMLAHostDedupLayerStripe(unittest.TestCase):
    def test_balanced_layer_stripe_ownership_with_sparse_indexer_and_drafts(self):
        # Stride-4 sparse DSA indexer (layers 0, 4, 8, 12, 16) + 2 packed drafts.
        skip = [i % 4 != 0 for i in range(18)]
        target_pool = _make_dsa_pool(18, skip_topk_layers=skip)
        draft_pools = (_make_dsa_pool(1), _make_dsa_pool(1))

        kv_by_rank = []
        idx_by_rank = []
        draft_by_rank = []
        for rank in range(4):
            with mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(rank, 4),
            ):
                bc = MLAHostDedupBroadcaster(
                    target_pool,
                    group=None,
                    src_global_rank=0,
                    packed_draft_device_pools=draft_pools,
                    p2p_ce=SimpleNamespace(dedup_rank=rank, dedup_size=4),
                    group_ranks=[0, 1, 2, 3],
                    layer_stripe_enabled=True,
                )
            kv_by_rank.append(bc.owned_target_kv_layers)
            idx_by_rank.append(bc.owned_target_idx_layers)
            draft_by_rank.append(bc.owned_draft_depths)

        # Partition covers every KV layer exactly once and balances 5/5/4/4.
        self.assertEqual(sorted(l for r in kv_by_rank for l in r), list(range(18)))
        self.assertEqual([len(r) for r in kv_by_rank], [5, 5, 4, 4])

        # Sparse stride-4 indexer layers (0,4,8,12,16) stripe by live ordinal ->
        # balanced 2/1/1/1 instead of all piling onto rank 0!
        self.assertEqual(
            sorted(l for r in idx_by_rank for l in r), [0, 4, 8, 12, 16]
        )
        self.assertEqual([len(r) for r in idx_by_rank], [2, 1, 1, 1])

        # Drafts (depths 0, 1) owned by (18+0)%4=2 and (18+1)%4=3.
        self.assertEqual(draft_by_rank, [(), (), (0,), (1,)])

    def test_broadcast_loaded_layer_routes_target_and_packed_drafts(self):
        skip = [False, True, False, True]
        target_pool = _make_dsa_pool(4, skip_topk_layers=skip)
        draft_pool = _make_dsa_pool(1)

        calls = []

        class _RecorderP2P:
            dedup_rank = 0
            dedup_size = 4

            def broadcast_layer(
                self,
                layer_buf,
                target,
                elem,
                src_dedup_rank=0,
                *,
                pool_kind=0,
                logical_layer_id=0,
                batch_epoch=0,
            ):
                calls.append(
                    (pool_kind, logical_layer_id, src_dedup_rank, batch_epoch)
                )

        bc = MLAHostDedupBroadcaster(
            target_pool,
            group=None,
            src_global_rank=0,
            packed_draft_device_pools=(draft_pool,),
            p2p_ce=_RecorderP2P(),
            group_ranks=[0, 1, 2, 3],
            layer_stripe_enabled=True,
        )
        prepared = bc.prepare_broadcast(torch.tensor([0, 1, 2, 3]), _FakeStream("s"))
        for lid in range(4):
            bc.broadcast_loaded_layer(
                lid,
                prepared,
                include_target_kv=True,
                include_target_idx=True,
                include_draft_kv_pools={id(draft_pool)},
                include_draft_idx_pools={id(draft_pool)},
            )

        # Layer 0 carries target KV (owner 0), live target IDX (owner 0),
        # and packed draft depth 0 KV+IDX (owner (4+0)%4=0).
        self.assertEqual(
            calls[:4],
            [
                (POOL_KIND_TARGET_KV, 0, 0, 1),
                (POOL_KIND_TARGET_IDX, 0, 0, 1),
                (POOL_KIND_DRAFT_KV, 0, 0, 1),
                (POOL_KIND_DRAFT_IDX, 0, 0, 1),
            ],
        )
        # Layer 1 has skip_topk=True -> only target KV (owner 1).
        self.assertEqual(calls[4], (POOL_KIND_TARGET_KV, 1, 1, 1))
        # Layer 2 has live indexer (2nd live ordinal -> owner 1) + target KV (owner 2).
        self.assertEqual(
            calls[5:7],
            [
                (POOL_KIND_TARGET_KV, 2, 2, 1),
                (POOL_KIND_TARGET_IDX, 2, 1, 1),
            ],
        )

    def test_context_properties_for_p2p_ce_vs_nccl_and_layer_stripe(self):
        p2p_bc = SimpleNamespace(
            is_src=False, layer_stripe_enabled=True, use_p2p_ce=True
        )
        ctx_p2p = MLAHostDedupContext(p2p_bc, None, None)
        self.assertTrue(ctx_p2p.layer_stripe_enabled)
        self.assertFalse(ctx_p2p.is_dummy_rank)
        self.assertTrue(ctx_p2p.uses_p2p_ce)
        self.assertFalse(ctx_p2p.needs_forward_stream_serialization)

        nccl_bc = SimpleNamespace(
            is_src=False, layer_stripe_enabled=False, use_p2p_ce=False
        )
        ctx_nccl = MLAHostDedupContext(nccl_bc, None, None)
        self.assertFalse(ctx_nccl.layer_stripe_enabled)
        self.assertTrue(ctx_nccl.is_dummy_rank)
        self.assertFalse(ctx_nccl.uses_p2p_ce)
        self.assertTrue(ctx_nccl.needs_forward_stream_serialization)

    def test_h2d_dedup_stream_async_under_p2p_ce_and_serialized_under_nccl(self):
        fake_dev = _FakeDeviceModule()
        h2d_stream = _FakeStream("h2d")
        fence_stream = _FakeStream("forward")

        ctrl = HiCacheController.__new__(HiCacheController)
        ctrl.load_fence_stream = fence_stream

        on_cur_entered = []

        class _FakeEngine:
            host_to_device_stream = h2d_stream

            def on_current_stream(self):
                on_cur_entered.append(True)
                return nullcontext()

        ctrl.l2_transfer_engine = _FakeEngine()

        # Zero-SM P2P CE active -> stays async on host_to_device_stream.
        ctrl.mla_host_dedup_ctx = SimpleNamespace(
            needs_forward_stream_serialization=False
        )
        with mock.patch("sglang.srt.managers.cache_controller.device_module", fake_dev):
            with ctrl._h2d_dedup_stream() as chosen:
                self.assertIs(chosen, h2d_stream)
        self.assertEqual(on_cur_entered, [])

        # NCCL fallback -> serializes onto load_fence_stream (forward stream).
        ctrl.mla_host_dedup_ctx = SimpleNamespace(
            needs_forward_stream_serialization=True
        )
        with mock.patch("sglang.srt.managers.cache_controller.device_module", fake_dev):
            with ctrl._h2d_dedup_stream() as chosen:
                self.assertIs(chosen, fence_stream)
        self.assertEqual(on_cur_entered, [True])

    def test_l2_transfer_dual_stream_h2d_and_dummy_d2h_skip(self):
        fake_dev = _FakeDeviceModule()
        loaded_layers = []
        bcast_layers = []
        done_layers = []

        class _FakeHostPool:
            layer_num = 4
            can_use_write_back_jit = False
            _is_dummy = False

            def prepare_transfer_indices(self, h, d, backend):
                return h, d

            def owns_transfer_layer(self, lid, *, is_draft=False):
                return lid in (0, 2)

            def load_to_device_per_layer_physical(
                self, dp, hi, di, lid, backend, *, is_draft=False
            ):
                loaded_layers.append((lid, fake_dev.current_stream()))

            def backup_from_device_all_layer_physical(self, dp, hi, di, backend):
                raise AssertionError("Dummy rank must skip D2H backup")

        dev_pool = SimpleNamespace(layer_num=4)

        class _FakeBroadcaster:
            device_pool = dev_pool
            layer_num = 4
            use_p2p_ce = True
            layer_stripe_enabled = True
            is_src = True

            def prepare_broadcast(self, indices, stream):
                return (indices, None)

            def broadcast_loaded_layer(self, lid, prep, **kwargs):
                bcast_layers.append((lid, kwargs["include_target_kv"]))

        dedup_ctx = MLAHostDedupContext(_FakeBroadcaster(), None, None)

        with (
            mock.patch("sglang.srt.mem_cache.l2_transfer.device_module", fake_dev),
            mock.patch(
                "sglang.srt.mem_cache.l2_transfer.shared_host_layout_domains",
                return_value=(),
            ),
            mock.patch(
                "sglang.srt.mem_cache.l2_transfer.make_timing_event_pair",
                return_value=(_FakeEvent(), _FakeEvent(), False),
            ),
        ):
            engine = L2TransferEngine("kernel", mla_host_dedup_ctx=dedup_ctx)
            self.assertIsNotNone(engine.h2d_local_stream)

            transfer = L2Transfer(
                host_pool=_FakeHostPool(),
                device_pool=dev_pool,
                host_indices=torch.tensor([0, 1]),
                device_indices=torch.tensor([2, 3]),
            )
            engine.submit_host_to_device(
                [transfer],
                transfer_layer_id_max=4,
                on_layer_done=done_layers.append,
            )

            # Only owned layers (0, 2) ran local H2D on h2d_local_stream;
            # all 4 layers ran broadcast & on_layer_done in order.
            self.assertEqual([lid for lid, _ in loaded_layers], [0, 2])
            self.assertTrue(
                all(s is engine.h2d_local_stream for _, s in loaded_layers)
            )
            self.assertEqual(bcast_layers, [(0, True), (1, True), (2, True), (3, True)])
            self.assertEqual(done_layers, [0, 1, 2, 3])
            self.assertEqual(len(engine.host_to_device_stream.waited_events), 2)

            # Dummy rank must skip D2H completely.
            dummy_ctx = SimpleNamespace(
                is_dummy_rank=True, layer_stripe_enabled=False
            )
            dummy_engine = L2TransferEngine("kernel", mla_host_dedup_ctx=dummy_ctx)
            dummy_engine.submit_device_to_host([transfer])


if __name__ == "__main__":
    unittest.main()
