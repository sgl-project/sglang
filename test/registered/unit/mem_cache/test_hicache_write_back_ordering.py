"""HiCache backups must wait for the checkpoint's KV producer."""

import threading
import unittest
from array import array
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestHiCacheWriteBackOrdering(UnifiedRadixCacheFixtures, CustomTestCase):
    def _request(self, cache, allocator, req_pool, start, length=8):
        req = self._make_req(req_pool)
        req.origin_input_ids = array("q", range(start, start + 2 * length))
        req.full_untruncated_fill_ids = array("q", range(start, start + length))
        req.output_ids = array("q")
        req.pending_bootstrap = False
        req.extend_end = length
        ids = allocator.alloc(length)
        self.assertIsNotNone(ids)
        req_pool.write((req.kv.req_pool_idx, slice(0, length)), ids)
        req.kv.kv_committed_len = length
        req.last_node = cache.root_node_handle()
        req.lock_receipt = DecLockRefParams()
        return req

    def test_write_back_internal_swa_waits_for_checkpoint_producer(self):
        self.cfg = CacheConfig(
            components=(ComponentType.FULL, ComponentType.SWA),
            page_size=1,
            sliding_window_size=4,
            num_layers=2,
            full_attention_layer_ids=(0,),
            kv_size=64,
            max_context_len=64,
            head_num=1,
            head_dim=64,
        )
        cache, allocator, req_pool = build_fixture(self.cfg)
        self._init_hicache(cache, write_policy="write_back")
        controller = cache.cache_controller
        forward = torch.cuda.Stream()
        controller.write_fence_stream = forward
        warm = self._request(cache, allocator, req_pool, 100, length=12)
        cache.checkpoint(warm, up_to=12)
        warm_eviction = cache.evict(
            EvictParams(
                window_num_tokens={cache.window_sub_pool_of_slot(ComponentType.SWA): 1}
            )
        )
        self.assertGreaterEqual(
            warm_eviction.window_num_tokens_evicted.get(
                cache.window_sub_pool_of_slot(ComponentType.SWA), 0
            ),
            1,
        )
        req = self._request(cache, allocator, req_pool, 0, length=12)
        kv = allocator.get_kvcache()
        buffers = [
            buf
            for pool in (kv.full_kv_pool, kv.swa_kv_pool)
            for buf in pool.k_buffer + pool.v_buffer
        ]
        for buf in buffers:
            buf.fill_(-1)
        read_done = torch.cuda.Event()
        read_done.record()
        torch.cuda.synchronize()
        engine = controller.l2_transfer_engine
        submit = engine.submit_device_to_host
        snapshots = []

        def record_copy(transfers):
            completion = submit(transfers)
            completion.finish_event.synchronize()
            for transfer in transfers:
                if transfer.host_indices.numel():
                    snapshots.append(
                        transfer.host_pool.get_data_page(
                            int(transfer.host_indices[0])
                        ).clone()
                    )
            return completion

        with torch.cuda.stream(forward):
            read_done.record()
            torch.cuda._sleep(600_000_000)
            for buf in buffers:
                buf.fill_(42)
        torch.cuda.current_stream().wait_event(read_done)
        try:
            with patch.object(engine, "submit_device_to_host", side_effect=record_copy):
                cache.checkpoint(req, up_to=12)
                self.assertEqual(controller.write_queue, [])
                # The active request pins Full and its final SWA window. An
                # older window from this same forward is still evictable.
                evicted = cache.evict(
                    EvictParams(
                        window_num_tokens={
                            cache.window_sub_pool_of_slot(ComponentType.SWA): 1
                        }
                    )
                )
            self.assertGreaterEqual(
                evicted.window_num_tokens_evicted.get(
                    cache.window_sub_pool_of_slot(ComponentType.SWA), 0
                ),
                1,
            )
            self.assertTrue(snapshots)
            for snapshot in snapshots:
                self.assertTrue(
                    torch.equal(snapshot, torch.full_like(snapshot, 42)),
                    f"expected 42, copied {snapshot.unique().tolist()}",
                )
        finally:
            forward.synchronize()

    def test_write_through_stashed_chunk_waits_for_its_producer(self):
        # Prefill read-done lets the scheduler stash a chunk while its forward
        # still writes the KV; the write-through backup must copy the final KV.
        self.cfg = CacheConfig(
            components=(ComponentType.FULL, ComponentType.SWA),
            page_size=1,
            sliding_window_size=4,
            num_layers=2,
            full_attention_layer_ids=(0,),
            kv_size=64,
            max_context_len=64,
            head_num=1,
            head_dim=64,
        )
        cache, allocator, req_pool = build_fixture(self.cfg)
        self._init_hicache(cache, write_policy="write_through")
        cache.write_through_threshold = 1
        controller = cache.cache_controller
        forward = torch.cuda.Stream()
        controller.write_fence_stream = forward
        req = self._request(cache, allocator, req_pool, 0, length=12)
        kv = allocator.get_kvcache()
        buffers = [
            buf
            for pool in (kv.full_kv_pool, kv.swa_kv_pool)
            for buf in pool.k_buffer + pool.v_buffer
        ]
        for buf in buffers:
            buf.fill_(-1)
        read_done = torch.cuda.Event()
        torch.cuda.synchronize()
        engine = controller.l2_transfer_engine
        submit = engine.submit_device_to_host
        snapshots = []

        def record_copy(transfers):
            completion = submit(transfers)
            completion.finish_event.synchronize()
            for transfer in transfers:
                if transfer.host_indices.numel():
                    snapshots.append(
                        transfer.host_pool.get_data_page(
                            int(transfer.host_indices[0])
                        ).clone()
                    )
            return completion

        with torch.cuda.stream(forward):
            read_done.record()
            torch.cuda._sleep(600_000_000)
            for buf in buffers:
                buf.fill_(42)
        torch.cuda.current_stream().wait_event(read_done)
        try:
            with patch.object(engine, "submit_device_to_host", side_effect=record_copy):
                cache.checkpoint(req, up_to=12)
                cache.flush_pending_backups()
            self.assertTrue(snapshots)
            for snapshot in snapshots:
                self.assertTrue(
                    torch.equal(snapshot, torch.full_like(snapshot, 42)),
                    f"expected 42, copied {snapshot.unique().tolist()}",
                )
        finally:
            forward.synchronize()

    def test_d2h_backup_orders_row_reuse_without_host_sync(self):
        """Row reuse after eviction/free must wait on the GPU for any still-in-flight
        D2H backup without blocking the host on torch.cuda.synchronize()."""
        size = 32
        head_num, head_dim, layer_num = 1, 64, 2
        g1 = torch.full(
            (size, head_num, head_dim), 1.0, dtype=torch.float16, device="cuda"
        )
        g2 = torch.full(
            (size, head_num, head_dim), 2.0, dtype=torch.float16, device="cuda"
        )
        zeros = torch.zeros_like(g1)

        for page_size in (1, 4):
            pool = MHATokenToKVPool(
                size=size,
                page_size=page_size,
                dtype=torch.float16,
                head_num=head_num,
                head_dim=head_dim,
                layer_num=layer_num,
                device="cuda",
                enable_memory_saver=False,
                enable_alt_stream=False,
            )
            host_pool = MHATokenToKVPoolHost(
                pool.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=2.0,
                host_size=0,
                page_size=page_size,
                layout="page_first",
                pin_memory=True,
                device_capacity_tokens=pool.size,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
            )
            try:
                alloc_cls = (
                    PagedTokenToKVPoolAllocator
                    if page_size > 1
                    else TokenToKVPoolAllocator
                )
                alloc_kwargs = {"page_size": page_size} if page_size > 1 else {}

                for need_sort, clear in product((False, True), repeat=2):
                    for forward_on_fence_stream in (False, True):
                        with self.subTest(
                            page_size=page_size,
                            need_sort=need_sort,
                            clear=clear,
                            forward_on_fence_stream=forward_on_fence_stream,
                        ):
                            host_pool.clear()
                            allocator = alloc_cls(
                                size=size,
                                **alloc_kwargs,
                                dtype=torch.float16,
                                device="cuda",
                                kvcache=pool,
                                need_sort=need_sort,
                            )
                            controller = HiCacheController(
                                token_to_kv_pool_allocator=allocator,
                                mem_pool_host=host_pool,
                                page_size=page_size,
                                tp_group=MagicMock(),
                                load_cache_event=threading.Event(),
                                write_policy="write_back",
                                io_backend="kernel",
                            )
                            forward = torch.cuda.Stream()
                            controller.write_fence_stream = forward
                            controller.load_fence_stream = forward
                            controller.forward_on_fence_stream = forward_on_fence_stream

                            warm = allocator.alloc(size)
                            self.assertIsNotNone(warm)
                            forward.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(forward):
                                for layer_id in range(layer_num):
                                    pool.set_kv_buffer(
                                        SimpleNamespace(layer_id=layer_id),
                                        warm,
                                        zeros,
                                        zeros,
                                    )
                            warm_host = controller.write(warm, node_id=0)
                            torch.cuda.synchronize()
                            allocator.free(warm)
                            host_pool.free(warm_host)
                            controller.ack_write_queue.clear()
                            torch.cuda.synchronize()

                            for iteration in range(4):
                                rows = allocator.alloc(size)
                                self.assertIsNotNone(rows)
                                forward.wait_stream(torch.cuda.current_stream())
                                with torch.cuda.stream(forward):
                                    for layer_id in range(layer_num):
                                        pool.set_kv_buffer(
                                            SimpleNamespace(layer_id=layer_id),
                                            rows,
                                            g1,
                                            g1,
                                        )

                                with torch.cuda.stream(
                                    controller.l2_transfer_engine.device_to_host_stream
                                ):
                                    torch.cuda._sleep(200_000_000)

                                host_indices = controller.write(
                                    rows, node_id=iteration + 1
                                )
                                self.assertIsNotNone(host_indices)
                                finish_event = controller.ack_write_queue[
                                    -1
                                ].finish_event

                                # Verify the actual CUDA dependency before allowing a
                                # conflicting write. A missing wait must fail safely.
                                waited = set()
                                real_wait = torch.cuda.Stream.wait_event

                                def trace_wait(stream, event):
                                    result = real_wait(stream, event)
                                    if event is finish_event:
                                        waited.add(stream.cuda_stream)
                                    return result

                                with patch.object(
                                    torch.cuda.Stream, "wait_event", trace_wait
                                ):
                                    if clear:
                                        allocator.clear()
                                    else:
                                        allocator.free(rows)
                                    reused = allocator.alloc(size)
                                required = {forward.cuda_stream}
                                if not forward_on_fence_stream:
                                    required.add(
                                        torch.cuda.current_stream().cuda_stream
                                    )
                                if not required.issubset(waited) or reused is None:
                                    finish_event.synchronize()
                                    self.fail("missing D2H wait before row reuse")
                                self.assertFalse(
                                    finish_event.query(),
                                    "allocator blocked the host on the in-flight D2H backup",
                                )

                                forward.wait_stream(torch.cuda.current_stream())
                                with torch.cuda.stream(forward):
                                    pool.set_kv_buffer(
                                        SimpleNamespace(layer_id=0), reused, g2, g2
                                    )

                                torch.cuda.synchronize()
                                for idx in host_indices[::page_size]:
                                    copied = host_pool.get_data_page(int(idx))
                                    self.assertTrue(
                                        torch.equal(copied, torch.ones_like(copied)),
                                        f"backup torn on iter {iteration}: unique={copied.unique().tolist()}",
                                    )
                                allocator.free(reused)
                                host_pool.free(host_indices)
                                controller.ack_write_queue.clear()
            finally:
                host_pool.destroy()

    def test_unified_radix_cache_write_back_eviction_and_reset_order_reuse(self):
        """Real UnifiedRadixCache write_back eviction (stream-fenced) and reset()
        must never let a reusing forward write tear an in-flight D2H backup."""
        self.cfg = CacheConfig(
            components=(ComponentType.FULL,),
            page_size=4,
            num_layers=2,
            full_attention_layer_ids=(0, 1),
            kv_size=16,
            max_context_len=16,
            head_num=1,
            head_dim=64,
        )
        cache, allocator, _ = build_fixture(self.cfg)
        self._init_hicache(cache, write_policy="write_back")
        controller = cache.cache_controller
        forward = torch.cuda.Stream()
        controller.write_fence_stream = forward
        controller.load_fence_stream = forward
        controller.forward_on_fence_stream = True
        kv = allocator.get_kvcache()
        g1 = torch.full((16, 1, 64), 1.0, dtype=torch.float16, device="cuda")
        g2 = torch.full((16, 1, 64), 2.0, dtype=torch.float16, device="cuda")

        # Warm up forward and D2H kernels before timing the race window.
        warm = allocator.alloc(16)
        self.assertIsNotNone(warm)
        forward.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(forward):
            for layer_id in range(2):
                kv.set_kv_buffer(SimpleNamespace(layer_id=layer_id), warm, g1, g1)
        key = RadixKey(array("q", range(16)))
        cache.insert(InsertParams(key=key, value=warm))
        cache.evict(EvictParams(num_tokens=16))
        cache.reset()
        allocator.clear()
        torch.cuda.synchronize()

        rows = allocator.alloc(16)
        self.assertIsNotNone(rows)
        forward.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(forward):
            for layer_id in range(2):
                kv.set_kv_buffer(SimpleNamespace(layer_id=layer_id), rows, g1, g1)
        cache.insert(InsertParams(key=key, value=rows))

        with torch.cuda.stream(controller.l2_transfer_engine.device_to_host_stream):
            torch.cuda._sleep(200_000_000)

        evicted = cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(evicted.num_tokens_evicted, 16)
        reused = allocator.alloc(16)
        self.assertIsNotNone(reused)
        forward.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(forward):
            kv.set_kv_buffer(SimpleNamespace(layer_id=0), reused, g2, g2)

        torch.cuda.synchronize()
        match = cache.match_prefix(MatchPrefixParams(key=key))
        self.assertEqual(match.host_hit_length, 16)
        host_indices = cache.tree_core.get_component_host_value(
            match.last_host_node, ComponentType.FULL
        )
        host_pool = controller.mem_pool_host.anchor_entry.host_pool
        for idx in host_indices[::4]:
            copied = host_pool.get_data_page(int(idx))
            self.assertTrue(
                torch.equal(copied, torch.ones_like(copied)),
                f"write_back backup torn: unique={copied.unique().tolist()}",
            )

        # Verify reset() also drains in-flight D2H backups safely before clearing.
        allocator.free(reused)
        rows2 = allocator.alloc(16)
        self.assertIsNotNone(rows2)
        forward.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(forward):
            for layer_id in range(2):
                kv.set_kv_buffer(SimpleNamespace(layer_id=layer_id), rows2, g1, g1)
        with torch.cuda.stream(controller.l2_transfer_engine.device_to_host_stream):
            torch.cuda._sleep(100_000_000)
        host_indices2 = controller.write(rows2, node_id=99)
        self.assertIsNotNone(host_indices2)
        finish_event2 = controller.ack_write_queue[-1].finish_event
        cache.reset()
        self.assertTrue(finish_event2.query())
        allocator.clear()
        for idx in host_indices2[::4]:
            copied = host_pool.get_data_page(int(idx))
            self.assertTrue(torch.equal(copied, torch.ones_like(copied)))


if __name__ == "__main__":
    unittest.main()
