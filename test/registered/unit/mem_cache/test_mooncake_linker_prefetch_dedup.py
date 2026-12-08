import threading
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call, patch

import torch
import torch.multiprocessing as mp

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.mla_host_dedup import MLAHostDedupBroadcaster
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store import (
    mooncake_direct_linker as mooncake,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
    _ExternalCachePrefetch,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

REQUEST = CacheRequestHandle("request", 0)


def transfer(name=PoolName.KV):
    slots = torch.tensor([0])
    return PoolTransfer(
        name=name, keys=["key"], host_indices=slots, device_indices=slots
    )


def make_linker(source=True):
    linker = object.__new__(mooncake.MooncakeDirectLinker)
    linker.load_mode, linker.num_layers, linker.staging = "prefetch", 2, None
    linker.gc_frozen, linker.load_queue, linker.load_thread = True, Queue(), Mock()
    linker.prefetch_broadcasts = {}
    linker.load_stream, linker.forward_stream = Mock(), Mock()
    linker.mla_broadcaster = Mock(is_src=source)
    linker.record_transfer_ready = Mock()
    linker.pool_group = Mock()
    linker.pool_group.resolve_transfers.side_effect = lambda transfers, **_: transfers
    return linker


def run_gloo_rank(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=Path(rendezvous).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        linker = make_linker(rank == 0)
        linker.finish_prefetch = Mock(wraps=linker.finish_prefetch)
        wrapper = object.__new__(UnifiedCacheLinkerWrapper)
        wrapper.cache_linker, wrapper.load_mode = linker, "prefetch"
        wrapper.prefetches = {}
        wrapper.metrics, wrapper.prefetch_async_lookup = None, False
        wrapper._windows = wrapper._skipped_windows = ()
        cache = wrapper.cache = Mock(
            page_size=1,
            prefetch_stop_policy="timeout",
            path_device_indices=Mock(return_value=torch.empty(0, dtype=torch.int64)),
            prefetch_loaded_tokens_by_reqid={},
            prefetch_loaded_storage_start_by_reqid={},
        )
        cache._all_reduce_attn_groups.side_effect = dist.all_reduce
        if rank == 1:
            wrapper.check_prefetch_events()
            cache._all_reduce_attn_groups.assert_not_called()
        dist.barrier()

        outcomes = ("success", "allocation", "short", "error", "cancel", "timeout")
        device = Mock(stream=lambda _: nullcontext())
        for attempt, outcome in enumerate(outcomes):
            request = CacheRequestHandle(REQUEST.rid, attempt)
            allocated = None if outcome == "allocation" and rank == 1 else transfer()
            component = Mock(
                build_external_linker_transfer=Mock(return_value=allocated)
            )
            wrapper._components = (component,)
            state = _ExternalCachePrefetch(
                key=RadixKey(array("q", [42])),
                hashes=["key"],
                device_hit_len=0,
                anchor_node_id=0,
                anchor_lock=None,
                req=None,
                lookup_future=None,
                component_transfers=[],
            )
            wrapper.prefetches[request] = state
            wrapper._start_prefetch_load(request, state, 1, [1])
            if outcome == "allocation":
                assert state.discard
                wrapper.check_prefetch_events()
                if rank == 0:
                    assert linker.load_queue.get_nowait()[0].cancelled()
            else:
                future = state.load_future
                assert future.done() == (rank == 1)
                if rank == 0:
                    assert linker.load_queue.get_nowait()[0] is future
                    assert future.set_running_or_notify_cancel()
                if outcome == "cancel" and rank == 1:
                    wrapper._cancel_prefetch(request)
                if outcome == "timeout":
                    state.wait_started = 0
                    assert wrapper.check_prefetch_progress(request)
                    assert request in wrapper.prefetches
                if rank == 0 and outcome == "error":
                    future.set_exception(RuntimeError("source failed"))
                elif rank == 0:
                    future.set_result(outcome != "short")
                with patch.object(mooncake, "device_module", device):
                    wrapper.check_prefetch_events()
            assert not wrapper.prefetches and not linker.prefetch_broadcasts
            linker.finish_prefetch.assert_called_with(
                request, publish=outcome == "success"
            )
        assert cache.insert.call_count == 1
        assert linker.mla_broadcaster.broadcast_loaded_layer.call_count == 2
        assert linker.load_queue.empty()
    finally:
        dist.destroy_process_group()


class TestMooncakePrefetchDedup(unittest.TestCase):
    def test_event_order_and_retry_isolation(self):
        linker = make_linker(False)
        ops = Mock()
        device = ops.device
        device.stream.return_value = nullcontext()
        broadcaster = linker.mla_broadcaster = ops.broadcaster
        broadcaster.is_src = False
        linker.forward_stream = ops.forward
        linker.record_transfer_ready.return_value = ops.ready
        retry = CacheRequestHandle(REQUEST.rid, 1)
        payload = transfer()
        for request in (REQUEST, retry):
            linker.prefetch_request(request, [payload])
        stream = linker.load_stream
        indices = {PoolName.KV: payload.host_indices}
        done = device.Event.return_value
        prepared = broadcaster.prepare_broadcast.return_value
        with patch.object(mooncake, "device_module", device):
            linker.finish_prefetch(REQUEST, publish=True)
            self.assertEqual(
                ops.mock_calls,
                [
                    call.device.stream(stream),
                    call.ready.wait(stream),
                    call.broadcaster.prepare_broadcast(indices, stream),
                    call.broadcaster.broadcast_loaded_layer(0, prepared),
                    call.broadcaster.broadcast_loaded_layer(1, prepared),
                    call.device.Event(),
                    call.device.Event().record(stream),
                    call.device.current_stream(),
                    call.device.current_stream().wait_event(done),
                    call.forward.wait_event(done),
                ],
            )
            stream.synchronize.assert_not_called()
            self.assertEqual(list(linker.prefetch_broadcasts), [retry])
            broadcaster.broadcast_loaded_layer.side_effect = RuntimeError(
                "broadcast failed"
            )
            with self.assertRaisesRegex(RuntimeError, "broadcast failed"):
                linker.finish_prefetch(retry, publish=True)
        stream.synchronize.assert_called_once()
        self.assertFalse(linker.prefetch_broadcasts)

    def test_row_mapping_records_input_on_load_stream(self):
        broadcaster = object.__new__(LinkerMLADedupBroadcaster)
        broadcaster.device = torch.device("cpu")
        broadcaster.pools = {
            PoolName.KV: SimpleNamespace(page_size=4, _row_span=1),
            PoolName.SWA: SimpleNamespace(page_size=4, _row_span=4),
        }
        slots = torch.tensor([12, 13, 14, 15, 4, 5, 6, 7])
        with (
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
            patch.object(torch.Tensor, "record_stream") as record,
            patch.object(
                MLAHostDedupBroadcaster,
                "prepare_broadcast",
                side_effect=lambda rows, _: rows,
            ),
        ):
            stream = Mock()
            rows = broadcaster.prepare_broadcast(
                {PoolName.KV: slots, PoolName.SWA: slots}, stream
            )
        record.assert_has_calls([call(stream), call(stream)])
        self.assertEqual(rows[PoolName.KV].tolist(), [3, 1])
        self.assertEqual(rows[PoolName.SWA].tolist(), slots.tolist())

    def test_context_parallel_gate_and_teardown(self):
        params = Mock(page_size=1, attn_cp_size=2, attn_cp_rank=0, pp_size=1, pp_rank=0)
        pool = Mock(rank_replicated=True, entry_map={}, num_layers=1)
        args = Mock(enable_linker_mla_dedup=True)
        config = {"load_mode": "prefetch"}
        with (
            patch.object(mooncake, "get_parallel", return_value=Mock(tp_size=2)),
            patch.object(mooncake, "get_model"),
            patch.object(
                mooncake, "resolve_hybrid_device_pool_group", return_value=pool
            ),
            patch.object(mooncake, "device_module", Mock()),
            patch.object(mooncake.threading, "Thread"),
            patch.object(LinkerMLADedupBroadcaster, "build") as build,
        ):
            cls = mooncake.MooncakeDirectLinker
            cp = cls(args, params, components=(), extra_config=config, storage=Mock())
            self.assertIsNone(cp.mla_broadcaster)
            build.assert_not_called()
            cp.close()
            params.attn_cp_size = 1
            linker = cls(
                args, params, components=(), extra_config=config, storage=Mock()
            )
        build.assert_called_once()
        ops = Mock()
        linker.load_queue.join = ops.drain
        linker.load_stream.synchronize = ops.sync
        linker.mla_broadcaster.destroy = ops.destroy
        pool.resolve_transfers.return_value = [transfer()]
        linker.mla_broadcaster.is_src = False
        linker.record_transfer_ready = Mock()
        for stop in (linker.reset, linker.close):
            self.assertTrue(linker.prefetch_request(REQUEST, [transfer()]).result())
            stop()
            self.assertFalse(linker.prefetch_broadcasts)
        self.assertEqual(
            ops.mock_calls,
            [call.drain(), call.sync(), call.drain(), call.sync(), call.destroy()],
        )

    def test_multi_pool_joins_after_short_read_or_exception(self):
        linker = make_linker()
        payload = [transfer(), transfer(PoolName.SWA)]
        # The test linker has no executor yet.
        with patch.object(linker, "_load_prefetch_pool", return_value=True):
            self.assertTrue(linker.load_all_layers(payload[:1]))
        for raises in (False, True):
            overlap = threading.Barrier(2, timeout=5)
            other_started, release = threading.Event(), threading.Event()

            def read(item):
                overlap.wait()
                if item.name == PoolName.SWA:
                    other_started.set()
                    return release.wait(5)
                if raises:
                    raise RuntimeError("pool read failed")
                return False

            with (
                ThreadPoolExecutor(2) as linker.load_io_executor,
                ThreadPoolExecutor(1) as caller,
            ):
                with patch.object(linker, "_load_prefetch_pool", side_effect=read):
                    result = caller.submit(linker.load_all_layers, payload)
                    try:
                        self.assertTrue(other_started.wait(5))
                        with self.assertRaises(TimeoutError):
                            result.result(timeout=0.1)
                    finally:
                        release.set()
                    self.assertFalse(result.result(timeout=5))

    def test_gloo_admission_and_publication(self):
        with TemporaryDirectory() as directory:
            mp.spawn(run_gloo_rank, args=(str(Path(directory) / "gloo"),), nprocs=2)


if __name__ == "__main__":
    unittest.main()
