import threading
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from queue import Queue
from unittest.mock import Mock, call, patch

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.mla_host_dedup import MLAHostDedupBroadcaster
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store import (
    mooncake_direct_linker as mooncake,
)
from sglang.srt.mem_cache.unified_cache import unified_cache_linker as ingress
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")
REQUEST = CacheRequestHandle("req", 0)
Linker = mooncake.MooncakeDirectLinker


def _transfer(name=PoolName.KV):
    slots = torch.tensor([0])
    return PoolTransfer(name, slots, slots, ["key"])


def _linker(source):
    linker = Linker.__new__(Linker)
    linker.load_mode, linker.num_layers, linker.page_size = "prefetch", 2, 1
    linker.staging, linker.gc_frozen, linker.prefetch_broadcasts = None, True, {}
    linker.load_queue, linker.load_thread = Queue(), Mock()
    linker.load_stream, linker.forward_stream = Mock(), Mock()
    linker.mla_broadcaster, linker.record_transfer_ready = Mock(is_src=source), Mock()
    linker.pool_group = Mock(resolve_transfers=lambda transfers, **_: transfers)
    return linker


def _publication(rank, rendezvous):
    dist.init_process_group("gloo", rendezvous, timedelta(seconds=15), 2, rank)
    try:
        linker = _linker(rank == 0)
        cls = ingress.UnifiedCacheLinkerWrapper
        wrapper = cls.__new__(cls)
        wrapper.cache_linker, wrapper.load_mode, wrapper.metrics = (
            linker,
            "prefetch",
            None,
        )
        wrapper.prefetches, wrapper.pending_publications = {}, ()
        wrapper.prefetch_async_lookup = wrapper.kv_sharded = False
        wrapper._prefetch_swa = None
        wrapper.rejected_tokens = {}
        wrapper._windows = wrapper._skipped_windows = ()
        cache = wrapper.cache = Mock(page_size=1, prefetch_stop_policy="timeout")
        cache.components = {}
        cache.token_to_kv_pool_allocator.pools_share_memory = False
        cache._pool_available.return_value = 1
        cache.path_device_indices.return_value = torch.empty(0, dtype=torch.int64)
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache._all_reduce_attn_groups.side_effect = dist.all_reduce
        wrapper.check_prefetch_events()
        cache._all_reduce_attn_groups.assert_not_called()

        device = Mock(stream=lambda _: nullcontext())
        key = RadixKey(array("q", [42]))
        outcomes = ("ok", "alloc", "short", "error", "cancel", "timeout")
        for attempt, outcome in enumerate(outcomes):
            req = CacheRequestHandle("req", attempt)
            slots = None if outcome == "alloc" and rank == 1 else _transfer()
            wrapper._components = (
                Mock(build_external_linker_transfer=lambda *_: slots),
            )
            state = ingress._ExternalCachePrefetch(
                key, ["key"], 0, 0, None, None, None, []
            )
            wrapper.prefetches[req] = state
            wrapper._start_prefetch_load(req, state, 1, [1])
            if rank == 0:
                future, _, _, kv_tokens = linker.load_queue.get_nowait()
                assert kv_tokens == 1 and future is state.load_future
                if outcome == "alloc":
                    assert future.cancelled()
                else:
                    assert future.set_running_or_notify_cancel()
            else:
                assert linker.load_queue.empty()
            if outcome == "cancel" and rank == 1:
                wrapper._cancel_prefetch(req)
            if outcome == "timeout":
                state.wait_started = 0
                assert (
                    wrapper.check_prefetch_progress(req) and req in wrapper.prefetches
                )
            if rank == 0 and outcome != "alloc":
                if outcome == "error":
                    future.set_exception(RuntimeError("source read failed"))
                else:
                    future.set_result(outcome != "short")
            with patch.object(mooncake, "device_module", device):
                wrapper.check_prefetch_events()
            assert not wrapper.prefetches and not linker.prefetch_broadcasts
            assert cache.insert.call_count == 1
        assert linker.mla_broadcaster.broadcast_loaded_layer.call_count == 2
    finally:
        dist.destroy_process_group()


def test_publication(tmp_path):
    mp.spawn(_publication, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize("same_stream", [False, True])
def test_broadcast_lifecycle(monkeypatch, same_stream):
    linker, ops = _linker(False), Mock()
    broadcaster = LinkerMLADedupBroadcaster.__new__(LinkerMLADedupBroadcaster)
    broadcaster.device, broadcaster.is_src = "cpu", False
    broadcaster.pools = {
        PoolName.KV: Mock(page_size=4, _row_span=1),
        PoolName.SWA: Mock(page_size=4, _row_span=4),
    }
    broadcaster.broadcast_loaded_layer = ops.layer
    linker.mla_broadcaster = broadcaster
    linker.record_transfer_ready.return_value = ops.ready
    ops.device.stream.return_value = nullcontext()
    current = ops.device.current_stream.return_value
    linker.forward_stream = current if same_stream else ops.forward
    monkeypatch.setattr(mooncake, "device_module", ops.device)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", ops.record)
    monkeypatch.setattr(
        MLAHostDedupBroadcaster, "prepare_broadcast", lambda _, rows, stream: rows
    )
    slots = torch.tensor([12, 13, 14, 15, 4, 5, 6, 7])
    payload = [PoolTransfer(name, host_indices=slots) for name in broadcaster.pools]
    retry = CacheRequestHandle("req", 1)
    for req in (REQUEST, retry):
        assert linker.prefetch_request(req, payload).result()

    linker.finish_prefetch(REQUEST, publish=True)
    stream, done = linker.load_stream, ops.device.Event.return_value
    rows = ops.layer.call_args.args[1]
    assert ops.mock_calls[1:8] == [
        call.ready.wait(stream),
        call.record(stream),
        call.record(stream),
        call.layer(0, rows),
        call.layer(1, rows),
        call.device.Event(),
        call.device.Event().record(stream),
    ]
    assert rows[PoolName.KV].tolist() == [3, 1]
    assert rows[PoolName.SWA].tolist() == slots.tolist()
    current.wait_event.assert_called_once_with(done)
    assert ops.forward.wait_event.call_args_list == (
        [] if same_stream else [call(done)]
    )
    stream.synchronize.assert_not_called()
    assert list(linker.prefetch_broadcasts) == [retry]
    ops.layer.side_effect = RuntimeError("broadcast failed")
    with pytest.raises(RuntimeError, match="broadcast failed"):
        linker.finish_prefetch(retry, publish=True)
    stream.synchronize.assert_called_once()
    assert not linker.prefetch_broadcasts


def test_cp_gate_and_teardown(monkeypatch):
    params = Mock(page_size=1, attn_cp_rank=0, pp_size=1, pp_rank=0)
    params.attn_tp_cache_group = params.tp_cache_group = None
    params.attn_cp_cache_group = None
    pool = Mock(rank_replicated=True, entry_map={}, num_layers=1)
    opts = dict(components=(), extra_config={"load_mode": "prefetch"}, storage=Mock())
    parallel = Mock(tp_size=2, attn_dcp_size=1)
    monkeypatch.setattr(mooncake, "get_parallel", Mock(return_value=parallel))
    monkeypatch.setattr(
        mooncake,
        "build_linker_storage_layout",
        Mock(
            return_value=Mock(
                entries={}, head_group_num=1, suffixes=None, model_name="test"
            )
        ),
    )
    monkeypatch.setattr(
        mooncake, "resolve_hybrid_device_pool_group", Mock(return_value=pool)
    )
    monkeypatch.setattr(mooncake, "device_module", Mock())
    monkeypatch.setattr(mooncake.threading, "Thread", Mock())
    build = Mock(return_value=Mock(is_src=False))
    monkeypatch.setattr(LinkerMLADedupBroadcaster, "build", build)
    args = Mock(enable_linker_mla_dedup=True)
    params.attn_cp_size = 2
    cp = Linker(args, params, **opts)
    assert cp.mla_broadcaster is None
    build.assert_not_called()
    cp.close()
    params.attn_cp_size = 1
    parallel.attn_dcp_size = 2
    dcp = Linker(args, params, **opts)
    build.assert_not_called()
    dcp.close()
    parallel.attn_dcp_size = 1
    linker = Linker(args, params, **opts)
    build.assert_called_once()
    ops = Mock()
    linker.load_queue.join, linker.load_stream.synchronize = ops.drain, ops.sync
    linker.mla_broadcaster.destroy = ops.destroy
    pool.resolve_transfers.return_value = [_transfer()]
    linker.record_transfer_ready = Mock()
    for stop in (linker.reset, linker.close):
        assert linker.prefetch_request(REQUEST, [_transfer()]).result()
        stop()
        assert not linker.prefetch_broadcasts
    assert ops.mock_calls == [call.drain(), call.sync()] * 2 + [call.destroy()]


@pytest.mark.parametrize("raises", [False, True], ids=["short", "error"])
def test_pool_reads_join_on_failure(raises):
    linker = _linker(True)
    overlap = threading.Barrier(2, timeout=5)
    started, release = threading.Event(), threading.Event()

    def read(transfer):
        overlap.wait()
        if transfer.name == PoolName.SWA:
            started.set()
            return release.wait(5)
        if raises:
            raise RuntimeError("pool read failed")
        return False

    with (
        ThreadPoolExecutor(2) as linker.load_io_executor,
        ThreadPoolExecutor(1) as caller,
    ):
        linker._load_prefetch_pool = read
        result = caller.submit(
            linker.load_all_layers, [_transfer(), _transfer(PoolName.SWA)]
        )
        try:
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                result.result(timeout=0.1)
        finally:
            release.set()
        assert result.result(timeout=5) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
