import gc
from array import array
from concurrent.futures import Future
from datetime import timedelta
from itertools import product
from unittest.mock import Mock, patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store import (
    mooncake_direct_linker as mooncake,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
Linker = mooncake.MooncakeDirectLinker


def _request():
    req = Req("req", "", array("q", range(7)), SamplingParams())
    req.refresh_fill_ids()
    req.last_node, req.init_next_round_input = 0, Mock()
    return req


def _wrapper(path="match", *, attn=None, tp=None, pp_rank=0, pp_size=1):
    backend = Linker.__new__(Linker)
    backend.load_mode = "layer_wise" if path == "match" else "prefetch"
    backend.prefetch_async_lookup = path == "async"
    backend.pools = {PoolName.KV: object()}
    backend.pool_group = Mock(rank_replicated=True)
    backend.pp_stage_suffixes = None
    store = backend.storage = MooncakeStore.__new__(MooncakeStore)
    store.config = Mock(
        master_server_address="master", standalone_storage=False, tenant_id="test"
    )
    store.config_prefix, store.pool_suffixes = "pr3", {PoolName.KV: "pp0"}
    backend.lookup, backend.submit_lookup = Mock(return_value=[1, 2, 3]), Mock()
    backend.prefetch = Mock(return_value=Future())
    backend.prefetch_request = lambda _, transfers: backend.prefetch(transfers)
    backend.finish_prefetch = Mock()

    cache = Mock(page_size=2, pp_rank=pp_rank, pp_size=pp_size, disable=False)
    cache.metrics_collector = cache.attn_cp_group = None
    cache.token_to_kv_pool_allocator.pools_share_memory = False
    cache.components = {}
    cache._pool_available.return_value = 6
    cache.tree_core.is_eagle = False
    cache.tree_components = (ComponentType.FULL,)
    cache.window_slots.return_value = ()
    cache.window_reprefill_tail_tokens.return_value = 0
    cache._components_tuple = (Mock(build_external_linker_transfer=_transfer),)
    cache.tp_group, cache.attn_tp_group = tp or dist.group.WORLD, attn
    cache.tp_world_size = dist.get_world_size(cache.tp_group)
    cache.get_last_hash_value.return_value = None
    cache.prefetch_timeout_base = cache.prefetch_timeout_per_page = 1
    cache._all_reduce_attn_groups.side_effect = (
        UnifiedRadixCache._all_reduce_attn_groups.__get__(cache)
    )
    return UnifiedCacheLinkerWrapper(cache, backend), backend


def _transfer(phase, node, keys):
    return PoolTransfer(PoolName.KV, keys=keys)


def _enable(wrapper, *, sharded=False, cp=1, dcp=1):
    cache, backend = wrapper.cache, wrapper.cache_linker
    params = Mock(
        attn_cp_size=cp,
        attn_cp_cache_group=cache.attn_cp_group,
        attn_tp_cache_group=cache.attn_tp_group,
        tp_cache_group=cache.tp_group,
    )
    with patch.object(mooncake, "get_parallel", return_value=Mock(attn_dcp_size=dcp)):
        backend.uniform_attn_keys = backend._attn_group_keys_are_uniform(
            params, backend.storage.pool_suffixes, kv_sharded=sharded
        )
    return backend.uniform_attn_keys


def _match(wrapper, req):
    key = RadixKey.from_req(req, req.full_untruncated_fill_ids, limit=6)
    return wrapper.match(key, req, MatchResult(0, 0, 0, 0)).host_hit_length


def _paths_and_cancel(rank):
    votes = {"match": (1, 1), "sync": (1, 3), "async": (3, 5)}
    cases = (([1, 3], 3), ([1, 2], 2), ([], 0), (RuntimeError("lookup"), 0))
    for path, dedup, (found, pages) in product(votes, (False, True), cases):
        wrapper, backend = _wrapper(path)
        backend.uniform_attn_keys = dedup
        req = _request()
        ready = backend.submit_lookup.return_value = Future()
        if isinstance(found, Exception):
            ready.set_exception(found)
            backend.lookup.side_effect = found
        else:
            ready.set_result(found)
            backend.lookup.return_value = found
        if path == "match":
            assert _match(wrapper, req) == pages * 2
        else:
            wrapper.prefetch(req)
            if path == "async":
                wrapper.check_prefetch_events()
            if pages:
                assert len(backend.prefetch.call_args.args[0][0].keys) == pages
            else:
                backend.prefetch.assert_not_called()
                assert not wrapper.prefetches
        rpc = backend.submit_lookup if path == "async" else backend.lookup
        assert rpc.call_count == int(not dedup or rank == 0)
        assert (
            wrapper.cache._all_reduce_attn_groups.call_count == votes[path][bool(pages)]
        )

    for refused in (True, False):
        wrapper, backend = _wrapper("async")
        assert _enable(wrapper)
        req, ready = _request(), Future()
        backend.submit_lookup.return_value = None if refused else ready
        wrapper.prefetch(req)
        if not refused:
            wrapper.check_prefetch_events()
            if rank == 1:
                wrapper.release_request(req.cache_request_handle)
            ready.set_result([1, 3])
            wrapper.check_prefetch_events()
            wrapper.cache.dec_lock_ref.assert_called_once()
        backend.prefetch.assert_not_called()
        assert not wrapper.prefetches


def _lease_and_pipeline(rank):
    for renewed, tokens in (([2], 4), ([], 0), (RuntimeError("lease"), 0)):
        wrapper, backend = _wrapper()
        backend.lookup.side_effect = [[1, 2, 3], renewed] if rank == 0 else [[2]]
        assert _match(wrapper, _request()) == tokens
        assert backend.lookup.call_count == (2 if rank == 0 else 1)

    pp0, backend = _wrapper(pp_size=2)
    assert _enable(pp0)
    backend.lookup_many = Mock(return_value=[[3]])
    req = _request()
    assert _match(pp0, req) == req.external_cache_hit_length == 6
    req.init_next_round_input.side_effect = lambda *a, **kw: _match(pp0, req)
    pp0.finish_ingress_matches([pp0.prepare_ingress_match(req)])
    assert req.host_hit_length == 6
    assert backend.lookup.call_count == backend.lookup_many.call_count == int(rank == 0)
    pp1, backend = _wrapper(pp_size=2, pp_rank=1)
    req.pp_external_boundary_frozen = True
    assert _match(pp1, req) == 6
    backend.lookup.assert_not_called()
    pp1.cache._all_reduce_attn_groups.assert_not_called()


def _topology(rank):
    lanes = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    wrapper, backend = _wrapper(attn=lanes[rank // 2])
    assert _enable(wrapper)
    pages = 3 if rank < 2 else 1
    backend.lookup.return_value = [pages]
    assert _match(wrapper, _request()) == pages * 2
    assert backend.lookup.call_count == int(rank % 2 == 0)
    for opts in (dict(sharded=True), dict(cp=2), dict(dcp=2)):
        assert not _enable(wrapper, **opts)
    with patch.object(wrapper.cache, "attn_cp_group", dist.group.WORLD):
        assert not _enable(wrapper)
    with patch.object(backend.pool_group, "rank_replicated", False):
        assert not _enable(wrapper)
    store = backend.storage
    with patch.object(store.config, "tenant_id", f"tenant-{rank}"):
        assert not _enable(wrapper)
    with patch.object(store, "config_prefix", f"tag-{rank}"):
        assert not _enable(wrapper)
    with patch.object(store, "linker_pool_suffixes", {PoolName.KV: ["mla"]}):
        assert _enable(wrapper)
        store.linker_pool_suffixes[PoolName.KV] = [f"shard-{rank}"]
        assert not _enable(wrapper)
    store.pool_suffixes[PoolName.KV] = f"pp-{rank}"
    assert not _enable(wrapper)

    singleton = [dist.new_group([r]) for r in range(4)][rank]
    for tp in (dist.group.WORLD, singleton):
        wrapper, backend = _wrapper(tp=tp, attn=singleton)
        enabled = tp is dist.group.WORLD
        assert _enable(wrapper) == enabled
        assert _match(wrapper, _request()) == 6
        assert backend.lookup.call_count == int(not enabled or rank == 0)


def _gloo_worker(rank, size, rendezvous):
    dist.init_process_group("gloo", rendezvous, timedelta(seconds=20), size, rank)
    try:
        if size == 2:
            _paths_and_cancel(rank)
            _lease_and_pipeline(rank)
        else:
            _topology(rank)
    finally:
        # Release groups held by cyclic mocks before Python finalizes Gloo workers.
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 4])
def test_lookup_dedup(tmp_path, size):
    mp.spawn(_gloo_worker, args=(size, (tmp_path / "gloo").as_uri()), nprocs=size)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
