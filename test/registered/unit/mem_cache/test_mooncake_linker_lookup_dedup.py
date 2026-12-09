import unittest
from array import array
from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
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
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=125, suite="base-a-test-cpu")
PATHS = ("match", "sync", "async")


def _request(*, bidir=-1):
    req = Req("req", "", array("q", range(7)), SamplingParams(), bidir_prefix_len=bidir)
    req.refresh_fill_ids()
    req.last_node = 0
    req.init_next_round_input = Mock()
    return req


def _linker(path="match", *, tp=None, attn=None, pp_size=1, pp_rank=0):
    backend = mooncake.MooncakeDirectLinker.__new__(mooncake.MooncakeDirectLinker)
    backend.load_mode = "layer_wise" if path == "match" else "prefetch"
    backend.prefetch_async_lookup = path == "async"
    backend.pool_group = Mock(
        rank_replicated=True, resolve_transfers=lambda transfers: transfers
    )
    # The PP lookup only needs the physical pool type to construct object names.
    backend.pools = {PoolName.KV: DevicePoolEntry.__new__(DevicePoolEntry)}
    backend.pp_rank, backend.stats = pp_rank, {"lookup": 0}
    backend.pp_stage_suffixes = (
        [{PoolName.KV: f"pp{i}"} for i in range(pp_size)] if pp_size > 1 else None
    )
    store = backend.storage = MooncakeStore.__new__(MooncakeStore)
    store.config = Mock(
        master_server_address="master", standalone_storage=False, tenant_id="test"
    )
    store.config_prefix, store.unified_suffixes = "pr3", None
    store.registered_pools = backend.pools
    store.pool_suffixes = {PoolName.KV: f"pp{pp_rank}"}
    backend.lookup = Mock(return_value=[1, 2, 3])
    backend.submit_lookup = Mock()
    backend.prefetch = Mock(return_value=Future())

    def build_transfer(phase, node, keys):
        return PoolTransfer(PoolName.KV, keys=keys)

    cache = Mock(
        page_size=2,
        pp_size=pp_size,
        pp_rank=pp_rank,
        disable=False,
        token_to_kv_pool_allocator=None,
        metrics_collector=None,
        tree_core=Mock(is_eagle=False),
        components={},
        tree_components=(ComponentType.FULL,),
        _components_tuple=(Mock(build_external_linker_transfer=build_transfer),),
        window_slots=lambda: (),
        tp_group=dist.group.WORLD if tp is None else tp,
        attn_tp_group=attn,
        attn_cp_group=None,
        prefetch_timeout_base=1,
        prefetch_timeout_per_page=1,
        get_last_hash_value=lambda _: None,
    )
    cache._active_attn_groups = lambda: UnifiedRadixCache._active_attn_groups(cache)
    cache._all_reduce_attn_groups.side_effect = lambda vote, op: (
        UnifiedRadixCache._all_reduce_attn_groups(cache, vote, op)
    )
    return UnifiedCacheLinkerWrapper(cache, backend), backend


def _enable(wrapper, backend, *, sharded=False, cp=1, dcp=1):
    cache = wrapper.cache
    params = SimpleNamespace(
        attn_cp_size=cp,
        attn_cp_cache_group=cache.attn_cp_group,
        attn_tp_cache_group=cache.attn_tp_group,
        tp_cache_group=cache.tp_group,
    )
    with patch.object(
        mooncake, "get_parallel", return_value=SimpleNamespace(attn_dcp_size=dcp)
    ):
        backend.uniform_attn_keys = backend._attn_group_keys_are_uniform(
            params, backend.storage.pool_suffixes, kv_sharded=sharded
        )
    return backend.uniform_attn_keys


def _match(wrapper, req, device=0):
    length = req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
    key = RadixKey.from_req(req, req.full_untruncated_fill_ids, limit=length)
    return wrapper.match(key, req, MatchResult(device, 0, 0, 0)).host_hit_length


def _probe(wrapper, backend, value, *, bidir=-1):
    req = _request(bidir=bidir)
    ready = Future()
    backend.submit_lookup.return_value = ready
    if isinstance(value, Exception):
        ready.set_exception(value)
        backend.lookup.side_effect = value
    else:
        ready.set_result(value)
        backend.lookup.return_value = value
    if wrapper.load_mode == "layer_wise":
        return _match(wrapper, req) // 2
    wrapper.prefetch(req)
    if wrapper.prefetch_async_lookup:
        wrapper.check_prefetch_events()
    if not backend.prefetch.called:
        assert not wrapper.prefetches
        return 0
    return len(backend.prefetch.call_args.args[0][0].keys)


def _lookup_paths(rank):
    for path, (miss, hit) in zip(PATHS, ((1, 1), (1, 2), (3, 5))):
        for found in ([1, 2, 3], [1, 3], [1, 2], []):
            for dedup in (False, True):
                wrapper, backend = _linker(path)
                if dedup:
                    assert _enable(wrapper, backend)
                assert _probe(wrapper, backend, found) == max(found, default=0)
                rpc = backend.submit_lookup if path == "async" else backend.lookup
                assert rpc.call_count == int(not dedup or rank == 0)
                reduce = wrapper.cache._all_reduce_attn_groups
                assert reduce.call_count == (hit if found else miss)
    wrapper, backend = _linker()
    assert _enable(wrapper, backend)
    assert _match(wrapper, _request(), device=6) == 0
    backend.lookup.assert_not_called()
    wrapper.cache._all_reduce_attn_groups.assert_not_called()
    assert wrapper._sync_restorable_prefix(
        [], num_pages=3, device_hit_pages=0, probes=rank == 0
    ) == (0, 0)


def _failures_and_lease(rank):
    for path in PATHS:
        for result in (ValueError("store failure"), None, [True], [2]):
            wrapper, backend = _linker(path)
            assert _enable(wrapper, backend)
            assert (
                _probe(wrapper, backend, result, bidir=6 if result == [2] else -1) == 0
            )
            rpc = backend.submit_lookup if path == "async" else backend.lookup
            assert rpc.call_count == int(rank == 0)
    for error in (None, RuntimeError("cannot submit")):
        wrapper, backend = _linker("async")
        assert _enable(wrapper, backend)
        backend.submit_lookup.side_effect = error
        backend.submit_lookup.return_value = None
        wrapper.prefetch(_request())
        assert not wrapper.prefetches
    for renewed, tokens in [([2], 4), (None, 0)]:
        wrapper, backend = _linker()
        backend.lookup.side_effect = [[1, 2, 3], renewed] if rank == 0 else [[2]]
        assert _match(wrapper, _request()) == tokens
        assert backend.lookup.call_count == (2 if rank == 0 else 1)
        if rank == 0:
            assert len(backend.lookup.call_args.kwargs["transfers"][0].keys) == 2


def _cancel_lookup(rank):
    wrapper, backend = _linker("async")
    assert _enable(wrapper, backend)
    if rank == 0:
        wrapper.check_prefetch_events()
        wrapper.cache._all_reduce_attn_groups.assert_not_called()
    dist.barrier()
    req, ready = _request(), Future()
    backend.submit_lookup.return_value = ready
    wrapper.prefetch(req)
    wrapper.check_prefetch_events()
    backend.prefetch.assert_not_called()
    if rank == 1:
        wrapper.release_request(req.cache_request_handle)
    ready.set_result([1, 3])
    wrapper.check_prefetch_events()
    backend.prefetch.assert_not_called()
    assert not wrapper.prefetches
    wrapper.cache.dec_lock_ref.assert_called_once()


def _topology(rank):
    lanes = [dist.new_group(members) for members in ([0, 1], [2, 3])]
    lane = lanes[rank // 2]
    wrapper, backend = _linker(attn=lane)
    assert _enable(wrapper, backend)
    backend.lookup.return_value = [3] if rank < 2 else [1]
    assert _match(wrapper, _request()) == (6 if rank < 2 else 2)
    assert backend.lookup.call_count == int(rank % 2 == 0)
    for opts in ({"sharded": True}, {"cp": 2}, {"dcp": 2}):
        assert not _enable(wrapper, backend, **opts)
    cp = [dist.new_group(members) for members in ([0, 2], [1, 3])]
    wrapper.cache.attn_cp_group = cp[rank % 2]
    assert not _enable(wrapper, backend)
    wrapper.cache.attn_cp_group = None
    backend.pool_group.rank_replicated = False
    assert not _enable(wrapper, backend)
    backend.pool_group.rank_replicated = True
    backend.storage.config_prefix = f"tag-{rank}"
    assert not _enable(wrapper, backend)
    backend.storage.config_prefix = "pr3"
    backend.storage.pool_suffixes[PoolName.KV] = f"pp-{rank}"
    assert not _enable(wrapper, backend)
    singletons = [dist.new_group([r]) for r in range(4)]
    wrapper, backend = _linker(tp=singletons[rank], attn=singletons[rank])
    assert not _enable(wrapper, backend)
    with patch.object(dist, "all_reduce") as reduce:
        assert _match(wrapper, _request()) == 6
    reduce.assert_not_called()
    backend.lookup.assert_called_once()


def _pipeline(rank):
    wrapper, backend = _linker(pp_size=2)
    assert _enable(wrapper, backend)
    backend.lookup = Mock(wraps=mooncake.MooncakeDirectLinker.lookup.__get__(backend))
    batch = backend.storage._batch_exist = Mock(
        side_effect=lambda keys: [1] * len(keys)
    )
    req = _request()
    assert _match(wrapper, req) == req.external_cache_hit_length == 6
    req.init_next_round_input.side_effect = lambda *args, **kwargs: _match(wrapper, req)
    wrapper.finish_ingress_matches([wrapper.prepare_ingress_match(req)])
    assert req.host_hit_length == 6
    assert batch.call_count == (2 if rank == 0 else 0)
    for call in batch.call_args_list:
        suffixes = [key.rsplit("_", 2)[-2] for key in call.args[0]]
        assert suffixes == ["pp0"] * 3 + ["pp1"] * 3
    wrapper, backend = _linker(pp_size=2, pp_rank=1)
    req.pp_external_boundary_frozen = True
    assert _match(wrapper, req) == 6
    backend.lookup.assert_not_called()
    wrapper.cache._all_reduce_attn_groups.assert_not_called()


def _worker(rank, size, rendezvous, scenario):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=20),
    )
    try:
        scenario(rank)
    finally:
        dist.destroy_process_group()


def _gloo(size, scenario):
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "gloo").as_uri()
        mp.spawn(_worker, args=(size, rendezvous, scenario), nprocs=size)


class TestMooncakeLinkerLookupDedup(CustomTestCase):
    def test_three_paths_and_neutral_miss(self):
        _gloo(2, _lookup_paths)

    def test_invalid_results_bidir_and_short_lease(self):
        _gloo(2, _failures_and_lease)

    def test_cancel_and_empty_queue(self):
        _gloo(2, _cancel_lookup)

    def test_dp_lanes_tp_fallback_and_topology_gates(self):
        _gloo(4, _topology)

    def test_pp0_ingress_and_pp1_frozen_boundary(self):
        _gloo(2, _pipeline)


if __name__ == "__main__":
    unittest.main()
