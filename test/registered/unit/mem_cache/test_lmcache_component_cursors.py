import importlib.util
import sys
from collections import namedtuple
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import (
    IncLockRefResult,
    InitLoadBackParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.kv.plan import (
    TREE_TOKEN,
    TREE_WINDOW,
    TreeSlot,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import (
    ComponentType,
    tree_slot_ids,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

# The window LMCache keeps (the tree's one window slot, as a one-window plan
# numbers it) and a further window, each by its sub-pool name and tree slot.
FIRST, SECOND = "window_4", "window_64"
SLOTS = (
    TreeSlot(component="FULL", family=TREE_TOKEN),
    TreeSlot(component="WINDOW_4", family=TREE_WINDOW, window=4),
)
FIRST_WINDOW = tree_slot_ids(SLOTS)["WINDOW_4"]
SECOND_WINDOW = ComponentType.of("WINDOW_64")

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def cache_class():
    # Exercise the real cache module without installing the optional MP service.
    metadata = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
    metadata.LMCacheExternalFlow = mock.Mock()
    metadata.LMCachePendingStore = namedtuple(
        "LMCachePendingStore", "operation node_id lock_params"
    )
    connector = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
    connector.UnifiedLMCacheMPConnector = mock.Mock()
    with mock.patch.dict(
        sys.modules, {metadata.__name__: metadata, connector.__name__: connector}
    ):
        spec = importlib.util.find_spec(
            "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.LMCacheUnifiedRadixCache


def _cache_and_request(cache_class, *, swa_enabled, swa_cursor=0):
    cache = cache_class.__new__(cache_class)
    cache.is_swa_enabled = swa_enabled
    cache._index_slots(SLOTS)
    cache.components = {FIRST_WINDOW: SimpleNamespace(window_sub_pool=FIRST)}
    cache.__dict__["_window_slot_sub_pools"] = {
        FIRST_WINDOW: FIRST,
        SECOND_WINDOW: SECOND,
    }
    cache.lmcache_connector = SimpleNamespace(aligned_swa_window_size=lambda: 4)
    flow = SimpleNamespace(
        load=SimpleNamespace(local_hit_tokens=2, device_indices=torch.arange(2, 8)),
        loaded_skip_tokens=0,
        total_hit=8,
        key=RadixKey(list(range(8))),
        prefix_published=False,
        mamba_value=None,
        free_mamba_after_load=False,
        request_mamba_value=None,
        allocated_request_mamba_for_load=False,
        load_req=None,
    )
    cache._external_flows = {"request": flow}
    req = SimpleNamespace(
        rid="request",
        kv=ReqKvInfo(
            req_pool_idx=0,
            kv_allocated_len=12,
            cache_protected_len=8,
            window_evicted_seqlens={SECOND: 6},
        ),
        priority=0,
        last_node=None,
        lock=None,
    )
    if swa_enabled:
        req.kv.set_evicted_seqlen(FIRST, swa_cursor)
    return cache, req, flow


@pytest.mark.parametrize("swa_cursor", [0, 6])
def test_external_swa_load_preserves_independent_cursors(cache_class, swa_cursor):
    cache, req, flow = _cache_and_request(
        cache_class, swa_enabled=True, swa_cursor=swa_cursor
    )

    cache._publish_external_loaded_prefix(req, token_ids_len=12)

    assert flow.prefix_published
    assert req.kv.cache_protected_len == 2
    assert req.kv.window_evicted_seqlens == {FIRST: max(swa_cursor, 4), SECOND: 6}


@pytest.mark.parametrize("swa_enabled", [False, True])
def test_mamba_publication_snapshots_component_cursors(cache_class, swa_enabled):
    cache, req, flow = _cache_and_request(cache_class, swa_enabled=swa_enabled)
    flow.mamba_value = torch.tensor([1], dtype=torch.int64)
    cache.req_to_token_pool = mock.Mock()
    cache.req_to_token_pool.req_to_token = torch.arange(12).reshape(1, 12)
    cache.insert = mock.Mock(return_value=InsertResult(prefix_len=8))
    cache.inc_lock_ref = mock.Mock(return_value=IncLockRefResult(node_id=42))
    matched = MatchResult(
        device_prefix_len=8,
        last_device_node=42,
        last_host_node=None,
        best_match_node=None,
    )

    with (
        mock.patch.object(UnifiedRadixCache, "match_prefix", return_value=matched),
        mock.patch.object(cache, "path_device_indices", return_value=torch.arange(8)),
    ):
        cache._publish_external_loaded_prefix(req, token_ids_len=12)

    insert_params = cache.insert.call_args.args[0]
    expected = {SECOND_WINDOW: 6}
    if swa_enabled:
        expected[FIRST_WINDOW] = 4
    assert insert_params.component_evicted_seqlens == expected
    req.kv.set_evicted_seqlen(SECOND, 99)
    assert insert_params.get_evicted_seqlen(SECOND_WINDOW) == 6
    assert req.kv.cache_protected_len == 8
    assert req.lock.receipt.node_id == 42
    assert flow.prefix_published
    assert flow.mamba_value is None


@pytest.fixture
def pp_cache(cache_class):
    def init_tree(cache, params):
        cache.tree_core = SimpleNamespace(is_eagle=False, page_size=1)
        cache._components_tuple = cache._window_slots = cache.tree_components = ()
        cache.token_to_kv_pool_allocator = mock.Mock()
        cache.req_to_token_pool = None
        cache.pp_sync_window = params.pp_size

    params = SimpleNamespace(
        tp_cache_group=None, pp_cache_group=None, pp_size=2, pp_rank=0
    )
    with (
        mock.patch.object(UnifiedRadixCache, "__init__", init_tree),
        mock.patch("atexit.register"),
    ):
        cache = cache_class(
            params,
            model_config=None,
            tp_size=1,
            tp_rank=0,
            lmcache_config_file=None,
            forward_stream=None,
        )
    cache.inc_lock_ref = lambda node: IncLockRefResult(node_id=node)
    cache.dec_lock_ref = mock.Mock()
    cache.lmcache_connector.chunk_size = 8
    cache.lmcache_connector.ready_prefix_count.return_value = 0
    return cache


@pytest.mark.parametrize(
    "outcome", ["no_slots", "retrieve_error", "success", "cancel", "cancel_inflight"]
)
def test_deferred_pp_load_admission(pp_cache, outcome):
    cache = pp_cache
    cache.prefetch_loaded_tokens_by_reqid = {}
    cache.prefetch_loaded_storage_start_by_reqid = {}
    slots = torch.arange(4, 12)
    cache._allocate_external_slots = mock.Mock(return_value=slots)
    prefix, vote = Future(), Future()
    connector = cache.lmcache_connector
    connector.poll_lookup.return_value = 8
    connector.defer_pp_min.side_effect = [prefix, vote]
    load = SimpleNamespace(device_indices=slots, local_hit_tokens=0, result=None)
    connector.submit_load.return_value = load
    req = SimpleNamespace(rid="r", storage_hit_length=8, host_hit_length=8)
    req.cache_request_handle = mock.Mock(rid=req.rid)
    flow = SimpleNamespace(
        lookup=SimpleNamespace(request_id=req.rid, lock_start=0),
        key=RadixKey(list(range(8))),
        total_hit=None,
        local_hit_tokens=None,
        load=None,
        load_req=None,
        pp_vote=None,
        load_completed=False,
        cancelled=False,
        prefix_published=False,
        retire_requested=False,
        released_skip_tokens=0,
        loaded_skip_tokens=0,
        allocated_request_mamba_for_load=False,
    )
    cache._external_flows = {req.rid: flow}
    params = InitLoadBackParams(best_match_node=1, host_hit_length=8, req=req)
    with mock.patch.object(
        UnifiedRadixCache, "match_prefix", return_value=MatchResult(0, 1, 1, 1)
    ):
        assert not cache.check_prefetch_progress(req.cache_request_handle)
        assert not cache.check_prefetch_progress(req.cache_request_handle)
        prefix.set_result(0)
        assert cache.check_prefetch_progress(req.cache_request_handle)
        assert cache.init_load_back(params) is None
        assert cache.init_load_back(params) is None
        cache._allocate_external_slots.assert_called_once_with(8)
        assert not cache.check_prefetch_progress(req.cache_request_handle)
        cache.check_hicache_events()
        connector.submit_load.assert_not_called()
        if outcome == "cancel":
            cache._abandon_attempt(req.cache_request_handle)
        vote.set_result(int(outcome != "no_slots"))
        cache.check_hicache_events()
        if outcome in ("no_slots", "cancel"):
            connector.submit_load.assert_not_called()
            connector.free_lookup_locks.assert_called_once_with("r", start=0, end=8)
        else:
            connector.submit_load.assert_called_once()
            assert not cache.check_prefetch_progress(req.cache_request_handle)
            match = MatchPrefixParams(key=flow.key, req=req)
            assert cache.match_prefix(match).device_prefix_len == 0
            cache.token_to_kv_pool_allocator.free.assert_not_called()
            if outcome == "cancel_inflight":
                cache._abandon_attempt(req.cache_request_handle)
                connector.finish_request.assert_not_called()
                cache.token_to_kv_pool_allocator.free.assert_not_called()
            load.result = outcome in ("success", "cancel_inflight")
            connector.ready_prefix_count.side_effect = len
            connector.complete_load.return_value = load.result
            cache.check_hicache_events()
            if outcome == "success":
                assert cache.check_prefetch_progress(req.cache_request_handle)
                assert cache.match_prefix(match).device_prefix_len == 8
                cache.token_to_kv_pool_allocator.free.assert_not_called()
                return
    assert req.rid not in cache._external_flows
    cache.dec_lock_ref.assert_called_once()
    cache.token_to_kv_pool_allocator.free.assert_called_once()
    assert torch.equal(cache.token_to_kv_pool_allocator.free.call_args.args[0], slots)
    if outcome.startswith("cancel"):
        connector.finish_request.assert_called_once_with("r")
    else:
        assert req.storage_hit_length == req.host_hit_length == 0
        assert cache.check_prefetch_progress(req.cache_request_handle)


@pytest.mark.parametrize(
    "common,missing",
    [(11, None), (0, None), (11, "peer"), (11, "indices"), (11, "mamba")],
)
def test_pp_store_common_prefix(pp_cache, common, missing):
    cache = pp_cache
    cache._mamba_component = object() if missing == "mamba" else None
    cache.tree_core.get_component_device_value = lambda *_: None
    cache.path_device_indices = lambda node: torch.arange(
        node - int(missing == "indices")
    )
    boundary, available = Future(), Future()
    connector = cache.lmcache_connector
    connector.defer_pp_min.side_effect = [boundary, available]
    connector.get_store_start.return_value = 0
    connector.device_indices_by_group.side_effect = lambda ids, **kwargs: ids
    connector.submit_store.return_value = SimpleNamespace(request_id="r")
    req = SimpleNamespace(
        rid="r",
        cache_salt="salt",
        extra_key=None,
        _user_cache_salt="salt",
        media_prefix_identity=None,
    )
    with mock.patch.object(
        UnifiedRadixCache,
        "match_prefix",
        side_effect=lambda params: MatchResult(len(params.key), len(params.key), 0, 0),
    ):
        cache._submit_store(req, list(range(16)))
        cache._request_session_finish(req.rid)
        connector.defer_pp_min.assert_called_once_with(16)
        connector.submit_store.assert_not_called()
        connector.finish_request.assert_not_called()
        assert cache.has_pending_cache_operations()
        boundary.set_result(common)
        cache.check_hicache_events()
        if common:
            connector.submit_store.assert_not_called()
            connector.finish_request.assert_not_called()
            connector.defer_pp_min.assert_called_with(
                int(missing not in ("indices", "mamba"))
            )
            available.set_result(int(missing is None))
            cache.check_hicache_events()

    if common and missing is None:
        connector.build_cache_salt.assert_called_once_with("salt", None)
        connector.submit_store.assert_called_once()
        _, tokens, indices = connector.submit_store.call_args.args
        assert list(tokens) == indices.tolist() == list(range(8))
        assert cache._pending_stores[0].node_id == 8
        connector.finish_request.assert_not_called()
        connector.ready_prefix_count.side_effect = len
        cache.check_hicache_events()
        connector.complete_store.assert_called_once()
    else:
        connector.submit_store.assert_not_called()
    assert not cache.has_pending_cache_operations()
    assert not cache._pending_store_counts
    connector.finish_request.assert_called_once_with("r")
    assert [call.args[0] for call in cache.dec_lock_ref.call_args_list] == (
        [16, 8] if common else [16]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
