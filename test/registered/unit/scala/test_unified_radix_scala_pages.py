# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from array import array
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.registry import TreeCacheBuildContext, create_tree_cache
from sglang.srt.mem_cache.unified_cache import tree_core_registry
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import MembershipLedger
from sglang.srt.scala.tree_cache import (
    SCALA_RADIX_BACKEND,
    ScalaFullComponent,
    ScalaUnifiedRadixCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4


class _RecordingScalaAllocator:
    device = torch.device("cpu")
    page_size = PAGE_SIZE
    storage = None
    scala_ledger = object()

    def __init__(self):
        self.free_calls = []
        self.quarantined = []
        self.reusable = []

    def free(self, indices, *, host_page_ids=None):
        pages = tuple(host_page_ids) if host_page_ids is not None else None
        self.free_calls.append((indices.clone(), pages))
        if pages is not None:
            self.quarantined.extend(pages)

    def retire_quarantine(self):
        self.reusable.extend(self.quarantined)
        self.quarantined.clear()


# The caches only treat real allocators as SCALA-capable; register the double.
BaseTokenToKVPoolAllocator.register(_RecordingScalaAllocator)


def _native_allocator():
    # What upstream's static storage reads of a paged allocator on a free.
    return SimpleNamespace(
        device=torch.device("cpu"),
        page_size=PAGE_SIZE,
        storage=None,
        has_window_pool=False,
        free=Mock(),
        free_segment=Mock(),
        free_segments=Mock(),
        scala_ledger=None,
    )


def _params(allocator, req_to_token_pool=None, *, disable=False, **overrides):
    return CacheInitParams(
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=PAGE_SIZE,
        disable=disable,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
        enable_kv_cache_events=False,
        **overrides,
    )


def _make_cache(allocator, req_to_token_pool=None, *, disable=False):
    return ScalaUnifiedRadixCache(
        _params(allocator, req_to_token_pool, disable=disable)
    )


def _make_native_cache(allocator):
    return UnifiedRadixCache(_params(allocator, tree_core_backend="python"))


def _request_table(rows):
    req_to_token = torch.tensor(rows, dtype=torch.int64)
    return SimpleNamespace(
        req_to_token=req_to_token,
        write=lambda index, values: req_to_token.__setitem__(index, values),
    )


def _finished_req(cache, rid, tokens, *, req_pool_idx, pages):
    # The fields a checkpoint of a finished request reads.
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=array("q", tokens),
        output_ids=array("q"),
        full_untruncated_fill_ids=array("q", tokens),
        finished=lambda: True,
        finished_reason=None,
        kv=ReqKvInfo(
            req_pool_idx=req_pool_idx,
            kv_committed_len=len(tokens),
            kv_allocated_len=len(tokens),
            scala_kv_pages=list(pages),
            scala_last_kv_slot=pages[-1] * PAGE_SIZE + (len(tokens) - 1) % PAGE_SIZE,
            scala_membership_registered=True,
        ),
        priority=0,
        extra_key=None,
        cache_salt=None,
        _user_cache_salt=None,
        session=None,
        session_id=None,
        kv_rotation_base=None,
        last_node=cache.root_node_handle(),
        lock=None,
    )


def _cache_finished_req(cache, req, *, up_to):
    # Insert the finished request and drop its tree lock, as its release does.
    cache.checkpoint(req, up_to=up_to)
    cache.unlock(req.lock)
    req.lock = None


def _key(tokens):
    return RadixKey(array("q", tokens))


def _insert(cache, tokens, values, pages=None):
    return cache.insert(
        InsertParams(
            key=_key(tokens),
            value=torch.tensor(values, dtype=torch.int64),
            scala_pages=pages,
        )
    )


def _matched_pages(cache, tokens):
    match = cache.match_prefix(MatchPrefixParams(key=_key(tokens)))
    return cache.path_scala_pages(match.last_device_node)


def _nodes(cache):
    pending = [cache.root_node]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(node.children.values())


def test_finished_request_eviction_uses_exact_host_pages_and_defers_reuse():
    allocator = _RecordingScalaAllocator()
    req_to_token_pool = _request_table(
        [
            [*range(40, 48), *([0] * 8)],
            [*range(80, 88), *([0] * 8)],
        ]
    )
    cache = _make_cache(allocator, req_to_token_pool)

    first = _finished_req(cache, "first", range(8), req_pool_idx=0, pages=[11, 7])
    _cache_finished_req(cache, first, up_to=8)

    result = cache.evict(EvictParams(num_tokens=8))
    assert result.num_tokens_evicted == 8
    assert len(allocator.free_calls) == 1
    freed_indices, freed_pages = allocator.free_calls[0]
    assert freed_indices.tolist() == list(range(40, 48))
    assert freed_pages == (11, 7)
    assert allocator.quarantined == [11, 7]
    assert allocator.reusable == []

    second = _finished_req(
        cache, "second", range(100, 108), req_pool_idx=1, pages=[23, 5]
    )
    _cache_finished_req(cache, second, up_to=8)
    assert _matched_pages(cache, second.origin_input_ids) == (23, 5)

    allocator.retire_quarantine()
    assert allocator.quarantined == []
    assert allocator.reusable == [11, 7]


def test_prefix_match_and_page_boundary_split_partition_scala_pages():
    allocator = _RecordingScalaAllocator()
    cache = _make_cache(allocator)
    tokens = list(range(12))
    _insert(cache, tokens, range(40, 52), (11, 7, 23))

    match = cache.match_prefix(MatchPrefixParams(key=_key(tokens[:8])))
    assert cache.path_device_indices(match.last_device_node).tolist() == list(
        range(40, 48)
    )
    assert cache.path_scala_pages(match.last_device_node) == (11, 7)

    prefix_node = cache.resolve_node_handle(match.last_device_node)
    suffix_node = next(iter(prefix_node.children.values()))
    assert prefix_node.component_data[ComponentType.FULL].metadata["scala_pages"] == (
        11,
        7,
    )
    assert suffix_node.component_data[ComponentType.FULL].metadata["scala_pages"] == (
        23,
    )


def test_scala_insert_requires_one_owner_per_aligned_page():
    cache = _make_cache(_RecordingScalaAllocator())

    with pytest.raises(RuntimeError, match="missing host page metadata"):
        _insert(cache, range(8), range(40, 48))
    with pytest.raises(RuntimeError, match="does not match the aligned key"):
        _insert(cache, range(8), range(40, 48), (11,))


def test_overlap_branch_frees_only_incoming_pages_and_each_owner_once():
    allocator = _RecordingScalaAllocator()
    cache = _make_cache(allocator)
    base = list(range(8))
    branch_a = base + list(range(100, 104))
    branch_b = base + list(range(200, 204))

    _insert(cache, branch_a, range(40, 52), (10, 11, 12))
    result = _insert(cache, branch_b, range(80, 92), (20, 21, 22))
    assert result.prefix_len == 8

    assert len(allocator.free_calls) == 1
    duplicate_indices, duplicate_pages = allocator.free_calls[0]
    assert duplicate_indices.tolist() == list(range(80, 88))
    assert duplicate_pages == (20, 21)
    assert _matched_pages(cache, branch_a) == (10, 11, 12)
    assert _matched_pages(cache, branch_b) == (10, 11, 22)

    cache.evict(EvictParams(num_tokens=100))
    freed_counts = Counter(
        page for _, pages in allocator.free_calls for page in (pages or ())
    )
    assert freed_counts == Counter({10: 1, 11: 1, 12: 1, 20: 1, 21: 1, 22: 1})
    assert allocator.reusable == []
    assert Counter(allocator.quarantined) == freed_counts

    allocator.retire_quarantine()
    assert allocator.quarantined == []
    assert Counter(allocator.reusable) == freed_counts


def test_non_scala_unified_cache_free_contract_is_unchanged():
    allocator = _native_allocator()
    cache = _make_native_cache(allocator)
    tokens = list(range(8))

    _insert(cache, tokens, range(40, 48))
    _insert(cache, tokens, range(80, 88))
    for node in _nodes(cache):
        assert "scala_pages" not in node.component_data[ComponentType.FULL].metadata
    cache.evict(EvictParams(num_tokens=8))

    # The duplicate of the second insert, then the evicted leaf: both through
    # the storage's segment free, neither with host page ids.
    duplicate, evicted = allocator.free_segment.call_args_list
    assert duplicate.args[0].tolist() == list(range(80, 88))
    assert duplicate.kwargs == {"start_pos": 0}
    assert evicted.args[0].tolist() == list(range(40, 48))
    assert evicted.kwargs == {"start_pos": 0}
    allocator.free.assert_not_called()
    allocator.free_segments.assert_not_called()


def test_scala_unified_cache_rejects_swa_before_building_components():
    allocator = _RecordingScalaAllocator()

    with pytest.raises(RuntimeError, match="sliding-window attention"):
        ScalaUnifiedRadixCache(
            CacheInitParams(
                req_to_token_pool=None,
                token_to_kv_pool_allocator=allocator,
                page_size=PAGE_SIZE,
                disable=False,
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=4
                ),
                enable_kv_cache_events=False,
            )
        )


def test_non_scala_radix_nodes_and_splits_have_no_scala_metadata():
    cache = _make_native_cache(_native_allocator())
    tokens = list(range(12))

    _insert(cache, tokens, range(40, 52))
    match = cache.match_prefix(MatchPrefixParams(key=_key(tokens[:8])))
    prefix_node = cache.resolve_node_handle(match.last_device_node)
    suffix_node = next(iter(prefix_node.children.values()))

    assert "scala_pages" not in MatchResult._fields
    for node in (cache.root_node, prefix_node, suffix_node):
        assert "scala_pages" not in node.component_data[ComponentType.FULL].metadata
    # The page list is keyword-only: upstream's positional slots are unchanged.
    positional = InsertParams(_key(tokens), None, torch.tensor([3]))
    assert positional.mamba_value.tolist() == [3]
    assert positional.scala_pages is None


def test_scala_cache_runs_on_the_python_tree_core_enabled_and_disabled():
    # Only the Python core drives component hooks; the Rust core keeps no
    # per-node metadata, so falling back to it would free pages without owners.
    for disable in (False, True):
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            cache = _make_cache(_RecordingScalaAllocator(), disable=disable)
        assert cache.disable == disable
        assert cache._tree_core_backend == "python"
        assert isinstance(cache.tree_core, UnifiedTreeCore)
        assert isinstance(cache.components[ComponentType.FULL], ScalaFullComponent)


@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("via", ["env", "params"])
def test_scala_cache_rejects_a_tree_core_other_than_python(disable, via):
    """A registered third core is refused when the cache is built, before its
    factory runs; it must not start and then fail at the first checkpoint."""
    factory = MagicMock()
    params = _params(
        _RecordingScalaAllocator(),
        disable=disable,
        tree_core_backend="scala_test_external" if via == "params" else None,
    )
    with (
        # register_tree_core_backend refuses duplicates; patch the table instead.
        patch.dict(
            tree_core_registry._TREE_CORE_REGISTRY, {"scala_test_external": factory}
        ),
        envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(
            "scala_test_external" if via == "env" else "python"
        ),
        pytest.raises(RuntimeError, match="UnifiedTreeCore backend"),
    ):
        ScalaUnifiedRadixCache(params)
    factory.assert_not_called()


def test_scala_backend_name_builds_the_scala_cache_enabled_and_disabled():
    for disable in (False, True):
        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=4 * PAGE_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        allocator.scala_ledger = MembershipLedger(
            page_size=PAGE_SIZE, track_request_slots=False
        )
        with get_context().override_server_args(
            radix_cache_backend=SCALA_RADIX_BACKEND
        ) as server_args:
            cache = create_tree_cache(
                TreeCacheBuildContext(
                    server_args=server_args,
                    params=CacheInitParams(
                        disable=disable,
                        req_to_token_pool=None,
                        token_to_kv_pool_allocator=allocator,
                        page_size=PAGE_SIZE,
                    ),
                    is_hybrid_swa=False,
                    is_hybrid_ssm=False,
                    enable_hierarchical_cache=False,
                    disable_radix_cache=disable,
                    tp_worker=None,
                    model_config=None,
                    tp_size=1,
                    tp_rank=0,
                    tp_group=None,
                )
            )
        assert type(cache) is ScalaUnifiedRadixCache
        assert cache.disable == disable


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
