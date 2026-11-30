import functools
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.minicpm.cache import (
    attach_compressed_cache,
)
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, StaticPoolShape
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class RecordingAllocator(BaseTokenToKVPoolAllocator):
    """Single-pool double. Subclassing the base routes free_full / free_segment /
    free_segments into free(), so a new free API cannot slip past the recorder."""

    def __init__(self, capacity: int):
        super().__init__(
            size=capacity,
            page_size=1,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.capacity = capacity
        self.next_slot = 1
        self.live: set[int] = set()

    def alloc(self, size: int):
        if size > self.available_size():
            return None
        slots = torch.arange(self.next_slot, self.next_slot + size, dtype=torch.int64)
        self.next_slot += size
        self.live.update(slots.tolist())
        return slots

    def free(self, slots: torch.Tensor):
        self.live.difference_update(slots.tolist())

    def available_size(self):
        return self.capacity - len(self.live)

    def get_all_free_pages(self):
        return self.free_pages

    def clear(self):
        self.next_slot = 1
        self.live.clear()


def make_pool_and_req(capacity: int = 64):
    allocator = RecordingAllocator(capacity)
    pool = ReqToTokenPool(
        size=2,
        row_width=64,
        device="cpu",
        enable_memory_saver=False,
    )
    attach_compressed_cache(
        pool,
        allocator,
        kernel_size=4,
        kernel_stride=2,
        enable_memory_saver=False,
    )
    req = SimpleNamespace(kv=ReqKvInfo())
    req_pool_idx = pool.alloc([req])[0]
    return pool, req, req_pool_idx, allocator


def alloc_extend(pool, req_pool_idx: int, seq_len: int):
    pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=torch.tensor([req_pool_idx], dtype=torch.int64),
        target_seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int64),
    )


def setup_function(_):
    # The cache reads its parallel topology from the context.
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test")


def teardown_function(_):
    reset_context()


def test_decode_does_not_duplicate_sparse_slots():
    """Retrying the same decode position must not allocate duplicate cache slots."""
    pool, _, req_pool_idx, _ = make_pool_and_req()
    cache = pool._aux_cache
    alloc_extend(pool, req_pool_idx, seq_len=15)

    pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=torch.tensor([req_pool_idx], dtype=torch.int64),
        target_seq_lens_cpu=torch.tensor([16], dtype=torch.int64),
    )
    available_after_first_decode = len(cache.free_slots)

    pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=torch.tensor([req_pool_idx], dtype=torch.int64),
        target_seq_lens_cpu=torch.tensor([16], dtype=torch.int64),
    )
    assert available_after_first_decode == 17
    assert len(cache.free_slots) == available_after_first_decode


def _state_stub():
    return SimpleNamespace(
        slots=SimpleNamespace(available_size=lambda: 1),
        pool=SimpleNamespace(size=1),
        ckpt_pool=None,
    )


def _state_model_observer(pool, allocator, tree_cache):
    return SchedulerPoolStatsObserver(
        tree_cache=tree_cache,
        storage=StaticKVStorage(
            pool,
            allocator,
            shape=StaticPoolShape(has_window=False, has_state=True, token_capacity=42),
        ),
        token_to_kv_pool_allocator=allocator,
        session_controller=None,
        hisparse_coordinator=None,
        enable_hisparse=False,
    )


def test_reserved_slots_are_excluded_from_full_pool_invariant():
    pool, _, _, allocator = make_pool_and_req(capacity=69)
    allocator.state = _state_stub()
    tree_cache = SimpleNamespace(
        supports_mamba=lambda: True,
        supports_prefix_sharing=lambda: False,
        full_protected_size=lambda: 0,
    )
    observer = _state_model_observer(pool, allocator, tree_cache)
    checker = SchedulerInvariantChecker(
        disaggregation_mode=None,
        page_size=1,
        tree_cache=tree_cache,
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=pool,
        pool_stats_observer=SimpleNamespace(session_held_tokens=lambda: 0),
        scheduler_stage_metrics=None,
    )

    leak, message = checker._check_full_pool(observer.get_pool_stats())

    assert not leak, message


def test_streaming_session_release_frees_compressed_slots():
    pool, _, req_pool_idx, allocator = make_pool_and_req()
    alloc_extend(pool, req_pool_idx, seq_len=16)
    dense_slots = allocator.alloc(16)
    pool.req_to_token[req_pool_idx, :16] = dense_slots.to(torch.int32)
    compressed_cache = pool._aux_cache
    assert len(compressed_cache.free_slots) < len(compressed_cache.reserved_slots)

    cache = SimpleNamespace(
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        logical_page_size=allocator.page_size,
        page_size=1,
        unlock=lambda lock: None,
    )
    cache.free_kv_row = functools.partial(BasePrefixCache.free_kv_row, cache)
    session = StreamingSession(cache)
    session.slots["session-a"] = SessionSlot(
        kv=ReqKvInfo(req_pool_idx=req_pool_idx, kv_allocated_len=16),
    )

    session.release_session("session-a")

    assert req_pool_idx in pool.free_slots
    assert len(compressed_cache.free_slots) == len(compressed_cache.reserved_slots)


def test_partial_failure_rolls_back_and_free_releases_every_slot():
    """A failed cache-level allocation must release slots allocated for other levels."""
    pool, req, req_pool_idx, allocator = make_pool_and_req(capacity=18)
    cache = pool._aux_cache

    with pytest.raises(RuntimeError, match="out of reserved slots"):
        alloc_extend(pool, req_pool_idx, seq_len=16)

    assert allocator.available_size() == 11
    assert len(cache.free_slots) == 7

    allocator.capacity = 20
    allocator.clear()
    pool.reset_aux_cache_allocator()
    alloc_extend(pool, req_pool_idx, seq_len=16)
    assert allocator.available_size() == 12
    assert len(cache.free_slots) == 0

    pool.free(req)
    assert req.kv.req_pool_idx is None
    assert allocator.available_size() == 12
    assert len(cache.free_slots) == 8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
