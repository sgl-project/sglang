"""Deterministic CPU tests for virtual-time KV cache event propagation delay."""

from __future__ import annotations

import hashlib
import math
import random
import struct
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from sglang_simulator.dataset import GenericRequest
from sglang_simulator.simulation.benchmark.cache_event_delay import (
    TIER_ALL,
    TIER_DEVICE,
    TIER_HOST,
    CacheAwarePolicy,
    CacheClearEvent,
    CacheInsertEvent,
    CacheRemoveEvent,
    DelayedCacheRouterIndex,
    PrefixHashTree,
    RoundRobinPolicy,
    SelectionContext,
    VirtualTimeCacheEventQueue,
    Worker,
    WorkerCacheEventBridge,
    capture_srt_events,
    compute_block_hashes,
)
from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.sglang.unified_radix_cache import (
    C_UnifiedRadixCacheHook,
)


def _reference_block_hashes(tokens: list[int], block_size: int) -> tuple[int, ...]:
    prior = None
    out = []
    for start in range(0, len(tokens), block_size):
        chunk = tokens[start : start + block_size]
        h = hashlib.sha256()
        if prior is not None:
            h.update(prior)
        h.update(struct.pack(f"<{len(chunk)}I", *chunk))
        digest = h.digest()
        out.append(int.from_bytes(digest[:8], "big", signed=True))
        prior = digest
    return tuple(out)


def test_compute_block_hashes_matches_sha256_and_namespaces():
    tokens = list(range(10))
    assert compute_block_hashes(tokens, 4) == _reference_block_hashes(tokens, 4)
    assert compute_block_hashes([], 4) == ()

    base = compute_block_hashes(tokens, 4)
    salted = compute_block_hashes(tokens, 4, cache_salt="tenant-a")
    lora = compute_block_hashes(tokens, 4, lora_name="adapter-1")
    assert salted != base
    assert lora != base
    assert salted != lora

    with pytest.raises(ValueError, match="block_size"):
        compute_block_hashes(tokens, 0)


def test_delay_queue_zero_lag_and_configurable_delay():
    zero_q = VirtualTimeCacheEventQueue(propagation_delay_s=0.0)
    ev = CacheInsertEvent(worker_url="http://w0:30000", block_hashes=(101, 102))
    rec = zero_q.enqueue(ev, emitted_at=0.25)
    assert rec.deliver_at == pytest.approx(0.25)
    assert zero_q.pending_count == 1

    delivered = zero_q.drain_until(0.25)
    assert [d.event for d in delivered] == [ev]
    assert zero_q.pending_count == 0
    assert zero_q.delivery_frontier == pytest.approx(0.25)

    lag_q = VirtualTimeCacheEventQueue(propagation_delay_s=0.1)
    lag_rec = lag_q.enqueue(ev, emitted_at=0.25)
    assert lag_rec.deliver_at == pytest.approx(0.35)
    assert lag_q.drain_until(0.349999) == []
    assert lag_q.pending_count == 1
    assert lag_q.next_delivery_time == pytest.approx(0.35)

    delivered = lag_q.drain_until(0.35)
    assert [d.event for d in delivered] == [ev]
    assert lag_q.emitted_count == 1
    assert lag_q.delivered_count == 1


def test_delay_queue_stable_order_for_equal_deadlines():
    queue = VirtualTimeCacheEventQueue(propagation_delay_s=0.1)
    e0 = CacheInsertEvent(worker_url="http://w0:30000", block_hashes=(1,))
    e1 = CacheRemoveEvent(worker_url="http://w0:30000", block_hashes=(1,))
    e2 = CacheInsertEvent(worker_url="http://w1:30000", block_hashes=(2,))
    e3 = CacheClearEvent(worker_url="http://w0:30000")

    # e0 (0.10 + 0.10), e1 (0.10 + 0.10), e2 (0.15 + 0.05), e3 (0.20 + 0.00)
    # all share exact deadline 0.20 and must deliver in enqueue order.
    r0 = queue.enqueue(e0, emitted_at=0.10)
    r1 = queue.enqueue(e1, emitted_at=0.10)
    r2 = queue.enqueue(e2, emitted_at=0.15, delay_s=0.05)
    r3 = queue.enqueue(e3, emitted_at=0.20, delay_s=0.0)

    assert [r.sequence for r in (r0, r1, r2, r3)] == [0, 1, 2, 3]
    delivered = queue.drain_until(0.20)
    assert [d.event for d in delivered] == [e0, e1, e2, e3]
    assert [d.sequence for d in delivered] == [0, 1, 2, 3]


def test_delay_queue_rejects_events_behind_frontier_and_invalid_inputs():
    with pytest.raises(ValueError, match="propagation_delay_s"):
        VirtualTimeCacheEventQueue(-0.01)
    with pytest.raises(ValueError, match="propagation_delay_s"):
        VirtualTimeCacheEventQueue(math.nan)

    queue = VirtualTimeCacheEventQueue(propagation_delay_s=0.05)
    ev = CacheInsertEvent(worker_url="http://w0:30000", block_hashes=(1,))

    with pytest.raises(ValueError, match="emitted_at"):
        queue.enqueue(ev, emitted_at=-0.1)
    with pytest.raises(ValueError, match="delay_s"):
        queue.enqueue(ev, emitted_at=0.1, delay_s=-0.5)

    queue.drain_until(0.5)
    assert queue.delivery_frontier == pytest.approx(0.5)

    with pytest.raises(ValueError, match="behind delivery frontier"):
        queue.enqueue(ev, emitted_at=0.49)

    with pytest.raises(ValueError, match="backwards"):
        queue.drain_until(0.49)

    # Boundary equality at the delivery frontier is valid.
    rec = queue.enqueue(ev, emitted_at=0.5)
    assert rec.deliver_at == pytest.approx(0.55)


def test_delay_queue_reset_semantics():
    queue = VirtualTimeCacheEventQueue(propagation_delay_s=0.2)
    ev = CacheInsertEvent(worker_url="http://w0:30000", block_hashes=(1,))
    queue.enqueue(ev, emitted_at=0.5)
    queue.drain_until(1.0)
    assert queue.delivery_frontier == pytest.approx(1.0)
    assert queue.delivered_count == 1

    queue.reset(propagation_delay_s=0.05)
    assert queue.propagation_delay_s == pytest.approx(0.05)
    assert queue.delivery_frontier == pytest.approx(0.0)
    assert queue.pending_count == 0
    assert queue.emitted_count == 0
    assert queue.delivered_count == 0
    assert queue.next_delivery_time is None

    # After reset, t=0.0 is valid again and sequence restarts at 0.
    rec = queue.enqueue(ev, emitted_at=0.0)
    assert rec.sequence == 0
    assert rec.deliver_at == pytest.approx(0.05)


def test_prefix_hash_tree_tiers_pruning_and_dp_ranks():
    tree = PrefixHashTree()
    w0 = "http://w0:30000"
    w1 = "http://w1:30000"
    hashes = (10, 20, 30, 40)

    # Multi-tier insert on GPU and CPU_PINNED.
    tree.insert(w0, None, hashes[:3], dp_rank=0, tiers=TIER_DEVICE)
    tree.insert(w0, None, hashes[:3], dp_rank=0, tiers=TIER_HOST)
    tree.insert(w0, None, hashes, dp_rank=1, tiers=TIER_DEVICE)
    tree.insert(w1, None, hashes[:2], dp_rank=0, tiers=TIER_DEVICE)

    assert tree.worker_depths([w0, w1], hashes) == {w0: 4, w1: 2}

    # Device eviction alone leaves host-backed blocks routable for (w0, dp=0).
    tree.remove(w0, hashes[:3], dp_rank=0, tiers=TIER_DEVICE)
    assert tree.prefix_depths(hashes)[(w0, 0)] == 3

    # Clear dp_rank=1 only; dp_rank=0 still keeps 3 host-backed blocks.
    tree.clear_worker(w0, dp_rank=1)
    assert tree.worker_depths([w0, w1], hashes) == {w0: 3, w1: 2}
    assert tree.node_count == 3

    # Removing an interior block freezes contiguous prefix match before the hole.
    tree.remove(w0, [hashes[1]], dp_rank=0, tiers=TIER_ALL)
    assert tree.prefix_depths(hashes)[(w0, 0)] == 1

    # Clearing all remaining workers prunes every node and reverse-index entry.
    tree.clear_worker(w0, dp_rank=None)
    tree.clear_worker(w1, dp_rank=None)
    assert tree.node_count == 0
    assert tree.reverse_index_size == 0


def test_prefix_hash_tree_reanchors_orphaned_chains():
    tree = PrefixHashTree()
    w0 = "http://w0:30000"
    hashes = (100, 200, 300, 400)
    # Simulate an engine that only announced blocks [200, 300] (e.g. parent 100 unseen).
    tree.insert(w0, parent_hash=100, block_hashes=hashes[1:3])
    assert tree.worker_depths([w0], hashes) == {w0: 3}


def test_delayed_visibility_of_insert_remove_and_clear_affects_routing():
    delay_s = 0.05
    index = DelayedCacheRouterIndex(propagation_delay_s=delay_s, block_size=4)
    fallback = RoundRobinPolicy()
    policy = CacheAwarePolicy(index, fallback_policy=fallback)

    workers = [Worker(0, "http://w0:30000"), Worker(1, "http://w1:30000")]
    prompt = list(range(8))  # 2 blocks of 4 tokens

    # Before any events, cold cache falls back to round-robin (selects worker 0).
    req0 = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.0})
    selected0 = policy.select(workers, SelectionContext(req0))
    assert selected0 is workers[0]

    # Worker 1 finishes prefill at t=0.01 and emits BlockStored; visible at t=0.06.
    index.emit(
        CacheInsertEvent.from_tokens("http://w1:30000", prompt, block_size=4),
        emitted_at=0.01,
    )

    # At t=0.04 (before t=0.06), insert has NOT propagated yet -> misses reuse,
    # round-robin advances to worker 1 (or worker 0 on next turn).
    req1 = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.04})
    assert index.match_depths([w.url for w in workers], prompt, now=0.04) == {}
    # Next round-robin pick is worker 1; force another miss to confirm w0 would pick next.
    selected1 = policy.select(workers, SelectionContext(req1))
    assert selected1 is workers[1]
    req_miss = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.05})
    assert policy.select(workers, SelectionContext(req_miss)) is workers[0]

    # At t=0.06, insert becomes visible -> router detects hit on worker 1!
    req2 = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.06})
    selected2 = policy.select(workers, SelectionContext(req2))
    assert selected2 is workers[1]

    # Worker 1 evicts the prefix at t=0.10; removal is hidden until t=0.15.
    hashes = compute_block_hashes(prompt, block_size=4)
    index.emit(
        CacheRemoveEvent(worker_url="http://w1:30000", block_hashes=hashes),
        emitted_at=0.10,
    )

    # At t=0.12, removal has NOT propagated -> router overestimates availability on w1.
    req3 = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.12})
    assert policy.select(workers, SelectionContext(req3)) is workers[1]

    # At t=0.15, removal lands -> router sees empty cache and falls back to round-robin (w1).
    req4 = GenericRequest(token_ids=prompt, custom_params={"created_time": 0.15})
    assert index.match_depths([w.url for w in workers], prompt, now=0.15) == {}
    assert policy.select(workers, SelectionContext(req4)) is workers[1]

    # Worker 0 stores prefix at t=0.16 (visible 0.21), then clears all at t=0.22 (visible 0.27).
    index.emit(
        CacheInsertEvent.from_tokens("http://w0:30000", prompt, block_size=4),
        emitted_at=0.16,
    )
    index.emit(CacheClearEvent(worker_url="http://w0:30000"), emitted_at=0.22)

    assert (
        policy.select_at(workers, SelectionContext(GenericRequest(token_ids=prompt)), now=0.25)
        is workers[0]
    )
    assert index.match_depths([w.url for w in workers], prompt, now=0.27) == {}


def test_cache_aware_policy_load_tiebreak_and_pressure_guard():
    index = DelayedCacheRouterIndex(propagation_delay_s=0.0, block_size=4)
    prompt = list(range(8))
    index.emit(
        CacheInsertEvent.from_tokens("http://w0:30000", prompt, block_size=4),
        emitted_at=0.0,
    )
    index.emit(
        CacheInsertEvent.from_tokens("http://w1:30000", prompt, block_size=4),
        emitted_at=0.0,
    )
    index.advance_to(0.0)

    policy = CacheAwarePolicy(
        index,
        min_matched_tokens=4,
        min_match_ratio=0.5,
        pressure_abs_threshold_requests=3,
        fallback_policy=RoundRobinPolicy(),
    )

    # Equal match -> prefers lower active_requests.
    workers = [
        Worker(0, "http://w0:30000", active_requests=2),
        Worker(1, "http://w1:30000", active_requests=0),
    ]
    ctx = SelectionContext(GenericRequest(token_ids=prompt))
    assert policy.select(workers, ctx) is workers[1]

    # Pressure guard skips overloaded cached worker when idle alternative exists.
    workers_hot = [
        Worker(0, "http://w0:30000", active_requests=4),
        Worker(1, "http://w1:30000", active_requests=0),
    ]
    # Remove w1's cache so only w0 is cached, yet w0 exceeds pressure threshold (4 - 0 >= 3).
    index.emit(
        CacheClearEvent(worker_url="http://w1:30000"),
        emitted_at=0.0,
    )
    index.advance_to(0.0)
    # RoundRobinPolicy picks w0 on its 1st fallback call and w1 on its 2nd call;
    # if w0 were chosen by cache affinity, BOTH calls would return w0.
    assert policy.select(workers_hot, ctx) is workers_hot[0]
    assert policy.select(workers_hot, ctx) is workers_hot[1]

    # Edge cases: empty pool returns None; tokenless prompt uses fallback (next RR is w0).
    assert policy.select([], ctx) is None
    assert policy.select(workers_hot, SelectionContext(GenericRequest(prompt="hi"))) is workers_hot[0]


def test_power_of_two_default_fallback_and_reset():
    random.seed(42)
    index = DelayedCacheRouterIndex(propagation_delay_s=0.05, block_size=4)
    policy = CacheAwarePolicy(index)
    workers = [Worker(0, "http://w0:30000"), Worker(1, "http://w1:30000")]
    req = GenericRequest(token_ids=list(range(8)), custom_params={"created_time": 0.0})
    selected = policy.select(workers, SelectionContext(req))
    assert selected in workers

    index.emit(
        CacheInsertEvent.from_tokens("http://w1:30000", list(range(8)), block_size=4),
        emitted_at=0.0,
    )
    index.reset(propagation_delay_s=0.01)
    assert index.propagation_delay_s == pytest.approx(0.01)
    assert index.delivery_frontier == pytest.approx(0.0)
    assert index.tree.node_count == 0


def test_srt_event_capture_and_unified_radix_cache_hook_bridge():
    @dataclass
    class BlockStored:
        block_hashes: list[int]
        parent_block_hash: int | None
        token_ids: list[int]
        block_size: int
        lora_id: int | None = None
        medium: str | None = "GPU"
        cache_salt: str | None = None
        lora_name: str | None = None

    @dataclass
    class BlockRemoved:
        block_hashes: list[int]
        medium: str | None = "GPU"

    class AllBlocksCleared:
        pass

    tokens = list(range(8))
    hashes = list(compute_block_hashes(tokens, block_size=4))
    srt_events = [
        BlockStored(
            block_hashes=hashes,
            parent_block_hash=None,
            token_ids=tokens,
            block_size=4,
            medium="GPU",
        ),
        BlockRemoved(block_hashes=[hashes[1]], medium="GPU"),
        AllBlocksCleared(),
    ]
    converted = capture_srt_events("http://w0:30000", srt_events, dp_rank=1)
    assert isinstance(converted[0], CacheInsertEvent)
    assert converted[0].dp_rank == 1
    assert isinstance(converted[1], CacheRemoveEvent)
    assert isinstance(converted[2], CacheClearEvent)

    with pytest.raises(TypeError, match="Unsupported KV cache event type"):
        capture_srt_events("http://w0:30000", [SimpleNamespace()])

    # Verify C_UnifiedRadixCacheHook + StateManager + WorkerCacheEventBridge integration.
    class FakeUnifiedRadixCache:
        def __init__(self):
            self.cache_controller = None
            self._events = []

        def check_hicache_events(self):
            return "checked"

        def take_events(self):
            drained = list(self._events)
            self._events.clear()
            return drained

    C_UnifiedRadixCacheHook.hook(FakeUnifiedRadixCache)
    StateManager.reset()
    try:
        index = DelayedCacheRouterIndex(propagation_delay_s=0.05, block_size=4)
        bridge = WorkerCacheEventBridge(index)
        cache = FakeUnifiedRadixCache()
        bridge.attach_radix_cache("http://w0:30000", cache)

        StateManager.set_global_clock(1.0)
        cache._events.append(srt_events[0])
        assert cache.check_hicache_events() == "checked"

        # Emitted at t=1.0, visible at t=1.05.
        assert index.match_depths(["http://w0:30000"], tokens, now=1.04) == {}
        assert index.match_depths(["http://w0:30000"], tokens, now=1.05) == {
            "http://w0:30000": 2
        }

        bridge.detach_radix_cache(cache)
        cache._events.append(srt_events[2])
        cache.check_hicache_events()
        # Detached sink no longer drains events.
        assert len(cache._events) == 1
    finally:
        StateManager.reset()
