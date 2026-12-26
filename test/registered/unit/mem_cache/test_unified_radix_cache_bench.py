"""Large-scale benchmark + fuzz correctness tests for UnifiedRadixCache.

Usage (standalone):
    bench: python3 test/registered/unit/mem_cache/test_unified_radix_cache_bench.py --bench --num-seqs 5000 --verify --components mamba swa
    CI Test: python -m pytest test/registered/unit/mem_cache/test_unified_radix_cache_bench.py -v -s
"""

import argparse
import gc
import logging
import random
import statistics
import sys
import time
import unittest
from array import array
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Callable

import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    EvictResult,
    InsertParams,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import restore_context, snapshot_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cuda_ci(est_time=26, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_HEAD_NUM = 2
_HEAD_DIM = 16
_NUM_LAYERS = 8
_GLOBAL_INTERVAL = 4
_DTYPE = torch.bfloat16
_SWA_WINDOW_SIZE = 128

_BENCH_NUM_SEQS = 5000
_BENCH_KV_SIZE = 500_000
_BENCH_CHUNK_LEN = 256

_DEFAULT_COMPONENTS = (ComponentType.FULL, ComponentType.MAMBA)
_TREE_CORE_TEST_BACKEND: str | None = None


@contextmanager
def _suppress_logs():
    root = logging.getLogger()
    prev = root.level
    root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.setLevel(prev)


def _full_attention_layer_ids():
    return list(range(_GLOBAL_INTERVAL - 1, _NUM_LAYERS, _GLOBAL_INTERVAL))


def _non_full_layer_ids():
    full = set(_full_attention_layer_ids())
    return [i for i in range(_NUM_LAYERS) if i not in full]


# ===================================================================
# Sequence generator
# ===================================================================
def gen_random_sequences(
    num_seqs: int = 2000,
    chunk_len: int = 256,
    vocab_size: int = 32000,
    seed: int = 42,
) -> list[list[int]]:
    """Generate *num_seqs* token sequences with tree-like prefix sharing.

    Phase 1 (50%): chain growth — each new seq extends a random existing one.
    Phase 2 (50%): fan-out burst — multiple children from the same parent.
    """
    rng = random.Random(seed)
    root_prefix = [rng.randint(1, vocab_size) for _ in range(max(1, chunk_len // 4))]
    sequences: list[list[int]] = [root_prefix[:]]

    # Phase 1: chain growth
    for _ in range(num_seqs // 2):
        parent = rng.choice(sequences)
        sequences.append(
            parent + [rng.randint(1, vocab_size)] * rng.randint(1, chunk_len)
        )

    # Phase 2: fan-out burst
    remaining = num_seqs - num_seqs // 2
    while remaining > 0:
        fan = min(rng.randint(2, 10), remaining)
        parent = rng.choice(sequences)
        for _ in range(fan):
            sequences.append(
                parent + [rng.randint(1, vocab_size)] * rng.randint(1, chunk_len)
            )
        remaining -= fan

    rng.shuffle(sequences)
    return sequences


# ===================================================================
# Cache factory
# ===================================================================
def create_bench_cache(
    kv_size,
    max_num_reqs,
    max_context_len,
    components,
    page_size=1,
    sliding_window_size=_SWA_WINDOW_SIZE,
):
    """Create cache.  Returns (tree, allocator, req_to_token_pool, make_req)."""
    device = get_device()
    has_mamba = ComponentType.MAMBA in components
    has_swa = ComponentType.SWA in components

    mamba2_cache_params = None
    if has_mamba:
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=256,
                n_groups=1,
                num_heads=2,
                head_dim=16,
                state_size=16,
                conv_kernel=4,
            )
            mamba2_cache_params = Mamba2CacheParams(
                shape=shape, layers=_non_full_layer_ids()
            )

    # --- req_to_token pool ---
    if has_mamba:
        req_to_token_pool = HybridReqToTokenPool(
            size=max_num_reqs,
            mamba_size=max(max_num_reqs * 2, 200),
            mamba_spec_state_size=max_num_reqs,
            row_width=max_context_len,
            device=device,
            enable_memory_saver=False,
            cache_params=mamba2_cache_params,
            mamba_layer_ids=_non_full_layer_ids(),
            enable_mamba_extra_buffer=(page_size > 1),
            speculative_num_draft_tokens=3,
        )
    else:
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        req_to_token_pool = ReqToTokenPool(
            size=max_num_reqs,
            row_width=max_context_len,
            device=device,
            enable_memory_saver=False,
        )

    # --- KV pool + allocator ---
    if has_swa:
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        pool = SWAKVPool(
            size=kv_size,
            size_swa=kv_size,
            page_size=page_size,
            dtype=_DTYPE,
            head_num=_HEAD_NUM,
            head_dim=_HEAD_DIM,
            swa_attention_layer_ids=_non_full_layer_ids(),
            full_attention_layer_ids=_full_attention_layer_ids(),
            device=device,
        )
        allocator = SWATokenToKVPoolAllocator(
            size=kv_size,
            size_swa=kv_size,
            page_size=page_size,
            dtype=_DTYPE,
            device=device,
            kvcache=pool,
            need_sort=False,
        )
    else:
        pool = HybridLinearKVPool(
            size=kv_size,
            dtype=_DTYPE,
            page_size=page_size,
            head_num=_HEAD_NUM,
            head_dim=_HEAD_DIM,
            full_attention_layer_ids=_full_attention_layer_ids(),
            device=device,
            enable_memory_saver=False,
            mamba_pool=req_to_token_pool.mamba_pool if has_mamba else None,
        )
        allocator = TokenToKVPoolAllocator(
            size=kv_size,
            dtype=_DTYPE,
            device=device,
            kvcache=pool,
            need_sort=False,
        )

    if req_to_token_pool.mamba_pool is not None:
        # As the KV cache configurator does: the allocator carries the state.
        allocator.state = req_to_token_pool.state

    # --- tree ---
    backend_override = (
        envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(_TREE_CORE_TEST_BACKEND)
        if _TREE_CORE_TEST_BACKEND is not None
        else nullcontext()
    )
    with backend_override:
        tree = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
                disable=False,
                tree_slots=tree_slots_of(
                    components, window=sliding_window_size if has_swa else None
                ),
                sliding_window_size=sliding_window_size if has_swa else None,
            )
        )

    _rid = [0]

    def make_req():
        from sglang.srt.managers.req import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        req = Req(
            rid=_rid[0],
            origin_input_text="",
            origin_input_ids=array("q"),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        _rid[0] += 1
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
        return req

    return tree, allocator, req_to_token_pool, make_req


# ===================================================================
# Shared bench environment + helpers
# ===================================================================
@dataclass
class _Env:
    tree: object
    alloc: object
    rtp: object
    make_req: Callable
    seqs: list
    has_mamba: bool
    has_swa: bool
    page_size: int
    avg_tokens: int


def _make_env(num_seqs, chunk_len, kv_size, components, page_size=1):
    """Create sequences + cache, return shared _Env."""
    if components is None:
        components = _DEFAULT_COMPONENTS
    seqs = gen_random_sequences(num_seqs=num_seqs, chunk_len=chunk_len)
    max_seq_len = max(len(s) for s in seqs)
    avg_tokens = sum(len(s) for s in seqs) // len(seqs)
    with _suppress_logs():
        tree, alloc, rtp, make_req = create_bench_cache(
            kv_size=kv_size,
            max_num_reqs=num_seqs + 100,
            max_context_len=max_seq_len + 10,
            components=components,
            page_size=page_size,
        )
    return _Env(
        tree,
        alloc,
        rtp,
        make_req,
        seqs,
        ComponentType.MAMBA in components,
        ComponentType.SWA in components,
        page_size,
        avg_tokens,
    )


def _alloc(env, n):
    if env.has_swa and env.page_size > 1:
        ps = env.page_size
        aligned = ((n + ps - 1) // ps) * ps
        if aligned > env.alloc.full_attn_allocator.available_size():
            return None
        if aligned > env.alloc.swa_attn_allocator.available_size():
            return None
        full_indices = env.alloc.full_attn_allocator.alloc(aligned)
        swa_indices = env.alloc.swa_attn_allocator.alloc(aligned)
        assert full_indices is not None and swa_indices is not None
        env.alloc.full_to_swa_index_mapping[full_indices] = swa_indices
        return full_indices[:n]
    return env.alloc.alloc(n)


def _alloc_with_evict(env, n):
    """Alloc *n* tokens, evicting if necessary.  Returns tensor or None."""
    v = _alloc(env, n)
    if v is None:
        env.tree.evict(EvictParams(num_tokens=n * 2, mamba_num=2))
        v = _alloc(env, n)
    return v


def _insert_seq(env, seq):
    """Insert one sequence (alloc + evict-fallback).  Returns True on success."""
    v = _alloc_with_evict(env, len(seq))
    if v is None:
        return False
    mamba_val = None
    if env.has_mamba:
        req = env.make_req()
        mamba_val = req.kv.mamba_pool_idx.unsqueeze(0)
    key = RadixKey(array("q", seq))
    env.tree.insert(InsertParams(key=key, value=v[: len(key)], mamba_value=mamba_val))
    return True


def _populate(env, count):
    """Insert first *count* sequences (with evict-fallback)."""
    for seq in env.seqs[:count]:
        _insert_seq(env, seq)


def _fill_no_evict(env):
    """Insert sequences until pool exhausted (no eviction).  Returns count."""
    inserted = 0
    for seq in env.seqs:
        v = _alloc(env, len(seq))
        if v is None:
            break
        mamba_val = None
        if env.has_mamba:
            req = env.make_req()
            mamba_val = req.kv.mamba_pool_idx.unsqueeze(0)
        key = RadixKey(array("q", seq))
        env.tree.insert(
            InsertParams(key=key, value=v[: len(key)], mamba_value=mamba_val)
        )
        inserted += 1
    return inserted


# ===================================================================
# Benchmark result + runner
# ===================================================================
@dataclass
class BenchResult:
    name: str
    num_ops: int
    total_tokens: int
    elapsed_s: float
    latencies_us: list[float]
    evicted: EvictResult | None = None
    requested_tokens: int = 0
    zero_evictions: int = 0

    @property
    def ops_per_sec(self):
        return self.num_ops / self.elapsed_s if self.elapsed_s > 0 else 0

    @property
    def tokens_per_sec(self):
        return self.total_tokens / self.elapsed_s if self.elapsed_s > 0 else 0

    @property
    def p50_us(self):
        return statistics.median(self.latencies_us) if self.latencies_us else 0

    @property
    def p99_us(self):
        if not self.latencies_us:
            return 0
        idx = int(len(self.latencies_us) * 0.99)
        return sorted(self.latencies_us)[min(idx, len(self.latencies_us) - 1)]

    def report(self):
        tok = (
            f"{self.tokens_per_sec:>12,.0f} tok/s"
            if self.total_tokens > 0 or self.evicted is not None
            else f"{'N/A':>12s} tok/s"
        )
        line = (
            f"  {self.name:<18s} | {tok} | {self.ops_per_sec:>10,.0f} ops/s | "
            f"p50={self.p50_us:>8,.0f}us  p99={self.p99_us:>8,.0f}us"
        )
        if self.evicted is not None:
            line += (
                " (host latency over all measured calls)"
                f"\n    full_tokens={self.total_tokens:,} (requested={self.requested_tokens:,})"
                f"  window_tokens={self.evicted.window_num_tokens_evicted}"
                f"  mamba_states={self.evicted.mamba_num_evicted:,}"
                f"\n    calls_with_release={self.num_ops - self.zero_evictions}"
                f"  calls_without_release={self.zero_evictions}"
            )
        return line


def bench_api(
    name, setup_fn, op_fn, num_ops, tokens_per_op=0, warmup=10, verify_fn=None
):
    """Time *op_fn(item)* for each item from *setup_fn()*.

    *verify_fn*, if provided, runs during warmup and once after timing
    (excluded from latency measurement).
    """
    items = setup_fn()
    assert len(items) >= num_ops + warmup, (
        f"need {num_ops + warmup} items, got {len(items)}"
    )

    for i in range(warmup):
        op_fn(items[i])
        if verify_fn:
            verify_fn(items[i])

    gc.collect()
    gc_was = gc.isenabled()
    gc.disable()

    latencies: list[float] = []
    t0 = time.perf_counter()
    for i in range(warmup, warmup + num_ops):
        ts = time.perf_counter()
        op_fn(items[i])
        latencies.append((time.perf_counter() - ts) * 1e6)
    elapsed = time.perf_counter() - t0

    if gc_was:
        gc.enable()
    if verify_fn:
        verify_fn(items[warmup + num_ops - 1])

    return BenchResult(
        name,
        num_ops,
        tokens_per_op * num_ops if tokens_per_op > 0 else 0,
        elapsed,
        latencies,
    )


# ===================================================================
# Five benchmark scenarios
# ===================================================================
def bench_insert(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    page_size=1,
):
    """Insert throughput (alloc + evict-fallback + insert)."""
    env = _make_env(num_seqs, chunk_len, kv_size, components, page_size)
    warmup = min(20, num_seqs // 10)

    return bench_api(
        "insert",
        lambda: list(range(len(env.seqs))),
        lambda idx: _insert_seq(env, env.seqs[idx]),
        num_seqs - warmup,
        env.avg_tokens,
        warmup,
        (lambda _: env.tree.sanity_check()) if verify else None,
    )


def bench_match_prefix(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    page_size=1,
):
    """Prefix matching throughput (hit / partial / miss mix)."""
    env = _make_env(num_seqs, chunk_len, kv_size, components, page_size)
    _populate(env, num_seqs // 2)

    rng = random.Random(123)
    pop = num_seqs // 2
    queries: list[list[int]] = []
    for _ in env.seqs:
        roll = rng.random()
        if roll < 0.33:
            queries.append(env.seqs[rng.randint(0, pop - 1)])
        elif roll < 0.66:
            base = env.seqs[rng.randint(0, pop - 1)]
            queries.append(base + [rng.randint(1, 32000)] * rng.randint(10, 100))
        else:
            queries.append([rng.randint(1, 32000)] * rng.randint(50, 300))

    def verify_fn(q):
        k = RadixKey(array("q", q))
        r1 = env.tree.match_prefix(MatchPrefixParams(key=k))
        r2 = env.tree.match_prefix(MatchPrefixParams(key=k))
        assert r1.device_prefix_len == r2.device_prefix_len, "match not idempotent"

    warmup = min(20, len(queries) // 10)
    return bench_api(
        "match_prefix",
        lambda: queries,
        lambda q: env.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", q)))),
        min(len(queries) - warmup, num_seqs),
        env.avg_tokens,
        warmup,
        verify_fn if verify else None,
    )


def _record_evictions(
    result: BenchResult, samples: list[EvictResult], evict_batch: int, warmup: int
):
    # Warmup drains the cache but does not contribute to measured throughput.
    total = EvictResult()
    zero = 0
    for sample in samples[warmup:]:
        total.add(sample)
        if not (
            sample.num_tokens_evicted
            or sample.mamba_num_evicted
            or any(sample.window_num_tokens_evicted.values())
        ):
            zero += 1
    result.evicted = total
    result.requested_tokens = evict_batch * result.num_ops
    result.total_tokens = total.num_tokens_evicted
    result.zero_evictions = zero


def bench_evict(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    page_size=1,
):
    """Full KV throughput and host latencies over all calls, including empty ones."""
    env = _make_env(num_seqs, chunk_len, kv_size, components, page_size)
    inserted = _fill_no_evict(env)

    evict_batch = max(100, kv_size // 200)
    num_evictions = max(inserted // 5, 100)
    items = [(evict_batch,)] * (num_evictions + 50)
    warmup = min(20, num_evictions // 10)

    samples = []
    free_before = env.alloc.owner_available_size() if verify else 0

    def evict(item):
        samples.append(env.tree.evict(EvictParams(num_tokens=item[0], mamba_num=2)))

    def verify_eviction(_):
        nonlocal free_before
        env.tree.sanity_check()
        if len(samples) == warmup:
            free_before = env.alloc.owner_available_size()

    result = bench_api(
        "evict",
        lambda: items,
        evict,
        num_evictions - warmup,
        warmup=warmup,
        verify_fn=verify_eviction if verify else None,
    )
    # Aggregate outside the timed loop so per-component bookkeeping isn't timed.
    _record_evictions(result, samples, evict_batch=evict_batch, warmup=warmup)
    if verify:
        # No refills during eviction, so the Full KV pool gives an independent count.
        freed = env.alloc.owner_available_size() - free_before
        assert result.total_tokens == freed, (
            f"Reported {result.total_tokens} Full KV tokens, allocator freed {freed}"
        )
    return result


def bench_lock_unlock(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    page_size=1,
):
    """Lock/unlock throughput — match nodes then cycle lock/unlock."""
    env = _make_env(num_seqs, chunk_len, kv_size, components, page_size)
    _populate(env, num_seqs // 2)

    nodes = []
    for seq in env.seqs[: num_seqs // 2]:
        r = env.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", seq))))
        if r.last_device_node != env.tree.root_node_handle():
            nodes.append(r.last_device_node)
    if not nodes:
        return BenchResult("lock_unlock", 0, 0, 0, [])

    rng = random.Random(99)
    num_pairs = min(len(nodes) * 2, num_seqs)
    items = [rng.choice(nodes) for _ in range(num_pairs + 50)]

    def op_fn(node):
        lr = env.tree.inc_lock_ref(node)
        env.tree.dec_lock_ref(
            node,
            lr.to_dec_params(),
        )

    warmup = min(20, num_pairs // 10)
    return bench_api(
        "lock_unlock",
        lambda: items,
        op_fn,
        num_pairs - warmup,
        0,
        warmup,
        (lambda _: env.tree.sanity_check()) if verify else None,
    )


def bench_release(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    page_size=1,
):
    """Request release throughput — full request lifecycle.

    Simulates: match_prefix → lock → alloc → fill req_to_token → checkpoint + free + unlock.
    """
    env = _make_env(num_seqs, chunk_len, kv_size, components, page_size)

    # Pre-build Req objects with token IDs filled into req_to_token
    req_items: list = []
    for seq in env.seqs:
        key = RadixKey(array("q", seq))
        mr = env.tree.match_prefix(MatchPrefixParams(key=key))
        matched_len = mr.device_prefix_len
        node = mr.last_device_node
        lr = env.tree.inc_lock_ref(node)

        remaining = len(seq) - matched_len
        if remaining > 0:
            v = _alloc_with_evict(env, remaining)
            if v is None:
                env.tree.dec_lock_ref(
                    node,
                    lr.to_dec_params(),
                )
                continue
            kv_indices = torch.cat(
                [env.tree.path_device_indices(mr.last_device_node), v]
            )
        else:
            kv_indices = env.tree.path_device_indices(mr.last_device_node)

        req = env.make_req()
        req.origin_input_ids = array("q", seq)
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", seq)
        req.extend_end = len(req.full_untruncated_fill_ids)
        req.last_node = node
        req.kv.cache_protected_len = matched_len
        req.kv.kv_committed_len = len(seq)
        if hasattr(lr, "to_dec_params"):
            req.lock = TreeLock(node, lr.to_dec_params())
        env.rtp.req_to_token[req.kv.req_pool_idx, : len(kv_indices)] = kv_indices
        req_items.append(req)

    if not req_items:
        return BenchResult("release", 0, 0, 0, [])

    warmup = min(20, len(req_items) // 10)
    return bench_api(
        "release",
        lambda: req_items,
        lambda req: finish_req(env.tree, req, req.kv.kv_committed_len),
        len(req_items) - warmup,
        env.avg_tokens,
        warmup,
        # Pool math doesn't hold here (many reqs still hold allocated tokens).
        (lambda _: env.tree.sanity_check()) if verify else None,
    )


# ===================================================================
# Runner
# ===================================================================
ALL_BENCHMARKS = {
    "insert": bench_insert,
    "match": bench_match_prefix,
    "evict": bench_evict,
    "lock": bench_lock_unlock,
    "release": bench_release,
}


def run_all_benchmarks(
    num_seqs=5000,
    chunk_len=256,
    kv_size=500_000,
    components=None,
    verify=False,
    benchmarks=None,
    page_size=1,
):
    if components is None:
        components = _DEFAULT_COMPONENTS
    if benchmarks is None or "all" in benchmarks:
        benchmarks = list(ALL_BENCHMARKS.keys())

    server_args = ServerArgs(model_path="dummy", page_size=page_size)
    # The mamba component reads mamba_cache_chunk_size, whose property otherwise
    # loads the HF config for self.model_path — impossible for the dummy model.
    server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, page_size)
    set_global_server_args_for_scheduler(server_args)

    impl_name = UnifiedRadixCache.__name__
    results = []
    for name in benchmarks:
        if name not in ALL_BENCHMARKS:
            print(f"[WARN] Unknown benchmark: {name}, skipping")
            continue
        results.append(
            ALL_BENCHMARKS[name](
                num_seqs=num_seqs,
                chunk_len=chunk_len,
                kv_size=kv_size,
                components=components,
                verify=verify,
                page_size=page_size,
            )
        )

    print("=" * 100)
    print(
        f"{impl_name} Benchmark | "
        f"num_seqs={num_seqs}  chunk_len={chunk_len}  kv_size={kv_size}  "
        f"page_size={page_size}  components={[c.value for c in components]}  verify={verify}"
    )
    print("-" * 100)
    for r in results:
        print(r.report())
    print("=" * 100)
    return results


# ===================================================================
# pytest wrapper
# ===================================================================
_CI_BENCH_CONFIGS = [
    dict(
        label="FULL_MAMBA_ps1",
        components=(ComponentType.FULL, ComponentType.MAMBA),
        page_size=1,
        num_seqs=5000,
        kv_size=500_000,
    ),
    dict(
        label="FULL_ps128",
        components=(ComponentType.FULL,),
        page_size=128,
        num_seqs=1000,
        kv_size=200_000,
    ),
    dict(
        label="FULL_SWA_ps128",
        components=(ComponentType.FULL, ComponentType.SWA),
        page_size=128,
        num_seqs=1000,
        kv_size=200_000,
    ),
]


class TestEvictionAccounting(CustomTestCase):
    def test_warmup_drains_cache(self):
        """Empty measured calls must report zero throughput even without --verify."""
        self.addCleanup(restore_context, snapshot_context())
        # Each of the 10 warmup calls requests eviction of 100 tokens. Cap the
        # cache at 512 tokens so warmup evicts everything before timing starts.
        (result,) = run_all_benchmarks(
            num_seqs=16,
            chunk_len=8,
            kv_size=512,
            components=(ComponentType.FULL,),
            benchmarks=["evict"],
        )
        self.assertEqual(result.total_tokens, 0)
        self.assertGreater(result.requested_tokens, 0)
        self.assertEqual(result.zero_evictions, result.num_ops)
        self.assertEqual(result.tokens_per_sec, 0)

    def test_measured_evictions_drain_cache(self):
        """Warmup leaves Full KV tokens for some, but not all, measured calls."""
        self.addCleanup(restore_context, snapshot_context())
        (result,) = run_all_benchmarks(
            num_seqs=128,
            chunk_len=64,
            kv_size=8192,
            components=(ComponentType.FULL,),
            benchmarks=["evict"],
            verify=True,
        )
        self.assertGreater(result.total_tokens, 0)
        self.assertLess(result.total_tokens, result.requested_tokens)
        self.assertGreater(result.zero_evictions, 0)
        self.assertLess(result.zero_evictions, result.num_ops)

    def test_actual_tokens_can_differ_from_request(self):
        """Eviction can overshoot a target or exhaust the cache partway through."""
        # Each call requests 100 tokens. Evicting a whole node frees 128 on
        # the first call, leaving just 16 for the second and none for the third.
        samples = [
            EvictResult(num_tokens_evicted=128),
            EvictResult(num_tokens_evicted=16),
            EvictResult(),
        ]
        result = BenchResult("evict", 3, 0, 2.0, [])
        _record_evictions(result, samples, evict_batch=100, warmup=0)
        self.assertEqual(result.total_tokens, 144)
        self.assertEqual(result.tokens_per_sec, 72)
        self.assertEqual(result.zero_evictions, 1)

    def test_only_warmup_freed_full_tokens(self):
        """Window and state releases count as work, not Full KV throughput."""
        # Warmup frees the last 128 Full KV tokens and one Mamba state.
        # The next two calls free only window tokens and Mamba states, so
        # Full KV throughput stays at zero. Only the final call frees nothing.
        samples = [
            EvictResult(num_tokens_evicted=128, mamba_num_evicted=1),
            EvictResult(window_num_tokens_evicted={"swa": 32, "other": 16}),
            EvictResult(mamba_num_evicted=2),
            EvictResult(window_num_tokens_evicted={"swa": 0}),
        ]
        result = BenchResult("evict", 3, 0, 1.0, [])
        _record_evictions(result, samples, evict_batch=100, warmup=1)
        self.assertEqual(result.requested_tokens, 300)
        self.assertEqual(result.tokens_per_sec, 0)
        self.assertEqual(
            result.evicted.window_num_tokens_evicted, {"swa": 32, "other": 16}
        )
        self.assertEqual(result.evicted.mamba_num_evicted, 2)
        self.assertEqual(result.zero_evictions, 1)


class _BenchSuite:
    """Mixin: subclass must set bench_cfg dict with keys: label, components, page_size, num_seqs, kv_size."""

    @classmethod
    def setUpClass(cls):
        page_size = cls.bench_cfg["page_size"]
        server_args = ServerArgs(model_path="dummy", page_size=page_size)
        # See run_all_benchmarks for why _mamba_cache_chunk_size is preset.
        server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, page_size)
        set_global_server_args_for_scheduler(server_args)

    def _run(self, bench_fn):
        cfg = self.bench_cfg
        r = bench_fn(
            cfg["num_seqs"],
            _BENCH_CHUNK_LEN,
            cfg["kv_size"],
            components=cfg["components"],
            verify=True,
            page_size=cfg["page_size"],
        )
        backend = (
            _TREE_CORE_TEST_BACKEND or envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.get()
        )
        print(f"[{backend}] {r.report()}")
        self.assertGreater(r.num_ops, 0)
        self.assertGreater(r.ops_per_sec, 0)

    def test_bench_insert(self):
        self._run(bench_insert)

    def test_bench_match_prefix(self):
        self._run(bench_match_prefix)

    def test_bench_evict(self):
        self._run(bench_evict)

    def test_bench_lock_unlock(self):
        self._run(bench_lock_unlock)

    def test_bench_release(self):
        self._run(bench_release)


for _cfg in _CI_BENCH_CONFIGS:
    _name = f"TestBench_{_cfg['label']}"
    globals()[_name] = type(
        _name,
        (_BenchSuite, CustomTestCase),
        {"bench_cfg": _cfg},
    )
    globals()[_name].__module__ = __name__
del _cfg, _name


# ===================================================================
# CLI
# ===================================================================
_TREE_CONFIGS = {
    "full": (ComponentType.FULL,),
    "mamba": (ComponentType.FULL, ComponentType.MAMBA),
    "swa": (ComponentType.FULL, ComponentType.SWA),
    "all": (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
}


def _run_bench_cli():
    parser = argparse.ArgumentParser(description="UnifiedRadixCache benchmark")
    parser.add_argument("--num-seqs", type=int, default=5000)
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--kv-size", type=int, default=500_000)
    parser.add_argument(
        "--components",
        nargs="+",
        choices=list(_TREE_CONFIGS.keys()),
        default=["mamba"],
        help="Component configs to benchmark",
    )
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument(
        "--verify", action="store_true", help="Enable correctness assertions"
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        help="insert match evict lock release all",
    )
    args, _ = parser.parse_known_args()

    for comp_name in args.components:
        components = _TREE_CONFIGS[comp_name]
        run_all_benchmarks(
            num_seqs=args.num_seqs,
            chunk_len=args.chunk_len,
            kv_size=args.kv_size,
            components=components,
            verify=args.verify,
            benchmarks=args.benchmarks,
            page_size=args.page_size,
        )


if __name__ == "__main__":
    # CI runs `python3 file.py`; it must execute the TestBench_* classes
    if "--bench" in sys.argv:
        sys.argv.remove("--bench")
        _run_bench_cli()
    else:
        unittest.main()
