"""Benchmark comparing direct, full storage, split, and adaptive KV transfer.

Evaluates decode-side multi-source KV transfer policies (Issue #60553):
  1. ``direct``       - Prefill transfers 100% of missing KV over the PD link.
  2. ``full_storage`` - Local HiCache restores 100% of cached L2/L3 prefix.
  3. ``split``        - Fixed 50/50 split between local storage and PD direct link.
  4. ``auto``         - Adaptive ``DecodeKVSourceSelector`` driven by the physical
                        cost model, live queue load signals, and online EWMA telemetry.

Provides two clearly separated modes:
  - **Suite A (``measured`` — Real Multi-Request Hardware Benchmark)**:
    Executes real concurrent multi-request KV tensor transfers across prefix
    lengths and concurrency levels using shared cached source prefix buffers
    and independent per-request destination + L2 staging buffers, auto-capped
    to fit within Colab T4 VRAM (<= 2.5 GiB) and host RAM (<= 2.5 GiB) budgets.
    Destination and staging buffers are poisoned with a sentinel before every
    run, storage (L3->L2->device) and PD direct streams launch concurrently on
    a shared barrier, warmup is completely drained before resetting the steady-
    state throughput clock, bit-exact KV integrity is checked on every timed
    request after stopping the timer, and true aggregate bandwidth is computed
    as ``total_transferred_bytes_across_batch / batch_wall_clock_time_s``.
  - **Suite B (``link_ratio_sweep`` — Simulated Link-Ratio Sensitivity Sweep)**:
    Drives real SGLang ``UnifiedRadixCache`` + ``DecodeHiCachePreallocMixin``
    admission and online EWMA feedback through an analytical dual-link queue
    model across balanced, storage-bottlenecked, and PD-link-bottlenecked link
    ratios, reporting true batch aggregate throughput alongside per-request
    mean/p50/p95 KV wait latencies.

Usage:
  python benchmark/hicache/bench_pd_kv_source_selection.py --device cpu --quick
  python benchmark/hicache/bench_pd_kv_source_selection.py --device cuda --mode all --output-json results.json --output-md results.md
"""

from __future__ import annotations

import argparse
import gc
import heapq
import json
import statistics
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Optional

import msgspec
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.decode_kv_source_selector import (
    DecodeKVSourceSelector,
    KVSourceCostConfig,
)
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams

# Realistic Llama-3.1-8B / Qwen3-8B BF16 KV size:
# 32 layers * 2 (K,V) * 8 kv_heads * 128 head_dim * 2 bytes = 131,072 bytes/token (128 KiB).
DEFAULT_KV_BYTES_PER_TOKEN = 32 * 2 * 8 * 128 * 2
DEFAULT_MAX_VRAM_GIB = 2.0
DEFAULT_MAX_HOST_GIB = 2.0
GIB = 1024**3
INIT_CHUNK_ROWS = 16
POISON_SENTINEL = -1.0
POLICIES = ("direct", "full_storage", "split", "auto")


class LinkRegime(msgspec.Struct, frozen=True):
    """Physical hardware bandwidth & latency parameters for link-ratio sensitivity sweeps."""

    name: str
    description: str
    direct_gbps: float
    l2_h2d_gbps: float
    l3_storage_gbps: float
    prefill_tok_per_s: float
    direct_overhead_ms: float = 0.5
    l2_overhead_ms: float = 1.2
    l3_overhead_ms: float = 4.0
    l2_fraction_of_prefix: float = 0.5
    l3_rate_limited: bool = False


REGIMES: dict[str, LinkRegime] = {
    "balanced": LinkRegime(
        name="balanced",
        description="Balanced dual links (RDMA 24 GB/s, PCIe H2D 25 GB/s, L3 6 GB/s)",
        direct_gbps=24.0,
        l2_h2d_gbps=25.0,
        l3_storage_gbps=6.0,
        prefill_tok_per_s=16_000.0,
        l2_fraction_of_prefix=0.5,
    ),
    "l2_fast_dual": LinkRegime(
        name="l2_fast_dual",
        description="Hot L2 host cache + fast RDMA (RDMA 24 GB/s, PCIe H2D 25 GB/s, 100% L2)",
        direct_gbps=24.0,
        l2_h2d_gbps=25.0,
        l3_storage_gbps=6.0,
        prefill_tok_per_s=16_000.0,
        l2_fraction_of_prefix=1.0,
    ),
    "storage_bottlenecked": LinkRegime(
        name="storage_bottlenecked",
        description="Slow/contended L3 storage (RDMA 24 GB/s, PCIe H2D 18 GB/s, L3 2.5 GB/s)",
        direct_gbps=24.0,
        l2_h2d_gbps=18.0,
        l3_storage_gbps=2.5,
        prefill_tok_per_s=16_000.0,
        l2_fraction_of_prefix=0.25,
    ),
    "pd_link_bottlenecked": LinkRegime(
        name="pd_link_bottlenecked",
        description="Congested PD direct link (RDMA 6 GB/s, PCIe H2D 25 GB/s, L3 10 GB/s)",
        direct_gbps=6.0,
        l2_h2d_gbps=25.0,
        l3_storage_gbps=10.0,
        prefill_tok_per_s=16_000.0,
        l2_fraction_of_prefix=0.5,
    ),
}


def _fill_kv_pattern_inplace(
    buf: torch.Tensor, chunk_rows: int = INIT_CHUNK_ROWS
) -> int:
    """Fill a 2D fp16 buffer in-place with position-dependent values in [1..127].

    Uses only a small O(chunk_rows * cols) temporary int32 tile (mutated in-place
    with ``remainder_``/``add_``) so peak initialization RAM stays within a few MiB
    of the resident buffer allocation. Returns the peak temporary bytes used.
    """
    n_rows, n_cols = buf.shape
    if n_rows == 0 or n_cols == 0:
        return 0
    k_max = min(chunk_rows, n_rows)
    col_base = torch.arange(n_cols, dtype=torch.int32)
    row_offsets = torch.arange(k_max, dtype=torch.int32).unsqueeze(1)
    for start in range(0, n_rows, k_max):
        end = min(start + k_max, n_rows)
        k = end - start
        vals = (row_offsets[:k] + start) * 17 + col_base
        vals.remainder_(126).add_(1)
        buf[start:end].copy_(vals, non_blocking=False)
    # Peak temp allocations: col_base + row_offsets + vals (int32 = 4 bytes/elem)
    return int((n_cols + k_max + k_max * n_cols) * 4)


class CellBuffers(msgspec.Struct):
    """All tensors owned by one measured benchmark cell (100% memory-accounted)."""

    prefill_src_kv: torch.Tensor
    host_l2_src_kv: torch.Tensor
    l3_storage_src_kv: torch.Tensor
    dst_decode_kvs: list[torch.Tensor]
    l2_stage_kvs: list[torch.Tensor]
    effective_kv_bytes_per_token: int
    estimated_device_bytes: int
    estimated_host_bytes: int
    init_scratch_bytes: int

    def _sum_unique_bytes(self, *, cuda: bool) -> int:
        all_tensors = [
            self.prefill_src_kv,
            self.host_l2_src_kv,
            self.l3_storage_src_kv,
            *self.dst_decode_kvs,
            *self.l2_stage_kvs,
        ]
        seen_ptrs: set[tuple[str, int]] = set()
        total = 0
        for t in all_tensors:
            if t.is_cuda != cuda:
                continue
            key = (str(t.device), t.data_ptr())
            if key in seen_ptrs:
                continue
            seen_ptrs.add(key)
            total += t.numel() * t.element_size()
        return total

    @property
    def actual_device_bytes(self) -> int:
        return self._sum_unique_bytes(cuda=True)

    @property
    def actual_host_bytes(self) -> int:
        return self._sum_unique_bytes(cuda=False)

    @property
    def peak_init_host_bytes(self) -> int:
        return self.actual_host_bytes + self.init_scratch_bytes


def compute_cell_memory_plan(
    *,
    fill_len: int,
    avail_l3: int,
    concurrency: int,
    target_kv_bytes_per_token: int,
    max_vram_gib: float = DEFAULT_MAX_VRAM_GIB,
    max_host_gib: float = DEFAULT_MAX_HOST_GIB,
    is_cuda: bool = True,
) -> tuple[int, int, int]:
    """Choose per-token KV bytes fitting VRAM and host RAM budgets for a cell.

    Exact resident buffer layout (100% of allocated tensors, no duplicate ``src_cpu``):
      - Device (VRAM on CUDA, host RAM on CPU):
        1 shared ``prefill_src_kv`` (``fill_len``) + ``C`` independent
        ``dst_decode_kvs`` (``C * fill_len``).
      - Host RAM:
        1 shared pageable ``l3_storage_src_kv`` (``fill_len``) +
        1 shared pinned/host ``host_l2_src_kv`` (``fill_len``) +
        ``C`` independent ``l2_stage_kvs`` (``C * max(1, avail_l3)``).
      - Reserves headroom for the tiny chunked in-place initialization tile so
        ``actual_host_bytes + init_scratch_bytes <= max_host_gib * GIB``.

    Returns ``(effective_kv_bytes_per_token, device_bytes, host_bytes)``.
    """
    device_tokens = (1 + concurrency) * fill_len
    host_tokens = 2 * fill_len + concurrency * max(1, avail_l3)

    vram_budget = int(max(0.02, max_vram_gib) * GIB)
    host_budget = int(max(0.02, max_host_gib) * GIB)
    # Reserve headroom for the small chunked in-place init tile (<= 16 MiB).
    scratch_reserve = min(16 * 1024 * 1024, host_budget // 8)
    usable_host_budget = max(1, host_budget - scratch_reserve)

    max_bytes_for_device = (
        vram_budget // max(1, device_tokens)
        if is_cuda
        else usable_host_budget // max(1, device_tokens + host_tokens)
    )
    max_bytes_for_host = (
        usable_host_budget // max(1, host_tokens)
        if is_cuda
        else usable_host_budget // max(1, device_tokens + host_tokens)
    )
    capped = min(target_kv_bytes_per_token, max_bytes_for_device, max_bytes_for_host)
    # Align down to 256 bytes (128 fp16 elements), floor at 256 bytes.
    eff_kv_bytes = max(256, (capped // 256) * 256)
    device_bytes = device_tokens * eff_kv_bytes if is_cuda else 0
    host_bytes = (
        host_tokens * eff_kv_bytes
        if is_cuda
        else (device_tokens + host_tokens) * eff_kv_bytes
    )
    return eff_kv_bytes, device_bytes, host_bytes


def allocate_cell_buffers(
    *,
    device: torch.device,
    fill_len: int,
    avail_l3: int,
    concurrency: int,
    target_kv_bytes_per_token: int,
    max_vram_gib: float = DEFAULT_MAX_VRAM_GIB,
    max_host_gib: float = DEFAULT_MAX_HOST_GIB,
) -> CellBuffers:
    """Allocate and initialize all cell KV tensors in-place within memory budgets."""
    is_cuda = device.type == "cuda"
    dtype = torch.float16
    elem_bytes = 2
    cell_kv_bytes, est_vram_b, est_host_b = compute_cell_memory_plan(
        fill_len=fill_len,
        avail_l3=avail_l3,
        concurrency=concurrency,
        target_kv_bytes_per_token=target_kv_bytes_per_token,
        max_vram_gib=max_vram_gib,
        max_host_gib=max_host_gib,
        is_cuda=is_cuda,
    )
    elems_per_tok = max(1, cell_kv_bytes // elem_bytes)
    stage_len = max(1, avail_l3)

    # Allocate the single pageable L3 source buffer and fill in-place in small chunks
    # (no separate src_cpu and no full-size temporary arange/clone copies).
    l3_storage_src_kv = torch.empty((fill_len, elems_per_tok), dtype=dtype)
    init_scratch_bytes = _fill_kv_pattern_inplace(l3_storage_src_kv)

    if is_cuda:
        host_l2_src_kv = torch.empty(
            (fill_len, elems_per_tok), dtype=dtype, pin_memory=True
        )
        host_l2_src_kv.copy_(l3_storage_src_kv)
        prefill_src_kv = torch.empty(
            (fill_len, elems_per_tok), dtype=dtype, device=device
        )
        prefill_src_kv.copy_(host_l2_src_kv)
        dst_decode_kvs = [
            torch.empty((fill_len, elems_per_tok), dtype=dtype, device=device)
            for _ in range(concurrency)
        ]
        l2_stage_kvs = [
            torch.empty((stage_len, elems_per_tok), dtype=dtype, pin_memory=True)
            for _ in range(concurrency)
        ]
    else:
        host_l2_src_kv = torch.empty((fill_len, elems_per_tok), dtype=dtype)
        host_l2_src_kv.copy_(l3_storage_src_kv)
        prefill_src_kv = torch.empty((fill_len, elems_per_tok), dtype=dtype)
        prefill_src_kv.copy_(l3_storage_src_kv)
        dst_decode_kvs = [
            torch.empty((fill_len, elems_per_tok), dtype=dtype)
            for _ in range(concurrency)
        ]
        l2_stage_kvs = [
            torch.empty((stage_len, elems_per_tok), dtype=dtype)
            for _ in range(concurrency)
        ]

    return CellBuffers(
        prefill_src_kv=prefill_src_kv,
        host_l2_src_kv=host_l2_src_kv,
        l3_storage_src_kv=l3_storage_src_kv,
        dst_decode_kvs=dst_decode_kvs,
        l2_stage_kvs=l2_stage_kvs,
        effective_kv_bytes_per_token=cell_kv_bytes,
        estimated_device_bytes=est_vram_b,
        estimated_host_bytes=est_host_b,
        init_scratch_bytes=init_scratch_bytes,
    )


def _run_barrier_timed_dual_branches(
    executor: ThreadPoolExecutor,
    admitted: list[tuple[int, Any, int, int, int]],
    fill_len: int,
    storage_fn,
    direct_fn,
    *,
    sync_after: Optional[Any] = None,
) -> tuple[
    float,
    float,
    list[float],
    dict[int, tuple[float, float]],
    dict[int, tuple[float, float]],
]:
    """Run storage and direct workers concurrently with an atomic barrier start.

    The ``threading.Barrier`` ``action`` callback records ``t_batch_start``
    atomically right before releasing both worker threads, preventing OS wakeup
    delay on one thread from undercounting work already running on the other.
    Per-request readiness latency and batch wall time consider active branches
    only (branches with ``> 0`` tokens).
    """
    batch_start_holder = [0.0]

    def _record_release_start() -> None:
        batch_start_holder[0] = time.perf_counter()

    start_barrier = threading.Barrier(2, action=_record_release_start)

    def _run_storage():
        start_barrier.wait()
        return storage_fn()

    def _run_direct():
        start_barrier.wait()
        return direct_fn()

    fut_s = executor.submit(_run_storage)
    fut_d = executor.submit(_run_direct)
    s_res = fut_s.result()
    d_res = fut_d.result()
    if sync_after is not None:
        sync_after()
    t_fallback_end = time.perf_counter()
    t_batch_start = batch_start_holder[0]

    req_lats_ms: list[float] = []
    active_done_times: list[float] = []
    for r, _, sel_l2, sel_l3, split_pos in admitted:
        has_restore = (sel_l2 + sel_l3) > 0
        has_direct = split_pos < fill_len
        if has_restore and has_direct:
            t_req_done = max(s_res[r][0], d_res[r][0])
            active_done_times.append(t_req_done)
        elif has_restore:
            t_req_done = s_res[r][0]
            active_done_times.append(t_req_done)
        elif has_direct:
            t_req_done = d_res[r][0]
            active_done_times.append(t_req_done)
        else:
            t_req_done = t_batch_start
        req_lats_ms.append(max(0.0, t_req_done - t_batch_start) * 1000.0)

    t_batch_end = max(active_done_times) if active_done_times else t_fallback_end
    batch_wall_s = max(1e-6, t_batch_end - t_batch_start)
    return t_batch_start, batch_wall_s, req_lats_ms, s_res, d_res


def _detect_memory_budgets(
    device: torch.device,
    max_vram_gib: float,
    max_host_gib: float,
) -> tuple[float, float]:
    eff_vram = max_vram_gib
    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            # Keep generous headroom (at most 50% of currently free VRAM, capped by max_vram_gib).
            eff_vram = min(eff_vram, max(0.25, (free_bytes / GIB) * 0.5))
        except Exception:
            pass
    eff_host = max_host_gib
    try:
        import psutil

        avail_gib = psutil.virtual_memory().available / GIB
        eff_host = min(eff_host, max(0.25, avail_gib * 0.35))
    except Exception:
        pass
    return eff_vram, eff_host


class _BenchEvent:
    def __init__(self, done: bool = True):
        self.done = done

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True


class _BenchHostPool(TokenToKVPoolAllocator):
    anchor_entry = SimpleNamespace(
        host_pool=SimpleNamespace(shared_allocation_domain=None), host_evict_fn=None
    )


class _BenchController:
    """Lightweight HiCache controller for UnifiedRadixCache benchmark harness."""

    def __init__(self, allocator: TokenToKVPoolAllocator, host_size: int):
        self.allocator = allocator
        self.write_policy = "write_through"
        self.mem_pool_host = _BenchHostPool(
            size=host_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.layer_done_counter = SimpleNamespace(
            producer_index=-1,
            num_counters=4,
            events=[SimpleNamespace(finish_event=_BenchEvent()) for _ in range(4)],
        )
        self.load_queue: list[Any] = []
        self.ack_load_queue: list[HiCacheAck] = []
        self.ack_write_queue: list[HiCacheAck] = []
        self._rate_limited = False

    def prefetch_rate_limited(self) -> bool:
        return self._rate_limited

    def write(self, device_indices, node_id, extra_pools, flush=True):
        self.ack_write_queue.append(HiCacheAck(_BenchEvent(), _BenchEvent(), [node_id]))
        return self.mem_pool_host.alloc(len(device_indices))

    def load(self, host_indices, node_id, extra_pools):
        indices = self.allocator.alloc(len(host_indices))
        if indices is not None:
            self.load_queue.append(node_id)
        return indices

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        counter = self.layer_done_counter
        counter.producer_index = (counter.producer_index + 1) % counter.num_counters
        event = counter.events[counter.producer_index].finish_event
        event.done = False
        self.ack_load_queue.append(HiCacheAck(_BenchEvent(), event, self.load_queue[:]))
        self.load_queue.clear()
        return counter.producer_index


class _BenchTransferQueue(DecodeHiCacheTransferMixin):
    def __init__(self, tree_cache: UnifiedRadixCache, selector: DecodeKVSourceSelector):
        self.tree_cache = tree_cache
        self._kv_source_selector = selector
        self._items: list[DecodeRequest] = []
        self.queue = SimpleNamespace(items=lambda: list(self._items))

    def add(self, dr: DecodeRequest) -> None:
        self._items.append(dr)

    def remove(self, dr: DecodeRequest) -> None:
        if dr in self._items:
            self._items.remove(dr)


class _BenchPreallocQueue(DecodeHiCachePreallocMixin):
    def __init__(
        self,
        tree_cache: UnifiedRadixCache,
        transfer_queue: _BenchTransferQueue,
        selector: DecodeKVSourceSelector,
    ):
        self.tree_cache = tree_cache
        self.transfer_queue = transfer_queue
        self._kv_source_selector = selector
        self.scheduler = SimpleNamespace(enable_decode_hicache=True)


def _tree_slots_full():
    from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot

    return (TreeSlot(component=ComponentType.FULL.name, family=TREE_TOKEN),)


def _build_radix_harness(
    *,
    page_size: int,
    max_tokens: int,
    selector: DecodeKVSourceSelector,
) -> tuple[
    UnifiedRadixCache,
    TokenToKVPoolAllocator,
    ReqToTokenPool,
    _BenchController,
    _BenchPreallocQueue,
    _BenchTransferQueue,
]:
    pool_size = max(max_tokens * 2, 4096)
    allocator = TokenToKVPoolAllocator(
        size=pool_size, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False
    )
    req_pool = ReqToTokenPool(
        size=64, row_width=pool_size, device="cpu", enable_memory_saver=False
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            tree_core_backend="python",
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            tree_slots=_tree_slots_full(),
        )
    )
    controller = _BenchController(allocator, host_size=pool_size)
    cache.cache_controller = controller
    cache.components[ComponentType.FULL]._full_kv_pool_host = controller.mem_pool_host
    cache.tree_core.set_hicache_enabled()
    cache.load_back_threshold = page_size
    cache.prefetch_threshold = page_size * 2

    transfer_q = _BenchTransferQueue(cache, selector)
    prealloc_q = _BenchPreallocQueue(cache, transfer_q, selector)
    return cache, allocator, req_pool, controller, prealloc_q, transfer_q


def _seed_l1_l2_prefix(
    cache: UnifiedRadixCache,
    allocator: TokenToKVPoolAllocator,
    tokens: array,
    l1_len: int,
    l2_len: int,
):
    """Populate UnifiedRadixCache with ``[0, l1_len)`` in L1 and ``[l1_len, l1_len + l2_len)`` in L2."""
    l1_holder = None
    if l1_len > 0:
        key_l1 = RadixKey(tokens[:l1_len])
        slots_l1 = allocator.alloc(l1_len)
        res = cache.insert(InsertParams(key=key_l1, value=slots_l1))
        allocator.free(slots_l1[: res.prefix_len])
        l1_node = cache.match_prefix(MatchPrefixParams(key=key_l1)).last_device_node
        l1_holder = cache.lock(l1_node)

    total_l1_l2 = l1_len + l2_len
    if l2_len > 0:
        key_l2 = RadixKey(tokens[:total_l1_l2])
        slots_l2 = allocator.alloc(total_l1_l2)
        res = cache.insert(InsertParams(key=key_l2, value=slots_l2))
        allocator.free(slots_l2[: res.prefix_len])
        l2_node = cache.match_prefix(MatchPrefixParams(key=key_l2)).last_device_node
        action = cache.tree_core.build_backup_kv_action(l2_node)
        cache._execute_and_commit_kv_backup(action)
        cache.writing_check()
        cache.evict(EvictParams(num_tokens=l2_len))

    return l1_holder


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# =============================================================================
# Suite A (mode="measured"): Real Multi-Request Hardware Dual-Stream Benchmark
# =============================================================================


def run_measured_hardware_benchmark(
    *,
    device: torch.device,
    prefix_lengths: list[int],
    concurrencies: list[int],
    suffix_len: int,
    page_size: int,
    kv_bytes_per_token: int,
    repeats: int,
    l2_fraction: float = 0.5,
    max_vram_gib: float = DEFAULT_MAX_VRAM_GIB,
    max_host_gib: float = DEFAULT_MAX_HOST_GIB,
) -> dict[str, Any]:
    """Run real multi-request concurrent KV tensor transfers on CPU or CUDA.

    Features:
      - Auto-budgeted memory footprint (<= max_vram_gib VRAM and <= max_host_gib
        host RAM per cell, freeing buffers between cells) so default mode runs
        cleanly on Colab T4 (15 GiB VRAM, ~12.7 GiB host RAM).
      - Shared cached prefix source buffers (matching real prefix caching) with
        independent per-request destination and L2 staging buffers.
      - Poison sentinel fill (``-1.0``) on destination + L2 staging buffers
        before every run so post-timer ``torch.equal`` verification proves
        every byte was genuinely transferred during the timed window.
      - True concurrent launch of storage (L3->L2->device) and PD direct
        (device->device) workers synchronized on a shared ``threading.Barrier``,
        avoiding host serialization of L3 staging before launching PD direct.
      - Complete warmup drain before resetting the steady-state throughput clock.
    """
    is_cuda = device.type == "cuda"
    eff_vram_gib, eff_host_gib = _detect_memory_budgets(
        device, max_vram_gib, max_host_gib
    )

    storage_stream = torch.cuda.Stream(device=device) if is_cuda else None
    direct_stream = torch.cuda.Stream(device=device) if is_cuda else None

    rows: list[dict[str, Any]] = []
    total_verified_requests = 0
    integrity_verified = True
    peak_vram_bytes = 0
    peak_host_bytes = 0
    measured_probed_gbps = {"l2_h2d": 0.0, "l3_staged": 0.0, "direct": 0.0}

    executor = ThreadPoolExecutor(max_workers=2)
    try:
        for prefix_len in prefix_lengths:
            l1_len = page_size
            avail_total = max(0, prefix_len - l1_len)
            avail_l2 = (int(avail_total * l2_fraction) // page_size) * page_size
            avail_l3 = avail_total - avail_l2
            fill_len = prefix_len + suffix_len
            tokens = array("q", range(fill_len))

            for conc in concurrencies:
                buffers = allocate_cell_buffers(
                    device=device,
                    fill_len=fill_len,
                    avail_l3=avail_l3,
                    concurrency=conc,
                    target_kv_bytes_per_token=kv_bytes_per_token,
                    max_vram_gib=eff_vram_gib,
                    max_host_gib=eff_host_gib,
                )
                cell_kv_bytes = buffers.effective_kv_bytes_per_token
                peak_vram_bytes = max(peak_vram_bytes, buffers.actual_device_bytes)
                peak_host_bytes = max(peak_host_bytes, buffers.peak_init_host_bytes)
                prefill_src_kv = buffers.prefill_src_kv
                host_l2_src_kv = buffers.host_l2_src_kv
                l3_storage_src_kv = buffers.l3_storage_src_kv
                dst_decode_kvs = buffers.dst_decode_kvs
                l2_stage_kvs = buffers.l2_stage_kvs
                stage_len = max(1, avail_l3)

                # Probe real hardware throughput for this cell's KV width (no hardcoded scaling)
                def _probe_link(kind: str, n_tokens: int) -> tuple[float, float]:
                    n_tok = min(n_tokens, fill_len)
                    if is_cuda:
                        torch.cuda.synchronize(device)
                        if kind == "l2":
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            with torch.cuda.stream(storage_stream):
                                ev0.record(storage_stream)
                                dst_decode_kvs[0][:n_tok].copy_(
                                    host_l2_src_kv[:n_tok], non_blocking=True
                                )
                                ev1.record(storage_stream)
                            ev1.synchronize()
                            dur_s = max(1e-6, ev0.elapsed_time(ev1) / 1000.0)
                        elif kind == "l3":
                            n_l3 = min(n_tok, stage_len)
                            t0 = time.perf_counter()
                            l2_stage_kvs[0][:n_l3].copy_(l3_storage_src_kv[:n_l3])
                            with torch.cuda.stream(storage_stream):
                                dst_decode_kvs[0][:n_l3].copy_(
                                    l2_stage_kvs[0][:n_l3], non_blocking=True
                                )
                            storage_stream.synchronize()
                            dur_s = max(1e-6, time.perf_counter() - t0)
                            return dur_s, n_l3 / dur_s
                        else:
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            with torch.cuda.stream(direct_stream):
                                ev0.record(direct_stream)
                                dst_decode_kvs[0][:n_tok].copy_(
                                    prefill_src_kv[:n_tok], non_blocking=True
                                )
                                ev1.record(direct_stream)
                            ev1.synchronize()
                            dur_s = max(1e-6, ev0.elapsed_time(ev1) / 1000.0)
                    else:
                        t0 = time.perf_counter()
                        if kind == "l2":
                            dst_decode_kvs[0][:n_tok].copy_(host_l2_src_kv[:n_tok])
                        elif kind == "l3":
                            n_l3 = min(n_tok, stage_len)
                            l2_stage_kvs[0][:n_l3].copy_(l3_storage_src_kv[:n_l3])
                            dst_decode_kvs[0][:n_l3].copy_(l2_stage_kvs[0][:n_l3])
                            dur_s = max(1e-6, time.perf_counter() - t0)
                            return dur_s, n_l3 / dur_s
                        else:
                            dst_decode_kvs[0][:n_tok].copy_(prefill_src_kv[:n_tok])
                        dur_s = max(1e-6, time.perf_counter() - t0)
                    return dur_s, n_tok / dur_s

                probe_n = min(fill_len, 1024)
                for kind in ("l2", "l3", "direct"):
                    _probe_link(kind, probe_n)
                l2_dur_s, hw_l2_tok_s = _probe_link("l2", probe_n)
                l3_dur_s, hw_l3_tok_s = _probe_link("l3", probe_n)
                direct_dur_s, hw_direct_tok_s = _probe_link("direct", probe_n)
                measured_probed_gbps = {
                    "l2_h2d": round((probe_n * cell_kv_bytes) / l2_dur_s / 1e9, 3),
                    "l3_staged": round(
                        (min(probe_n, stage_len) * cell_kv_bytes) / l3_dur_s / 1e9, 3
                    ),
                    "direct": round((probe_n * cell_kv_bytes) / direct_dur_s / 1e9, 3),
                }

                cell_stats: dict[str, dict[str, Any]] = {}
                for policy in POLICIES:
                    selector = DecodeKVSourceSelector(
                        KVSourceCostConfig(
                            direct_tok_per_s=hw_direct_tok_s,
                            l2_tok_per_s=hw_l2_tok_s,
                            l3_tok_per_s=hw_l3_tok_s,
                            # Pure dual-stream KV transfer measurement (no synthetic prefill sleep).
                            prefill_compute_tok_per_s=1e9,
                            direct_overhead_s=0.00002,
                            l2_overhead_s=0.00002,
                            l3_overhead_s=0.00005,
                            min_split_gain_ratio=0.02,
                        )
                    )
                    cache, allocator, _, _, prealloc_q, _ = _build_radix_harness(
                        page_size=page_size, max_tokens=fill_len, selector=selector
                    )
                    l1_holder = _seed_l1_l2_prefix(
                        cache, allocator, tokens, l1_len, avail_l2
                    )
                    if avail_l3 > 0:
                        cache.enable_storage = True
                        cache.is_backuped = lambda node: True
                        cache.get_last_hash_value = lambda node: "bench-hw-hash"
                        cache.query_storage_hit_length = lambda *a, **kw: avail_l3

                    per_req_latencies_ms: list[float] = []
                    batch_wall_s_list: list[float] = []
                    batch_bytes_list: list[int] = []
                    ratios: list[float] = []
                    choices_count = {"direct": 0, "split": 0, "full_storage": 0}

                    with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override(
                        policy
                    ):
                        # Execute rep=0 as warmup, completely drain before rep=1..repeats.
                        for rep in range(repeats + 1):
                            # Poison BOTH destination and L2 staging buffers outside timer.
                            for r in range(conc):
                                dst_decode_kvs[r][:fill_len].fill_(POISON_SENTINEL)
                                l2_stage_kvs[r][:stage_len].fill_(POISON_SENTINEL)
                                dst_decode_kvs[r][:l1_len].copy_(
                                    prefill_src_kv[:l1_len]
                                )
                            if is_cuda:
                                torch.cuda.synchronize(device)

                            admitted: list[tuple[int, Req, int, int, int]] = []
                            with prealloc_q._track_admission_batch_load():
                                for r in range(conc):
                                    req = Req(
                                        rid=f"hw-{policy}-{prefix_len}-c{conc}-r{rep}-{r}",
                                        origin_input_text="",
                                        origin_input_ids=tokens,
                                        sampling_params=SamplingParams(
                                            max_new_tokens=4
                                        ),
                                    )
                                    req.kv.req_pool_idx = r + 1
                                    result = match_kv_cache(
                                        req, cache, req.origin_input_ids
                                    )
                                    req.lock = cache.lock(result.last_device_node)
                                    pm = prealloc_q._build_decode_prefix_match(
                                        req, result, align_size=page_size
                                    )
                                    if (
                                        pm.l3_storage_hit_length > 0
                                        and pm.l3_storage_hit_length
                                        < cache.prefetch_threshold
                                    ):
                                        pm.l3_storage_hit_length = 0
                                        if (
                                            0
                                            < pm.l2_host_hit_length
                                            < cache.load_back_threshold
                                        ):
                                            pm.l2_host_hit_length = 0
                                    prealloc_q._note_batch_admitted_load(pm, fill_len)
                                    admitted.append(
                                        (
                                            r,
                                            req,
                                            pm.l2_host_hit_length,
                                            pm.l3_storage_hit_length,
                                            pm.decode_prefix_len,
                                        )
                                    )

                            batch_bytes = (
                                conc * (avail_total + suffix_len) * cell_kv_bytes
                            )

                            # Launch storage (L3->L2->device) and direct (device->device)
                            # concurrently across a barrier whose action records t0 atomically
                            # right before releasing both threads.
                            def _storage_worker():
                                out: dict[int, tuple[float, float]] = {}
                                for r, _, sel_l2, sel_l3, split_pos in admitted:
                                    ts0 = time.perf_counter()
                                    if sel_l2 + sel_l3 > 0:
                                        if sel_l2 > 0:
                                            l2_end = l1_len + sel_l2
                                            if is_cuda:
                                                with torch.cuda.stream(storage_stream):
                                                    dst_decode_kvs[r][
                                                        l1_len:l2_end
                                                    ].copy_(
                                                        host_l2_src_kv[l1_len:l2_end],
                                                        non_blocking=True,
                                                    )
                                            else:
                                                dst_decode_kvs[r][l1_len:l2_end].copy_(
                                                    host_l2_src_kv[l1_len:l2_end]
                                                )
                                        if sel_l3 > 0:
                                            l3_start = l1_len + sel_l2
                                            l2_stage_kvs[r][:sel_l3].copy_(
                                                l3_storage_src_kv[l3_start:split_pos]
                                            )
                                            if is_cuda:
                                                with torch.cuda.stream(storage_stream):
                                                    dst_decode_kvs[r][
                                                        l3_start:split_pos
                                                    ].copy_(
                                                        l2_stage_kvs[r][:sel_l3],
                                                        non_blocking=True,
                                                    )
                                            else:
                                                dst_decode_kvs[r][
                                                    l3_start:split_pos
                                                ].copy_(l2_stage_kvs[r][:sel_l3])
                                        if is_cuda:
                                            storage_stream.synchronize()
                                    t_done = time.perf_counter()
                                    out[r] = (t_done, max(1e-6, t_done - ts0))
                                return out

                            def _direct_worker():
                                out: dict[int, tuple[float, float]] = {}
                                for r, _, _, _, split_pos in admitted:
                                    td0 = time.perf_counter()
                                    if split_pos < fill_len:
                                        if is_cuda:
                                            with torch.cuda.stream(direct_stream):
                                                dst_decode_kvs[r][
                                                    split_pos:fill_len
                                                ].copy_(
                                                    prefill_src_kv[split_pos:fill_len],
                                                    non_blocking=True,
                                                )
                                            direct_stream.synchronize()
                                        else:
                                            dst_decode_kvs[r][split_pos:fill_len].copy_(
                                                prefill_src_kv[split_pos:fill_len]
                                            )
                                    t_done = time.perf_counter()
                                    out[r] = (t_done, max(1e-6, t_done - td0))
                                return out

                            _, batch_wall_s, req_lats_ms, s_res, d_res = (
                                _run_barrier_timed_dual_branches(
                                    executor,
                                    admitted,
                                    fill_len,
                                    _storage_worker,
                                    _direct_worker,
                                    sync_after=(
                                        (lambda: torch.cuda.synchronize(device))
                                        if is_cuda
                                        else None
                                    ),
                                )
                            )

                            for r, _, sel_l2, sel_l3, split_pos in admitted:
                                _, s_svc = s_res[r]
                                _, d_svc = d_res[r]
                                if sel_l2 + sel_l3 > 0:
                                    selector.observe_storage_restore(
                                        sel_l2, sel_l3, s_svc
                                    )
                                if split_pos < fill_len:
                                    selector.observe_direct_transfer(
                                        fill_len - split_pos, d_svc
                                    )

                            # Warmup rep=0 is completely drained above; only record rep >= 1.
                            if rep > 0:
                                for r, _, sel_l2, sel_l3, _ in admitted:
                                    if not torch.equal(
                                        dst_decode_kvs[r][:fill_len],
                                        prefill_src_kv[:fill_len],
                                    ):
                                        integrity_verified = False
                                    total_verified_requests += 1
                                    sel_total = sel_l2 + sel_l3
                                    ratios.append(
                                        sel_total / avail_total
                                        if avail_total > 0
                                        else 0.0
                                    )
                                    if sel_total == 0:
                                        choices_count["direct"] += 1
                                    elif sel_total == avail_total:
                                        choices_count["full_storage"] += 1
                                    else:
                                        choices_count["split"] += 1
                                per_req_latencies_ms.extend(req_lats_ms)
                                batch_wall_s_list.append(batch_wall_s)
                                batch_bytes_list.append(batch_bytes)

                            for _, req, _, _, _ in admitted:
                                cache.unlock(req.lock)

                    if l1_holder is not None:
                        cache.unlock(l1_holder)

                    total_bytes_timed = sum(batch_bytes_list)
                    total_wall_s_timed = sum(batch_wall_s_list)
                    true_agg_gbps = (
                        total_bytes_timed / max(total_wall_s_timed, 1e-9) / 1e9
                    )
                    mean_batch_ms = statistics.mean(batch_wall_s_list) * 1000.0
                    mean_req_ms = statistics.mean(per_req_latencies_ms)
                    total_reqs_measured = max(1, len(per_req_latencies_ms))
                    cell_stats[policy] = {
                        "prefix_len": prefix_len,
                        "suffix_len": suffix_len,
                        "concurrency": conc,
                        "kv_bytes_per_token": cell_kv_bytes,
                        "policy": policy,
                        "batch_mean_ms": round(mean_batch_ms, 4),
                        "req_mean_ms": round(mean_req_ms, 4),
                        "req_p50_ms": round(_percentile(per_req_latencies_ms, 0.50), 4),
                        "req_p95_ms": round(_percentile(per_req_latencies_ms, 0.95), 4),
                        "agg_gbps": round(true_agg_gbps, 3),
                        "mean_storage_ratio": round(statistics.mean(ratios), 3),
                        "pct_direct": round(
                            100.0 * choices_count["direct"] / total_reqs_measured, 1
                        ),
                        "pct_split": round(
                            100.0 * choices_count["split"] / total_reqs_measured, 1
                        ),
                        "pct_full_storage": round(
                            100.0 * choices_count["full_storage"] / total_reqs_measured,
                            1,
                        ),
                    }

                direct_batch_ms = cell_stats["direct"]["batch_mean_ms"]
                full_batch_ms = cell_stats["full_storage"]["batch_mean_ms"]
                for policy in POLICIES:
                    row = cell_stats[policy]
                    row["speedup_vs_direct"] = round(
                        direct_batch_ms / max(row["batch_mean_ms"], 1e-9), 3
                    )
                    row["speedup_vs_full_storage"] = round(
                        full_batch_ms / max(row["batch_mean_ms"], 1e-9), 3
                    )
                    rows.append(row)

                # Release per-cell buffers before allocating the next cell.
                _probe_link = _storage_worker = _direct_worker = None
                buffers = None
                l3_storage_src_kv = None
                prefill_src_kv = None
                host_l2_src_kv = None
                dst_decode_kvs = None
                l2_stage_kvs = None
                gc.collect()
                if is_cuda:
                    torch.cuda.empty_cache()
    finally:
        executor.shutdown(wait=True)

    return {
        "mode": "measured_hardware_multi_request",
        "device": str(device),
        "target_kv_bytes_per_token": kv_bytes_per_token,
        "estimated_peak_vram_gib": round(peak_vram_bytes / GIB, 3),
        "estimated_peak_host_gib": round(peak_host_bytes / GIB, 3),
        "measured_l2_h2d_gbps": measured_probed_gbps["l2_h2d"],
        "measured_l3_staged_gbps": measured_probed_gbps["l3_staged"],
        "measured_direct_gbps": measured_probed_gbps["direct"],
        "kv_integrity_verified": integrity_verified,
        "verified_timed_requests": total_verified_requests,
        "rows": rows,
    }


# =============================================================================
# Suite B (mode="link_ratio_sweep"): Simulated Link-Ratio Sensitivity Sweep
# =============================================================================


def _simulate_regime_cell(
    *,
    regime: LinkRegime,
    policy: str,
    prefix_len: int,
    suffix_len: int,
    concurrency: int,
    num_requests: int,
    page_size: int,
    kv_bytes_per_token: int,
) -> dict[str, Any]:
    """Run real SGLang DecodeHiCachePreallocMixin admission over a simulated dual-link queue."""
    l1_len = page_size
    avail_total = max(0, prefix_len - l1_len)
    avail_l2 = (
        int(avail_total * regime.l2_fraction_of_prefix) // page_size
    ) * page_size
    avail_l3 = avail_total - avail_l2
    fill_len = prefix_len + suffix_len

    direct_tok_s = (regime.direct_gbps * 1e9) / kv_bytes_per_token
    l2_tok_s = (regime.l2_h2d_gbps * 1e9) / kv_bytes_per_token
    l3_tok_s = (regime.l3_storage_gbps * 1e9) / kv_bytes_per_token
    direct_oh_s = regime.direct_overhead_ms / 1000.0
    l2_oh_s = regime.l2_overhead_ms / 1000.0
    l3_oh_s = regime.l3_overhead_ms / 1000.0

    selector = DecodeKVSourceSelector(
        KVSourceCostConfig(
            direct_overhead_s=direct_oh_s,
            l2_overhead_s=l2_oh_s,
            l3_overhead_s=l3_oh_s,
            prefill_compute_tok_per_s=regime.prefill_tok_per_s,
            ewma_alpha=0.3,
        )
    )

    tokens = array("q", range(fill_len))
    cache, allocator, _, controller, prealloc_q, transfer_q = _build_radix_harness(
        page_size=page_size, max_tokens=fill_len, selector=selector
    )
    controller._rate_limited = regime.l3_rate_limited
    l1_holder = _seed_l1_l2_prefix(cache, allocator, tokens, l1_len, avail_l2)

    if avail_l3 > 0:
        cache.enable_storage = True
        cache.is_backuped = lambda node: True
        cache.get_last_hash_value = lambda node: "bench-hash"
        cache.query_storage_hit_length = lambda *args, **kwargs: (
            0 if controller.prefetch_rate_limited() else avail_l3
        )

    l3_free_at = 0.0
    l2_free_at = 0.0
    direct_free_at = 0.0
    prefill_free_at = 0.0
    now = 0.0

    inflight_heap: list[
        tuple[float, int, DecodeRequest, int, int, float, int, float]
    ] = []
    latencies_ms: list[float] = []
    storage_ratios: list[float] = []
    choices_count = {"direct": 0, "split": 0, "full_storage": 0}
    warmup_reqs = max(concurrency, 4)

    def _retire_finished(up_to_time: float) -> None:
        while inflight_heap and inflight_heap[0][0] <= up_to_time:
            (
                _,
                _,
                dr,
                s_l2,
                s_l3,
                dur_storage,
                d_toks,
                dur_direct,
            ) = heapq.heappop(inflight_heap)
            transfer_q.remove(dr)
            if s_l3 > 0:
                cache.ongoing_prefetch.pop(dr.req.cache_request_handle, None)
            cache.unlock(dr.req.lock)
            if s_l2 + s_l3 > 0:
                selector.observe_storage_restore(s_l2, s_l3, dur_storage)
            if d_toks > 0:
                dr.kv_receiver.kv_transfer_duration_s = dur_direct
                transfer_q._observe_direct_transfer_done(dr, fill_len)

    def _submit_one(idx: int) -> tuple[float, int, int, float]:
        nonlocal l3_free_at, l2_free_at, direct_free_at, prefill_free_at
        req = Req(
            rid=f"sim-{regime.name}-{policy}-{idx}",
            origin_input_text="",
            origin_input_ids=tokens,
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        req.kv.req_pool_idx = (idx % 32) + 1
        result = match_kv_cache(req, cache, req.origin_input_ids)
        req.lock = cache.lock(result.last_device_node)
        pm = prealloc_q._build_decode_prefix_match(req, result, align_size=page_size)
        sel_l2 = pm.l2_host_hit_length
        sel_l3 = pm.l3_storage_hit_length
        if sel_l3 > 0 and (
            sel_l3 < cache.prefetch_threshold or controller.prefetch_rate_limited()
        ):
            pm.l3_storage_hit_length = 0
            sel_l3 = 0
            if 0 < pm.l2_host_hit_length < cache.load_back_threshold:
                pm.l2_host_hit_length = 0
                sel_l2 = 0

        dr = DecodeRequest(
            req=req,
            kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Success),
            prefix_match=pm,
            hicache_restore_status=HiCacheRestoreResult.PENDING,
        )
        transfer_q.add(dr)
        if sel_l3 > 0:
            cache.ongoing_prefetch[req.cache_request_handle] = SimpleNamespace(
                prefetch_key=tokens[:sel_l3]
            )

        s_total = sel_l2 + sel_l3
        if s_total <= 0:
            t_storage_done = now
            storage_service_s = 0.0
        else:
            t_l3_done = now
            l3_service_s = 0.0
            if sel_l3 > 0:
                t_l3_start = max(now, l3_free_at)
                l3_service_s = l3_oh_s + sel_l3 / l3_tok_s
                t_l3_done = t_l3_start + l3_service_s
                l3_free_at = t_l3_done
            t_l2_start = max(now, t_l3_done, l2_free_at)
            l2_service_s = l2_oh_s + s_total / l2_tok_s
            t_storage_done = t_l2_start + l2_service_s
            l2_free_at = t_storage_done
            storage_service_s = max(1e-6, l3_service_s + l2_service_s)

        direct_prefix = max(0, avail_total - s_total)
        direct_tokens = direct_prefix + suffix_len
        t_prefill_start = max(now, prefill_free_at)
        t_prefill_done = t_prefill_start + suffix_len / regime.prefill_tok_per_s
        prefill_free_at = t_prefill_done

        if direct_tokens <= 0:
            t_direct_done = t_prefill_done
            direct_service_s = 0.0
        else:
            t_dir_cursor = max(now, direct_free_at)
            if direct_prefix > 0:
                t_dir_cursor = t_dir_cursor + direct_oh_s + direct_prefix / direct_tok_s
            if suffix_len > 0:
                t_suf_start = max(t_prefill_done, t_dir_cursor)
                oh = direct_oh_s if direct_prefix == 0 else 0.0
                t_dir_cursor = t_suf_start + oh + suffix_len / direct_tok_s
            t_direct_done = t_dir_cursor
            direct_free_at = t_direct_done
            direct_service_s = max(1e-6, direct_oh_s + direct_tokens / direct_tok_s)

        t_ready = max(t_storage_done, t_direct_done)
        kv_wait_ms = (t_ready - now) * 1000.0
        heapq.heappush(
            inflight_heap,
            (
                t_ready,
                idx,
                dr,
                sel_l2,
                sel_l3,
                storage_service_s,
                direct_tokens,
                direct_service_s,
            ),
        )
        return t_ready, sel_l2, sel_l3, kv_wait_ms

    with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override(policy):
        # Phase 1: Warmup requests (to calibrate EWMA) — completely drained before timing!
        for idx in range(warmup_reqs):
            while len(inflight_heap) >= concurrency:
                now = max(now, inflight_heap[0][0])
                _retire_finished(now)
            _submit_one(idx)

        # Drain warmup completely and reset virtual throughput clock to 0.0.
        if inflight_heap:
            final_warmup_t = max(item[0] for item in inflight_heap)
            _retire_finished(final_warmup_t + 1.0)
        now = 0.0
        l3_free_at = 0.0
        l2_free_at = 0.0
        direct_free_at = 0.0
        prefill_free_at = 0.0
        measure_end_t = 0.0

        # Phase 2: Timed steady-state requests from clean t = 0.0.
        for idx in range(warmup_reqs, warmup_reqs + num_requests):
            while len(inflight_heap) >= concurrency:
                now = max(now, inflight_heap[0][0])
                _retire_finished(now)
            t_ready, sel_l2, sel_l3, kv_wait_ms = _submit_one(idx)
            measure_end_t = max(measure_end_t, t_ready)
            latencies_ms.append(kv_wait_ms)
            s_total = sel_l2 + sel_l3
            storage_ratios.append(s_total / avail_total if avail_total > 0 else 0.0)
            if s_total == 0:
                choices_count["direct"] += 1
            elif s_total == avail_total:
                choices_count["full_storage"] += 1
            else:
                choices_count["split"] += 1

        if inflight_heap:
            final_t = max(item[0] for item in inflight_heap)
            _retire_finished(final_t + 1.0)

    if l1_holder is not None:
        cache.unlock(l1_holder)

    mean_ms = statistics.mean(latencies_ms)
    p50_ms = _percentile(latencies_ms, 0.50)
    p95_ms = _percentile(latencies_ms, 0.95)
    total_measured = max(1, len(latencies_ms))
    total_batch_bytes = total_measured * (avail_total + suffix_len) * kv_bytes_per_token
    batch_makespan_s = max(1e-9, measure_end_t)
    true_agg_gbps = (total_batch_bytes / batch_makespan_s) / 1e9

    return {
        "regime": regime.name,
        "prefix_len": prefix_len,
        "suffix_len": suffix_len,
        "concurrency": concurrency,
        "policy": policy,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "agg_gbps": round(true_agg_gbps, 2),
        "mean_storage_ratio": round(statistics.mean(storage_ratios), 3),
        "pct_direct": round(100.0 * choices_count["direct"] / total_measured, 1),
        "pct_split": round(100.0 * choices_count["split"] / total_measured, 1),
        "pct_full_storage": round(
            100.0 * choices_count["full_storage"] / total_measured, 1
        ),
        "selector_stats": selector.snapshot_stats(),
    }


def run_link_ratio_sensitivity_sweep(
    *,
    regime_names: list[str],
    prefix_lengths: list[int],
    suffix_lengths: list[int],
    concurrencies: list[int],
    num_requests: int,
    page_size: int,
    kv_bytes_per_token: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for rname in regime_names:
        regime = REGIMES[rname]
        for prefix_len in prefix_lengths:
            for suffix_len in suffix_lengths:
                for concurrency in concurrencies:
                    cell_rows: dict[str, dict[str, Any]] = {}
                    for policy in POLICIES:
                        cell_rows[policy] = _simulate_regime_cell(
                            regime=regime,
                            policy=policy,
                            prefix_len=prefix_len,
                            suffix_len=suffix_len,
                            concurrency=concurrency,
                            num_requests=num_requests,
                            page_size=page_size,
                            kv_bytes_per_token=kv_bytes_per_token,
                        )
                    direct_ms = cell_rows["direct"]["mean_ms"]
                    full_ms = cell_rows["full_storage"]["mean_ms"]
                    for policy in POLICIES:
                        row = cell_rows[policy]
                        row["speedup_vs_direct"] = round(
                            direct_ms / max(row["mean_ms"], 1e-9), 3
                        )
                        row["speedup_vs_full_storage"] = round(
                            full_ms / max(row["mean_ms"], 1e-9), 3
                        )
                        rows.append(row)
    return {
        "mode": "simulated_link_ratio_sweep",
        "kv_bytes_per_token": kv_bytes_per_token,
        "regimes": {
            name: msgspec.structs.asdict(REGIMES[name]) for name in regime_names
        },
        "rows": rows,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Multi-Source KV Transfer Source Selection Benchmark (#60553)")
    lines.append("")

    hw = report.get("measured_hardware")
    if hw is not None:
        lines.append(
            f"## Suite A: Measured Multi-Request Hardware Benchmark (`device={hw['device']}`, "
            f"`target_kv_bytes/tok={hw['target_kv_bytes_per_token']}`, "
            f"`peak_vram={hw['estimated_peak_vram_gib']} GiB`, "
            f"`peak_host={hw['estimated_peak_host_gib']} GiB`, "
            f"`L2 H2D={hw['measured_l2_h2d_gbps']} GB/s`, "
            f"`L3 Staged={hw['measured_l3_staged_gbps']} GB/s`, "
            f"`Direct={hw['measured_direct_gbps']} GB/s`, "
            f"`kv_integrity={hw['kv_integrity_verified']}` across {hw['verified_timed_requests']} timed reqs)"
        )
        lines.append("")
        lines.append(
            "| Prefix | Suffix | Conc | KV B/tok | Policy | Batch (ms) | Req Mean (ms) | Req p50 (ms) | Req p95 (ms) | Batch Agg BW (GB/s) | Ratio | D/S/F (%) | vs Direct | vs Full |"
        )
        lines.append(
            "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"
        )
        for r in hw["rows"]:
            dsf = f"{r['pct_direct']:.0f}/{r['pct_split']:.0f}/{r['pct_full_storage']:.0f}"
            lines.append(
                f"| {r['prefix_len']} | {r['suffix_len']} | {r['concurrency']} | {r['kv_bytes_per_token']} | `{r['policy']}` | "
                f"{r['batch_mean_ms']:.3f} | {r['req_mean_ms']:.3f} | {r['req_p50_ms']:.3f} | "
                f"{r['req_p95_ms']:.3f} | {r['agg_gbps']:.2f} | {r['mean_storage_ratio']:.2f} | "
                f"{dsf} | {r['speedup_vs_direct']:.2f}x | {r['speedup_vs_full_storage']:.2f}x |"
            )
        lines.append("")

    sweep = report.get("link_ratio_sensitivity_sweep")
    if sweep is not None:
        lines.append(
            "## Suite B: Simulated Link-Ratio Sensitivity Sweep (Analytical Queue Model + Real SGLang Admission)"
        )
        lines.append("")
        lines.append(
            "| Regime | Prefix | Suffix | Conc | Policy | Mean (ms) | p50 (ms) | p95 (ms) | Batch Agg BW (GB/s) | Ratio | D/S/F (%) | vs Direct | vs Full |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in sweep["rows"]:
            dsf = f"{r['pct_direct']:.0f}/{r['pct_split']:.0f}/{r['pct_full_storage']:.0f}"
            lines.append(
                f"| `{r['regime']}` | {r['prefix_len']} | {r['suffix_len']} | {r['concurrency']} | "
                f"`{r['policy']}` | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                f"{r['agg_gbps']:.2f} | {r['mean_storage_ratio']:.2f} | {dsf} | "
                f"{r['speedup_vs_direct']:.2f}x | {r['speedup_vs_full_storage']:.2f}x |"
            )
        lines.append("")

        auto_rows = [r for r in sweep["rows"] if r["policy"] == "auto"]
        split_rows = [r for r in sweep["rows"] if r["policy"] == "split"]
        if auto_rows:
            lines.append("## Summary (Simulated Link-Ratio Sweep)")
            lines.append("")
            lines.append(
                f"- `auto` mean speedup vs `direct`: "
                f"**{statistics.mean(r['speedup_vs_direct'] for r in auto_rows):.2f}x** "
                f"(max **{max(r['speedup_vs_direct'] for r in auto_rows):.2f}x**)"
            )
            lines.append(
                f"- `auto` mean speedup vs `full_storage`: "
                f"**{statistics.mean(r['speedup_vs_full_storage'] for r in auto_rows):.2f}x** "
                f"(max **{max(r['speedup_vs_full_storage'] for r in auto_rows):.2f}x**)"
            )
            lines.append(
                f"- `split` (fixed 50/50) mean speedup vs `direct`: "
                f"**{statistics.mean(r['speedup_vs_direct'] for r in split_rows):.2f}x**, "
                f"vs `full_storage`: "
                f"**{statistics.mean(r['speedup_vs_full_storage'] for r in split_rows):.2f}x**"
            )
            lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare direct, full_storage, split, and auto KV transfer across prefix lengths and loads."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device for real PyTorch KV tensor transfers.",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "measured", "link_ratio_sweep"),
        default="all",
        help="Benchmark suite to run: real measured hardware transfers, simulated link-ratio sweep, or both.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced matrix for fast local CPU/GPU verification.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=64,
        help="KV cache page size in tokens.",
    )
    parser.add_argument(
        "--kv-bytes-per-token",
        type=int,
        default=None,
        help="Target KV bytes per token for measured hardware benchmark (auto-capped to memory budget).",
    )
    parser.add_argument(
        "--max-vram-gib",
        type=float,
        default=DEFAULT_MAX_VRAM_GIB,
        help="Peak GPU VRAM budget in GiB for Suite A measured cells (default: 2.0 GiB, Colab T4 safe).",
    )
    parser.add_argument(
        "--max-host-gib",
        type=float,
        default=DEFAULT_MAX_HOST_GIB,
        help="Peak host RAM budget in GiB for Suite A measured cells (default: 2.0 GiB, Colab T4 safe).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save structured JSON benchmark results.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=None,
        help="Optional path to save Markdown comparison tables.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")

    if args.quick:
        hw_prefixes = [256, 1024, 4096]
        hw_concurrencies = [1, 4]
        hw_repeats = 2
        hw_kv_bytes = (
            args.kv_bytes_per_token
            if args.kv_bytes_per_token is not None
            else (DEFAULT_KV_BYTES_PER_TOKEN if device.type == "cuda" else 4096)
        )
        matrix_regimes = ["balanced", "storage_bottlenecked", "pd_link_bottlenecked"]
        matrix_prefixes = [256, 1024, 4096, 8192]
        matrix_suffixes = [32, 512]
        matrix_concurrencies = [1, 4, 16]
        matrix_requests = 16
    else:
        hw_prefixes = [256, 1024, 4096, 8192]
        hw_concurrencies = [1, 4, 8]
        hw_repeats = 4
        hw_kv_bytes = (
            args.kv_bytes_per_token
            if args.kv_bytes_per_token is not None
            else (DEFAULT_KV_BYTES_PER_TOKEN if device.type == "cuda" else 8192)
        )
        matrix_regimes = [
            "balanced",
            "l2_fast_dual",
            "storage_bottlenecked",
            "pd_link_bottlenecked",
        ]
        matrix_prefixes = [256, 1024, 4096, 8192]
        matrix_suffixes = [32, 512]
        matrix_concurrencies = [1, 4, 8, 16]
        matrix_requests = 24

    t_start = time.perf_counter()
    hw_result = None
    sweep_result = None
    if args.mode in ("all", "measured"):
        hw_result = run_measured_hardware_benchmark(
            device=device,
            prefix_lengths=hw_prefixes,
            concurrencies=hw_concurrencies,
            suffix_len=32,
            page_size=args.page_size,
            kv_bytes_per_token=hw_kv_bytes,
            repeats=hw_repeats,
            max_vram_gib=args.max_vram_gib,
            max_host_gib=args.max_host_gib,
        )
    if args.mode in ("all", "link_ratio_sweep"):
        sweep_result = run_link_ratio_sensitivity_sweep(
            regime_names=matrix_regimes,
            prefix_lengths=matrix_prefixes,
            suffix_lengths=matrix_suffixes,
            concurrencies=matrix_concurrencies,
            num_requests=matrix_requests,
            page_size=args.page_size,
            kv_bytes_per_token=DEFAULT_KV_BYTES_PER_TOKEN,
        )
    elapsed_total_s = time.perf_counter() - t_start

    report: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "mode": args.mode,
            "quick": args.quick,
            "page_size": args.page_size,
            "elapsed_total_s": round(elapsed_total_s, 3),
        },
    }
    if hw_result is not None:
        report["measured_hardware"] = hw_result
    if sweep_result is not None:
        report["link_ratio_sensitivity_sweep"] = sweep_result

    md = format_markdown_report(report)
    print(md)
    print(f"Completed in {elapsed_total_s:.2f}s (device={device}, mode={args.mode}).")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if args.output_md:
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(md + "\n")

    return report


if __name__ == "__main__":
    main()
