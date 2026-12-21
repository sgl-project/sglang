"""NVFP4 DSA main-cache gather/dequantization.

The persistent cache stores each token's 576-element MLA row as TensorRT-LLM's
default NVFP4 MLA row (layout: nvfp4_mla_row360_layout; 360 content bytes at a
368- or 360-byte row stride): E2M1 nope groups, RoPE groups with a main and a
residual E2M1 term, and one E4M3 scale per term. TRTLLM-GEN sparse MLA consumes
FP8, so the generation path uses a persistent CUDA kernel adapted from
TensorRT-LLM to gather and convert selected rows into a compact FP8 cache. The
context path deduplicates the selected slots first, then gathers each distinct
row once with the same kernel; with a device-side compaction it takes the
distinct-row count from the device, so the path has no host sync. Every reader
dequantizes with nvfp4_mla_row360_dequant.cuh (TensorRT-LLM's numerics), so a
stored row reads back identically everywhere.

SGLANG_DSA_P_RECORDS pools hold 352-byte "nvfp4.fp8rope" records instead (D's
format: E2M1 NoPE with block-16 E4M3 scales, unscaled E4M3 RoPE, no global
scale). The gathers pick the reader by the pool's row width: 352 selects
nvfp4_fp8rope_gather.cuh (D's SM107 converter, so P reads the bytes D reads;
the global scale argument is ignored), any other width the row kernel.

Proof-only shadow (rows only; skipped for records): SGLANG_NVFP4_MLA_CLITE_SHADOW=N checks the first N eager
gathers of batches with at least SGLANG_NVFP4_MLA_CLITE_SHADOW_MIN_CTX (default
100,000) context tokens against the H28 path (nonzero compaction, 324-byte rows).
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa import nvfp4_mla_row360_layout as row360

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)
_logged_gather_paths: set[str] = set()
# Workaround for flashinfer-ai/flashinfer#6484: TRTLLM-GEN sparse MLA reads ~256 rows
# from its cache start whatever the cache size (B200); doubled, as SM10.7 is unmeasured.
_TRTLLM_GEN_MIN_KV_ROWS = 512
# 352 B "nvfp4.fp8rope" record (layout: nvfp4_fp8rope_gather.cuh); same value as nvfp4_fp8rope_kwriter.RECORD_BYTES.
RECORD_ROW_STRIDE = 352


def _log_gather_path_once(path: str) -> None:
    if path not in _logged_gather_paths:
        _logged_gather_paths.add(path)
        logger.info("NVFP4 DSA KV cache: %s gather of packed rows", path)


def _records_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_DSA_P_RECORDS.get()


def _is_records(kv_cache: torch.Tensor) -> bool:
    return kv_cache.shape[-1] == RECORD_ROW_STRIDE


def nvfp4_mla_row_bytes(head_dim: int, records: bool | None = None) -> int:
    """Row stride of the pool's packed rows: 352 for records (``records`` None: SGLANG_DSA_P_RECORDS),
    else 360 content bytes at stride 368 or 360."""
    if head_dim != row360.HEAD_DIM:
        raise ValueError(
            f"the NVFP4 MLA row needs head_dim {row360.HEAD_DIM}, got {head_dim}"
        )
    if records if records is not None else _records_enabled():
        return RECORD_ROW_STRIDE
    return row360.row_stride()


def _check_packed_rows(kv_cache: torch.Tensor, head_dim: int) -> None:
    if (
        head_dim != row360.HEAD_DIM
        or kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 3
        or kv_cache.shape[1] != 1
        or kv_cache.shape[2] not in (*row360.SUPPORTED_ROW_STRIDES, RECORD_ROW_STRIDE)
        or not kv_cache.is_contiguous()
    ):
        raise ValueError(
            f"expected contiguous NVFP4 MLA rows [slots, 1, {(*row360.SUPPORTED_ROW_STRIDES, RECORD_ROW_STRIDE)}] "
            f"uint8 for head_dim {row360.HEAD_DIM}, got shape={tuple(kv_cache.shape)} "
            f"dtype={kv_cache.dtype} head_dim={head_dim}"
        )


@cache_once
def _jit_nvfp4_mla_gather_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("NVFP4 MLA CUDA gather requires SM10x")
    return load_jit(
        "nvfp4_mla_cache_gather_row360_sm10x",
        cuda_files=["dsa/nvfp4_mla_cache_gather.cuh"],
        cuda_wrappers=[
            ("gather", "nvfp4_mla::GatherKernel::run"),
            ("gather_counted", "nvfp4_mla::GatherKernel::run_counted"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


@cache_once
def _jit_nvfp4_fp8rope_gather_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("nvfp4.fp8rope record CUDA gather requires SM10x")
    return load_jit(
        "nvfp4_fp8rope_gather_sm10x",
        cuda_files=["dsa/nvfp4_fp8rope_gather.cuh"],
        cuda_wrappers=[
            ("gather", "nvfp4_fp8rope_gather::GatherKernel::run"),
            ("gather_counted", "nvfp4_fp8rope_gather::GatherKernel::run_counted"),
            ("gather_paged", "nvfp4_fp8rope_gather::PagedGatherKernel::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def _cuda_gather_module(records: bool = False) -> Module:
    """The JIT gather (records: the 352 B record reader). Neither the JIT nor a
    cold build may run inside CUDA Graph capture; neither format has a portable
    fallback (its writer is JIT too)."""
    try:
        return (
            _jit_nvfp4_fp8rope_gather_module()
            if records
            else _jit_nvfp4_mla_gather_module()
        )
    except Exception as error:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "The NVFP4 MLA CUDA gather failed to build during CUDA Graph "
                "capture; call preload_nvfp4_mla_gather before capturing."
            ) from error
        raise


def device_compaction_available(head_dim: int) -> bool:
    """Whether the context gather can take a device-side distinct-row count."""
    return head_dim == row360.HEAD_DIM


def preload_nvfp4_mla_gather(device: torch.device, head_dim: int) -> None:
    """Build the generation gather before CUDA Graph capture (and the record
    gather when SGLANG_DSA_P_RECORDS is on: callers do not pass the row width)."""
    del device
    if head_dim != row360.HEAD_DIM:
        raise ValueError(
            f"the NVFP4 MLA row needs head_dim {row360.HEAD_DIM}, got {head_dim}"
        )
    _cuda_gather_module()
    _log_gather_path_once("CUDA")
    if _records_enabled():
        _cuda_gather_module(records=True)
        _log_gather_path_once("CUDA records")
        if _shadow_calls_left() > 0:
            logger.warning("%s is row-only; it skips record (352 B) pools", _SHADOW_ENV)


def gather_records_paged(
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> torch.Tensor:
    """FP8 rows ``output[:n]`` ([>= n, (1,) 576]) from the 352 B records of slots ``indices``
    (nvfp4_mla_row360.gather_dequant semantics; no global scale)."""
    rows = kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _cuda_gather_module(records=True).gather_paged(
        rows,
        indices.reshape(-1),
        output.view(output.shape[0], row360.HEAD_DIM),
        page_size,
        page_stride_bytes,
    )
    return output


def gather_dequant_nvfp4_mla_cache_generation(
    kv_cache: torch.Tensor,
    physical_indices: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    head_dim: int,
    page_size: int,
    output: torch.Tensor | None = None,
    compact_indices: torch.Tensor | None = None,
    seq_lens_cpu: torch.Tensor | None = None,
    shadow: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather/dequantize generation rows without cross-query deduplication.

    ``output`` and ``compact_indices`` allow the attention backend to reuse
    stable scratch allocations across layers and CUDA Graph replays. The CUDA
    implementation is the optimized persistent, asynchronously prefetched
    TensorRT-LLM algorithm. Record pools (row width 352) ignore ``global_scale``.
    """
    if physical_indices.ndim != 2 or physical_indices.dtype != torch.int32:
        raise ValueError("physical_indices must be contiguous int32 [rows, topk]")
    physical_indices = physical_indices.contiguous()
    _check_packed_rows(kv_cache, head_dim)
    total_rows = physical_indices.numel()
    if total_rows > torch.iinfo(torch.int32).max:
        raise ValueError("NVFP4 MLA gather exceeds int32 compact indexing")
    padded_rows = ((total_rows + page_size - 1) // page_size) * page_size
    if output is None:
        output = torch.empty(
            (max(padded_rows, _TRTLLM_GEN_MIN_KV_ROWS), 1, head_dim),
            dtype=torch.float8_e4m3fn,
            device=kv_cache.device,
        )[:padded_rows]
    else:
        if (
            output.dtype != torch.float8_e4m3fn
            or output.device != kv_cache.device
            or output.ndim != 3
            or output.shape[0] < padded_rows
            or output.shape[1:] != (1, head_dim)
        ):
            raise ValueError("output scratch has incompatible shape, dtype, or device")
        output = output[:padded_rows]
    if compact_indices is None:
        compact_indices = torch.empty_like(physical_indices, dtype=torch.int32)
    else:
        if (
            compact_indices.dtype != torch.int32
            or compact_indices.device != physical_indices.device
            or compact_indices.numel() < total_rows
        ):
            raise ValueError(
                "compact_indices scratch has incompatible dtype or capacity"
            )
        compact_indices = compact_indices.reshape(-1)[:total_rows].view_as(
            physical_indices
        )

    compact_kv = output.view(padded_rows // page_size, 1, page_size, head_dim)
    if total_rows == 0:
        return compact_kv, compact_indices

    if _is_records(kv_cache):
        _cuda_gather_module(records=True).gather(
            kv_cache, physical_indices, output, compact_indices
        )
        _log_gather_path_once("CUDA records")
        return compact_kv, compact_indices
    _cuda_gather_module().gather(
        kv_cache,
        physical_indices,
        output,
        compact_indices,
        global_scale,
    )
    _log_gather_path_once("CUDA")
    ctx = _shadow_context_tokens(seq_lens_cpu) if shadow else None
    if ctx is not None and not torch.cuda.is_current_stream_capturing():
        _shadow_generation(
            kv_cache, physical_indices, global_scale, output, compact_indices, ctx
        )
    return compact_kv, compact_indices


def gather_dequant_nvfp4_mla_cache(
    kv_cache: torch.Tensor,
    physical_indices: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    head_dim: int,
    page_size: int,
    compaction: tuple[torch.Tensor, ...] | None = None,
    seq_lens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the distinct selected NVFP4 rows into a compact FP8 paged cache.

    Args:
        kv_cache: ``[num_slots, 1, row_stride]`` packed rows (row stride 368 or 360),
            or 352 B nvfp4.fp8rope records.
        physical_indices: ``[num_queries, topk]`` physical token slots; ``-1``
            marks padding.
        global_scale: one FP32 dequantization scale for this layer (ignored for records).
        head_dim: logical MLA row width (576).
        page_size: tokens per TRTLLM-GEN KV page (normally 64).
        compaction: ``compact_selected_slots(physical_indices)`` or
            ``compact_selected_slots_device(...)`` when the caller already has
            it, e.g. from a layer sharing these top-k indices.
        seq_lens_cpu: the batch's host sequence lengths; only the proof-only
            shadow reads them (to pick real long-context batches).

    Returns:
        ``compact_kv`` with shape ``[num_pages, 1, page_size, head_dim]`` and
        dtype FP8 E4M3, plus remapped ``compact_indices`` with the same shape as
        ``physical_indices`` and dtype int32.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "The basic NVFP4 DSA gather uses dynamic eager allocations and cannot "
            "run during CUDA Graph capture yet."
        )
    if physical_indices.ndim != 2:
        raise ValueError(
            f"physical_indices must be 2-D, got shape={tuple(physical_indices.shape)}"
        )
    _check_packed_rows(kv_cache, head_dim)
    if compaction is not None and len(compaction) == 3:
        result = _gather_counted_rows(
            kv_cache, compaction, global_scale, head_dim=head_dim, page_size=page_size
        )
    else:
        _log_gather_path_once("context")
        compaction = (
            compaction
            if compaction is not None
            else compact_selected_slots(physical_indices, num_slots=kv_cache.shape[0])
        )
        unique_slots, compact_indices = compaction
        if unique_slots.numel() == 0:
            compact_rows = torch.zeros(
                (max(page_size, _TRTLLM_GEN_MIN_KV_ROWS), 1, head_dim),
                dtype=torch.float8_e4m3fn,
                device=kv_cache.device,
            )[:page_size]
            return compact_rows.view(1, 1, page_size, head_dim), compact_indices

        # Row i of the output is distinct slot i, the rank compact_indices refer to.
        compact_kv, _ = gather_dequant_nvfp4_mla_cache_generation(
            kv_cache,
            unique_slots.to(torch.int32).view(1, -1),
            global_scale,
            head_dim=head_dim,
            page_size=page_size,
            shadow=False,
        )
        result = compact_kv, compact_indices
    ctx = None if _is_records(kv_cache) else _shadow_context_tokens(seq_lens_cpu)
    if ctx is not None:
        _shadow_context(
            kv_cache, physical_indices, global_scale, compaction, result[0], ctx
        )
    return result


def _gather_counted_rows(
    kv_cache: torch.Tensor,
    compaction: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    global_scale: torch.Tensor,
    *,
    head_dim: int,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize the first count[0] (device) rows of a capacity-sized distinct-slot list.

    Row i is distinct slot i, as in the host-synchronised path; rows past the
    count are never written and never referenced by the remapped indices.
    """
    unique_slots, compact_indices, count = compaction
    capacity = unique_slots.numel()
    padded_rows = ((capacity + page_size - 1) // page_size) * page_size
    output = torch.empty(
        (max(padded_rows, _TRTLLM_GEN_MIN_KV_ROWS), 1, head_dim),
        dtype=torch.float8_e4m3fn,
        device=kv_cache.device,
    )[:padded_rows]
    rows = unique_slots.view(1, -1)
    if _is_records(kv_cache):
        _cuda_gather_module(records=True).gather_counted(
            kv_cache, rows, output, torch.empty_like(rows), count
        )
        _log_gather_path_once("context-device records")
    else:
        _cuda_gather_module().gather_counted(
            kv_cache, rows, output, torch.empty_like(rows), global_scale, count
        )
        _log_gather_path_once("context-device")
    return output.view(
        padded_rows // page_size, 1, page_size, head_dim
    ), compact_indices


@triton.jit
def _scatter_marked_slots_kernel(
    marks_ptr, inclusive_ptr, unique_ptr, num_slots, capacity, BLOCK: tl.constexpr
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_pool = slot < num_slots
    marked = tl.load(marks_ptr + slot, mask=in_pool, other=0) != 0
    rank = tl.load(inclusive_ptr + slot, mask=in_pool, other=0) - 1
    tl.store(unique_ptr + rank, slot, mask=in_pool & marked & (rank < capacity))


# SGLANG_NVFP4_FUSED_SLOT_COMPACTION: 0 (default) | 1 fused kernels (same outputs) | shadow (serve the stock path, compare the fused one)
_FUSED_SLOT_COMPACTION = os.environ.get("SGLANG_NVFP4_FUSED_SLOT_COMPACTION", "0")
_FUSED_SLOT_STATS = {"calls": 0, "bad": 0}
_fused_slot_failed = False
# SGLANG_NVFP4_COMPACT_DUMP=<dir>: micro-only one-shot dump of the compaction input (N-th full 16k-chunk call on one device)
_COMPACT_DUMP_DIR = os.environ.get("SGLANG_NVFP4_COMPACT_DUMP", "")
_compact_dump_state = {"calls": 0, "done": False}


def _shadow_tag() -> str:
    import time

    d = torch.distributed
    return "pid=%d rank=%d t=%.3f" % (
        os.getpid(),
        d.get_rank() if d.is_available() and d.is_initialized() else -1,
        time.time(),
    )


def _maybe_dump_compact_input(
    physical_indices: torch.Tensor, num_slots: int, capacity: int
) -> None:
    if _compact_dump_state["done"] or physical_indices.numel() < 16384 * 2048:
        return
    device = torch.cuda.current_device()
    if device != int(os.environ.get("SGLANG_NVFP4_COMPACT_DUMP_DEVICE", "0")):
        return
    _compact_dump_state["calls"] += 1
    n = _compact_dump_state["calls"]
    if n != int(os.environ.get("SGLANG_NVFP4_COMPACT_DUMP_SKIP", "40")):
        return
    _compact_dump_state["done"] = True
    try:
        path = f"{_COMPACT_DUMP_DIR}/compact_in_dev{device}_{os.getpid()}_{n}.pt"
        torch.save(
            {
                "physical_indices": physical_indices.detach().cpu(),
                "num_slots": num_slots,
                "capacity": capacity,
                "shape": tuple(physical_indices.shape),
                "dtype": str(physical_indices.dtype),
                "call_idx": n,
            },
            path,
        )
        logger.info(
            "[nvfp4_compact_dump] wrote %s numel=%d num_slots=%d",
            path,
            physical_indices.numel(),
            num_slots,
        )
    except Exception as e:  # micro-only diagnostic: never take the rank down
        logger.warning("[nvfp4_compact_dump] failed: %r", e)


def compact_selected_slots_device(
    physical_indices: torch.Tensor, *, num_slots: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """compact_selected_slots_device, optionally through the fused kernels (slot_compact.py); outputs identical."""
    global _fused_slot_failed
    if _COMPACT_DUMP_DIR:
        _maybe_dump_compact_input(physical_indices, num_slots, capacity)
    mode = _FUSED_SLOT_COMPACTION
    if mode == "0" or _fused_slot_failed:
        return _compact_selected_slots_device_stock(
            physical_indices, num_slots=num_slots, capacity=capacity
        )
    try:
        from sglang.kernels.ops.attention.dsa.slot_compact import (
            compact_selected_slots_device_fused,
            fused_slot_compaction_applies,
        )

        if not fused_slot_compaction_applies(physical_indices):
            return _compact_selected_slots_device_stock(
                physical_indices, num_slots=num_slots, capacity=capacity
            )
        fused = compact_selected_slots_device_fused(
            physical_indices, num_slots=num_slots, capacity=capacity
        )
    except (
        Exception
    ) as e:  # build failure: fall back for the life of the process (eager prefill only)
        _fused_slot_failed = True
        logger.warning(
            "The fused NVFP4 slot compaction is disabled; falling back to the stock path: %r",
            e,
        )
        return _compact_selected_slots_device_stock(
            physical_indices, num_slots=num_slots, capacity=capacity
        )
    if mode != "shadow":
        return fused
    stock = _compact_selected_slots_device_stock(
        physical_indices, num_slots=num_slots, capacity=capacity
    )
    count = int(stock[2].item())
    ok = (
        int(fused[2].item()) == count
        and torch.equal(stock[0][:count], fused[0][:count])
        and torch.equal(stock[1], fused[1])
    )
    stats = _FUSED_SLOT_STATS
    stats["calls"] += 1
    stats["bad"] += 0 if ok else 1
    if not ok or stats["calls"] % 50 == 1:
        logger.info(
            "[nvfp4_compact shadow] %s numel=%d distinct=%d equal=%s calls=%d bad=%d",
            _shadow_tag(),
            physical_indices.numel(),
            count,
            ok,
            stats["calls"],
            stats["bad"],
        )
    return stock


def _compact_selected_slots_device_stock(
    physical_indices: torch.Tensor, *, num_slots: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """compact_selected_slots without a host round trip.

    Same marks (padding marks slot 0) and ranks, from a device prefix sum
    instead of nonzero(): the distinct slots land, ascending, in a list of the
    host-known ``capacity`` (>= the distinct count) with the count left on the
    device for the gather. ``compact_indices`` is identical to the synced path.
    """
    flat = physical_indices.reshape(-1)
    valid = flat >= 0
    slots = torch.where(valid, flat, 0).long()
    marks = torch.zeros(num_slots, dtype=torch.int32, device=flat.device)
    marks.index_fill_(0, slots, 1)
    inclusive = torch.cumsum(marks, 0, dtype=torch.int32)
    unique_slots = torch.empty(capacity, dtype=torch.int32, device=flat.device)
    block = 1024
    _scatter_marked_slots_kernel[(triton.cdiv(num_slots, block),)](
        marks, inclusive, unique_slots, num_slots, capacity, BLOCK=block
    )
    compact_indices = torch.where(valid, inclusive[slots] - 1, -1).to(torch.int32)
    return unique_slots, compact_indices.view_as(physical_indices), inclusive[-1:]


def compact_selected_slots(
    physical_indices: torch.Tensor, *, num_slots: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted distinct valid slots, and each index remapped to its position there.

    A slot map over the pool replaces sorting all ``num_queries * topk``
    entries; padding entries mark slot 0, which only adds one unread row.
    """
    flat = physical_indices.reshape(-1)
    valid = flat >= 0
    slots = torch.where(valid, flat, 0).long()
    slot_map = torch.zeros(num_slots, dtype=torch.int32, device=flat.device)
    slot_map.index_fill_(0, slots, 1)
    unique_slots = slot_map.nonzero().squeeze(1)
    slot_map[unique_slots] = torch.arange(
        unique_slots.numel(), dtype=torch.int32, device=flat.device
    )
    compact_indices = torch.where(valid, slot_map[slots], -1).to(torch.int32)
    return unique_slots, compact_indices.view_as(physical_indices)


@triton.jit
def _logical_context_plan_kernel(
    page_table_ptr, ctx_ptr, off_ptr, logical_ptr, slots_ptr, width, BLOCK: tl.constexpr
):
    req = tl.program_id(0)
    pos = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = pos < width
    ctx = tl.load(ctx_ptr + req)
    off = tl.load(off_ptr + req)
    tl.store(logical_ptr + req * width + pos, off + pos, mask=in_row)
    live = in_row & (pos < ctx)
    slot = tl.load(page_table_ptr + req * width + pos, mask=live, other=0)
    tl.store(slots_ptr + off + pos, slot, mask=live)


def logical_context_plan(
    page_table: torch.Tensor, ctx_lens: torch.Tensor, total_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row plan of the logical-identity context gather (SGLANG_DSA_P_LOGICAL_GATHER).

    Request r's whole context lands in scratch rows [off_r, off_r + ctx_r), in
    logical order (off = exclusive prefix sum of ``ctx_lens``; ``total_rows`` is
    their host-known sum). Returns ``logical`` [bs, W] (off_r + position: the
    prefill index transform's page table, so a pick's compact index is its row
    and holes stay -1) and ``slots`` [total_rows] (row -> physical slot).
    """
    page_table = page_table.to(torch.int32).contiguous()
    bs, width = page_table.shape
    ctx = ctx_lens.to(torch.int32)
    off = torch.cumsum(ctx, 0, dtype=torch.int32) - ctx
    logical = torch.empty_like(page_table)
    slots = torch.empty(total_rows, dtype=torch.int32, device=page_table.device)
    block = 1024
    _logical_context_plan_kernel[(bs, triton.cdiv(width, block))](
        page_table, ctx, off, logical, slots, width, BLOCK=block
    )
    return logical, slots


# ---- Proof-only shadow of the H28 path (off unless SGLANG_NVFP4_MLA_CLITE_SHADOW > 0) ----
# Only gathers of batches with >= SGLANG_NVFP4_MLA_CLITE_SHADOW_MIN_CTX context tokens (sum of the
# host seq_lens; default 100,000) count, so warmup / autotune forwards are skipped.
# Each shadowed gather re-stages the same rows through the H28 path in the same forward:
# the nonzero compaction of the same top-k, and the H28 324-byte gather over 324-byte rows
# packed from the device rows by the host-tier pack kernel (same nope and RoPE-main bytes,
# so no second pool), plus the core's own gather of the same slots as the exact reference.
_SHADOW_ENV = "SGLANG_NVFP4_MLA_CLITE_SHADOW"
_SHADOW_MIN_CTX_ENV = "SGLANG_NVFP4_MLA_CLITE_SHADOW_MIN_CTX"
_SHADOW_GATE_KEYS = (
    "path_mismatch",
    "count_mismatch",
    "capacity_overflow",
    "slot_mismatch",
    "remap_mismatch",
    "compact_mismatch",
    "nope_mismatch",
    "core_mismatch",
    "rope_main_mismatch",
    "rope_residual_mismatch",
)
_SHADOW_ROW_KEYS = (
    "nope_mismatch",
    "core_mismatch",
    "rope_main_mismatch",
    "rope_residual_mismatch",
    "rope_changed",
    "fma_split",
    "fma_unfused",
    "fma_main",
    "fma_residual",
    "host_rows",
)
_SHADOW_CHUNK_ROWS = 1 << 16
_shadow_remaining: int | None = None
_shadow_calls = 0
_shadow_totals: dict[str, int] = {}
_shadow_coverage = {"max_ctx": 0, "max_rows": 0, "host_gathers": 0}
_shadow_layer_ids: dict[int, int] = {}
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _shadow_calls_left() -> int:
    global _shadow_remaining
    if _shadow_remaining is None:
        _shadow_remaining = int(os.environ.get(_SHADOW_ENV, "0"))
    return _shadow_remaining


def _shadow_context_tokens(seq_lens_cpu: torch.Tensor | None) -> int | None:
    """The batch's context tokens if this gather is to be shadowed, else None (host-only)."""
    if _shadow_calls_left() <= 0 or seq_lens_cpu is None:
        return None
    ctx = int(seq_lens_cpu.sum())
    return ctx if ctx >= int(os.environ.get(_SHADOW_MIN_CTX_ENV, "100000")) else None


def register_nvfp4_mla_layers(buffers: list[torch.Tensor], start_layer: int) -> None:
    """Name each layer's rows in the shadow log (only while the shadow is on)."""
    if _shadow_calls_left() > 0:
        for i, buffer in enumerate(buffers):
            _shadow_layer_ids[buffer.data_ptr()] = start_layer + i


@cache_once
def _jit_h28_gather_module() -> Module:
    # The H28 324-byte gather, unchanged but for its namespace; shadow use only.
    return load_jit(
        "nvfp4_mla_cache_gather_h28_shadow_sm10x",
        cuda_files=["dsa/nvfp4_mla_cache_gather_h28.cuh"],
        cuda_wrappers=[("gather", "nvfp4_mla_h28::GatherKernel::run")],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def _nibbles(packed: torch.Tensor) -> torch.Tensor:
    """[n, k] E2M1 pairs -> [n, 2k] codes, element 2i from the low nibble."""
    packed = packed.long()
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)


def _e4m3_values(codes: torch.Tensor) -> torch.Tensor:
    return codes.contiguous().view(torch.float8_e4m3fn).float()


def _to_e4m3_bytes(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def shadow_counts(
    new_rows: torch.Tensor,
    old_rows: torch.Tensor,
    core_rows: torch.Tensor,
    device_rows: torch.Tensor,
    host_rows: torch.Tensor,
    global_scale: torch.Tensor,
) -> dict[str, int]:
    """Bitwise comparison of the staged rows of the same slots.

    new_rows / old_rows / core_rows: [v, 576] uint8 FP8 rows staged by the merged
    gather (device rows), the H28 gather (324-byte rows) and the core gather
    (device rows); device_rows: [v, stride] the device rows; host_rows: [v, 324]
    the same rows packed to the host form (the H28 gather's input).
    Gate (all 0): nope bytes new == H28; all bytes new == core; H28 RoPE ==
    e4m3(main term) decoded from the 324-byte row; new RoPE == e4m3(main term +
    residual term) (main from the 324-byte row, residual from the device row; the
    two FMA contractions of the sum are also accepted and counted, fma_*).
    """
    rope = row360.HEAD_DIM - row360.RESIDUAL_DIM
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=new_rows.device)
    g = global_scale.reshape(()).float()
    res_data = [
        row360.residual_res_data_offset(r) for r in range(row360.RESIDUAL_GROUPS)
    ]
    res_scales = [
        row360.residual_res_scale_offset(r) for r in range(row360.RESIDUAL_GROUPS)
    ]
    main = lut[
        _nibbles(host_rows[:, row360.HOST_ROPE_MAIN_OFFSET : row360.HOST_SCALE_OFFSET])
    ]
    main_combined = (
        _e4m3_values(
            host_rows[:, row360.HOST_ROPE_SCALE_OFFSET : row360.HOST_ROW_BYTES]
        )
        * g
    ).repeat_interleave(16, dim=1)
    residual = lut[
        _nibbles(torch.cat([device_rows[:, o : o + 8] for o in res_data], dim=1))
    ]
    residual_combined = (
        _e4m3_values(device_rows[:, res_scales]) * g
    ).repeat_interleave(16, dim=1)
    main_term = main * main_combined
    residual_term = residual * residual_combined
    unfused = _to_e4m3_bytes(main_term + residual_term)
    # An E2M1 value times an FP32 scale is exact in FP64, so these are single roundings.
    fma_main = _to_e4m3_bytes(
        (main.double() * main_combined.double() + residual_term.double()).float()
    )
    fma_residual = _to_e4m3_bytes(
        (residual.double() * residual_combined.double() + main_term.double()).float()
    )
    new_rope, old_rope = new_rows[:, rope:], old_rows[:, rope:]
    # Host-loaded rows: RoPE residual scales 0 but main scales set (the writer stores both >= 2^-9).
    rope_main_scales = [
        row360.residual_main_scale_offset(r) for r in range(row360.RESIDUAL_GROUPS)
    ]
    host_loaded = (device_rows[:, res_scales] == 0).all(dim=1) & (
        device_rows[:, rope_main_scales] != 0
    ).any(dim=1)
    split = (unfused != fma_main) | (unfused != fma_residual)
    return {
        "nope_mismatch": int((new_rows[:, :rope] != old_rows[:, :rope]).sum()),
        "core_mismatch": int((new_rows != core_rows).sum()),
        "rope_main_mismatch": int((old_rope != _to_e4m3_bytes(main_term)).sum()),
        "rope_residual_mismatch": int(
            (
                (new_rope != unfused)
                & (new_rope != fma_main)
                & (new_rope != fma_residual)
            ).sum()
        ),
        "rope_changed": int((new_rope != old_rope).sum()),
        "fma_split": int(split.sum()),
        "fma_unfused": int((split & (new_rope == unfused)).sum()),
        "fma_main": int((split & (new_rope == fma_main)).sum()),
        "fma_residual": int((split & (new_rope == fma_residual)).sum()),
        "host_rows": int(host_loaded.sum()),
    }


def _shadow_rows(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    new_rows: torch.Tensor,
    global_scale: torch.Tensor,
) -> dict[str, int]:
    """shadow_counts for staged rows ``new_rows`` [v, 576] uint8 of pool slots ``slots`` [v]."""
    from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import (
        gather_dequant,
        pack_layers,
    )

    device = kv_cache.device
    num_slots, stride = kv_cache.shape[0], kv_cache.shape[2]
    pool = kv_cache.view(num_slots, stride)
    layer_ptrs = torch.tensor([kv_cache.data_ptr()], dtype=torch.int64, device=device)
    totals = dict.fromkeys(_SHADOW_ROW_KEYS, 0)
    for start in range(0, slots.numel(), _SHADOW_CHUNK_ROWS):
        chunk = slots[start : start + _SHADOW_CHUNK_ROWS].to(torch.int32)
        n = chunk.numel()
        stage = torch.empty(
            (n, 1, 1, row360.HOST_ROW_BYTES), dtype=torch.uint8, device=device
        )
        pack_layers(layer_ptrs, chunk, stage, stride)
        host = stage.view(n, row360.HOST_ROW_BYTES)
        old = torch.empty(
            (n, 1, row360.HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        _jit_h28_gather_module().gather(
            host.view(n, 1, row360.HOST_ROW_BYTES),
            torch.arange(n, dtype=torch.int32, device=device).view(1, n),
            old,
            torch.empty((1, n), dtype=torch.int32, device=device),
            global_scale,
        )
        core = torch.empty(
            (n, row360.HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        gather_dequant(kv_cache, chunk, global_scale, core)
        counts = shadow_counts(
            new_rows[start : start + n],
            old.view(n, row360.HEAD_DIM).view(torch.uint8),
            core.view(torch.uint8),
            pool[chunk.long()],
            host,
            global_scale,
        )
        for key, value in counts.items():
            totals[key] += value
    return totals


def _shadow_context(
    kv_cache: torch.Tensor,
    physical_indices: torch.Tensor,
    global_scale: torch.Tensor,
    compaction: tuple[torch.Tensor, ...],
    compact_kv: torch.Tensor,
    ctx: int,
) -> None:
    """(a) nonzero compaction + H28 324-byte gather vs (b) this gather's compaction + rows."""
    slots, remap = compact_selected_slots(physical_indices, num_slots=kv_cache.shape[0])
    n = slots.numel()
    if len(compaction) == 3:
        path = "context-device"
        unique_slots, compact_indices, count = compaction
        count = int(count.reshape(-1)[0])
    else:
        path = "context-nonzero"
        unique_slots, compact_indices = compaction
        count = unique_slots.numel()
    live = min(n, count, unique_slots.numel())
    # The production path the env selects (dsa_backend: SGLANG_NVFP4_DEVICE_COMPACTION=1 -> device compaction).
    expect = (
        "context-device"
        if os.environ.get("SGLANG_NVFP4_DEVICE_COMPACTION", "0") == "1"
        else "context-nonzero"
    )
    counts = {
        "path_mismatch": int(path != expect),
        "count_mismatch": int(count != n),
        "capacity_overflow": int(count > unique_slots.numel()),
        "slot_mismatch": int((unique_slots[:live].long() != slots[:live]).sum()),
        "remap_mismatch": int((compact_indices != remap).sum()),
    }
    counts.update(
        _shadow_rows(
            kv_cache,
            slots[:live],
            compact_kv.reshape(-1, row360.HEAD_DIM)[:live].view(torch.uint8),
            global_scale,
        )
    )
    _shadow_log(
        f"{path} expect={expect}", kv_cache, physical_indices.numel(), n, ctx, counts
    )


def _shadow_generation(
    kv_cache: torch.Tensor,
    physical_indices: torch.Tensor,
    global_scale: torch.Tensor,
    output: torch.Tensor,
    compact_indices: torch.Tensor,
    ctx: int,
) -> None:
    flat = physical_indices.reshape(-1)
    total = flat.numel()
    valid = (flat >= 0) & (flat < kv_cache.shape[0])
    expected = torch.where(
        valid, torch.arange(total, dtype=torch.int32, device=flat.device), -1
    )
    counts = {"compact_mismatch": int((compact_indices.reshape(-1) != expected).sum())}
    counts.update(
        _shadow_rows(
            kv_cache,
            flat[valid].long(),
            output.view(-1, row360.HEAD_DIM)[:total][valid].view(torch.uint8),
            global_scale,
        )
    )
    _shadow_log("generation", kv_cache, total, int(valid.sum()), ctx, counts)


def _shadow_log(
    path: str,
    kv_cache: torch.Tensor,
    pairs: int,
    rows: int,
    ctx: int,
    counts: dict[str, int],
) -> None:
    global _shadow_remaining, _shadow_calls
    layer = _shadow_layer_ids.get(kv_cache.data_ptr(), f"?{kv_cache.data_ptr():#x}")
    logger.info(
        "NVFP4 c-lite shadow %s layer=%s ctx=%d pairs=%d rows=%d stride=%d %s",
        path,
        layer,
        ctx,
        pairs,
        rows,
        kv_cache.shape[2],
        " ".join(f"{key}={value}" for key, value in counts.items()),
    )
    _shadow_calls += 1
    for key, value in counts.items():
        _shadow_totals[key] = _shadow_totals.get(key, 0) + value
    _shadow_coverage["max_ctx"] = max(_shadow_coverage["max_ctx"], ctx)
    _shadow_coverage["max_rows"] = max(_shadow_coverage["max_rows"], rows)
    _shadow_coverage["host_gathers"] += int(counts["host_rows"] > 0)
    _shadow_remaining -= 1
    if _shadow_remaining == 0:
        gate = all(_shadow_totals.get(key, 0) == 0 for key in _SHADOW_GATE_KEYS)
        logger.info(
            "NVFP4 c-lite shadow done: calls=%d gate=%s %s %s",
            _shadow_calls,
            "PASS" if gate else "FAIL",
            " ".join(f"{key}={value}" for key, value in _shadow_coverage.items()),
            " ".join(f"{key}={value}" for key, value in _shadow_totals.items()),
        )
