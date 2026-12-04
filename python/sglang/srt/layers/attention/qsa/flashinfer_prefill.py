"""FlashInfer 0.7.4+ QToken-KvBlock-Sparse paged prefill for QSA on Blackwell.

Attends ``FLASHINFER_QSA_PREFILL_GROUP_SIZE`` (8) consecutive query rows of a
request as one CUTLASS tile over the union of their selected compressed KV
blocks, reading each KV block once per group instead of once per query row.
Consumes SGLang's NHD paged KV pool zero-copy via a ``.transpose(1, 2)`` view.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip, is_npu, is_sm100_supported

# 8 query rows per FlashInfer route (matches Qwen3.8 QSA prefill geometry).
FLASHINFER_QSA_PREFILL_GROUP_SIZE = 8

_SUPPORTED_BLOCK_SIZES = frozenset({4, 8, 16, 32, 64, 128})
_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 192, 256})
_SUPPORTED_KV_DTYPES = frozenset({torch.bfloat16, torch.float8_e4m3fn})
_SUPPORTED_Q_DTYPES = frozenset({torch.bfloat16, torch.float8_e4m3fn})
_MAX_BLOCK_TOPK = 512
_PIN_RING_SLOTS = 4
_DEFAULT_MAX_CACHED_WRAPPERS = 1024
_DEFAULT_MAX_WS_SIZE_ENTRIES = 1024
_WS_MIN_BYTES = 1 << 20
_WS_GROWTH_STEP_BYTES = 4 << 20

_UNINITIALIZED = object()
_prims_ts_api: Any = _UNINITIALIZED


def _is_cuda_stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _align_workspace_bytes(target_bytes: int) -> int:
    target = max(0, int(target_bytes))
    step = _WS_GROWTH_STEP_BYTES
    return max(_WS_MIN_BYTES, ((target + step - 1) // step) * step)


def _get_flashinfer_prims_ts():
    """Lazily import FlashInfer 0.7.4+ ``prims_ts`` block-sparse prefill APIs."""
    global _prims_ts_api
    if _prims_ts_api is _UNINITIALIZED:
        try:
            from flashinfer.attention.prims_ts import (
                QTokenKvBlockSparsePagedTSWrapper,
                get_q_token_kv_block_sparse_workspace_size,
                make_q_token_kv_block_sparse_qo_indptr,
            )

            _prims_ts_api = (
                QTokenKvBlockSparsePagedTSWrapper,
                get_q_token_kv_block_sparse_workspace_size,
                make_q_token_kv_block_sparse_qo_indptr,
            )
        except Exception:
            _prims_ts_api = None
    return _prims_ts_api


def is_flashinfer_qsa_prefill_supported(
    kv_dtype: torch.dtype,
    block_size: int,
    block_topk: int,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
    q_dtype: Optional[torch.dtype] = None,
) -> bool:
    """Return whether FlashInfer ``QTokenKvBlockSparsePagedTSWrapper`` can run."""
    if (
        is_npu()
        or is_hip()
        or not is_sm100_supported()
        or is_batch_invariant_mode_enabled()
        or _is_cuda_stream_capturing()
    ):
        return False
    if _get_flashinfer_prims_ts() is None:
        return False
    if kv_dtype not in _SUPPORTED_KV_DTYPES:
        return False
    if q_dtype is not None:
        if q_dtype not in _SUPPORTED_Q_DTYPES:
            return False
        if q_dtype == torch.float8_e4m3fn and kv_dtype != torch.float8_e4m3fn:
            return False
    if block_size not in _SUPPORTED_BLOCK_SIZES:
        return False
    if page_size < block_size or page_size % block_size != 0:
        return False
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    if block_topk <= 0 or block_topk > _MAX_BLOCK_TOPK:
        return False
    if num_kv_heads <= 0 or num_q_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    return FLASHINFER_QSA_PREFILL_GROUP_SIZE * (num_q_heads // num_kv_heads) <= 128


def build_qsa_prefill_qo_indptr_cpu(
    cu_seqlens_q_cpu: torch.Tensor,
    num_tokens: int,
    group_size: int = FLASHINFER_QSA_PREFILL_GROUP_SIZE,
) -> torch.Tensor:
    """Vectorized CPU builder matching ``make_q_token_kv_block_sparse_qo_indptr``.

    FlashInfer's helper walks every route in a Python ``while`` loop (~3.2 ms
    for 16k tokens per call). Generating each request's strides with
    ``torch.arange`` produces identical ``int32`` route offsets in ~15 us.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")

    offsets = [int(v) for v in cu_seqlens_q_cpu.tolist()]
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] < 0
        or offsets[-1] > num_tokens
        or any(end < begin for begin, end in zip(offsets, offsets[1:]))
    ):
        raise ValueError(
            "cu_seqlens_q_cpu must start at 0, be non-decreasing, and end <= num_tokens"
        )

    parts: list[torch.Tensor] = [torch.zeros(1, dtype=torch.int32)]
    for begin, end in zip(offsets, offsets[1:]):
        length = end - begin
        if length <= 0:
            continue
        full = length // group_size
        if full > 0:
            parts.append(
                torch.arange(1, full + 1, dtype=torch.int32) * group_size + begin
            )
        if length % group_size != 0:
            parts.append(torch.tensor([end], dtype=torch.int32))

    tail_start = offsets[-1]
    if tail_start < num_tokens:
        tail_len = num_tokens - tail_start
        full = tail_len // group_size
        if full > 0:
            parts.append(
                torch.arange(1, full + 1, dtype=torch.int32) * group_size + tail_start
            )
        if tail_len % group_size != 0:
            parts.append(torch.tensor([num_tokens], dtype=torch.int32))

    return torch.cat(parts)


class QSAFlashInferPrefillCache:
    """Persistent workspace, pinned ``qo_indptr`` staging, and wrapper LRU cache.

    Eliminates per-layer host overhead across the 12 QSA layers of a prefill:
    - ``prepare_qo_indptr`` stages route offsets once per forward pass through a
      4-slot pinned host ring (safe under overlap scheduling) into a persistent
      grow-only device buffer whose stable ``data_ptr()`` enables wrapper reuse.
    - ``get_workspace`` maintains a grow-only device workspace buffer and caches
      ``get_q_token_kv_block_sparse_workspace_size`` by geometry.
    - ``get_wrapper`` caches planned ``QTokenKvBlockSparsePagedTSWrapper``
      instances per ``(layer KV pointers, shape, workspace pointer)`` so repeat
      prefill shapes bypass ``plan()`` and ``_prepare_*()`` completely.
    """

    def __init__(
        self,
        max_wrappers: int = _DEFAULT_MAX_CACHED_WRAPPERS,
        max_ws_size_entries: int = _DEFAULT_MAX_WS_SIZE_ENTRIES,
    ) -> None:
        self._max_wrappers = max(1, int(max_wrappers))
        self._max_ws_size_entries = max(1, int(max_ws_size_entries))
        self._workspace: Optional[torch.Tensor] = None
        self._ws_size_cache: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._wrappers: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._qo_gpu: Optional[torch.Tensor] = None
        self._qo_pin_ring: list[torch.Tensor] = []
        self._qo_pin_events: list[torch.cuda.Event] = []
        self._qo_pin_idx: int = 0
        self._qo_pin_cap: int = 0

    def prepare_qo_indptr(
        self,
        cu_seqlens_q_cpu: torch.Tensor,
        num_tokens: int,
        device: torch.device,
        group_size: int = FLASHINFER_QSA_PREFILL_GROUP_SIZE,
    ) -> torch.Tensor:
        """Build ``qo_indptr`` on CPU and DMA it into the persistent GPU buffer."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and _is_cuda_stream_capturing():
            raise RuntimeError(
                "QSA FlashInfer prefill cannot stage qo_indptr during CUDA "
                "graph capture"
            )
        qo_cpu = build_qsa_prefill_qo_indptr_cpu(
            cu_seqlens_q_cpu, num_tokens, group_size=group_size
        )
        n = qo_cpu.numel()
        if (
            self._qo_gpu is None
            or self._qo_gpu.device != device
            or self._qo_gpu.numel() < n
        ):
            cap = max(n, 4096)
            self._qo_gpu = torch.empty(cap, dtype=torch.int32, device=device)
            # Persistent qo_indptr storage changed; evict stale wrappers.
            self._wrappers.clear()

        if device.type == "cuda":
            if self._qo_pin_cap < n or not self._qo_pin_ring:
                for ev in self._qo_pin_events:
                    if not ev.query():
                        ev.synchronize()
                pin_cap = max(n, 4096)
                self._qo_pin_ring = [
                    torch.empty(pin_cap, dtype=torch.int32, pin_memory=True)
                    for _ in range(_PIN_RING_SLOTS)
                ]
                self._qo_pin_events = [
                    torch.cuda.Event() for _ in range(_PIN_RING_SLOTS)
                ]
                self._qo_pin_cap = pin_cap
                self._qo_pin_idx = 0
            slot = self._qo_pin_idx
            self._qo_pin_idx = (slot + 1) % len(self._qo_pin_ring)
            pin_buf = self._qo_pin_ring[slot]
            event = self._qo_pin_events[slot]
            if not event.query():
                event.synchronize()
            pin_buf[:n].copy_(qo_cpu)
            dst = self._qo_gpu[:n]
            dst.copy_(pin_buf[:n], non_blocking=True)
            event.record()
            return dst

        dst = self._qo_gpu[:n]
        dst.copy_(qo_cpu)
        return dst

    def get_workspace(
        self,
        get_ws_size,
        q_input: torch.Tensor,
        k_pages_hnd: torch.Tensor,
        block_table: torch.Tensor,
        *,
        block_topk: int,
        max_seq_len_kv: int,
        qo_indptr: torch.Tensor,
        block_size: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ws_key = (
            q_input.shape,
            q_input.dtype,
            k_pages_hnd.shape[1:],
            k_pages_hnd.dtype,
            block_table.shape,
            block_topk,
            max_seq_len_kv,
            qo_indptr.numel(),
            block_size,
            out_dtype,
            q_input.device,
        )
        ws_bytes = self._ws_size_cache.get(ws_key)
        if ws_bytes is not None:
            self._ws_size_cache.move_to_end(ws_key)
        else:
            ws_bytes = max(
                0,
                int(
                    get_ws_size(
                        q_input,
                        k_pages_hnd,
                        block_table,
                        block_topk=block_topk,
                        max_seq_len_kv=max_seq_len_kv,
                        qo_indptr=qo_indptr,
                        group_size=FLASHINFER_QSA_PREFILL_GROUP_SIZE,
                        kv_block_size=block_size,
                        split_kv=False,
                        out_dtype=out_dtype,
                    )
                ),
            )
            self._ws_size_cache[ws_key] = ws_bytes
            while len(self._ws_size_cache) > self._max_ws_size_entries:
                self._ws_size_cache.popitem(last=False)

        if (
            self._workspace is None
            or self._workspace.device != q_input.device
            or self._workspace.numel() < ws_bytes
        ):
            if q_input.device.type == "cuda" and _is_cuda_stream_capturing():
                raise RuntimeError(
                    "QSA FlashInfer prefill cannot grow workspace during CUDA "
                    "graph capture"
                )
            # Grow in 4 MiB steps (minimum 1 MiB) so steady-state serving never
            # reallocates after the largest prefill shape is observed, and
            # ws_bytes == 0 never allocates a 0-byte buffer.
            prev = (
                0
                if self._workspace is None or self._workspace.device != q_input.device
                else self._workspace.numel()
            )
            target = max(ws_bytes, prev * 2)
            alloc_bytes = _align_workspace_bytes(target)
            self._workspace = torch.empty(
                alloc_bytes, dtype=torch.uint8, device=q_input.device
            )
            self._wrappers.clear()
        return self._workspace

    def get_wrapper(
        self,
        wrapper_cls,
        plan_key: tuple[Any, ...],
        *,
        num_routes: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        page_size: int,
        block_topk: int,
        max_seq_len_kv: int,
        device: torch.device,
        workspace: torch.Tensor,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ):
        wrapper = self._wrappers.get(plan_key)
        if wrapper is not None:
            self._wrappers.move_to_end(plan_key)
            return wrapper

        if device.type == "cuda" and _is_cuda_stream_capturing():
            raise RuntimeError(
                "QSA FlashInfer prefill cannot plan a wrapper during CUDA graph capture"
            )
        wrapper = wrapper_cls()
        wrapper.plan(
            num_routes,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_size,
            page_size,
            block_topk,
            max_seq_len_kv,
            device=device,
            workspace_buffer=workspace,
            group_size=FLASHINFER_QSA_PREFILL_GROUP_SIZE,
            packed_query=True,
            split_kv=False,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=out_dtype,
        )
        self._wrappers[plan_key] = wrapper
        while len(self._wrappers) > self._max_wrappers:
            self._wrappers.popitem(last=False)
        return wrapper


@triton.jit
def _zero_partial_tail_kv_kernel(
    k_ptr,
    v_ptr,
    block_table_ptr,
    seq_lens_ptr,
    stride_k_page,
    stride_k_tok,
    stride_k_head,
    stride_v_page,
    stride_v_tok,
    stride_v_head,
    stride_table,
    PAGE_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    """Zero unwritten tail slots in each request's final partial KV block.

    FlashInfer's block-sparse kernel loads whole ``KV_BLOCK``-token blocks and
    applies causal masking to QK scores, which does not clear NaN/Inf bytes
    left in unwritten tail slots of ``V``. Because ``PAGE_SIZE`` is a multiple
    of ``KV_BLOCK``, every tail position in ``[seq_len, block_end)`` lies in
    the request's already-allocated final page.
    """
    req = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + req).to(tl.int64)
    block_end = ((seq_len + KV_BLOCK - 1) // KV_BLOCK) * KV_BLOCK
    cols = tl.arange(0, HEAD_DIM_BLOCK)
    col_mask = cols < HEAD_DIM
    zeros_k = tl.zeros([HEAD_DIM_BLOCK], dtype=k_ptr.dtype.element_ty)
    zeros_v = tl.zeros([HEAD_DIM_BLOCK], dtype=v_ptr.dtype.element_ty)
    for k_off in tl.static_range(KV_BLOCK - 1):
        pos = seq_len + k_off
        if pos < block_end:
            page = tl.load(block_table_ptr + req * stride_table + pos // PAGE_SIZE).to(
                tl.int64
            )
            tok = pos % PAGE_SIZE
            k_base = page * stride_k_page + tok * stride_k_tok
            v_base = page * stride_v_page + tok * stride_v_tok
            for h in tl.static_range(NUM_KV_HEADS):
                tl.store(
                    k_ptr + k_base + h * stride_k_head + cols,
                    zeros_k,
                    mask=col_mask,
                )
                tl.store(
                    v_ptr + v_base + h * stride_v_head + cols,
                    zeros_v,
                    mask=col_mask,
                )


def zero_partial_tail_kv(
    k_pages_nhd: torch.Tensor,
    v_pages_nhd: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
) -> None:
    """Zero unwritten tail slots in separate NHD paged K/V buffers."""
    num_reqs = seq_lens.numel()
    if num_reqs == 0 or block_size <= 1:
        return
    _, page_size, num_kv_heads, head_dim = k_pages_nhd.shape
    _zero_partial_tail_kv_kernel[(num_reqs,)](
        k_pages_nhd,
        v_pages_nhd,
        block_table,
        seq_lens,
        k_pages_nhd.stride(0),
        k_pages_nhd.stride(1),
        k_pages_nhd.stride(2),
        v_pages_nhd.stride(0),
        v_pages_nhd.stride(1),
        v_pages_nhd.stride(2),
        block_table.stride(0),
        PAGE_SIZE=page_size,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HEAD_DIM_BLOCK=triton.next_power_of_2(head_dim),
        KV_BLOCK=block_size,
    )


def qsa_sparse_paged_prefill_flashinfer(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens_q_cpu: Optional[torch.Tensor] = None,
    *,
    page_size: int,
    block_size: int,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    workspace_holder: Optional[dict[str, torch.Tensor]] = None,
    qo_indptr: Optional[torch.Tensor] = None,
    prefill_cache: Optional[QSAFlashInferPrefillCache] = None,
    skip_zero_partial_tail: bool = False,
) -> torch.Tensor:
    """Run FlashInfer ``QTokenKvBlockSparsePagedTSWrapper`` over SGLang's NHD pool.

    ``k_buffer`` / ``v_buffer`` are SGLang's rank-3 ``[total_slots, num_kv_heads,
    head_dim]`` buffers (contiguous pages of ``page_size`` slots). A zero-copy
    ``.view(num_pages, page_size, num_kv_heads, head_dim).transpose(1, 2)``
    exposes them in FlashInfer's HND shape while preserving NHD strides.
    """
    api = _get_flashinfer_prims_ts()
    if api is None:
        raise RuntimeError(
            "FlashInfer >= 0.7.4 prims_ts is required for QSA FlashInfer prefill"
        )
    wrapper_cls, get_ws_size, _ = api

    if q.ndim != 3:
        raise ValueError(
            f"q must be rank-3 [tokens, q_heads, head_dim], got {tuple(q.shape)}"
        )
    if q.dtype not in _SUPPORTED_Q_DTYPES:
        raise ValueError(f"q.dtype must be bfloat16 or float8_e4m3fn, got {q.dtype}")
    if k_buffer.ndim != 3:
        raise ValueError(
            "k_buffer must be rank-3 NHD [slots, kv_heads, head_dim], "
            f"got {tuple(k_buffer.shape)}"
        )
    if v_buffer.shape != k_buffer.shape or v_buffer.dtype != k_buffer.dtype:
        raise ValueError(
            "v_buffer must match k_buffer shape and dtype: "
            f"k={tuple(k_buffer.shape)}/{k_buffer.dtype}, "
            f"v={tuple(v_buffer.shape)}/{v_buffer.dtype}"
        )
    if not k_buffer.is_contiguous() or not v_buffer.is_contiguous():
        raise ValueError("k_buffer and v_buffer must be contiguous")
    if k_buffer.dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(
            f"k_buffer.dtype must be bfloat16 or float8_e4m3fn, got {k_buffer.dtype}"
        )
    if q.dtype == torch.float8_e4m3fn and k_buffer.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"float8_e4m3fn query requires float8_e4m3fn KV cache, got {k_buffer.dtype}"
        )
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")

    num_tokens, num_q_heads, head_dim = q.shape
    if k_buffer.shape[2] != head_dim:
        raise ValueError(
            f"k_buffer head_dim {k_buffer.shape[2]} does not match q head_dim "
            f"{head_dim}"
        )
    num_kv_heads = k_buffer.shape[1]
    num_pages = k_buffer.shape[0] // page_size
    if num_pages <= 0:
        raise ValueError(
            f"k_buffer has fewer slots ({k_buffer.shape[0]}) than "
            f"page_size ({page_size})"
        )

    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    if num_tokens == 0:
        return out

    usable_slots = num_pages * page_size
    k_pages_nhd = k_buffer[:usable_slots].view(
        num_pages, page_size, num_kv_heads, head_dim
    )
    v_pages_nhd = v_buffer[:usable_slots].view(
        num_pages, page_size, num_kv_heads, head_dim
    )

    if (
        block_table.device != q.device
        or block_table.dtype != torch.int32
        or not block_table.is_contiguous()
    ):
        block_table = block_table.to(device=q.device, dtype=torch.int32).contiguous()
    if (
        block_indices.device != q.device
        or block_indices.dtype != torch.int32
        or not block_indices.is_contiguous()
    ):
        block_indices = block_indices.to(
            device=q.device, dtype=torch.int32
        ).contiguous()
    if (
        token_to_req.device != q.device
        or token_to_req.dtype != torch.int32
        or not token_to_req.is_contiguous()
    ):
        token_to_req = token_to_req.to(device=q.device, dtype=torch.int32).contiguous()
    if (
        positions.device != q.device
        or positions.dtype != torch.int32
        or not positions.is_contiguous()
    ):
        positions = positions.to(device=q.device, dtype=torch.int32).contiguous()

    if not skip_zero_partial_tail:
        if (
            seq_lens.device != q.device
            or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()
        ):
            seq_lens = seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
        zero_partial_tail_kv(
            k_pages_nhd, v_pages_nhd, block_table, seq_lens, block_size
        )

    # Zero-copy HND view over SGLang's NHD paged pool.
    k_pages_hnd = k_pages_nhd.transpose(1, 2)
    v_pages_hnd = v_pages_nhd.transpose(1, 2)

    kv_dtype = k_buffer.dtype
    if kv_dtype == torch.float8_e4m3fn and q.dtype != torch.float8_e4m3fn:
        q_input = q.to(torch.float8_e4m3fn).contiguous()
    else:
        q_input = q.contiguous()

    if qo_indptr is None:
        if cu_seqlens_q_cpu is None:
            raise ValueError("either qo_indptr or cu_seqlens_q_cpu must be provided")
        if prefill_cache is not None:
            qo_indptr = prefill_cache.prepare_qo_indptr(
                cu_seqlens_q_cpu, num_tokens, device=q.device
            )
        else:
            qo_indptr_cpu = build_qsa_prefill_qo_indptr_cpu(
                cu_seqlens_q_cpu,
                num_tokens,
                group_size=FLASHINFER_QSA_PREFILL_GROUP_SIZE,
            )
            if q.device.type == "cuda":
                qo_indptr = qo_indptr_cpu.pin_memory().to(
                    device=q.device, non_blocking=True
                )
            else:
                qo_indptr = qo_indptr_cpu.to(device=q.device)
    else:
        if qo_indptr.ndim != 1 or qo_indptr.numel() < 2:
            raise ValueError(
                "qo_indptr must be a 1-D tensor with at least 2 elements, "
                f"got shape {tuple(qo_indptr.shape)}"
            )
        if (
            qo_indptr.device != q.device
            or qo_indptr.dtype != torch.int32
            or not qo_indptr.is_contiguous()
        ):
            qo_indptr = qo_indptr.to(device=q.device, dtype=torch.int32).contiguous()

    max_seq_len_kv = int(block_table.shape[1]) * page_size
    block_topk = int(block_indices.shape[1])
    num_routes = qo_indptr.numel() - 1

    if prefill_cache is not None:
        workspace = prefill_cache.get_workspace(
            get_ws_size,
            q_input,
            k_pages_hnd,
            block_table,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            qo_indptr=qo_indptr,
            block_size=block_size,
            out_dtype=out.dtype,
        )
        plan_key = (
            k_pages_hnd.data_ptr(),
            k_pages_hnd.shape,
            k_pages_hnd.stride(),
            v_pages_hnd.data_ptr(),
            v_pages_hnd.shape,
            v_pages_hnd.stride(),
            qo_indptr.data_ptr(),
            workspace.data_ptr(),
            workspace.numel(),
            num_routes,
            num_tokens,
            int(block_table.shape[0]),
            int(block_table.shape[1]),
            max_seq_len_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            page_size,
            block_size,
            block_topk,
            q_input.dtype,
            kv_dtype,
            out.dtype,
            q.device,
        )
        wrapper = prefill_cache.get_wrapper(
            wrapper_cls,
            plan_key,
            num_routes=num_routes,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            page_size=page_size,
            block_topk=block_topk,
            max_seq_len_kv=max_seq_len_kv,
            device=q.device,
            workspace=workspace,
            q_dtype=q_input.dtype,
            kv_dtype=kv_dtype,
            out_dtype=out.dtype,
        )
    else:
        if q.device.type == "cuda" and _is_cuda_stream_capturing():
            raise RuntimeError(
                "QSA FlashInfer prefill cannot plan a wrapper during CUDA graph capture"
            )
        ws_bytes = max(
            0,
            int(
                get_ws_size(
                    q_input,
                    k_pages_hnd,
                    block_table,
                    block_topk=block_topk,
                    max_seq_len_kv=max_seq_len_kv,
                    qo_indptr=qo_indptr,
                    group_size=FLASHINFER_QSA_PREFILL_GROUP_SIZE,
                    kv_block_size=block_size,
                    split_kv=False,
                    out_dtype=out.dtype,
                )
            ),
        )
        if workspace_holder is not None:
            workspace = workspace_holder.get("buf")
            if (
                workspace is None
                or workspace.device != q.device
                or workspace.numel() < ws_bytes
            ):
                alloc_bytes = _align_workspace_bytes(ws_bytes)
                workspace = torch.empty(alloc_bytes, dtype=torch.uint8, device=q.device)
                workspace_holder["buf"] = workspace
            elif ws_bytes > 0:
                workspace = workspace[:ws_bytes]
        else:
            alloc_bytes = _align_workspace_bytes(ws_bytes)
            workspace = torch.empty(alloc_bytes, dtype=torch.uint8, device=q.device)

        wrapper = wrapper_cls()
        wrapper.plan(
            num_routes,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_size,
            page_size,
            block_topk,
            max_seq_len_kv,
            device=q.device,
            workspace_buffer=workspace,
            group_size=FLASHINFER_QSA_PREFILL_GROUP_SIZE,
            packed_query=True,
            split_kv=False,
            q_dtype=q_input.dtype,
            kv_dtype=kv_dtype,
            out_dtype=out.dtype,
        )

    wrapper.run(
        q_input,
        (k_pages_hnd, v_pages_hnd),
        block_table,
        block_indices,
        token_to_req,
        positions,
        qo_indptr=qo_indptr,
        sm_scale=scale * k_scale,
        v_scale=v_scale,
        out=out,
    )
    return out


__all__ = [
    "FLASHINFER_QSA_PREFILL_GROUP_SIZE",
    "QSAFlashInferPrefillCache",
    "build_qsa_prefill_qo_indptr_cpu",
    "is_flashinfer_qsa_prefill_supported",
    "qsa_sparse_paged_prefill_flashinfer",
    "zero_partial_tail_kv",
]
