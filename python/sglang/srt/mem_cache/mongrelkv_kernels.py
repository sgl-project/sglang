"""Pure-Python / Triton GPU staging, dequantization, batched KV scatter,
SWA window preparation, and startup JIT warmup kernels for MongrelKV in SGLang.

All kernels enforce ``spec/SECURITY.md §3.3-3.4`` finiteness and canonical
``Int8Group32`` invariants fail-closed before any live KV cache mutation, and
provide exact PyTorch CPU fallbacks so unit tests verify identical semantics on
CPU-only environments or when Triton is unavailable.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

logger = logging.getLogger(__name__)

_SLAB_ALIGN_BYTES: int = 16
HYBRID_RECURRENT_GROUP_SIZE: int = 32
# Conservative FP16 scale thresholds below which |q * scale| < 65504 (max FP16).
_FP16_SAFE_SCALE_INT8: float = 511.0
_FP16_SAFE_SCALE_INT4: float = 8187.0


def _codec_error(msg: str) -> Exception:
    from sglang.srt.mem_cache.mongrelkv import MongrelKvCodecError

    return MongrelKvCodecError(msg)


def _align_up(n: int, align: int = _SLAB_ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def compute_tensors_storage_bytes(tensors: Sequence[torch.Tensor | None]) -> int:
    """Compute exact memory footprint accounting for shared or sliced backing
    storages (``max(logical_bytes, unique_storage_bytes)`` across unique
    ``(device, untyped_storage().data_ptr())`` pairs)."""
    logical_bytes = 0
    seen_storages: dict[tuple[str, int], int] = {}
    for t in tensors:
        if t is None:
            continue
        logical_bytes += int(t.numel()) * int(t.element_size())
        try:
            storage = t.untyped_storage()
            key = (str(t.device), int(storage.data_ptr()))
            s_bytes = int(storage.nbytes())
            prev = seen_storages.get(key, 0)
            if s_bytes > prev:
                seen_storages[key] = s_bytes
        except (RuntimeError, AttributeError):
            logger.debug(
                "Skipping storage inspection for tensor shape=%s", tuple(t.shape)
            )
    storage_bytes = sum(seen_storages.values())
    return max(logical_bytes, storage_bytes)


class StagingSlabPool:
    """Bounded ring of reusable pinned host + device ``uint8`` staging slabs.

    Eliminates per-layer ``torch.empty(..., pin_memory=True)`` allocation storms
    and synchronous unpinned H2D bounce copies. Each slot is guarded by a CUDA /
    HIP event recorded immediately after its async H2D transfer so host bytes
    are never overwritten while DMA is still in flight, without blocking on
    unrelated compute unless the ring wraps around before DMA finishes.
    """

    def __init__(
        self,
        *,
        max_slab_bytes: int = 64 * 1024 * 1024,
        num_slabs: int = 2,
    ) -> None:
        if isinstance(max_slab_bytes, bool) or max_slab_bytes < 0:
            raise ValueError(f"max_slab_bytes must be >= 0, got {max_slab_bytes!r}")
        if isinstance(num_slabs, bool) or num_slabs < 1:
            raise ValueError(f"num_slabs must be >= 1, got {num_slabs!r}")
        self._max_slab_bytes = int(max_slab_bytes)
        self._num_slabs = int(num_slabs)
        self._lock = threading.Lock()
        self._cursor = 0
        self._host_slabs: list[torch.Tensor | None] = [None] * self._num_slabs
        self._dev_slabs: list[torch.Tensor | None] = [None] * self._num_slabs
        self._dev_slab_devices: list[torch.device | None] = [None] * self._num_slabs
        self._events: list[Any] = [None] * self._num_slabs
        self.reuse_hits: int = 0
        self.alloc_count: int = 0

    @property
    def max_slab_bytes(self) -> int:
        return self._max_slab_bytes

    def clear(self) -> None:
        with self._lock:
            for i in range(self._num_slabs):
                self._host_slabs[i] = None
                self._dev_slabs[i] = None
                self._dev_slab_devices[i] = None
                self._events[i] = None
            self._cursor = 0

    def copy_chunks_to_device(
        self,
        chunks: Sequence[bytes | bytearray | memoryview | np.ndarray],
        device: torch.device,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Pack raw byte buffers into one aligned contiguous host slab, issue a
        single non-blocking H2D transfer, and return ``(dev_u8, spans)`` where
        ``spans[i] = (offset, length)`` indexes ``dev_u8``."""
        views: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        offset = 0
        for chunk in chunks:
            if isinstance(chunk, np.ndarray):
                arr = np.ascontiguousarray(chunk).view(np.uint8).reshape(-1)
            else:
                arr = np.frombuffer(chunk, dtype=np.uint8)
            nbytes = int(arr.size)
            spans.append((offset, nbytes))
            views.append(arr)
            offset = _align_up(offset + nbytes)

        total_bytes = offset
        if total_bytes == 0:
            return torch.empty(0, dtype=torch.uint8, device=device), spans

        use_cuda = device.type == "cuda"
        with self._lock:
            if total_bytes <= self._max_slab_bytes and self._max_slab_bytes > 0:
                slot = self._cursor
                self._cursor = (self._cursor + 1) % self._num_slabs
                ev = self._events[slot]
                if ev is not None and use_cuda and not ev.query():
                    ev.synchronize()

                host_slab = self._host_slabs[slot]
                dev_slab = self._dev_slabs[slot]
                same_dev = self._dev_slab_devices[slot] == device
                if (
                    host_slab is None
                    or host_slab.numel() < total_bytes
                    or (use_cuda and not host_slab.is_pinned())
                    or dev_slab is None
                    or dev_slab.numel() < total_bytes
                    or not same_dev
                ):
                    alloc_size = min(
                        self._max_slab_bytes,
                        max(total_bytes, _align_up(total_bytes, 4096)),
                    )
                    host_slab = torch.empty(
                        alloc_size,
                        dtype=torch.uint8,
                        pin_memory=use_cuda,
                    )
                    dev_slab = torch.empty(
                        alloc_size,
                        dtype=torch.uint8,
                        device=device,
                    )
                    self._host_slabs[slot] = host_slab
                    self._dev_slabs[slot] = dev_slab
                    self._dev_slab_devices[slot] = device
                    self.alloc_count += 1
                else:
                    self.reuse_hits += 1

                host_np = host_slab[:total_bytes].numpy()
                for arr, (off, nbytes) in zip(views, spans, strict=True):
                    if nbytes > 0:
                        host_np[off : off + nbytes] = arr
                dev_view = dev_slab[:total_bytes]
                dev_view.copy_(host_slab[:total_bytes], non_blocking=use_cuda)
                if use_cuda:
                    ev = self._events[slot]
                    if ev is None:
                        ev = torch.cuda.Event()
                        self._events[slot] = ev
                    ev.record()
                return dev_view, spans

        # Oversized single transfer fallback: bounded pool does not retain it.
        host_tmp = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=use_cuda)
        host_np = host_tmp.numpy()
        for arr, (off, nbytes) in zip(views, spans, strict=True):
            if nbytes > 0:
                host_np[off : off + nbytes] = arr
        dev_tmp = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev_tmp.copy_(host_tmp, non_blocking=use_cuda)
        self.alloc_count += 1
        return dev_tmp, spans


# ---------------------------------------------------------------------------
# Pure-Python AST-Clean Triton GPU Kernels (F3, F9)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit(do_not_specialize=["n_rows"])
    def _dequant_int8_g32_kv_kernel(
        k_q_ptr,  # [N_GROUPS, 32] int8
        k_s_ptr,  # [N_GROUPS] float16
        v_q_ptr,  # [N_GROUPS, 32] int8
        v_s_ptr,  # [N_GROUPS] float16
        out_k_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        out_v_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        n_rows,
        HEAD_DIM: tl.constexpr,
        GROUPS_PER_HEAD: tl.constexpr,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        total_groups = n_rows * GROUPS_PER_HEAD
        g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        g_mask = g_offs < total_groups

        row_idx = g_offs // GROUPS_PER_HEAD
        g_in_head = g_offs % GROUPS_PER_HEAD

        elem = tl.arange(0, 32)
        q_idx = g_offs[:, None] * 32 + elem[None, :]
        q_mask = g_mask[:, None]

        ks = tl.load(k_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        kq = tl.load(k_q_ptr + q_idx, mask=q_mask, other=0).to(tl.float32)
        k_val = kq * ks[:, None]

        vs = tl.load(v_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        vq = tl.load(v_q_ptr + q_idx, mask=q_mask, other=0).to(tl.float32)
        v_val = vq * vs[:, None]

        out_idx = row_idx[:, None] * HEAD_DIM + g_in_head[:, None] * 32 + elem[None, :]
        tl.store(out_k_ptr + out_idx, k_val, mask=q_mask)
        tl.store(out_v_ptr + out_idx, v_val, mask=q_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _dequant_int4_g32_kv_kernel(
        k_p_ptr,  # [N_GROUPS, 16] int8 (packed two signed int4 nibbles per byte)
        k_s_ptr,  # [N_GROUPS] float16
        v_p_ptr,  # [N_GROUPS, 16] int8
        v_s_ptr,  # [N_GROUPS] float16
        out_k_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        out_v_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        n_rows,
        HEAD_DIM: tl.constexpr,
        GROUPS_PER_HEAD: tl.constexpr,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        total_groups = n_rows * GROUPS_PER_HEAD
        g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        g_mask = g_offs < total_groups

        row_idx = g_offs // GROUPS_PER_HEAD
        g_in_head = g_offs % GROUPS_PER_HEAD

        b_offs = tl.arange(0, 16)
        p_idx = g_offs[:, None] * 16 + b_offs[None, :]
        p_mask = g_mask[:, None]

        ks = tl.load(k_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        kp = tl.load(k_p_ptr + p_idx, mask=p_mask, other=0).to(tl.int32)
        k_lo = ((kp << 28) >> 28).to(tl.float32) * ks[:, None]
        k_hi = ((kp << 24) >> 28).to(tl.float32) * ks[:, None]

        vs = tl.load(v_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        vp = tl.load(v_p_ptr + p_idx, mask=p_mask, other=0).to(tl.int32)
        v_lo = ((vp << 28) >> 28).to(tl.float32) * vs[:, None]
        v_hi = ((vp << 24) >> 28).to(tl.float32) * vs[:, None]

        base = (
            row_idx[:, None] * HEAD_DIM + g_in_head[:, None] * 32 + b_offs[None, :] * 2
        )
        tl.store(out_k_ptr + base, k_lo, mask=p_mask)
        tl.store(out_k_ptr + base + 1, k_hi, mask=p_mask)
        tl.store(out_v_ptr + base, v_lo, mask=p_mask)
        tl.store(out_v_ptr + base + 1, v_hi, mask=p_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _dequant_q8_0_kv_kernel(
        k_u8_ptr,  # [N_GROUPS, 34] uint8 (2B f16 scale + 32B int8)
        v_u8_ptr,  # [N_GROUPS, 34] uint8
        out_k_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        out_v_ptr,  # [N_ROWS, HEAD_DIM] target dtype
        n_rows,
        HEAD_DIM: tl.constexpr,
        GROUPS_PER_HEAD: tl.constexpr,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        total_groups = n_rows * GROUPS_PER_HEAD
        g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        g_mask = g_offs < total_groups

        row_idx = g_offs // GROUPS_PER_HEAD
        g_in_head = g_offs % GROUPS_PER_HEAD
        base_byte = g_offs * 34

        k_b0 = tl.load(k_u8_ptr + base_byte, mask=g_mask, other=0).to(tl.uint16)
        k_b1 = tl.load(k_u8_ptr + base_byte + 1, mask=g_mask, other=0).to(tl.uint16)
        ks = tl.cast(k_b0 | (k_b1 << 8), tl.float16, bitcast=True).to(tl.float32)

        v_b0 = tl.load(v_u8_ptr + base_byte, mask=g_mask, other=0).to(tl.uint16)
        v_b1 = tl.load(v_u8_ptr + base_byte + 1, mask=g_mask, other=0).to(tl.uint16)
        vs = tl.cast(v_b0 | (v_b1 << 8), tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 32)
        q_byte_idx = base_byte[:, None] + 2 + elem[None, :]
        q_mask = g_mask[:, None]

        kq = tl.cast(
            tl.load(k_u8_ptr + q_byte_idx, mask=q_mask, other=0), tl.int8, bitcast=True
        )
        vq = tl.cast(
            tl.load(v_u8_ptr + q_byte_idx, mask=q_mask, other=0), tl.int8, bitcast=True
        )

        k_val = kq.to(tl.float32) * ks[:, None]
        v_val = vq.to(tl.float32) * vs[:, None]

        out_idx = row_idx[:, None] * HEAD_DIM + g_in_head[:, None] * 32 + elem[None, :]
        tl.store(out_k_ptr + out_idx, k_val, mask=q_mask)
        tl.store(out_v_ptr + out_idx, v_val, mask=q_mask)

    @triton.jit(do_not_specialize=["num_tokens"])
    def _scatter_kv_layers_batched_kernel(
        dst_ptrs_ptr,  # [num_entries] uint64 data_ptr of 3D [S, H, D] or 4D [P, H, PS, D]
        src_ptrs_ptr,  # [num_entries] uint64 data_ptr of [T, H, D]
        slot_ids_ptr,  # [T] int64
        dst_stride_outer,  # 3D: stride(0); 4D: stride(0) (page stride)
        dst_stride_h,  # 3D: stride(1); 4D: stride(1)
        dst_stride_inner,  # 3D: 0;         4D: stride(2) (tok-in-page stride)
        dst_stride_d,  # 3D: stride(2); 4D: stride(3)
        src_stride_t,
        src_stride_h,
        src_stride_d,
        num_tokens,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_HND: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
    ):
        # Map tokens onto grid X (up to 2^31-1 blocks) and buffer entries onto
        # grid Y (<= 2 * MAX_MONGREL_KV_LAYERS << 65,535) so long pages
        # (>65,535 tokens) never exceed CUDA/HIP grid-Y launch limits (F3).
        tok_idx = tl.program_id(0)
        entry_idx = tl.program_id(1)
        if tok_idx >= num_tokens:
            return

        slot = tl.load(slot_ids_ptr + tok_idx).to(tl.int64)
        dst_raw = tl.load(dst_ptrs_ptr + entry_idx)
        src_raw = tl.load(src_ptrs_ptr + entry_idx)
        dst_ptr = tl.cast(dst_raw, tl.pointer_type(tl.uint16))
        src_ptr = tl.cast(src_raw, tl.pointer_type(tl.uint16))

        if IS_HND:
            page_idx = slot // PAGE_SIZE
            page_off = slot % PAGE_SIZE
            dst_tok_base = page_idx * dst_stride_outer + page_off * dst_stride_inner
        else:
            dst_tok_base = slot * dst_stride_outer
        src_tok_base = tok_idx.to(tl.int64) * src_stride_t

        for h in range(NUM_HEADS):
            d_h = dst_tok_base + h * dst_stride_h
            s_h = src_tok_base + h * src_stride_h
            for d0 in range(0, HEAD_DIM, BLOCK_D):
                d = d0 + tl.arange(0, BLOCK_D)
                mask = d < HEAD_DIM
                vals = tl.load(src_ptr + s_h + d * src_stride_d, mask=mask)
                tl.store(dst_ptr + d_h + d * dst_stride_d, vals, mask=mask)

    @triton.jit(do_not_specialize=["bs", "sliding_window_size"])
    def _prepare_swa_window_lens_kernel(
        req_pool_indices_ptr,  # [bs] int32/int64
        seq_lens_ptr,  # [bs] int32/int64
        swa_min_pos_ptr,  # [max_reqs] int32
        out_window_lens_ptr,  # [bs] int32
        out_start_idx_ptr,  # [bs] int32
        bs,
        sliding_window_size,
        HAS_SWA_MIN_POS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < bs
        sl = tl.load(seq_lens_ptr + offs, mask=mask, other=0).to(tl.int32)
        if HAS_SWA_MIN_POS:
            rp = tl.load(req_pool_indices_ptr + offs, mask=mask, other=0).to(tl.int64)
            min_p = tl.load(swa_min_pos_ptr + rp, mask=mask, other=0).to(tl.int32)
            avail = tl.maximum(sl - min_p, 0)
        else:
            avail = tl.maximum(sl, 0)
        w_len = tl.minimum(avail, sliding_window_size)
        start_idx = sl - w_len
        tl.store(out_window_lens_ptr + offs, w_len, mask=mask)
        tl.store(out_start_idx_ptr + offs, start_idx, mask=mask)

else:  # pragma: no cover
    _dequant_int8_g32_kv_kernel = None
    _dequant_int4_g32_kv_kernel = None
    _dequant_q8_0_kv_kernel = None
    _scatter_kv_layers_batched_kernel = None
    _prepare_swa_window_lens_kernel = None


# ---------------------------------------------------------------------------
# SWA Window-Length Prep Entry Point (CUDA-Graph Safe, Zero Host Sync)
# ---------------------------------------------------------------------------


def prepare_swa_window_lens(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sliding_window_size: int,
    *,
    swa_min_pos: torch.Tensor | None = None,
    has_active_swa_min_pos: bool | None = None,
    out_window_lens: torch.Tensor | None = None,
    out_start_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute effective SWA ``(window_kv_lens, window_kv_start_idx)`` honoring
    per-request ``swa_min_pos`` on device with zero host synchronizations.

    For a sparse global-only MKKV request with ``swa_min_pos[req_pool_idx] == P``:
    - During extend with ``extend_prefix_lens == P``, ``avail = max(P - P, 0) == 0``
      so SWA layers read zero unpopulated prefix slots (eliminating ``K=0, V=0``
      softmax dilution per ``MKKV-v2 §7``).
    - During decode with ``seq_len > P``, ``avail = seq_len - P`` and
      ``window_kv_lens = min(avail, sliding_window_size)`` so SWA layers attend
      strictly to populated live tokens ``[max(seq_len - W, P), seq_len)``.
    """
    bs = int(seq_lens.shape[0])
    device = seq_lens.device
    out_dtype = seq_lens.dtype
    if out_window_lens is None:
        out_window_lens = torch.empty((bs,), dtype=torch.int32, device=device)
    if out_start_idx is None:
        out_start_idx = torch.empty((bs,), dtype=torch.int32, device=device)
    if bs == 0:
        return (
            out_window_lens.to(dtype=out_dtype),
            out_start_idx.to(dtype=out_dtype),
        )

    eff_active = (
        (swa_min_pos is not None)
        if has_active_swa_min_pos is None
        else bool(has_active_swa_min_pos)
    )
    use_min_pos = eff_active and swa_min_pos is not None and swa_min_pos.numel() > 0
    if (
        HAS_TRITON
        and seq_lens.is_cuda
        and req_pool_indices.is_cuda
        and (not use_min_pos or swa_min_pos.device == device)
        and out_window_lens.dtype == torch.int32
        and out_start_idx.dtype == torch.int32
    ):
        dummy_min = (
            swa_min_pos
            if use_min_pos
            else torch.empty((1,), dtype=torch.int32, device=device)
        )
        grid = (_cdiv(bs, 1024),)
        _prepare_swa_window_lens_kernel[grid](
            req_pool_indices[:bs].contiguous(),
            seq_lens[:bs].contiguous(),
            dummy_min,
            out_window_lens[:bs],
            out_start_idx[:bs],
            bs,
            int(sliding_window_size),
            HAS_SWA_MIN_POS=use_min_pos,
            BLOCK_SIZE=1024,
        )
        w_lens = out_window_lens[:bs]
        w_start = out_start_idx[:bs]
        if out_dtype != torch.int32:
            w_lens = w_lens.to(dtype=out_dtype)
            w_start = w_start.to(dtype=out_dtype)
        return w_lens, w_start

    sl_i32 = seq_lens[:bs].to(dtype=torch.int32)
    if use_min_pos:
        assert swa_min_pos is not None
        rp = req_pool_indices[:bs].to(device=swa_min_pos.device, dtype=torch.int64)
        min_p = swa_min_pos[rp].to(device=device, dtype=torch.int32)
        avail = torch.clamp(sl_i32 - min_p, min=0)
    else:
        avail = torch.clamp(sl_i32, min=0)
    w_lens = torch.clamp(avail, max=int(sliding_window_size))
    w_start = sl_i32 - w_lens
    out_window_lens[:bs].copy_(w_lens)
    out_start_idx[:bs].copy_(w_start)
    if out_dtype != torch.int32:
        return w_lens.to(dtype=out_dtype), w_start.to(dtype=out_dtype)
    return w_lens, w_start


# ---------------------------------------------------------------------------
# Batched Device Dequantization + Security Validation Entry Points (F7, F10)
# ---------------------------------------------------------------------------


def _check_canonical_int8_g32_device(
    q_i8: torch.Tensor,
    s_i16: torch.Tensor,
    what: str,
    *,
    out_checks: list[tuple[str, torch.Tensor]] | None = None,
) -> None:
    """Validate ``spec/SECURITY.md §3.3-3.4`` canonical Int8Group32 invariants
    across a whole batch on device using bitwise ``|`` (zero implicit ``or``
    host syncs, or zero host syncs when ``out_checks`` is provided)."""
    neg_flag = (s_i16 < 0).any()
    nonfin_flag = ((s_i16 & 0x7C00) == 0x7C00).any()
    bad_q_flag = (q_i8 == -128).any()
    zero_nz_flag = ((s_i16 == 0).unsqueeze(-1) & (q_i8 != 0)).any()
    checks = (
        (f"{what} Int8Group32 contains negative scale", neg_flag),
        (f"{what} Int8Group32 contains non-finite FP16 scale", nonfin_flag),
        (
            f"{what} Int8Group32 contains non-canonical quantized value -128",
            bad_q_flag,
        ),
        (
            f"{what} Int8Group32 has zero scale with non-zero quantized element",
            zero_nz_flag,
        ),
    )
    if out_checks is not None:
        out_checks.extend(checks)
        return
    any_bad = neg_flag | nonfin_flag | bad_q_flag | zero_nz_flag
    if bool(any_bad):
        for err_msg, flag in checks:
            if bool(flag):
                raise _codec_error(err_msg)


def dequant_mkkv_bf16_kv_batched(
    k_i16: torch.Tensor,
    v_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "MKKV BF16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and cast batched BF16 ``(L, T, H, D)`` K and V into
    ``target_dtype`` on device."""
    nonfin = ((k_i16 & 0x7F80) == 0x7F80).any() | ((v_i16 & 0x7F80) == 0x7F80).any()
    if bool(nonfin):
        raise _codec_error(f"{what} contains non-finite BF16 value")
    if target_dtype == torch.float16:
        ovf = ((k_i16 & 0x7FFF) >= 0x4780).any() | ((v_i16 & 0x7FFF) >= 0x4780).any()
        if bool(ovf):
            raise _codec_error(
                f"{what} BF16 cast to {target_dtype} produced non-finite value"
            )
    k_bf16 = k_i16.view(torch.bfloat16)
    v_bf16 = v_i16.view(torch.bfloat16)
    if target_dtype != torch.bfloat16:
        return k_bf16.to(dtype=target_dtype), v_bf16.to(dtype=target_dtype)
    return k_bf16.clone(), v_bf16.clone()


def dequant_mkkv_int8_g32_kv_batched(
    k_q_i8: torch.Tensor,
    k_s_i16: torch.Tensor,
    v_q_i8: torch.Tensor,
    v_s_i16: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    validate_canonical: bool = True,
    what: str = "MKKV INT8_G32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and dequantize batched INT8-G32 K+V into separate
    ``(out_k, out_v)`` each ``(L, T, H, D)`` in ``target_dtype`` on device."""
    if validate_canonical:
        checks: list[tuple[str, torch.Tensor]] = []
        _check_canonical_int8_g32_device(
            k_q_i8, k_s_i16, f"{what} K", out_checks=checks
        )
        _check_canonical_int8_g32_device(
            v_q_i8, v_s_i16, f"{what} V", out_checks=checks
        )
        any_bad = torch.stack(
            [flag.to(device=k_q_i8.device, dtype=torch.bool) for _, flag in checks]
        ).any()
        if bool(any_bad):
            for err_msg, flag in checks:
                if bool(flag):
                    raise _codec_error(err_msg)

    n_layers, n_tokens, n_heads, n_groups, _ = k_q_i8.shape
    head_dim = n_groups * 32
    out_shape = (n_layers, n_tokens, n_heads, head_dim)
    out_k = torch.empty(out_shape, dtype=target_dtype, device=k_q_i8.device)
    out_v = torch.empty(out_shape, dtype=target_dtype, device=k_q_i8.device)
    if out_k.numel() == 0:
        return out_k, out_v

    k_s_f16 = k_s_i16.view(torch.float16)
    v_s_f16 = v_s_i16.view(torch.float16)

    if HAS_TRITON and k_q_i8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (_cdiv(total_groups, groups_per_block),)
        _dequant_int8_g32_kv_kernel[grid](
            k_q_i8.contiguous(),
            k_s_f16.contiguous(),
            v_q_i8.contiguous(),
            v_s_f16.contiguous(),
            out_k,
            out_v,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        k_res = (
            (k_q_i8.to(torch.float32) * k_s_f16.to(torch.float32).unsqueeze(-1))
            .reshape(out_shape)
            .to(dtype=target_dtype)
        )
        v_res = (
            (v_q_i8.to(torch.float32) * v_s_f16.to(torch.float32).unsqueeze(-1))
            .reshape(out_shape)
            .to(dtype=target_dtype)
        )
        out_k.copy_(k_res)
        out_v.copy_(v_res)

    if target_dtype == torch.float16:
        max_s = torch.maximum(k_s_f16.abs().amax(), v_s_f16.abs().amax())
        nonfin = (max_s > _FP16_SAFE_SCALE_INT8) & (
            (~torch.all(torch.isfinite(out_k))) | (~torch.all(torch.isfinite(out_v)))
        )
        if bool(nonfin):
            raise _codec_error(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
    return out_k, out_v


def dequant_mkkv_int4_g32_kv_batched(
    k_p_i8: torch.Tensor,
    k_s_i16: torch.Tensor,
    v_p_i8: torch.Tensor,
    v_s_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "MKKV INT4_G32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and dequantize batched INT4-G32 K+V into separate
    ``(out_k, out_v)`` each ``(L, T, H, D)`` in ``target_dtype`` on device."""
    nonfin = ((k_s_i16 & 0x7C00) == 0x7C00).any() | ((v_s_i16 & 0x7C00) == 0x7C00).any()
    if bool(nonfin):
        raise _codec_error(f"{what} contains non-finite FP16 scale")

    n_layers, n_tokens, n_heads, n_groups = k_s_i16.shape
    head_dim = n_groups * 32
    out_shape = (n_layers, n_tokens, n_heads, head_dim)
    out_k = torch.empty(out_shape, dtype=target_dtype, device=k_p_i8.device)
    out_v = torch.empty(out_shape, dtype=target_dtype, device=k_p_i8.device)
    if out_k.numel() == 0:
        return out_k, out_v

    k_s_f16 = k_s_i16.view(torch.float16)
    v_s_f16 = v_s_i16.view(torch.float16)

    if HAS_TRITON and k_p_i8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (_cdiv(total_groups, groups_per_block),)
        _dequant_int4_g32_kv_kernel[grid](
            k_p_i8.contiguous(),
            k_s_f16.contiguous(),
            v_p_i8.contiguous(),
            v_s_f16.contiguous(),
            out_k,
            out_v,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        for p_i8, s_f16, dst_t in (
            (k_p_i8, k_s_f16, out_k),
            (v_p_i8, v_s_f16, out_v),
        ):
            p32 = p_i8.to(torch.int32)
            lo = (p32 << 28) >> 28
            hi = (p32 << 24) >> 28
            q_f32 = (
                torch.stack((lo, hi), dim=-1)
                .reshape(n_layers, n_tokens, n_heads, n_groups, 32)
                .to(torch.float32)
            )
            res = (
                (q_f32 * s_f16.to(torch.float32).unsqueeze(-1))
                .reshape(out_shape)
                .to(dtype=target_dtype)
            )
            dst_t.copy_(res)

    if target_dtype == torch.float16:
        max_s = torch.maximum(k_s_f16.abs().amax(), v_s_f16.abs().amax())
        nonfin_out = (max_s > _FP16_SAFE_SCALE_INT4) & (
            (~torch.all(torch.isfinite(out_k))) | (~torch.all(torch.isfinite(out_v)))
        )
        if bool(nonfin_out):
            raise _codec_error(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
    return out_k, out_v


def dequant_hybrid_f16_kv_batched(
    k_i16: torch.Tensor,
    v_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "Hybrid F16 KV",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and cast batched F16 ``(L, T, H, D)`` K and V into
    ``target_dtype`` on device."""
    nonfin = ((k_i16 & 0x7C00) == 0x7C00).any() | ((v_i16 & 0x7C00) == 0x7C00).any()
    if bool(nonfin):
        raise _codec_error(f"{what} contains non-finite FP16 value")
    k_f16 = k_i16.view(torch.float16)
    v_f16 = v_i16.view(torch.float16)
    if target_dtype != torch.float16:
        return k_f16.to(dtype=target_dtype), v_f16.to(dtype=target_dtype)
    return k_f16.clone(), v_f16.clone()


def dequant_hybrid_q8_0_kv_batched(
    k_u8: torch.Tensor,
    v_u8: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "Hybrid Q8_0 KV",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and dequantize batched GGML ``Q8_0`` K+V blocks
    ``(L, T, H, G, 34)`` uint8 into separate ``(out_k, out_v)`` each
    ``(L, T, H, D)`` in ``target_dtype`` on device."""
    nonfin = ((k_u8[..., 1] & 0x7C) == 0x7C).any() | (
        (v_u8[..., 1] & 0x7C) == 0x7C
    ).any()
    if bool(nonfin):
        raise _codec_error(f"{what} Q8_0 contains non-finite FP16 scale")

    n_layers, n_tokens, n_heads, n_groups, _ = k_u8.shape
    head_dim = n_groups * 32
    out_shape = (n_layers, n_tokens, n_heads, head_dim)
    out_k = torch.empty(out_shape, dtype=target_dtype, device=k_u8.device)
    out_v = torch.empty(out_shape, dtype=target_dtype, device=k_u8.device)
    if out_k.numel() == 0:
        return out_k, out_v

    if HAS_TRITON and k_u8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (_cdiv(total_groups, groups_per_block),)
        _dequant_q8_0_kv_kernel[grid](
            k_u8.contiguous(),
            v_u8.contiguous(),
            out_k,
            out_v,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        for blk_u8, dst_t in ((k_u8, out_k), (v_u8, out_v)):
            s_f16 = (
                blk_u8[..., :2]
                .clone(memory_format=torch.contiguous_format)
                .view(torch.float16)
                .squeeze(-1)
            )
            q_i8 = blk_u8[..., 2:].view(torch.int8)
            res = (
                (q_i8.to(torch.float32) * s_f16.to(torch.float32).unsqueeze(-1))
                .reshape(out_shape)
                .to(dtype=target_dtype)
            )
            dst_t.copy_(res)

    if target_dtype == torch.float16:
        nonfin_out = (~torch.all(torch.isfinite(out_k))) | (
            ~torch.all(torch.isfinite(out_v))
        )
        if bool(nonfin_out):
            raise _codec_error(
                f"{what} Q8_0 cast to {target_dtype} produced non-finite value"
            )
    return out_k, out_v


def dequant_hybrid_int8_g32_recurrent_batched(
    raw_u8: torch.Tensor,
    n_elements: int,
    target_dtype: torch.dtype,
    what: str = "Hybrid Int8Group32 recurrent state",
    *,
    out_checks: list[tuple[str, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Validate canonical ``Int8Group32`` and dequantize ``(L, encoded_len)``
    uint8 recurrent state bytes (e.g. 30 Qwen4 GDN layers) on device in one
    batched pass -> ``(L, n_elements)`` in ``target_dtype``.

    When ``out_checks`` is supplied, device-resident boolean failure flags are
    appended with zero host synchronizations so the caller can combine all
    recurrent validation checks into a single reduction (F7, F10).
    """
    n_layers = int(raw_u8.shape[0])
    if n_elements == 0:
        return torch.empty((n_layers, 0), dtype=target_dtype, device=raw_u8.device)

    gs = HYBRID_RECURRENT_GROUP_SIZE
    full_groups = n_elements // gs
    rem = n_elements - full_groups * gs
    full_bytes = full_groups * (2 + gs)
    exp_len = full_bytes + ((2 + rem) if rem > 0 else 0)
    if int(raw_u8.shape[1]) != exp_len:
        raise _codec_error(
            f"{what} Int8Group32 length {raw_u8.shape[1]} != expected {exp_len}"
        )

    local_checks: list[tuple[str, torch.Tensor]] = (
        out_checks if out_checks is not None else []
    )
    out = torch.empty((n_layers, n_elements), dtype=target_dtype, device=raw_u8.device)
    if full_groups > 0:
        full_view = raw_u8[:, :full_bytes].reshape(n_layers, full_groups, 2 + gs)
        s_i16 = (
            full_view[:, :, :2]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int16)
            .squeeze(-1)
        )
        q_i8 = full_view[:, :, 2:].view(torch.int8)
        _check_canonical_int8_g32_device(q_i8, s_i16, what, out_checks=local_checks)
        s_f32 = s_i16.view(torch.float16).to(torch.float32)
        vals = (q_i8.to(torch.float32) * s_f32.unsqueeze(-1)).reshape(
            n_layers, full_groups * gs
        )
        out[:, : full_groups * gs].copy_(vals.to(dtype=target_dtype))

    if rem > 0:
        tail_view = raw_u8[:, full_bytes:]
        s_i16_t = (
            tail_view[:, :2]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int16)
        )
        q_i8_t = tail_view[:, 2 : 2 + rem].view(torch.int8).unsqueeze(1)
        _check_canonical_int8_g32_device(
            q_i8_t, s_i16_t, f"{what} tail", out_checks=local_checks
        )
        s_f32_t = s_i16_t.view(torch.float16).to(torch.float32)
        vals_t = q_i8_t.squeeze(1).to(torch.float32) * s_f32_t
        out[:, full_groups * gs :].copy_(vals_t.to(dtype=target_dtype))

    if target_dtype != torch.float32:
        local_checks.append(
            (
                f"{what} cast to {target_dtype} produced non-finite value",
                ~torch.all(torch.isfinite(out)),
            )
        )

    if out_checks is None and local_checks:
        any_bad = torch.stack(
            [
                flag.to(device=raw_u8.device, dtype=torch.bool)
                for _, flag in local_checks
            ]
        ).any()
        if bool(any_bad):
            for err_msg, flag in local_checks:
                if bool(flag):
                    raise _codec_error(err_msg)
    return out


def scatter_kv_layers_batched(
    dst_bufs: Sequence[torch.Tensor],
    src_tensors: Sequence[torch.Tensor],
    slot_ids: torch.Tensor,
    *,
    is_hnd: bool,
    page_size: int = 1,
    rollback_journal: list[tuple[torch.Tensor, torch.Tensor, bool, int]] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, bool, int]]:
    """Scatter ``src_tensors[i]`` ``[T, H, D]`` into SGLang KV buffer
    ``dst_bufs[i]`` (3D ``[S, H, D]`` NHD or 4D ``[P, H, PS, D]`` HND) at
    ``slot_ids`` ``[T]``.

    Uses a single batched Triton kernel launch on CUDA/ROCm when buffers share
    a 2-byte floating dtype (BF16/FP16) and identical layout/strides with
    ``len(dst_bufs) > 1``; falls back cleanly to per-buffer indexing otherwise.
    Records every touched ``(dst_buf, slot_ids, is_hnd, page_size)`` entry into
    ``rollback_journal`` BEFORE mutating it so partial failures scrub every
    already-written buffer cleanly (F2).
    """
    n_entries = len(dst_bufs)
    if n_entries == 0:
        return []
    if len(src_tensors) != n_entries:
        raise ValueError(
            f"dst_bufs ({n_entries}) and src_tensors ({len(src_tensors)}) length mismatch"
        )
    first_dst = dst_bufs[0]
    first_src = src_tensors[0]
    idx = (
        slot_ids
        if slot_ids.device == first_dst.device and slot_ids.dtype == torch.int64
        else slot_ids.to(device=first_dst.device, dtype=torch.int64, non_blocking=True)
    )
    written = [(buf, idx, is_hnd, page_size) for buf in dst_bufs]
    num_tokens = int(idx.numel())
    if num_tokens == 0:
        return written

    can_triton = (
        HAS_TRITON
        and first_dst.is_cuda
        and first_dst.element_size() == 2
        and n_entries > 1
        and (
            (is_hnd and first_dst.ndim == 4 and page_size >= 1)
            or (not is_hnd and first_dst.ndim == 3)
        )
        and all(
            b.device == first_dst.device
            and b.dtype == first_dst.dtype
            and b.shape[1:] == first_dst.shape[1:]
            and b.stride() == first_dst.stride()
            and s.device == first_dst.device
            and s.dtype == first_dst.dtype
            and s.shape == first_src.shape
            and s.stride() == first_src.stride()
            for b, s in zip(dst_bufs, src_tensors, strict=True)
        )
    )
    if can_triton:
        dst_ptrs = torch.tensor(
            [b.data_ptr() for b in dst_bufs],
            dtype=torch.uint64,
            device=first_dst.device,
        )
        src_ptrs = torch.tensor(
            [s.data_ptr() for s in src_tensors],
            dtype=torch.uint64,
            device=first_dst.device,
        )
        num_heads = int(first_dst.shape[1])
        head_dim = int(first_dst.shape[-1])
        block_d = min(1024, _next_power_of_2(head_dim))
        if is_hnd:
            dst_stride_outer = first_dst.stride(0)
            dst_stride_h = first_dst.stride(1)
            dst_stride_inner = first_dst.stride(2)
            dst_stride_d = first_dst.stride(3)
        else:
            dst_stride_outer = first_dst.stride(0)
            dst_stride_h = first_dst.stride(1)
            dst_stride_inner = 0
            dst_stride_d = first_dst.stride(2)
        if rollback_journal is not None:
            rollback_journal.extend(written)
        _scatter_kv_layers_batched_kernel[(num_tokens, n_entries)](
            dst_ptrs,
            src_ptrs,
            idx.contiguous(),
            dst_stride_outer,
            dst_stride_h,
            dst_stride_inner,
            dst_stride_d,
            first_src.stride(0),
            first_src.stride(1),
            first_src.stride(2),
            num_tokens,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            IS_HND=is_hnd,
            PAGE_SIZE=page_size,
        )
        return written

    page_idx = idx // page_size if is_hnd else None
    page_off = idx % page_size if is_hnd else None
    for entry, src_t in zip(written, src_tensors, strict=True):
        dst_buf, entry_idx, _, _ = entry
        src_dev = (
            src_t
            if src_t.device == dst_buf.device
            else src_t.to(dst_buf.device, non_blocking=True)
        )
        if rollback_journal is not None:
            rollback_journal.append(entry)
        if is_hnd:
            assert page_idx is not None and page_off is not None
            dst_buf[page_idx, :, page_off, :] = src_dev
        else:
            dst_buf[entry_idx] = src_dev
    return written


# ---------------------------------------------------------------------------
# Startup Kernel & ROCm AITER / Triton Prefix-Prefill Warmup (Issues 8 & 11)
# ---------------------------------------------------------------------------


def _collect_pool_kv_tensors(token_to_kv_pool: Any) -> list[torch.Tensor]:
    if token_to_kv_pool is None:
        return []
    if isinstance(token_to_kv_pool, Mapping):
        return [t for t in token_to_kv_pool.values() if isinstance(t, torch.Tensor)]
    if isinstance(token_to_kv_pool, (list, tuple)):
        return [t for t in token_to_kv_pool if isinstance(t, torch.Tensor)]

    tensors: list[torch.Tensor] = []
    for attr in ("full_kv_pool", "swa_kv_pool"):
        sub = getattr(token_to_kv_pool, attr, None)
        if sub is not None and sub is not token_to_kv_pool:
            tensors.extend(_collect_pool_kv_tensors(sub))
    for buf_attr in ("k_buffer", "v_buffer"):
        bufs = getattr(token_to_kv_pool, buf_attr, None)
        if isinstance(bufs, (list, tuple)):
            tensors.extend(t for t in bufs if isinstance(t, torch.Tensor))
    return tensors


def warmup_mongrelkv_kernels(
    token_to_kv_pool: Any,
    *,
    include_swa_prep: bool = True,
) -> int:
    """Pre-compile all MongrelKV Triton kernels on tiny 1-token dummy GPU
    tensors matching every unique attention KV geometry in ``token_to_kv_pool``
    so Req 0 incurs zero cold-start Triton JIT compilation stall.

    Covers:
    - BF16 batched dequant path sanity launch
    - ``_dequant_int8_g32_kv_kernel``
    - ``_dequant_int4_g32_kv_kernel``
    - ``_dequant_q8_0_kv_kernel``
    - ``_scatter_kv_layers_batched_kernel`` (per unique NHD/HND, ``page_size``,
      ``num_heads``, ``head_dim``, ``dtype``)
    - ``_prepare_swa_window_lens_kernel`` (``HAS_SWA_MIN_POS=False`` & ``True``)

    Safely returns ``0`` on CPU tensors, empty pools, or non-Triton / non-CUDA
    environments. Never mutates ``token_to_kv_pool``.
    """
    if token_to_kv_pool is None or not HAS_TRITON or not torch.cuda.is_available():
        return 0

    tensors = _collect_pool_kv_tensors(token_to_kv_pool)
    dequant_specs: list[tuple[torch.dtype, torch.device, int]] = []
    seen_dequant: set[tuple[torch.dtype, torch.device, int]] = set()
    scatter_specs: list[tuple[torch.dtype, torch.device, int, int, bool, int]] = []
    seen_scatter: set[tuple[torch.dtype, torch.device, int, int, bool, int]] = set()
    devices: list[torch.device] = []
    seen_devices: set[torch.device] = set()

    for t in tensors:
        if not t.is_cuda:
            continue
        if t.device not in seen_devices:
            seen_devices.add(t.device)
            devices.append(t.device)
        if t.ndim not in (3, 4) or t.dtype not in (torch.bfloat16, torch.float16):
            continue
        is_hnd = t.ndim == 4
        if is_hnd:
            _, num_heads, page_size, head_dim = (int(d) for d in t.shape)
        else:
            _, num_heads, head_dim = (int(d) for d in t.shape)
            page_size = 1
        if (
            num_heads <= 0
            or page_size <= 0
            or head_dim < 32
            or head_dim % 32 != 0
            or int(t.stride(-1)) != 1
        ):
            continue
        dq_key = (t.dtype, t.device, head_dim)
        if dq_key not in seen_dequant:
            seen_dequant.add(dq_key)
            dequant_specs.append(dq_key)
        sc_key = (t.dtype, t.device, num_heads, head_dim, is_hnd, page_size)
        if sc_key not in seen_scatter:
            seen_scatter.add(sc_key)
            scatter_specs.append(sc_key)

    if not devices:
        return 0

    launched = 0
    groups_per_block = 32
    for dtype, device, head_dim in dequant_specs:
        n_groups = head_dim // 32
        grid = (_cdiv(n_groups, groups_per_block),)
        out_k = torch.empty((1, head_dim), dtype=dtype, device=device)
        out_v = torch.empty((1, head_dim), dtype=dtype, device=device)
        k_s = torch.zeros((n_groups,), dtype=torch.float16, device=device)
        v_s = torch.zeros((n_groups,), dtype=torch.float16, device=device)

        # Warm BF16 batched helper
        bf16_dummy = torch.zeros((1, 1, 1, head_dim), dtype=torch.int16, device=device)
        dequant_mkkv_bf16_kv_batched(bf16_dummy, bf16_dummy, dtype)
        launched += 1

        k_q = torch.zeros((n_groups, 32), dtype=torch.int8, device=device)
        v_q = torch.zeros((n_groups, 32), dtype=torch.int8, device=device)
        _dequant_int8_g32_kv_kernel[grid](
            k_q,
            k_s,
            v_q,
            v_s,
            out_k,
            out_v,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

        k_p = torch.zeros((n_groups, 16), dtype=torch.int8, device=device)
        v_p = torch.zeros((n_groups, 16), dtype=torch.int8, device=device)
        _dequant_int4_g32_kv_kernel[grid](
            k_p,
            k_s,
            v_p,
            v_s,
            out_k,
            out_v,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

        k_u8 = torch.zeros((n_groups, 34), dtype=torch.uint8, device=device)
        v_u8 = torch.zeros((n_groups, 34), dtype=torch.uint8, device=device)
        _dequant_q8_0_kv_kernel[grid](
            k_u8,
            v_u8,
            out_k,
            out_v,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

    for dtype, device, num_heads, head_dim, is_hnd, page_size in scatter_specs:
        if is_hnd:
            d0 = torch.empty(
                (1, num_heads, page_size, head_dim), dtype=dtype, device=device
            )
            d1 = torch.empty(
                (1, num_heads, page_size, head_dim), dtype=dtype, device=device
            )
        else:
            d0 = torch.empty((2, num_heads, head_dim), dtype=dtype, device=device)
            d1 = torch.empty((2, num_heads, head_dim), dtype=dtype, device=device)
        s0 = torch.zeros((1, num_heads, head_dim), dtype=dtype, device=device)
        s1 = torch.zeros((1, num_heads, head_dim), dtype=dtype, device=device)
        slots = torch.zeros((1,), dtype=torch.int64, device=device)
        scatter_kv_layers_batched(
            [d0, d1], [s0, s1], slots, is_hnd=is_hnd, page_size=page_size
        )
        launched += 1

    if include_swa_prep and _prepare_swa_window_lens_kernel is not None:
        for device in devices:
            rp = torch.zeros((1,), dtype=torch.int64, device=device)
            sl = torch.ones((1,), dtype=torch.int32, device=device)
            min_p = torch.zeros((2,), dtype=torch.int32, device=device)
            out_w = torch.empty((1,), dtype=torch.int32, device=device)
            out_s = torch.empty((1,), dtype=torch.int32, device=device)
            for has_min in (False, True):
                _prepare_swa_window_lens_kernel[(1,)](
                    rp,
                    sl,
                    min_p,
                    out_w,
                    out_s,
                    1,
                    16,
                    HAS_SWA_MIN_POS=has_min,
                    BLOCK_SIZE=1024,
                )
                launched += 1

    return launched


def build_rocm_aiter_prefix_prefill_warmup_shapes(
    *,
    page_size: int,
    max_num_batched_tokens: int,
    max_model_len: int,
    max_num_reqs: int,
) -> tuple[tuple[int, int, int], ...]:
    """Return generic ``(extend_tokens_total, cached_prefix_len, num_reqs)``
    warmup shapes covering ROCm AITER Triton unified-attention prefix-prefill
    and segmented 3D split-KV ``reduce_segments`` specialization bands.

    - 2D prefix-prefill (``max_seqlen_k <= 512``): ``max_seqlen_q`` bands
      (``<= 16``, ``17..64``, ``> 64``, ``> 128``, ``>= 256``), 16-token
      aligned vs unaligned query lengths, single vs multi-sequence batches.
    - 3D split-KV + ``reduce_segments`` (``max_seqlen_k > 512``):
      ``NUM_SEGMENTS_PER_SEQ`` bands across cached prefix lengths (512, 1024,
      2048, 4096) for both prefill (``qlen > 1``) and decode (``qlen == 1``),
      and ``num_seqs == 1`` vs ``num_seqs > 1``.
    """
    if max_num_batched_tokens <= 0 or max_model_len <= 1 or max_num_reqs <= 0:
        return ()

    bs = max(16, int(page_size))
    candidates_2d = (
        (16, bs, 1),
        (17, bs, 1),
        (64, 2 * bs, 1),
        (65, 2 * bs, 1),
        (128, 4 * bs, 1),
        (129, 4 * bs, 1),
        (256, 4 * bs, 1),
        (65, 2 * bs, 2),
    )
    candidates_3d = (
        (17, 512, 1),
        (17, 1024, 1),
        (17, 2048, 1),
        (17, 4096, 1),
        (384, 512, 1),
        (2, 512, 2),
        (2, 1024, 2),
        (2, 2048, 2),
        (2, 4096, 2),
        (1, 512, 1),
        (1, 1024, 1),
        (1, 2048, 1),
        (1, 4096, 1),
        (1, 512, 2),
        (1, 1024, 2),
        (1, 2048, 2),
        (1, 4096, 2),
    )

    shapes: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for is_3d, group in ((False, candidates_2d), (True, candidates_3d)):
        for q_per_req, raw_ctx, reqs in group:
            if reqs > max_num_reqs:
                continue
            total_tokens = q_per_req * reqs
            if total_tokens > max_num_batched_tokens or q_per_req >= max_model_len:
                continue
            ctx = min(raw_ctx, max_model_len - q_per_req)
            if ctx <= 0:
                continue
            if is_3d and (q_per_req + ctx) <= 512:
                continue
            entry = (total_tokens, ctx, reqs)
            if entry not in seen:
                seen.add(entry)
                shapes.append(entry)

    if not shapes:
        q = min(16, max_num_batched_tokens, max_model_len - 1)
        ctx = min(bs, max_model_len - q)
        if q >= 1 and ctx >= 1:
            shapes.append((q, ctx, 1))

    return tuple(shapes)


def build_triton_prefix_prefill_warmup_shapes(
    *,
    page_size: int,
    max_num_batched_tokens: int,
    max_model_len: int,
    max_num_reqs: int,
) -> tuple[tuple[int, int, int], ...]:
    """Return compact generic ``(extend_tokens_total, cached_prefix_len, num_reqs)``
    warmup shapes for SGLang's Triton attention backend covering cached-prefix
    prefill (``cached > 0, extend > 1``) for single and multi-sequence batches."""
    if max_num_batched_tokens <= 0 or max_model_len <= 1 or max_num_reqs <= 0:
        return ()

    bs = max(16, int(page_size))
    candidates = (
        (17, bs, 1),
        (17, bs, 2),
        (2, bs, 1),
        (2, bs, 2),
        (65, 2 * bs, 1),
        (65, 2 * bs, 2),
    )
    shapes: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for q_per_req, raw_ctx, reqs in candidates:
        if reqs > max_num_reqs:
            continue
        total_tokens = q_per_req * reqs
        if total_tokens > max_num_batched_tokens or q_per_req >= max_model_len:
            continue
        ctx = min(raw_ctx, max_model_len - q_per_req)
        if ctx <= 0:
            continue
        entry = (total_tokens, ctx, reqs)
        if entry not in seen:
            seen.add(entry)
            shapes.append(entry)
    return tuple(shapes)


def resolve_prefix_prefill_warmup_consensus(
    *,
    local_has_target_backend: bool,
    local_ready: bool,
    local_is_aiter: bool = False,
    pp_group: Any = None,
    tp_group: Any = None,
    out_use_aiter: list[bool] | None = None,
) -> bool:
    """Coordinate TP/PP consensus before running collective warmup dummy
    forwards so pipeline or tensor-parallel stages never deadlock when only a
    subset of stages own target attention layers."""
    has_backend_int = 1 if local_has_target_backend else 0
    ready_int = 1 if local_ready else 0
    is_aiter_int = 1 if local_is_aiter else 0

    for grp in (tp_group, pp_group):
        if grp is None:
            continue
        world_size = int(getattr(grp, "world_size", 1) or 1)
        if world_size <= 1:
            continue
        cpu_all_reduce = getattr(grp, "cpu_all_reduce_", None)
        cpu_group = getattr(grp, "cpu_group", None)
        vec = torch.tensor(
            [has_backend_int, ready_int, is_aiter_int], dtype=torch.int64
        )
        if callable(cpu_all_reduce):
            cpu_all_reduce(vec)
        elif cpu_group is not None and torch.distributed.is_initialized():
            torch.distributed.all_reduce(vec, group=cpu_group)
        else:
            # Conservative fail-closed: avoid risking a collective hang.
            return False
        has_backend_int = 1 if int(vec[0].item()) > 0 else 0
        ready_int = 1 if int(vec[1].item()) == world_size else 0
        is_aiter_int = 1 if int(vec[2].item()) > 0 else 0
        if has_backend_int == 0 or ready_int == 0:
            return False

    if out_use_aiter is not None:
        out_use_aiter.clear()
        out_use_aiter.append(bool(is_aiter_int > 0))
    return bool(has_backend_int > 0 and ready_int > 0)


def warmup_prefix_prefill_attention(
    model_runner: Any,
    *,
    run_dummy_extend: Any = None,
    is_rocm: bool | None = None,
) -> int:
    """Warm up ROCm AITER / Triton prefix-prefill (``cached > 0, extend > 1``)
    attention kernels during engine startup with TP/PP consensus so Req 0/1 do
    not pay 70-620 ms cold-start Triton JIT spikes (Issues 8 & 11).

    Uses padding row 0 / scratch slots and never mutates active request slots.
    Returns the number of warmup shapes executed.
    """
    if getattr(model_runner, "is_draft_worker", False):
        return 0
    if getattr(model_runner, "device", "cpu") != "cuda":
        return 0

    if is_rocm is None:
        try:
            from sglang.srt.platforms import current_platform

            is_rocm = bool(current_platform.is_rocm())
        except (ImportError, AttributeError, RuntimeError):
            is_rocm = False

    attn_backend = getattr(model_runner, "attn_backend", None)
    backend_name = type(attn_backend).__name__ if attn_backend is not None else ""
    is_aiter = "Aiter" in backend_name
    is_triton_attn = "Triton" in backend_name
    has_mongrelkv = getattr(model_runner, "mongrel_kv_policy", None) is not None

    local_has_target = (is_rocm and (is_aiter or is_triton_attn)) or (
        has_mongrelkv and (is_aiter or is_triton_attn)
    )

    model_config = getattr(model_runner, "model_config", None)
    is_encoder_decoder = bool(getattr(model_config, "is_encoder_decoder", False))
    is_generation = bool(getattr(model_config, "is_generation", True))
    max_model_len = int(getattr(model_config, "context_len", 0) or 0)
    page_size = int(getattr(model_runner, "page_size", 1) or 1)
    req_pool = getattr(model_runner, "req_to_token_pool", None)
    kv_pool = getattr(model_runner, "token_to_kv_pool", None)
    max_num_reqs = int(getattr(req_pool, "size", 0) or 0)
    row_width = int(getattr(req_pool, "row_width", 0) or 0)
    max_kv_tokens = int(getattr(kv_pool, "size", 0) or 0)
    server_args = getattr(model_runner, "server_args", None)
    max_batched = int(
        getattr(server_args, "chunked_prefill_size", 0)
        or getattr(server_args, "max_prefill_tokens", 0)
        or max_model_len
    )

    local_ready = (
        is_generation
        and not is_encoder_decoder
        and req_pool is not None
        and kv_pool is not None
        and max_model_len > 1
        and max_num_reqs > 0
        and max_kv_tokens > 0
        and max_batched > 0
    )

    pp_group = getattr(model_runner, "pp_group", None)
    tp_group = getattr(model_runner, "tp_group", None)
    if pp_group is None:
        try:
            from sglang.srt.distributed import get_pp_group

            pp_group = get_pp_group()
        except (ImportError, AssertionError, RuntimeError):
            pp_group = None
    if tp_group is None:
        try:
            from sglang.srt.distributed import get_tp_group

            tp_group = get_tp_group()
        except (ImportError, AssertionError, RuntimeError):
            tp_group = None

    use_aiter_out: list[bool] = []
    if not resolve_prefix_prefill_warmup_consensus(
        local_has_target_backend=local_has_target,
        local_ready=local_ready,
        local_is_aiter=is_aiter,
        pp_group=pp_group,
        tp_group=tp_group,
        out_use_aiter=use_aiter_out,
    ):
        return 0
    agreed_aiter = use_aiter_out[0] if use_aiter_out else is_aiter

    eff_max_len = min(max_model_len, max_kv_tokens)
    if row_width > 0:
        eff_max_len = min(eff_max_len, row_width)
    if agreed_aiter:
        shapes = build_rocm_aiter_prefix_prefill_warmup_shapes(
            page_size=page_size,
            max_num_batched_tokens=max_batched,
            max_model_len=eff_max_len,
            max_num_reqs=max_num_reqs,
        )
    else:
        shapes = build_triton_prefix_prefill_warmup_shapes(
            page_size=page_size,
            max_num_batched_tokens=max_batched,
            max_model_len=eff_max_len,
            max_num_reqs=max_num_reqs,
        )
    if not shapes:
        return 0

    if run_dummy_extend is not None:
        executed = 0
        for total_tokens, cached_len, num_reqs in shapes:
            run_dummy_extend(total_tokens, cached_len, num_reqs)
            executed += 1
        return executed

    # Live runner dummy extend warmup on padding row 0 (non-destructive).
    if not hasattr(model_runner, "forward"):
        return 0
    try:
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
    except ImportError:
        return 0

    device = torch.device(model_runner.device)
    executed = 0
    logger.info(
        "Warming up %s prefix-prefill kernels (%d shapes).",
        backend_name,
        len(shapes),
    )
    with torch.inference_mode():
        for total_tokens, cached_len, num_reqs in shapes:
            q_per_req = total_tokens // num_reqs
            if q_per_req <= 0:
                continue
            try:
                input_ids = torch.zeros(
                    (total_tokens,), dtype=torch.int64, device=device
                )
                req_pool_indices = torch.zeros(
                    (num_reqs,), dtype=torch.int64, device=device
                )
                prefix_lens = torch.full(
                    (num_reqs,), cached_len, dtype=torch.int32, device=device
                )
                extend_lens = torch.full(
                    (num_reqs,), q_per_req, dtype=torch.int32, device=device
                )
                seq_lens = prefix_lens + extend_lens
                out_cache_loc = torch.zeros(
                    (total_tokens,), dtype=torch.int64, device=device
                )
                pos_parts = [
                    torch.arange(
                        cached_len,
                        cached_len + q_per_req,
                        dtype=torch.int64,
                        device=device,
                    )
                    for _ in range(num_reqs)
                ]
                positions = torch.cat(pos_parts, dim=0)
                fb = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=num_reqs,
                    input_ids=input_ids,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    out_cache_loc=out_cache_loc,
                    seq_lens_sum=int((cached_len + q_per_req) * num_reqs),
                    positions=positions,
                    extend_num_tokens=total_tokens,
                    extend_seq_lens=extend_lens,
                    extend_prefix_lens=prefix_lens,
                    extend_seq_lens_cpu=[q_per_req] * num_reqs,
                    extend_prefix_lens_cpu=[cached_len] * num_reqs,
                    seq_lens_cpu=seq_lens.cpu(),
                    req_to_token_pool=req_pool,
                    token_to_kv_pool=kv_pool,
                    attn_backend=attn_backend,
                )
                attn_backend.init_forward_metadata(fb)
                model_runner.forward(fb)
                executed += 1
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                logger.debug(
                    "Skipping prefix-prefill warmup shape (%d, %d, %d) on %s: %s",
                    total_tokens,
                    cached_len,
                    num_reqs,
                    backend_name,
                    exc,
                )
                break
    return executed
