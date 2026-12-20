"""Persistent Triton UVM KV-swap kernel for HiCache ``page_first_direct`` pools.

Replaces ``cudaMemcpyBatchAsync`` per-(page, layer) descriptor loops
(``transfer_kv_per_layer_direct_pf_lf`` / ``transfer_kv_all_layer_direct_lf_pf``)
with a single persistent Triton kernel launch per call over unified virtual
addressing (UVA / pinned host memory), preserving:
  - exact ``page_first_direct`` host layout (100% compatible with Mooncake L3),
  - exact per-layer ``LayerDoneCounter`` events in ``L2TransferEngine``,
  - exact stream ordering on ``host_to_device_stream`` / ``device_to_host_stream``,
  - zero recompilation across runtime page counts, layer counts, or page sizes
    (no ``tl.constexpr`` on runtime dimensions; ``do_not_specialize`` on scalars).

Env controls (default OFF = exact stock DMA behavior):
  - ``SGLANG_HICACHE_TRITON_UVA_SWAP=1`` (default ``False``)
  - ``SGLANG_HICACHE_TRITON_UVA_SWAP_SMS=64`` (persistent grid CTAs, default 64)
  - ``SGLANG_HICACHE_TRITON_UVA_SWAP_MIN_ITEMS=16`` (below this many page-layer
    copies, DMA submits faster than a kernel launch)
  - ``SGLANG_HICACHE_TRITON_UVA_SWAP_LOG_INTERVAL_S=30`` (periodic throughput summary)
"""

from __future__ import annotations

import logging
from sglang.srt.environ import envs
import threading
import time
import weakref
from typing import Optional, Sequence

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

logger = logging.getLogger(__name__)

# 1024 x int64 = 8192 bytes per streaming chunk.
_BLOCK_WORDS = 1024
_DEFAULT_SMS = 64
_DEFAULT_MIN_ITEMS = 16
_DEFAULT_LOG_S = 30.0
_NUM_WARPS = 8


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "host_base_ptr",
            "num_pages",
            "num_layers",
            "start_layer_id",
            "host_stride0_bytes",
            "host_stride1_bytes",
            "dev_stride0_bytes",
            "copy_words",
        ],
        do_not_specialize_on_alignment=[
            "host_base_ptr",
            "num_pages",
            "num_layers",
            "start_layer_id",
            "host_stride0_bytes",
            "host_stride1_bytes",
            "dev_stride0_bytes",
            "copy_words",
        ],
    )
    def _triton_uva_swap_pf_lf_kernel(
        host_base_ptr,
        dev_layer_ptrs_ptr,
        host_page_ids_ptr,
        dev_tok_ids_ptr,
        num_pages,
        num_layers,
        start_layer_id,
        host_stride0_bytes,
        host_stride1_bytes,
        dev_stride0_bytes,
        copy_words,
        IS_D2H: tl.constexpr,
        BLOCK_WORDS: tl.constexpr,
    ):
        """Persistent grid streaming 8-byte words between page_first_direct host
        memory and layer_first device buffers through UVA.

        Every dimension (``num_pages``, ``num_layers``, ``start_layer_id``,
        strides, ``copy_words``) is a runtime scalar so MLA (36,864 B) and DSA
        indexer (8,448 B) share the exact same compiled binary for all batch sizes.
        """
        pid = tl.program_id(0).to(tl.int64)
        num_ctas = tl.num_programs(0).to(tl.int64)
        n_pages = num_pages.to(tl.int64)
        n_layers = num_layers.to(tl.int64)
        total_items = n_pages * n_layers
        host_base = host_base_ptr.to(tl.int64)
        h_s0 = host_stride0_bytes.to(tl.int64)
        h_s1 = host_stride1_bytes.to(tl.int64)
        d_s0 = dev_stride0_bytes.to(tl.int64)
        l0 = start_layer_id.to(tl.int64)
        n_words = copy_words.to(tl.int64)
        offs = tl.arange(0, BLOCK_WORDS).to(tl.int64)

        item = pid
        while item < total_items:
            page_idx = item // n_layers
            layer_idx = item - page_idx * n_layers
            host_page_id = tl.load(host_page_ids_ptr + page_idx).to(tl.int64)
            dev_tok_id = tl.load(dev_tok_ids_ptr + page_idx).to(tl.int64)
            dev_base = tl.load(dev_layer_ptrs_ptr + layer_idx).to(tl.int64)

            host_addr = host_base + host_page_id * h_s0 + (l0 + layer_idx) * h_s1
            dev_addr = dev_base + dev_tok_id * d_s0

            h_ptr = host_addr.to(tl.pointer_type(tl.int64))
            d_ptr = dev_addr.to(tl.pointer_type(tl.int64))

            w = tl.zeros((), dtype=tl.int64)
            while w < n_words:
                idx = w + offs
                mask = idx < n_words
                if IS_D2H:
                    vals = tl.load(d_ptr + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(h_ptr + idx, vals, mask=mask)
                else:
                    vals = tl.load(h_ptr + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(d_ptr + idx, vals, mask=mask)
                w += BLOCK_WORDS
            item += num_ctas

else:
    _triton_uva_swap_pf_lf_kernel = None


class _TritonUvaSwapState:
    def __init__(self) -> None:
        self.enabled = envs.SGLANG_HICACHE_TRITON_UVA_SWAP.get()
        self.sms = max(1, envs.SGLANG_HICACHE_TRITON_UVA_SWAP_SMS.get())
        self.min_items = max(1, envs.SGLANG_HICACHE_TRITON_UVA_SWAP_MIN_ITEMS.get())
        self.log_interval_s = float(
            envs.SGLANG_HICACHE_TRITON_UVA_SWAP_LOG_INTERVAL_S.get()
        )
        self.t_log = time.monotonic()
        self.stats: dict[str, list[float]] = {}
        self.logged_fallbacks: set[tuple[str, str]] = set()
        self.announced = False
        self._lock = threading.Lock()

    def refresh(self) -> None:
        self.enabled = envs.SGLANG_HICACHE_TRITON_UVA_SWAP.get()

    def maybe_announce(self) -> None:
        if self.announced:
            return
        with self._lock:
            if self.announced:
                return
            self.announced = True
        logger.info(
            "HiCache Triton UVA swap active: enabled=%s sms=%d min_items=%d triton=%s",
            self.enabled,
            self.sms,
            self.min_items,
            HAS_TRITON,
        )

    def note_fallback(self, op: str, reason: str, items: int = 0) -> None:
        """Log the first occurrence of each fallback reason and count it in periodic stats."""
        self.maybe_announce()
        key = (op, reason)
        should_log = False
        with self._lock:
            if key not in self.logged_fallbacks:
                self.logged_fallbacks.add(key)
                should_log = True
        if should_log:
            logger.info(
                "HiCache Triton UVA swap fallback reason: op=%s reason=%s items=%d "
                "(enabled=%s sms=%d min_items=%d)",
                op,
                reason,
                items,
                self.enabled,
                self.sms,
                self.min_items,
            )
        self.note(f"fallback-{op}:{reason}", items, 0, 0.0)

    def note(self, key: str, items: int, nbytes: int, host_s: float) -> None:
        if self.log_interval_s <= 0:
            return
        with self._lock:
            s = self.stats.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            s[0] += 1.0
            s[1] += float(items)
            s[2] += float(nbytes)
            s[3] += host_s
            now = time.monotonic()
            if now - self.t_log >= self.log_interval_s:
                span, self.t_log = now - self.t_log, now
                stats, self.stats = self.stats, {}
                logger.info(
                    "HiCache Triton UVA swap (%.0fs): %s",
                    span,
                    "; ".join(
                        "%s calls=%d items=%d %.2fGB host=%.1fms (%.3fms/call)"
                        % (
                            k,
                            int(v[0]),
                            int(v[1]),
                            v[2] / 1e9,
                            v[3] * 1e3,
                            v[3] * 1e3 / max(v[0], 1.0),
                        )
                        for k, v in sorted(stats.items())
                    ),
                )


_STATE: Optional[_TritonUvaSwapState] = None


def _state() -> _TritonUvaSwapState:
    global _STATE
    if _STATE is None:
        _STATE = _TritonUvaSwapState()
    return _STATE


def reset_state_for_tests() -> None:
    """Reset cached env state (for unit tests only)."""
    global _STATE
    _STATE = None


def triton_uva_swap_enabled() -> bool:
    """True when ``SGLANG_HICACHE_TRITON_UVA_SWAP=1`` is active."""
    st = _state()
    st.refresh()
    return st.enabled


# Thread-local 1-entry cache for per-layer H2D loops: L2TransferEngine passes
# the exact same (host_indices, device_indices) tensors across all 18-21 layers
# on the same CUDA stream, so layer 0 uploads the page-ID pair once and layers
# 1..L-1 reuse it with zero H2D overhead.
_TLS = threading.local()


def _prepare_page_ids_gpu(
    host_indices: torch.Tensor,
    dev_indices: torch.Tensor,
    page_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return ``(host_page_ids_gpu, dev_tok_ids_gpu, num_pages)`` on ``device``."""
    stream_id = (
        torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0
    )
    h_ver = getattr(host_indices, "_version", -1)
    d_ver = getattr(dev_indices, "_version", -1)
    cache = getattr(_TLS, "idx_cache", None)
    if cache is not None:
        c_h_ref, c_d_ref, c_h_ver, c_d_ver, c_ps, c_dev, c_stream, c_pair, c_n = cache
        if (
            c_h_ref() is host_indices
            and c_d_ref() is dev_indices
            and c_h_ver == h_ver
            and c_d_ver == d_ver
            and c_ps == page_size
            and c_dev == device
            and c_stream == stream_id
        ):
            return c_pair[0], c_pair[1], c_n

    if page_size > 1:
        host_pages = host_indices[::page_size] // page_size
        dev_toks = dev_indices[::page_size]
    else:
        host_pages = host_indices
        dev_toks = dev_indices

    n = int(host_pages.numel())
    if n == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        return empty, empty, 0

    if host_pages.device == device and dev_toks.device == device:
        h_gpu = host_pages.to(dtype=torch.int64).contiguous()
        d_gpu = dev_toks.to(dtype=torch.int64).contiguous()
        pair = (h_gpu, d_gpu)
    elif dev_toks.device == device:
        # Pagewise fast path leaves device_indices on CUDA and host_indices on CPU:
        # keep dev_toks on GPU (zero GPU->CPU sync) and async-upload host_pages only.
        d_gpu = dev_toks.to(dtype=torch.int64).contiguous()
        h_cpu = host_pages.to(device="cpu", dtype=torch.int64)
        h_pin = torch.empty((n,), dtype=torch.int64, pin_memory=(device.type == "cuda"))
        h_pin.copy_(h_cpu)
        h_gpu = h_pin.to(device=device, non_blocking=True)
        pair = (h_gpu, d_gpu)
    elif host_pages.device == device:
        h_gpu = host_pages.to(dtype=torch.int64).contiguous()
        d_cpu = dev_toks.to(device="cpu", dtype=torch.int64)
        d_pin = torch.empty((n,), dtype=torch.int64, pin_memory=(device.type == "cuda"))
        d_pin.copy_(d_cpu)
        d_gpu = d_pin.to(device=device, non_blocking=True)
        pair = (h_gpu, d_gpu)
    else:
        # Pack both 1-D index arrays into one pinned host buffer and issue a
        # single async H2D copy. PyTorch's CachingHostAllocator tracks the
        # active stream before recycling pinned memory, avoiding CPU/GPU races.
        h_cpu = host_pages.to(device="cpu", dtype=torch.int64)
        d_cpu = dev_toks.to(device="cpu", dtype=torch.int64)
        packed_cpu = torch.empty((2, n), dtype=torch.int64, pin_memory=(device.type == "cuda"))
        packed_cpu[0].copy_(h_cpu)
        packed_cpu[1].copy_(d_cpu)
        packed_gpu = packed_cpu.to(device=device, non_blocking=True)
        pair = (packed_gpu[0], packed_gpu[1])

    _TLS.idx_cache = (
        weakref.ref(host_indices),
        weakref.ref(dev_indices),
        h_ver,
        d_ver,
        page_size,
        device,
        stream_id,
        pair,
        n,
    )
    return pair[0], pair[1], n


def _can_use_kernel(
    *,
    host_buf: torch.Tensor,
    dev_buf: torch.Tensor,
    page_size: int,
    pin_memory: bool,
    total_items: int,
) -> tuple[bool, int, int, int, int, str]:
    """Validate UVA alignment and geometry.

    Returns ``(ok, copy_bytes, h_s0, h_s1, d_s0, reason)`` where ``reason`` is
    ``""`` on success or a structured diagnostic token on fallback.
    """
    if not HAS_TRITON:
        return False, 0, 0, 0, 0, "triton_unavailable"
    if not pin_memory:
        return False, 0, 0, 0, 0, "host_not_pinned"
    if dev_buf.device.type != "cuda" or host_buf.device.type != "cpu":
        return (
            False,
            0,
            0,
            0,
            0,
            f"unexpected_devices(host={host_buf.device.type},dev={dev_buf.device.type})",
        )
    if host_buf.ndim < 2 or dev_buf.ndim < 1:
        return (
            False,
            0,
            0,
            0,
            0,
            f"unexpected_ndim(host={host_buf.ndim},dev={dev_buf.ndim})",
        )
    st = _state()
    if total_items < st.min_items:
        return False, 0, 0, 0, 0, f"below_min_items({total_items}<{st.min_items})"
    elem_size = int(host_buf.element_size())
    dev_elem_size = int(dev_buf.element_size())
    if dev_elem_size != elem_size:
        return False, 0, 0, 0, 0, f"elem_size_mismatch(host={elem_size},dev={dev_elem_size})"
    h_s0 = int(host_buf.stride(0)) * elem_size
    h_s1 = int(host_buf.stride(1)) * elem_size
    d_s0 = int(dev_buf.stride(0)) * elem_size
    copy_bytes = int(page_size) * d_s0
    if copy_bytes <= 0 or copy_bytes > h_s1:
        return (
            False,
            0,
            0,
            0,
            0,
            f"copy_bytes_invalid(copy={copy_bytes},h_s1={h_s1})",
        )
    if (
        (copy_bytes & 7) != 0
        or (h_s0 & 7) != 0
        or (h_s1 & 7) != 0
        or (d_s0 & 7) != 0
        or (int(host_buf.data_ptr()) & 7) != 0
        or (int(dev_buf.data_ptr()) & 7) != 0
    ):
        return (
            False,
            0,
            0,
            0,
            0,
            "unaligned_8B("
            f"copy={copy_bytes},h_s0={h_s0},h_s1={h_s1},d_s0={d_s0},"
            f"h_ptr={int(host_buf.data_ptr()) & 7},d_ptr={int(dev_buf.data_ptr()) & 7})",
        )
    return True, copy_bytes, h_s0, h_s1, d_s0, ""


def _validate_dev_bufs(
    dev_bufs: Sequence[torch.Tensor],
    dev0: torch.Tensor,
    d_s0: int,
) -> str:
    """Return ``""`` if all device layer buffers match ``dev0``'s stride/alignment, else reason."""
    elem_size = int(dev0.element_size())
    for i, buf in enumerate(dev_bufs[1:], start=1):
        if (
            buf.device != dev0.device
            or int(buf.element_size()) != elem_size
            or int(buf.stride(0)) * elem_size != d_s0
            or (int(buf.data_ptr()) & 7) != 0
        ):
            return f"non_uniform_dev_buf(layer_offset={i})"
    return ""


def triton_uva_swap_per_layer_pf_lf(
    *,
    host_buf: torch.Tensor,
    dev_buf: torch.Tensor,
    host_indices: torch.Tensor,
    dev_indices: torch.Tensor,
    host_layer_id: int,
    page_size: int,
    pin_memory: bool = True,
    dev_ptr_tensor: Optional[torch.Tensor] = None,
) -> bool:
    """Single-launch persistent Triton H2D copy for one layer (``page_first_direct`` -> device).

    Returns ``True`` if executed via Triton kernel, ``False`` to fall back to DMA.
    Preserves per-layer ``LayerDoneCounter`` events in ``L2TransferEngine``.
    """
    st = _state()
    st.refresh()
    if not st.enabled:
        return False
    st.maybe_announce()
    num_tokens = int(host_indices.numel())
    if num_tokens == 0:
        return True
    if page_size <= 0 or (num_tokens % page_size) != 0:
        st.note_fallback("h2d-per-layer", f"bad_page_size(tokens={num_tokens},ps={page_size})")
        return False
    num_pages = num_tokens // page_size
    ok, copy_bytes, h_s0, h_s1, d_s0, reason = _can_use_kernel(
        host_buf=host_buf,
        dev_buf=dev_buf,
        page_size=page_size,
        pin_memory=pin_memory,
        total_items=num_pages,
    )
    if not ok:
        st.note_fallback("h2d-per-layer", reason, items=num_pages)
        return False

    t0 = time.perf_counter()
    device = dev_buf.device
    h_pages_gpu, d_toks_gpu, n = _prepare_page_ids_gpu(
        host_indices, dev_indices, page_size, device
    )
    if n == 0:
        return True

    if dev_ptr_tensor is not None and dev_ptr_tensor.device == device and dev_ptr_tensor.numel() == 1:
        dev_ptrs = dev_ptr_tensor
    else:
        dev_ptrs = torch.tensor([dev_buf.data_ptr()], dtype=torch.uint64, device=device)

    grid_x = min(st.sms, n)
    _triton_uva_swap_pf_lf_kernel[(grid_x,)](
        int(host_buf.data_ptr()),
        dev_ptrs,
        h_pages_gpu,
        d_toks_gpu,
        n,
        1,
        int(host_layer_id),
        h_s0,
        h_s1,
        d_s0,
        copy_bytes // 8,
        IS_D2H=False,
        BLOCK_WORDS=_BLOCK_WORDS,
        num_warps=_NUM_WARPS,
    )
    st.note("kernel-h2d", n, n * copy_bytes, time.perf_counter() - t0)
    return True


def triton_uva_swap_layers_pf_lf(
    *,
    host_buf: torch.Tensor,
    dev_bufs: Sequence[torch.Tensor],
    host_indices: torch.Tensor,
    dev_indices: torch.Tensor,
    start_layer_id: int,
    page_size: int,
    pin_memory: bool = True,
    dev_layer_ptrs: Optional[torch.Tensor] = None,
) -> bool:
    """Single-launch persistent Triton H2D copy for a contiguous run of host layers
    (``page_first_direct`` -> ``dev_bufs``), used by ``load_to_device_layers_pagewise``.

    Eliminates GPU staging allocations and per-layer ``index_copy_`` launches while
    preserving exact ``LayerDoneCounter`` group-barrier semantics.
    Returns ``True`` if executed via Triton kernel, ``False`` to fall back to DMA.
    """
    st = _state()
    st.refresh()
    if not st.enabled:
        return False
    st.maybe_announce()
    num_layers = len(dev_bufs)
    num_tokens = int(host_indices.numel())
    if num_tokens == 0 or num_layers == 0:
        return True
    if page_size <= 0 or (num_tokens % page_size) != 0:
        st.note_fallback("h2d-layers", f"bad_page_size(tokens={num_tokens},ps={page_size})")
        return False
    num_pages = num_tokens // page_size
    total_items = num_pages * num_layers

    dev0 = dev_bufs[0]
    ok, copy_bytes, h_s0, h_s1, d_s0, reason = _can_use_kernel(
        host_buf=host_buf,
        dev_buf=dev0,
        page_size=page_size,
        pin_memory=pin_memory,
        total_items=total_items,
    )
    if not ok:
        st.note_fallback("h2d-layers", reason, items=total_items)
        return False
    bad_buf = _validate_dev_bufs(dev_bufs, dev0, d_s0)
    if bad_buf:
        st.note_fallback("h2d-layers", bad_buf, items=total_items)
        return False

    t0 = time.perf_counter()
    device = dev0.device
    h_pages_gpu, d_toks_gpu, n = _prepare_page_ids_gpu(
        host_indices, dev_indices, page_size, device
    )
    if n == 0:
        return True

    if (
        dev_layer_ptrs is not None
        and dev_layer_ptrs.device == device
        and dev_layer_ptrs.numel() == num_layers
    ):
        dev_ptrs = dev_layer_ptrs
    else:
        dev_ptrs = torch.tensor(
            [b.data_ptr() for b in dev_bufs], dtype=torch.uint64, device=device
        )

    grid_x = min(st.sms, n * num_layers)
    _triton_uva_swap_pf_lf_kernel[(grid_x,)](
        int(host_buf.data_ptr()),
        dev_ptrs,
        h_pages_gpu,
        d_toks_gpu,
        n,
        num_layers,
        int(start_layer_id),
        h_s0,
        h_s1,
        d_s0,
        copy_bytes // 8,
        IS_D2H=False,
        BLOCK_WORDS=_BLOCK_WORDS,
        num_warps=_NUM_WARPS,
    )
    st.note(
        "kernel-h2d-layers",
        n * num_layers,
        n * num_layers * copy_bytes,
        time.perf_counter() - t0,
    )
    return True


def triton_uva_swap_all_layer_lf_pf(
    *,
    dev_bufs: Sequence[torch.Tensor],
    host_buf: torch.Tensor,
    dev_indices: torch.Tensor,
    host_indices: torch.Tensor,
    page_size: int,
    pin_memory: bool = True,
    dev_layer_ptrs: Optional[torch.Tensor] = None,
    start_layer_id: int = 0,
) -> bool:
    """Single-launch persistent Triton D2H copy for all layers (device -> ``page_first_direct``).

    Returns ``True`` if executed via Triton kernel, ``False`` to fall back to DMA.
    """
    st = _state()
    st.refresh()
    if not st.enabled:
        return False
    st.maybe_announce()
    num_layers = len(dev_bufs)
    num_tokens = int(host_indices.numel())
    if num_tokens == 0 or num_layers == 0:
        return True
    if page_size <= 0 or (num_tokens % page_size) != 0:
        st.note_fallback("d2h-all", f"bad_page_size(tokens={num_tokens},ps={page_size})")
        return False
    num_pages = num_tokens // page_size
    total_items = num_pages * num_layers

    dev0 = dev_bufs[0]
    ok, copy_bytes, h_s0, h_s1, d_s0, reason = _can_use_kernel(
        host_buf=host_buf,
        dev_buf=dev0,
        page_size=page_size,
        pin_memory=pin_memory,
        total_items=total_items,
    )
    if not ok:
        st.note_fallback("d2h-all", reason, items=total_items)
        return False
    bad_buf = _validate_dev_bufs(dev_bufs, dev0, d_s0)
    if bad_buf:
        st.note_fallback("d2h-all", bad_buf, items=total_items)
        return False

    t0 = time.perf_counter()
    device = dev0.device
    h_pages_gpu, d_toks_gpu, n = _prepare_page_ids_gpu(
        host_indices, dev_indices, page_size, device
    )
    if n == 0:
        return True

    if (
        dev_layer_ptrs is not None
        and dev_layer_ptrs.device == device
        and dev_layer_ptrs.numel() == num_layers
    ):
        dev_ptrs = dev_layer_ptrs
    else:
        dev_ptrs = torch.tensor(
            [b.data_ptr() for b in dev_bufs], dtype=torch.uint64, device=device
        )

    grid_x = min(st.sms, n * num_layers)
    _triton_uva_swap_pf_lf_kernel[(grid_x,)](
        int(host_buf.data_ptr()),
        dev_ptrs,
        h_pages_gpu,
        d_toks_gpu,
        n,
        num_layers,
        int(start_layer_id),
        h_s0,
        h_s1,
        d_s0,
        copy_bytes // 8,
        IS_D2H=True,
        BLOCK_WORDS=_BLOCK_WORDS,
        num_warps=_NUM_WARPS,
    )
    st.note("kernel-d2h", n * num_layers, n * num_layers * copy_bytes, time.perf_counter() - t0)
    return True
