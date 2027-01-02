# SPDX-License-Identifier: Apache-2.0
"""SGLANG_PREFILL_ATTN_AMD_KERNELS: MiniMax-M3.1 extend (prefill and chunked prefill) sparse attention
on AITER's FlyDSL NVFP4 sparse prefill kernel (``aiter.ops.flydsl.sparse_pa_nvfp4_prefill``), gfx950 +
the packed NVFP4 pool, one KV head per rank. Default off.

The kernel's page (``aiter/ops/flydsl/kernels/sparse_pa_nvfp4_common.py``: 128 tokens, a K side then a
V side of 8192 B e2m1 data + 1024 B e4m3 scales) keeps K codes token-major like our pool row but
swizzles the K scales, transposes V to token-pair nibbles and stores V scales group-major, so the
pool cannot be read in place. Per layer the pages a forward's top-k selects are repacked
(NVFP4 -> NVFP4, 18 KiB each, no widening) into a scratch with each request's context at a
contiguous page range, like the Gluon path's bf16 gather but only for the selected pages.

Runs in the eager break of the breakable prefill graph (host lengths are read). Inert (warning
logged once) unless gfx950, flydsl >= 0.5 and an AITER that has ``sparse_pa_nvfp4_prefill`` are
importable. State contract: the per-forward metadata and the repack scratch are kept per (device,
stream): every layer of a forward writes and reads them on that stream, so reuse is ordered by the
stream (one scheduler thread; the metadata is rebuilt when the requests' host lengths change). A
scratch is kept for the life of the process once grown, at most 512 MiB per device and stream that
runs extend attention, outside the static memory fraction: size ``--mem-fraction-static`` with that
in mind; ``reset_state()`` releases it.
"""

from __future__ import annotations

import functools
import logging
from itertools import accumulate
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.srt.environ import envs
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)

_PAGE = 128
_D = 128
_TOPK = 16
_SIDE_BYTES = _PAGE * 72  # 8192 B codes + 1024 B scales per side and KV head
_PAGE_BYTES = 2 * _SIDE_BYTES
# Limit on the repack scratch of one forward: 512 MiB, about 3.7M context tokens summed over its requests.
# Above it flydsl_sparse_prefill returns None and the caller runs its existing path.
_MAX_SCRATCH_BYTES = 512 << 20


def _flydsl_ok(switch: str) -> bool:
    from sglang.srt.utils import is_gfx95_supported

    if not is_gfx95_supported():
        logger.warning("%s is set but the device is not gfx950: inert", switch)
        return False
    try:
        import flydsl
        from packaging.version import InvalidVersion, Version

        ver = Version(Version(flydsl.__version__).base_version)
    except (ImportError, AttributeError, InvalidVersion) as e:
        logger.warning("%s inert: %r", switch, e)
        return False
    if ver < Version("0.5.0"):
        logger.warning("%s inert: flydsl %s < 0.5.0", switch, ver)
        return False
    return True


@functools.cache
def prefill_attn_kernel():
    """AITER's ``sparse_pa_nvfp4_prefill``, or None (switch off, or inert and logged once).

    Reads SGLANG_PREFILL_ATTN_AMD_KERNELS once per process; tests that toggle it call .cache_clear()."""
    if not envs.SGLANG_PREFILL_ATTN_AMD_KERNELS.get() or not _flydsl_ok(
        "SGLANG_PREFILL_ATTN_AMD_KERNELS"
    ):
        return None
    try:
        from aiter.ops.flydsl import sparse_pa_nvfp4_prefill
    except (ImportError, AttributeError) as e:
        logger.warning(
            "SGLANG_PREFILL_ATTN_AMD_KERNELS inert: this AITER has no sparse_pa_nvfp4_prefill: %r",
            e,
        )
        return None
    logger.info("SGLANG_PREFILL_ATTN_AMD_KERNELS on: AITER FlyDSL NVFP4 sparse prefill")
    return sparse_pa_nvfp4_prefill


# ----------------------------------------------------------------- per-forward metadata


class _Meta:
    """Per forward: each token's request / position, each request's scratch page range."""

    def __init__(self, cu_seqlens, prefix_lens, q_lens, seq_lens_host, total_q):
        dev = cu_seqlens.device
        self.pages_per_req = [-(-int(s) // _PAGE) for s in seq_lens_host]
        self.total_pages = sum(self.pages_per_req)
        self.max_pages = max(self.pages_per_req)
        self.page_start = async_h2d(
            list(accumulate(self.pages_per_req, initial=0))[:-1],
            dtype=torch.int32,
            device=dev,
        )
        self.req_id = torch.repeat_interleave(
            torch.arange(len(q_lens), dtype=torch.int32, device=dev),
            async_h2d(q_lens, dtype=torch.int64, device=dev),
            output_size=total_q,
        )
        pos = torch.arange(total_q, dtype=torch.int32, device=dev)
        rid = self.req_id.long()
        self.kv_lens = (prefix_lens[rid] + pos - cu_seqlens[rid] + 1).to(torch.int32)
        # scratch page of each (request, logical block); clamped past a request's span
        cols = torch.arange(self.max_pages, dtype=torch.int32, device=dev)
        span = self.span = async_h2d(self.pages_per_req, dtype=torch.int32, device=dev)
        self.block_table = (
            self.page_start[:, None] + torch.minimum(cols[None, :], span[:, None] - 1)
        ).contiguous()
        self.page_req = torch.repeat_interleave(
            torch.arange(len(q_lens), dtype=torch.int32, device=dev),
            span.long(),
            output_size=self.total_pages,
        )
        self.page_pos = (
            torch.arange(self.total_pages, dtype=torch.int32, device=dev)
            - self.page_start[self.page_req.long()]
        )


# (device, stream handle) -> (host lengths, _Meta): one entry per stream, built and read on that stream.
_META: dict = {}


def _stream_key(device: torch.device) -> tuple:
    return (device, torch.cuda.current_stream(device).cuda_stream)


def _get_meta(cu_seqlens, prefix_lens, q_lens, seq_lens_host) -> _Meta:
    """Layer-invariant: rebuilt when the forward's requests (their host lengths) change; one entry
    per (device, stream). The key leaves out prefix_lens and cu_seqlens: within a forward both follow
    from q_lens and seq_lens (prefix = seq - q, cu = cumsum(q))."""
    skey = _stream_key(cu_seqlens.device)
    lens = (tuple(q_lens), tuple(seq_lens_host))
    hit = _META.get(skey)
    if hit is not None and hit[0] == lens:
        return hit[1]
    meta = _Meta(cu_seqlens, prefix_lens, q_lens, seq_lens_host, sum(q_lens))
    _META[skey] = (lens, meta)
    return meta


# ------------------------------------------------------------------- page repack


@triton.jit
def _repack_nvfp4_page_kernel(
    k_pay_ptr,
    k_sc_ptr,
    v_pay_ptr,
    v_sc_ptr,
    out_ptr,  # [pages, 18432] uint8, the AITER kernel's page
    flags_ptr,  # [pages] int8: page selected by some token's top-k
    page_req_ptr,
    page_pos_ptr,
    req_pool_ptr,
    req_to_token_ptr,
    stride_k_pay,
    stride_k_sc,
    stride_v_pay,
    stride_v_sc,
    stride_r2t,
    USE_FLAGS: tl.constexpr,
):
    p = tl.program_id(0)
    if USE_FLAGS:
        if tl.load(flags_ptr + p) == 0:
            return
    req = tl.load(page_req_ptr + p)
    pos = tl.load(page_pos_ptr + p)
    pool_row = tl.load(req_pool_ptr + req).to(tl.int64)
    slot = tl.load(req_to_token_ptr + pool_row * stride_r2t + pos * 128).to(tl.int64)
    src = slot // 128
    dst = out_ptr + p.to(tl.int64) * 18432

    # K codes: token-major [128 tok][64 B] in both layouts
    kb = tl.arange(0, 8192)
    tl.store(dst + kb, tl.load(k_pay_ptr + src * stride_k_pay + kb))

    tok = tl.arange(0, 128)[:, None]
    grp = tl.arange(0, 8)[None, :]
    # K scales [4 w][4 c][16 n][2 st][2 i]: token 32 w + 8 (n // 4) + 4 st + n % 4, group 2 c + i
    k_sc = tl.load(k_sc_ptr + src * stride_k_sc + tok * 8 + grp)
    r = tok % 32
    n = 4 * (r // 8) + r % 4
    k_sc_off = (
        (((tok // 32) * 4 + grp // 2) * 16 + n) * 2 + (r % 8) // 4
    ) * 2 + grp % 2
    tl.store(dst + 8192 + k_sc_off, k_sc)
    # V scales group-major [8 groups][128 tokens]
    v_sc = tl.load(v_sc_ptr + src * stride_v_sc + tok * 8 + grp)
    tl.store(dst + 9216 + 8192 + grp * 128 + tok, v_sc)

    # V codes [16 token octets][16 dim octets][8 dims][4 B], byte = dim d of tokens 2j (low), 2j + 1
    j = tl.arange(0, 64)[:, None]
    i = tl.arange(0, 64)[None, :]
    v_base = v_pay_ptr + src * stride_v_pay
    ve = tl.load(v_base + (2 * j) * 64 + i).to(tl.int32)
    vo = tl.load(v_base + (2 * j + 1) * 64 + i).to(tl.int32)
    lo = (ve & 0xF) | ((vo & 0xF) << 4)  # dim 2 i
    hi = (ve >> 4) | (vo & 0xF0)  # dim 2 i + 1
    t = 2 * j
    d = 2 * i
    off_lo = ((t // 8 * 16 + d // 8) * 8 + d % 8) * 4 + (t % 8) // 2
    tl.store(dst + 9216 + off_lo, lo.to(tl.uint8))
    tl.store(dst + 9216 + off_lo + 4, hi.to(tl.uint8))  # dim + 1 inside the same octet


# (device, stream handle) -> grow-only buffer. Module state: one scheduler thread per rank; reset_state()
# clears it (tests, or to give the memory back).
_SCRATCH: dict = {}


def reset_state() -> None:
    """Drop the per-forward metadata and the repack scratch."""
    _META.clear()
    _SCRATCH.clear()


@functools.cache
def _warn_scratch_oom() -> None:
    logger.warning(
        "SGLANG_PREFILL_ATTN_AMD_KERNELS: repack scratch out of device memory, "
        "running the existing path; lower --mem-fraction-static to keep the route"
    )


def _scratch(device: torch.device, pages: int) -> Optional[torch.Tensor]:
    """Grow-only repack scratch per (device, current stream): the pages are written and read on that
    stream and every layer of a forward reuses it, which is safe by stream order. Another stream gets
    its own buffer. None when growing it runs out of device memory (the caller falls back)."""
    key = _stream_key(device)
    buf = _SCRATCH.get(key)
    need = pages * _PAGE_BYTES
    if buf is None or buf.numel() < need:
        grow = -(-need // (64 << 20)) * (64 << 20)
        # Grows after the KV pool took its budget: out of memory falls back, it does not crash.
        try:
            buf = torch.empty(grow, dtype=torch.uint8, device=device)
        except torch.cuda.OutOfMemoryError:
            _warn_scratch_oom()
            return None
        _SCRATCH[key] = buf
    return buf[:need].view(pages, _PAGE_BYTES)


def _single_head_rows(cache: Nvfp4Cache) -> bool:
    pay, sc = cache.payload, cache.scales
    return (
        cache.num_heads == 1
        and cache.page_size == _PAGE
        and pay.dtype == torch.uint8
        and sc.dtype == torch.uint8
        and pay.shape[-1] == _D // 2
        and sc.shape[-1] == _D // 16
        and pay.stride(-1) == 1
        and pay.stride(-2) == _D // 2
        and sc.stride(-1) == 1
        and sc.stride(-2) == _D // 16
    )


def repack_pages(
    k_cache: Nvfp4Cache,
    v_cache: Nvfp4Cache,
    meta: _Meta,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    flags: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The forward's context pages of one layer in the AITER kernel's layout ``[pages, 18432]``
    (into ``out``, else the stream's scratch); with ``flags`` only the flagged pages are written
    (the rest are never read)."""
    if out is None:
        out = _scratch(k_cache.device, meta.total_pages)
        if out is None:
            raise torch.cuda.OutOfMemoryError("NVFP4 sparse prefill repack scratch")
    _repack_nvfp4_page_kernel[(meta.total_pages,)](
        k_cache.payload,
        k_cache.scales,
        v_cache.payload,
        v_cache.scales,
        out,
        flags if flags is not None else meta.page_req,
        meta.page_req,
        meta.page_pos,
        req_pool_indices,
        req_to_token,
        k_cache.payload.stride(0),
        k_cache.scales.stride(0),
        v_cache.payload.stride(0),
        v_cache.scales.stride(0),
        req_to_token.stride(0),
        USE_FLAGS=flags is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _page_flags_kernel(
    topk_ptr,
    req_id_ptr,
    page_start_ptr,
    span_ptr,
    flags_ptr,
    total_q,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rmask = rows < total_q
    req = tl.load(req_id_ptr + rows, mask=rmask, other=0)
    base = tl.load(page_start_ptr + req, mask=rmask, other=0)
    span = tl.load(span_ptr + req, mask=rmask, other=0)
    ids = tl.load(
        topk_ptr + rows[:, None] * TOPK + tl.arange(0, TOPK)[None, :],
        mask=rmask[:, None],
        other=-1,
    )
    one = tl.full([BLOCK, TOPK], 1, tl.int8)
    # Only ids inside the request's own page range are flagged (never a neighbour's page). Blocks of this kernel
    # may store the same value 1 to the same flag byte concurrently: the stores are idempotent, no block reads a
    # flag, and the flags are consumed by the repack kernel, a later launch on the same stream, so they are
    # visible by the kernel boundary (kernel end release, kernel start acquire; AMDGPU LLVM memory model).
    tl.store(
        flags_ptr + base[:, None] + ids, one, mask=(ids >= 0) & (ids < span[:, None])
    )


def selected_page_flags(topk_idx: torch.Tensor, meta: _Meta) -> torch.Tensor:
    """int8 ``[total_pages]``: 1 where some token's top-k selects the page."""
    flags = torch.zeros(meta.total_pages, dtype=torch.int8, device=topk_idx.device)
    total_q = topk_idx.shape[1]
    _page_flags_kernel[(triton.cdiv(total_q, 64),)](
        topk_idx,
        meta.req_id,
        meta.page_start,
        meta.span,
        flags,
        total_q,
        TOPK=_TOPK,
        BLOCK=64,
    )
    return flags


# ----------------------------------------------------------------------- entries


def can_use_flydsl_prefill_attn(
    q, k_cache, v_cache, sink, topk_idx, block_size_k, seq_lens_cpu, q_lens_cpu,
    q_scale, k_scale, v_scale, loc_mapping,
) -> bool:  # fmt: skip
    if (
        seq_lens_cpu is None
        or q_lens_cpu is None
        or len(q_lens_cpu) == 0
        or len(q_lens_cpu) != len(seq_lens_cpu)
    ):
        return False
    unit = lambda s: s is None or s == 1.0  # noqa: E731
    shapes_ok = (
        isinstance(k_cache, Nvfp4Cache)
        and isinstance(v_cache, Nvfp4Cache)
        and _single_head_rows(k_cache)
        and _single_head_rows(v_cache)
        and sink is None
        and loc_mapping is None
        and block_size_k == _PAGE
        and q.dim() == 3
        and q.shape[1] == 16
        and q.shape[2] == _D
        and q.dtype == torch.bfloat16
        and topk_idx.dim() == 3
        and topk_idx.shape[0] == 1
        and topk_idx.shape[2] == _TOPK
        and topk_idx.dtype in (torch.int32, torch.int64)
        and q.shape[0] == topk_idx.shape[1] == sum(int(n) for n in q_lens_cpu)
        and unit(q_scale)
        and unit(k_scale)
        and unit(v_scale)
    )
    return shapes_ok and prefill_attn_kernel() is not None


def flydsl_sparse_prefill(
    q: torch.Tensor,  # [T, 16, 128] bf16
    k_cache: Nvfp4Cache,
    v_cache: Nvfp4Cache,
    topk_idx: torch.Tensor,  # [1, T, 16] int32 logical blocks, -1 none
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    prefix_lens: torch.Tensor,
    seq_lens_cpu,
    q_lens_cpu,
    sm_scale: Optional[float] = None,
    selected_only: bool = True,
) -> Optional[torch.Tensor]:
    """bf16 ``[T, 16, 128]``, or None when the scratch limit is exceeded or the scratch cannot be
    allocated (caller falls back).

    ``selected_only`` repacks only the pages some token's top-k selects (the rest are never read);
    False repacks every page of the forward (the unit test compares the two)."""
    kernel = prefill_attn_kernel()
    q_lens = [int(n) for n in q_lens_cpu]
    seq_host = [
        int(s)
        for s in (
            seq_lens_cpu.tolist() if torch.is_tensor(seq_lens_cpu) else seq_lens_cpu
        )
    ]
    meta = _get_meta(cu_seqlens, prefix_lens, q_lens, seq_host)
    if meta.total_pages * _PAGE_BYTES > _MAX_SCRATCH_BYTES:
        return None
    if sm_scale is None:
        sm_scale = _D**-0.5
    q = q.contiguous()
    topk = topk_idx.to(torch.int32).contiguous()
    flags = selected_page_flags(topk, meta) if selected_only else None
    pages = _scratch(k_cache.device, meta.total_pages)
    if pages is None:
        return None
    repack_pages(k_cache, v_cache, meta, req_to_token, req_pool_indices, flags, pages)
    # causal key count of each row = its position + 1
    return kernel(
        q,
        pages,
        topk,
        meta.block_table,
        meta.req_id,
        meta.kv_lens,
        float(sm_scale),
        out=torch.empty_like(q),
    )
