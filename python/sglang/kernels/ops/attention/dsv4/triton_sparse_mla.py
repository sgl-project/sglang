"""Triton sparse MLA attention for DeepSeek-V4 / V4.1 on GPUs without FlashMLA (SM80).

Each query token attends to the keys its index lists select (``-1`` skips), with
an attention sink in the softmax denominator. Keys are read from:

- a paged V4.1 cache in the block-split ``V41`` (512 e4m3 + 16 ue8m0 scales) or
  ``V41_FP4`` (256 bytes of e2m1 pairs + 32 e4m3 scales) layout, decoded in the
  kernel from bytes, so no FP8 type is needed;
- or a flat bf16 ``[N, 512]`` workspace (sparse prefill).

A second ("extra") cache and index list, e.g. the compressed keys next to the
SWA window, join the same softmax. Up to ``SPLIT_TOKENS`` query tokens, every
32-key chunk is a program of its own and a second kernel combines the chunks
in a fixed order; larger batches run one program per (token, 16 heads). Neither
path depends on the other tokens in the batch. The two paths sum the keys in a
different order, though, so a token's bits can change when its batch crosses
``SPLIT_TOKENS``; they agree to rounding.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import _e2m1_code_to_fp32
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.quantization.fp8_bytes import e4m3_from_byte
from sglang.kernels.ops.quantization.fp8_utils import ue8m0_to_fp32 as _ue8m0_to_fp32

_FLAT, _V41, _V41_FP4 = 0, 1, 2
_FORMATS = {
    KVLayout.V41.bytes_per_token: _V41,
    KVLayout.V41_FP4.bytes_per_token: _V41_FP4,
}
SPLIT_TOKENS = 48
_BLOCK_H = 16
_BLOCK_N = 32


@triton.jit
def _read_kv(ptr, loc, ok, page_bytes, page_size, FMT: tl.constexpr):
    d = tl.arange(0, 512)
    loc = loc.to(tl.int64)
    if FMT == 0:
        kv = tl.load(
            ptr + loc[:, None] * 512 + d[None, :], mask=ok[:, None], other=0.0
        ).to(tl.bfloat16)
    else:
        page = (loc // page_size) * page_bytes
        row = loc % page_size
        if FMT == 1:
            code = tl.load(
                ptr + (page + row * 512)[:, None] + d[None, :],
                mask=ok[:, None],
                other=0,
            )
            scale = tl.load(
                ptr + (page + page_size * 512 + row * 16)[:, None] + (d // 32)[None, :],
                mask=ok[:, None],
                other=127,
            )
            kv = (e4m3_from_byte(code) * _ue8m0_to_fp32(scale)).to(tl.bfloat16)
        else:
            byte = tl.load(
                ptr + (page + row * 256)[:, None] + (d // 2)[None, :],
                mask=ok[:, None],
                other=0,
            ).to(tl.int32)
            # Even elements are the low nibble.
            code = tl.where((d[None, :] & 1) == 0, byte & 0xF, byte >> 4)
            scale = tl.load(
                ptr + (page + page_size * 256 + row * 32)[:, None] + (d // 16)[None, :],
                mask=ok[:, None],
                other=0,
            )
            kv = (_e2m1_code_to_fp32(code) * e4m3_from_byte(scale)).to(tl.bfloat16)
    return kv


@triton.jit
def _accumulate(q, kv, ok, o, best, total, softmax_scale):
    score = tl.dot(q, tl.trans(kv)) * softmax_scale
    score = tl.where(ok[None, :], score, float("-inf"))
    new_best = tl.maximum(tl.max(score, axis=1), best)
    p = tl.exp(score - new_best[:, None])
    alpha = tl.exp(best - new_best)
    total = total * alpha + tl.sum(p, axis=1)
    o = o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv)
    return o, new_best, total


@triton.jit
def _load_q(q_ptr, t, h, h_ok, q_stride_t, q_stride_h):
    d = tl.arange(0, 512)
    return tl.load(
        q_ptr + t * q_stride_t + h[:, None] * q_stride_h + d[None, :],
        mask=h_ok[:, None],
        other=0.0,
    )


@triton.jit
def _sparse_mla_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    ekv_ptr,
    eidx_ptr,
    elen_ptr,
    sink_ptr,
    o_ptr,
    q_stride_t,
    q_stride_h,
    idx_stride,
    eidx_stride,
    page_bytes,
    page_size,
    epage_bytes,
    epage_size,
    heads,
    width,
    ewidth,
    softmax_scale,
    BH: tl.constexpr,
    BN: tl.constexpr,
    FMT: tl.constexpr,
    EFMT: tl.constexpr,
    EXTRA: tl.constexpr,
    HAS_LEN: tl.constexpr,
    HAS_ELEN: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    h_ok = h < heads
    q = _load_q(q_ptr, t, h, h_ok, q_stride_t, q_stride_h)
    o = tl.zeros((BH, 512), tl.float32)
    # A finite floor: a row with no valid index comes out as zeros.
    best = tl.full((BH,), -1e30, tl.float32)
    total = tl.zeros((BH,), tl.float32)

    end = width
    if HAS_LEN:
        end = tl.minimum(tl.load(len_ptr + t).to(tl.int32), width)
    for start in range(0, end, BN):
        pos = start + tl.arange(0, BN)
        loc = tl.load(idx_ptr + t * idx_stride + pos, mask=pos < end, other=-1)
        ok = loc >= 0
        kv = _read_kv(kv_ptr, tl.where(ok, loc, 0), ok, page_bytes, page_size, FMT)
        o, best, total = _accumulate(q, kv, ok, o, best, total, softmax_scale)
    if EXTRA:
        eend = ewidth
        if HAS_ELEN:
            eend = tl.minimum(tl.load(elen_ptr + t).to(tl.int32), ewidth)
        for start in range(0, eend, BN):
            pos = start + tl.arange(0, BN)
            loc = tl.load(eidx_ptr + t * eidx_stride + pos, mask=pos < eend, other=-1)
            ok = loc >= 0
            kv = _read_kv(
                ekv_ptr, tl.where(ok, loc, 0), ok, epage_bytes, epage_size, EFMT
            )
            o, best, total = _accumulate(q, kv, ok, o, best, total, softmax_scale)

    sink = tl.load(sink_ptr + h, mask=h_ok, other=0.0).to(tl.float32)
    total = total + tl.exp(sink - best)
    d = tl.arange(0, 512)
    tl.store(
        o_ptr + t * (heads * 512) + h[:, None] * 512 + d[None, :],
        (o / total[:, None]).to(tl.bfloat16),
        mask=h_ok[:, None],
    )


@triton.jit
def _sparse_mla_split_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    ekv_ptr,
    eidx_ptr,
    elen_ptr,
    part_ptr,
    q_stride_t,
    q_stride_h,
    idx_stride,
    eidx_stride,
    page_bytes,
    page_size,
    epage_bytes,
    epage_size,
    heads,
    width,
    ewidth,
    first_extra,
    chunks,
    softmax_scale,
    BH: tl.constexpr,
    BN: tl.constexpr,
    FMT: tl.constexpr,
    EFMT: tl.constexpr,
    HAS_LEN: tl.constexpr,
    HAS_ELEN: tl.constexpr,
):
    # One BN-key chunk of the index lists: (o, max, sum) of its own softmax.
    t = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    h_ok = h < heads
    chunk = tl.program_id(2)
    offset = tl.arange(0, BN)
    if chunk < first_extra:
        end = width
        if HAS_LEN:
            end = tl.minimum(tl.load(len_ptr + t).to(tl.int32), width)
        pos = chunk * BN + offset
        loc = tl.load(idx_ptr + t * idx_stride + pos, mask=pos < end, other=-1)
        ok = loc >= 0
        kv = _read_kv(kv_ptr, tl.where(ok, loc, 0), ok, page_bytes, page_size, FMT)
    else:
        eend = ewidth
        if HAS_ELEN:
            eend = tl.minimum(tl.load(elen_ptr + t).to(tl.int32), ewidth)
        pos = (chunk - first_extra) * BN + offset
        loc = tl.load(eidx_ptr + t * eidx_stride + pos, mask=pos < eend, other=-1)
        ok = loc >= 0
        kv = _read_kv(ekv_ptr, tl.where(ok, loc, 0), ok, epage_bytes, epage_size, EFMT)
    q = _load_q(q_ptr, t, h, h_ok, q_stride_t, q_stride_h)
    o, best, total = _accumulate(
        q,
        kv,
        ok,
        tl.zeros((BH, 512), tl.float32),
        tl.full((BH,), -1e30, tl.float32),
        tl.zeros((BH,), tl.float32),
        softmax_scale,
    )
    d = tl.arange(0, 512)
    part = part_ptr + (t * chunks + chunk) * heads * 514 + h * 514
    tl.store(part[:, None] + d[None, :], o, mask=h_ok[:, None])
    tl.store(part + 512, best, mask=h_ok)
    tl.store(part + 513, total, mask=h_ok)


@triton.jit
def _sparse_mla_combine_kernel(part_ptr, sink_ptr, o_ptr, heads, chunks):
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, 512)
    acc = tl.zeros((512,), tl.float32)
    best = tl.full((1,), -1e30, tl.float32)
    total = tl.zeros((1,), tl.float32)
    for chunk in range(0, chunks):
        part = part_ptr + (t * chunks + chunk) * heads * 514 + h * 514
        m = tl.load(part + 512 + tl.arange(0, 1))
        s = tl.load(part + 513 + tl.arange(0, 1))
        new_best = tl.maximum(best, m)
        keep, add = tl.exp(best - new_best), tl.exp(m - new_best)
        acc = acc * keep + tl.load(part + d) * add
        total = total * keep + s * add
        best = new_best
    total = total + tl.exp(tl.load(sink_ptr + h).to(tl.float32) - best)
    tl.store(o_ptr + (t * heads + h) * 512 + d, (acc / total).to(tl.bfloat16))


def _cache_args(cache: torch.Tensor):
    """(byte or bf16 view, format, page stride in bytes, page size)."""
    if cache.dtype == torch.bfloat16:
        cache = cache.reshape(-1, cache.shape[-1])
        assert cache.is_contiguous() and cache.shape[-1] == 512, cache.shape
        return cache, _FLAT, 0, 1
    # [pages, page_size, 1, bytes per token], a view whose stride(0) is the
    # padded page stride (DeepseekV4AttnBackend.forward builds it).
    fmt = _FORMATS.get(cache.shape[-1])
    if fmt is None:
        raise ValueError(
            f"unsupported KV layout: {cache.shape[-1]} bytes per token; "
            "expected the block-split V41 (528) or V41_FP4 (288) layout"
        )
    return cache.view(torch.uint8), fmt, cache.stride(0), cache.shape[1]


def _rows(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


def triton_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: torch.Tensor,
    softmax_scale: float,
    extra_kv: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse MLA over ``kv`` (and ``extra_kv``): ``q`` ``[T, H, 512]`` bf16 ->
    ``[T, H, 512]`` bf16.

    ``indices`` ``[T, ...]`` holds slots of ``kv`` (token rows of a paged cache,
    rows of a flat one), ``-1`` for none; ``topk_length`` ``[T]`` optionally
    bounds each row. ``attn_sink`` ``[H]`` joins the softmax denominator.
    """
    tokens, heads, dim = q.shape
    assert dim == 512 and q.stride(2) == 1, (q.shape, q.stride())
    assert attn_sink.shape[0] >= heads, (attn_sink.shape, heads)
    out = q.new_empty(tokens, heads, dim, dtype=torch.bfloat16)
    if tokens == 0:
        return out
    indices = _rows(indices)
    kv, fmt, page_bytes, page_size = _cache_args(kv)
    extra = extra_kv is not None and extra_indices is not None
    if extra:
        extra_indices = _rows(extra_indices)
        ekv, efmt, epage_bytes, epage_size = _cache_args(extra_kv)
    else:
        extra_indices = indices
        ekv, efmt, epage_bytes, epage_size = kv, fmt, page_bytes, page_size
    has_elen = extra and extra_topk_length is not None
    lengths = indices if topk_length is None else topk_length.reshape(-1)
    elengths = extra_topk_length.reshape(-1) if has_elen else indices
    common = (
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        extra_indices.stride(0),
        page_bytes,
        page_size,
        epage_bytes,
        epage_size,
        heads,
        indices.shape[1],
        extra_indices.shape[1],
    )
    flags = dict(
        BH=_BLOCK_H,
        BN=_BLOCK_N,
        FMT=fmt,
        EFMT=efmt,
        HAS_LEN=topk_length is not None,
        HAS_ELEN=has_elen,
    )
    head_blocks = triton.cdiv(heads, _BLOCK_H)
    if tokens <= SPLIT_TOKENS:
        first_extra = triton.cdiv(indices.shape[1], _BLOCK_N)
        chunks = first_extra + (
            triton.cdiv(extra_indices.shape[1], _BLOCK_N) if extra else 0
        )
        part = torch.empty(
            tokens, chunks, heads, 514, dtype=torch.float32, device=q.device
        )
        _sparse_mla_split_kernel[(tokens, head_blocks, chunks)](
            q,
            kv,
            indices,
            lengths,
            ekv,
            extra_indices,
            elengths,
            part,
            *common,
            first_extra,
            chunks,
            float(softmax_scale),
            **flags,
            num_warps=4,
        )
        _sparse_mla_combine_kernel[(tokens, heads)](
            part, attn_sink, out, heads, chunks, num_warps=2
        )
        return out
    _sparse_mla_kernel[(tokens, head_blocks)](
        q,
        kv,
        indices,
        lengths,
        ekv,
        extra_indices,
        elengths,
        attn_sink,
        out,
        *common,
        float(softmax_scale),
        EXTRA=extra,
        **flags,
        num_warps=8,
    )
    return out
