# SPDX-License-Identifier: Apache-2.0
"""Sage selected attention for K128 parents on Hopper and Blackwell."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from .layout import check_selected

_MAX_FLAT = 2**31 - 1
_SCALE = 128**-0.5


@triton.jit
def _expand(
    Ids, Children, Counts, nb, n64, start, rows, keep, width, BLOCK: tl.constexpr
):
    # Two Q64 rows share a Q128 list. A missing second K64 can occur only
    # at the end of the sorted row. Never emit an out-of-range index.
    i, h = tl.program_id(0), tl.program_id(1).to(tl.int64)
    src = Ids + (h * nb + start + i) * keep
    j = tl.arange(0, BLOCK)
    x = tl.load(src + j // 2, j < width, 0)
    child = tl.minimum(2 * x + (j & 1), n64 - 1)
    dst = h * rows + 2 * i
    tl.store(Children + dst * width + j, child, j < width)
    tl.store(Children + (dst + 1) * width + j, child, (j < width) & (2 * i + 1 < rows))
    if Counts is not None:
        last = tl.load(src + keep - 1)
        count = 2 * keep - (last == nb - 1).to(tl.int32)
        tl.store(Counts + dst, count)
        tl.store(Counts + dst + 1, count, 2 * i + 1 < rows)


def _metadata(ids, n, start, length):
    h, nb, keep = ids.shape
    n64, rows = n // 64, length // 64
    width = min(n64, 2 * keep)
    children = ids.new_empty((1, h, rows, width))
    counts = ids.new_empty((1, h, rows)) if n64 % 2 and keep < nb else None
    block = triton.next_power_of_2(max(32, width))
    _expand[(triton.cdiv(rows, 2), h)](
        ids,
        children,
        counts,
        nb,
        n64,
        start // 128,
        rows,
        keep,
        width,
        block,
        num_warps=1 if block <= 128 else 4,
    )
    return children, counts


@triton.jit
def _restore(
    Y,
    LSE,
    Q8,
    QS,
    Mean,
    Out,
    Corrected,
    rows,
    stride,
    H: tl.constexpr,
    GROUP: tl.constexpr,
):
    # The SM120 attention normalizer refers to centered INT8 keys. Apply the
    # missing logit using the actual quantized Q and the BF16 mean subtracted
    # by the library. Fuse BHSD -> NHD with this pass.
    h = tl.program_id(1)
    t = tl.program_id(0) * 32 + tl.arange(0, 32)
    d = tl.arange(0, 128)
    src = (h * rows + t[:, None]) * 128 + d[None, :]
    q = tl.load(Q8 + src).to(tl.float32)
    mean = tl.load(Mean + (h // GROUP) * 128 + d).to(tl.float32)
    scale = tl.load(QS + h * ((rows + 127) // 128 * 4) + tl.program_id(0))
    bias = tl.sum(q * mean[None, :], 1) * (scale * 0.08838834764831845)
    z = tl.load(LSE + h * rows + t)
    tl.store(Corrected + h.to(tl.int64) * stride + t, z + bias)
    y = tl.load(Y + src)
    tl.store(Out + (t[:, None] * H + h) * 128 + d[None, :], y)


@lru_cache(maxsize=1)
def _sm120_ops():
    from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
    from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
        quantize_sage_kv_sm120,
        quantize_sage_q_sm120,
    )

    return quantize_sage_q_sm120, quantize_sage_kv_sm120, bsa_attn_sm120_blk64_sage_fwd


def _aligned(x):
    # CAKE quantization uses 32-byte vector loads even for contiguous views.
    return (x if x.data_ptr() % 32 == 0 else x.clone()).unsqueeze(0)


def _chunk_rows(n, heads, keep):
    # Q, output and [H,Q64,capacity] each need to fit signed 32-bit indexing.
    per_tile = heads * max(128 * 128, 2 * min(n // 64, 2 * keep))
    tiles = _MAX_FLAT // per_tile
    if tiles < 1:
        raise ValueError("Sage index capacity is too large for a Q128 tile")
    return min(n, 128 * tiles)


def _attend(q, k, v, ids, sm120):
    n, h, _ = q.shape
    if k.numel() > _MAX_FLAT:
        raise ValueError("a full KV tensor must fit signed 32-bit element offsets")
    chunk = _chunk_rows(n, h, ids.shape[-1])
    y = torch.empty_like(q)
    z = q.new_empty((h, n), dtype=torch.float32)
    if sm120:
        quantize_q, quantize_kv, attention = _sm120_ops()
        ki, vf, ks, vs, mean = quantize_kv(
            k.transpose(0, 1)[None], v.transpose(0, 1)[None], return_k_mean=True
        )
    else:
        from flashinfer.cake_sage_block_sparse_attention_backend import (
            bsa_attn_sm100_sage_quantize_fwd_cake as attention,
        )

        kb, vb = _aligned(k), _aligned(v)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        length = end - start
        indices, counts = _metadata(ids, n, start, length)
        params = dict(q2k_block_nums=counts, softmax_scale=_SCALE, return_lse=True)
        if sm120:
            qi, qs = quantize_q(q[start:end].transpose(0, 1)[None])
            out, lse = attention(
                qi,
                ki,
                vf,
                qs,
                ks,
                vs,
                indices,
                indices.shape[-1],
                backend="cute_dsl",
                **params,
            )
            _restore[(length // 32, h)](
                out,
                lse,
                qi,
                qs,
                mean,
                y[start:end],
                z[:, start:end],
                length,
                n,
                h,
                h // k.shape[1],
                num_warps=4,
            )
            del qi, qs, out, lse
        else:
            # The CAKE quantizer does not center K. Its LSE is already in ln.
            _, lse = attention(
                _aligned(q[start:end]),
                kb,
                vb,
                indices,
                indices.shape[-1],
                out=y[None, start:end],
                lse=z[None] if length == n else None,
                **params,
            )
            if length != n:
                z[:, start:end].copy_(lse[0])
            del lse
        del indices, counts, params
    return y, z


@torch.inference_mode()
def selected(q, k, v, ids, n):
    """Native GQA. Return BF16 [n,H,128] and natural-log FP32 LSE [H,n]."""
    check_selected(q, k, v, ids, n)
    if n % 64:
        raise ValueError("Sage requires a 64-aligned video prefix")
    sm = torch.cuda.get_device_capability(q.device)
    if sm == (9, 0):
        # The FlashInfer K64 path targets Blackwell. Hopper computes online
        # INT8 QK and FP8 PV with two Q64 tiles per routed Q128.
        from .hopper import _sage_selected

        return _sage_selected(q, k, v, ids, n)
    if sm not in ((10, 0), (10, 3), (12, 0)):
        raise ValueError("Sage requires SM90, SM100, SM103 or SM120")
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        q, k, v = q[:n], k[:n], v[:n]
        h = q.shape[1]
        if ids.shape[-1] == 0:
            return torch.zeros_like(q), q.new_full(
                (h, n), -float("inf"), dtype=torch.float32
            )
        sm120 = sm == (12, 0)
        return _attend(q, k, v, ids, sm120)
