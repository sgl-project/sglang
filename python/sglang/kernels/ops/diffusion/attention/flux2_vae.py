# SPDX-License-Identifier: Apache-2.0
"""2D L2-resident tiled attention for 512-wide KL VAE mid-block bottlenecks.

PyTorch's SDPA falls back to an SM80 memory-efficient FMHA kernel for
``head_dim=512`` (cuDNN FlashAttention caps at ``head_dim <= 256``). On SM90+
GPUs, tiling Q and K into large blocks (``8192 x 8192`` on Hopper SM90 for
``tokens >= 16384``, ``4096 x 4096`` otherwise) executes both ``Q @ K^T`` and
``P @ V`` on native Tensor Core GEMMs with FP32 accumulation and FP32 post-GEMM
row normalization.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_MIN_TOKENS = 4096
_SUPPORTED_WIDTH = 512
_Q_TILE = 4096
_K_TILE = 4096
_SM90_LARGE_MIN_TOKENS = 16384
_SM90_LARGE_TILE = 8192


def _select_tile_shape(tokens: int) -> tuple[int, int]:
    from sglang.kernels.arch import current_arch

    if current_arch().is_sm(9, 0) and tokens >= _SM90_LARGE_MIN_TOKENS:
        return min(_SM90_LARGE_TILE, tokens), min(_SM90_LARGE_TILE, tokens)
    return min(_Q_TILE, tokens), min(_K_TILE, tokens)


@triton.jit
def _tile_online_softmax_bf16(
    logits_ptr,
    probs_ptr,
    m_ptr,
    l_ptr,
    alpha_ptr,
    cols,
    logits_stride,
    probs_stride,
    scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FIRST_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < cols
    vals = (
        tl.load(
            logits_ptr + row.to(tl.int64) * logits_stride + offs,
            mask=mask,
            other=-float("inf"),
        )
        * scale
    )
    blk_max = tl.max(vals, axis=0)
    if FIRST_TILE:
        new_m = blk_max
        p = tl.where(mask, tl.exp(vals - new_m), 0.0)
        new_l = tl.sum(p, axis=0)
        tl.store(m_ptr + row, new_m)
        tl.store(l_ptr + row, new_l)
        tl.store(
            probs_ptr + row.to(tl.int64) * probs_stride + offs,
            p.to(tl.bfloat16),
            mask=mask,
        )
    else:
        old_m = tl.load(m_ptr + row)
        old_l = tl.load(l_ptr + row)
        new_m = tl.maximum(old_m, blk_max)
        alpha = tl.exp(old_m - new_m)
        p = tl.where(mask, tl.exp(vals - new_m), 0.0)
        new_l = old_l * alpha + tl.sum(p, axis=0)
        tl.store(m_ptr + row, new_m)
        tl.store(l_ptr + row, new_l)
        tl.store(alpha_ptr + row, alpha)
        tl.store(
            probs_ptr + row.to(tl.int64) * probs_stride + offs,
            p.to(tl.bfloat16),
            mask=mask,
        )


@triton.jit
def _acc_update_or_finalize(
    acc_ptr,
    pv_ptr,
    alpha_ptr,
    l_ptr,
    out_ptr,
    width: tl.constexpr,
    IS_LAST: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, width)
    idx = row.to(tl.int64) * width + offs
    a = tl.load(alpha_ptr + row)
    acc = tl.load(acc_ptr + idx) * a + tl.load(pv_ptr + idx)
    if IS_LAST:
        inv_l = 1.0 / tl.load(l_ptr + row)
        tl.store(out_ptr + idx, (acc * inv_l).to(tl.bfloat16))
    else:
        tl.store(acc_ptr + idx, acc)


@triton.jit
def _finalize_only(
    acc_ptr,
    l_ptr,
    out_ptr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, width)
    idx = row.to(tl.int64) * width + offs
    inv_l = 1.0 / tl.load(l_ptr + row)
    acc = tl.load(acc_ptr + idx)
    tl.store(out_ptr + idx, (acc * inv_l).to(tl.bfloat16))


def try_flux2_vae_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor | None:
    """Compute exact-softmax 2D-tiled BF16 attention for 512-wide VAE bottlenecks."""
    if not (
        query.ndim == 3
        and query.shape == key.shape == value.shape
        and query.shape[0] >= 1
        and query.shape[1] >= _MIN_TOKENS
        and query.shape[2] == _SUPPORTED_WIDTH
        and query.is_cuda
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
    ):
        return None

    batch, tokens, width = query.shape
    device = query.device
    preferred_q, preferred_k = _select_tile_shape(tokens)
    tile_candidates = [(preferred_q, preferred_k)]
    fallback_pair = (min(_Q_TILE, tokens), min(_K_TILE, tokens))
    if fallback_pair != (preferred_q, preferred_k):
        tile_candidates.append(fallback_pair)

    output = logits = probs = acc = pv = m_buf = l_buf = alpha_buf = None
    q_tile = k_tile = 0
    for q_cand, k_cand in tile_candidates:
        try:
            output = torch.empty_like(query)
            logits = torch.empty((q_cand, k_cand), device=device, dtype=torch.float32)
            probs = torch.empty((q_cand, k_cand), device=device, dtype=torch.bfloat16)
            acc = torch.empty((q_cand, width), device=device, dtype=torch.float32)
            pv = torch.empty((q_cand, width), device=device, dtype=torch.float32)
            m_buf = torch.empty((q_cand,), device=device, dtype=torch.float32)
            l_buf = torch.empty((q_cand,), device=device, dtype=torch.float32)
            alpha_buf = torch.empty((q_cand,), device=device, dtype=torch.float32)
            q_tile, k_tile = q_cand, k_cand
            break
        except torch.OutOfMemoryError:
            output = logits = probs = acc = pv = m_buf = l_buf = alpha_buf = None
    if output is None:
        return None
    block_n = triton.next_power_of_2(k_tile)

    scale = 1.0 / math.sqrt(width)
    num_k = (tokens + k_tile - 1) // k_tile

    with torch.cuda.device(device):
        for b in range(batch):
            q0, k0, v0, out0 = query[b], key[b], value[b], output[b]
            kt = k0.T
            for qs in range(0, tokens, q_tile):
                qn = min(q_tile, tokens - qs)
                q_sl = q0[qs : qs + qn]
                acc_sl = acc[:qn]
                pv_sl = pv[:qn]
                out_sl = out0[qs : qs + qn]
                for ki in range(num_k):
                    ks = ki * k_tile
                    kn = min(k_tile, tokens - ks)
                    sc = logits[:qn, :kn]
                    pr = probs[:qn, :kn]
                    torch.mm(q_sl, kt[:, ks : ks + kn], out_dtype=torch.float32, out=sc)
                    _tile_online_softmax_bf16[(qn,)](
                        sc,
                        pr,
                        m_buf,
                        l_buf,
                        alpha_buf,
                        kn,
                        sc.stride(0),
                        pr.stride(0),
                        scale=scale,
                        BLOCK_N=block_n,
                        FIRST_TILE=(ki == 0),
                        num_warps=8,
                    )
                    if ki == 0:
                        torch.mm(
                            pr,
                            v0[ks : ks + kn],
                            out_dtype=torch.float32,
                            out=acc_sl,
                        )
                        if num_k == 1:
                            _finalize_only[(qn,)](
                                acc_sl, l_buf, out_sl, width=width, num_warps=4
                            )
                    else:
                        torch.mm(
                            pr,
                            v0[ks : ks + kn],
                            out_dtype=torch.float32,
                            out=pv_sl,
                        )
                        _acc_update_or_finalize[(qn,)](
                            acc_sl,
                            pv_sl,
                            alpha_buf,
                            l_buf,
                            out_sl,
                            width=width,
                            IS_LAST=(ki == num_k - 1),
                            num_warps=4,
                        )
    return output
