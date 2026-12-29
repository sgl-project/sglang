# SPDX-License-Identifier: Apache-2.0
"""Windowed SSA2 over the video prefix of a packed sequence."""

from __future__ import annotations

import math
from functools import lru_cache

import torch

from sglang.kernels.ops.attention import ssa2_prepare
from sglang.kernels.ops.attention.ssa2_merge import ssa2_merge
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _cached_block_sizes,
    _sm90_sparse_attention,
)

_SCALE = 128**-0.5


def _pack(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid: tuple[int, int, int]
) -> torch.Tensor:
    """Reuse a packed Ulysses allocation when the three views are interleaved."""
    n, h, d = q.shape
    if (
        q.stride() == k.stride() == v.stride() == (h * 3 * d, 3 * d, 1)
        and q.data_ptr() % 16 == 0
        and q.data_ptr() + d * q.element_size()
        == k.data_ptr()
        == v.data_ptr() - d * v.element_size()
        and q.untyped_storage().data_ptr()
        == k.untyped_storage().data_ptr()
        == v.untyped_storage().data_ptr()
    ):
        return q.as_strided((n, h, 3, d), (h * 3 * d, 3 * d, d, 1)).view(*grid, h, 3, d)
    return torch.stack((q, k, v), dim=2).view(*grid, h, 3, d)


@lru_cache(maxsize=1)
def _sm120_ops():
    from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
    from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
        quantize_sage_kv_sm120,
        quantize_sage_q_sm120,
    )

    return (
        quantize_sage_q_sm120,
        quantize_sage_kv_sm120,
        bsa_attn_sm120_blk64_sage_fwd,
    )


def _selected(plan):
    q, k, v = plan.q, plan.k, plan.v
    ids = plan.indices.unsqueeze(0)
    keep = ids.shape[-1]
    sm = torch.cuda.get_device_capability(q.device)
    if sm == (12, 0):
        quantize_q, quantize_kv, attention = _sm120_ops()
        qi, qs = quantize_q(q.unsqueeze(0))
        ki, vf, ks, vs, mean = quantize_kv(
            k.unsqueeze(0), v.unsqueeze(0), return_k_mean=True
        )
        # Merging the three partitions requires the per-query FP32 log normalizer.
        out, lse = attention(
            qi,
            ki,
            vf,
            qs,
            ks,
            vs,
            ids,
            keep,
            block_sizes=_cached_block_sizes(q.shape[1], q.device),
            softmax_scale=_SCALE,
            return_lse=True,
            backend="cute_dsl",
        )
        return out[0], lse[0], (qi, qs, mean)

    q, k, v = (a.transpose(0, 1).unsqueeze(0) for a in (q, k, v))
    if sm == (9, 0):
        # The SM90 Sage kernel has K128 geometry. Use the native K64 path
        # so the selected and omitted sets remain exact complements.
        out, lse = _sm90_sparse_attention(q, k, v, ids, keep, _SCALE, return_lse=True)
    elif sm in ((10, 0), (10, 3)):
        from flashinfer.cake_sage_block_sparse_attention_backend import (
            bsa_attn_sm100_sage_quantize_fwd_cake,
        )

        out, lse = bsa_attn_sm100_sage_quantize_fwd_cake(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            ids,
            keep,
            block_sizes=_cached_block_sizes(q.shape[1], q.device),
            softmax_scale=_SCALE,
            return_lse=True,
        )
    else:
        raise ValueError(f"Unsupported SSA2 compute capability {sm}")
    return out[0].transpose(0, 1), lse[0], None


def video_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    valid_tokens: int,
    sparsity: float,
    dense,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """One Ulysses head shard in token-major order, with optional pad rows.

    Dense context queries attend to all valid keys. Video queries attend to
    context keys (including the sink) and two disjoint sets of video keys.
    Return None for a grid outside the sparse contract, before any launches.
    """
    from sglang.srt.runtime_context import get_stream

    if sinks is not None:
        # Keep complete frames for the temporal neighbours. The residual
        # frames join the dense suffix as both queries and keys.
        frames, height, width = grid
        period = 64 // math.gcd(height * width, 64)
        grid = (frames - frames % period, height, width)
    n = math.prod(grid)
    q_heads, kv_heads = q.shape[1], k.shape[1]
    chunk = 8 if sinks is not None else q_heads
    group = q_heads // kv_heads
    blocks = n // 64
    keep = blocks - math.floor(sparsity * blocks)
    if (
        q.device.type != "cuda"
        or any(t.device != q.device or t.dtype != torch.bfloat16 for t in (q, k, v))
        or q.shape[-1] != 128
        or k.shape != v.shape
        or q.shape[::2] != k.shape[::2]
        or q_heads % kv_heads
        or (sinks is not None and (group != 8 or sinks.shape != (q_heads,)))
        or (sinks is None and group != 1)
        or not n < valid_tokens <= q.shape[0]
        or n % 64
        or grid[1] * grid[2] % 16
        or not 12 <= keep < blocks
        or chunk * blocks * blocks >= 2**31
        or (
            n * chunk * 384 >= 2**31
            and torch.cuda.get_device_capability(q.device) != (10, 3)
        )
        or torch.cuda.get_device_capability(q.device)
        not in ((9, 0), (10, 0), (10, 3), (12, 0))
    ):
        return None
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SSA2 requires eager attention")
        current = torch.cuda.current_stream(q.device)
        aux = get_stream(f"ssa2_context_{q.device.index}")
        aux.wait_stream(current)
        for tensor in (q, k, v):
            tensor.record_stream(aux)
        # FlashAttention on Base excludes the sink. Preview includes it.
        with torch.cuda.stream(aux):
            ctx_out = dense.forward(
                q[None, n:valid_tokens],
                k[None, :valid_tokens],
                v[None, :valid_tokens],
                return_softmax_lse=sinks is not None,
            )
            if sinks is not None:
                from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
                    apply_attention_sink_and_pad,
                )

                sinks.record_stream(aux)
                ctx_out = apply_attention_sink_and_pad(
                    *ctx_out, sinks, valid_tokens - n
                )
            ctx, ctx_lse = dense.forward(
                q[None, :n],
                k[None, n:valid_tokens],
                v[None, n:valid_tokens],
                return_softmax_lse=True,
            )
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        # Pack a single KV group at a time. No replicated KV is exchanged
        # or materialized outside the packed SSA2 input.
        for start in range(0, q_heads, chunk):
            heads = slice(start, start + chunk)
            kv = slice(start // group, (start + chunk) // group)
            q_part = q[:n, heads]
            packed = _pack(
                q_part, k[:n, kv].expand_as(q_part), v[:n, kv].expand_as(q_part), grid
            )
            plan = ssa2_prepare(packed, keep)
            selected, lse, centering = _selected(plan)
            if start == 0:
                current.wait_stream(aux)
                for tensor in (ctx_out, ctx, ctx_lse):
                    tensor.record_stream(current)
            ssa2_merge(
                selected,
                lse,
                plan,
                ctx[0, :, heads],
                ctx_lse[0, heads],
                out[:n, heads],
                centering=centering,
                sinks=sinks[heads] if sinks is not None else None,
            )
            del packed, plan, selected, lse, centering
        out[n:valid_tokens].copy_(ctx_out[0])
        # Padding is a separate varlen sequence. It must never act as context.
        if valid_tokens < q.shape[0]:
            out[valid_tokens:] = dense.forward(
                q[None, valid_tokens:], k[None, valid_tokens:], v[None, valid_tokens:]
            )[0]
    return out
